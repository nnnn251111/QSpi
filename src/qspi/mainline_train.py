"""Single-right-arm segmented training; this entry never alters legacy presets."""
import argparse
import dataclasses
import functools
import json
import os
from pathlib import Path
import shutil
import sys
import time
import subprocess

import numpy as np
from qspi.frontend import ROOT, fingerprint, load_config

OPENPI = ROOT / "deploy_pi05/openpi-RLT"


def cadence_indices(lengths, stride):
    if stride < 1 or any(n <= 0 for n in lengths):
        raise ValueError("Invalid episode lengths/cadence")
    indices, offset = [], 0
    for n in lengths:
        indices.extend(range(offset, offset+n, stride))
        offset += n
    return indices


def validate_mask_archive(packed, shape, source_indices, frame_count, stride):
    expected_shape=(2,480,640)
    if tuple(int(x) for x in shape)!=expected_shape:
        raise ValueError("Unexpected packed mask shape")
    expected_indices=np.arange(0,frame_count,stride)
    if not np.array_equal(source_indices,expected_indices):
        raise ValueError("Mask updates do not match the deployment cadence")
    bits=np.unpackbits(np.asarray(packed,dtype=np.uint8),axis=1,count=int(np.prod(expected_shape)))
    if bits.shape[0]!=len(expected_indices):
        raise ValueError("Mask update count does not match the episode")
    areas=bits.reshape(len(expected_indices),2,-1).sum(axis=2)
    if np.any(areas==0):
        raise ValueError("An object or destination mask is empty; quarantine this episode")


def audit_prepared_masks(dataset_root,stride):
    audit=json.loads((dataset_root/'teacher_plan_audit.json').read_text())
    if not audit.get('passed'):raise ValueError('Terminal teacher identity audit has not passed')
    seen=set()
    for split in ("train","validation"):
        root=dataset_root/split
        contract=json.loads((root/"meta/qspi_contract.json").read_text())
        if audit['config_sha256']!=contract['sha256']:
            raise ValueError('Teacher identity audit belongs to another preprocessing version')
        episodes=[json.loads(line) for line in (root/"meta/episodes.jsonl").read_text().splitlines()]
        if len(episodes)!=len(contract["source_mapping"]):
            raise ValueError(f"{split}: source mapping count differs from the dataset")
        for episode,mapping in zip(episodes,contract["source_mapping"],strict=True):
            source_id=int(mapping["source_episode_index"])
            if source_id in seen:raise ValueError('Duplicate episode or train/validation leakage')
            seen.add(source_id)
            artifacts=dataset_root/"episodes"/f"{source_id:06d}"
            quality=json.loads((artifacts/"quality.json").read_text())
            if not quality.get("lossless_rgb_verified"):
                raise ValueError(f"Episode {source_id}: lossless RGB check failed")
            if int(quality['source_frames'])!=episode['length'] or mapping['length']!=episode['length']:
                raise ValueError(f'Episode {source_id}: inconsistent frame counts')
            with np.load(artifacts/"masks.npz",allow_pickle=False) as archive:
                validate_mask_archive(archive["packed"],archive["shape"],archive["source_frame_indices"],
                    int(quality["source_frames"]),stride)
    if seen!=set(audit['episodes']):raise ValueError('Teacher audit episode set differs from dataset')


def install_contract(config, contract):
    from openpi.training import data_loader
    from openpi.models import model
    from openpi.shared import normalize
    from torch.utils.data import Subset
    create = data_loader.create_torch_dataset
    preprocess = model.preprocess_observation
    save = normalize.save

    def sampled(dc, horizon, mc):
        root = Path(dc.root)
        actual = json.loads((root / "meta/qspi_contract.json").read_text())
        if actual["sha256"] != fingerprint(config):
            raise ValueError("Dataset preprocessing differs from current recipe")
        lengths = [json.loads(x)["length"] for x in (root / "meta/episodes.jsonl").read_text().splitlines()]
        dataset = create(dc, horizon, mc)
        if len(dataset) != sum(lengths):
            raise ValueError("Episode length mismatch")
        return Subset(dataset, cadence_indices(lengths, config["observation_stride"]))

    def deterministic(rng, observation, *, train=False, **kwargs):
        return preprocess(None, observation, train=False, **kwargs)

    def save_with_contract(directory, stats):
        save(directory, stats)
        Path(directory, "qspi_contract.json").write_text(json.dumps(contract, indent=2))

    data_loader.create_torch_dataset = sampled
    model.preprocess_observation = deterministic
    normalize.save = save_with_contract


def extend_training_budget(cfg, total_steps):
    if total_steps is None:
        return cfg
    if not cfg.resume or total_steps <= cfg.num_train_steps:
        raise ValueError('--total-steps requires --resume and must exceed the original training budget')
    # Preserve the original LR schedule; its terminal LR applies after its original decay horizon.
    return dataclasses.replace(cfg, num_train_steps=total_steps)


def configuration(args, recipe):
    # Arrow/Torch must load before config/JAX in this installed stack.
    from openpi.training import data_loader
    from openpi.training import config
    from openpi.training.weight_loaders import CheckpointWeightLoader
    base = config.get_config("pi05_r1arm_lora")
    t = recipe["training"]
    return dataclasses.replace(base, exp_name=args.experiment,
        data=dataclasses.replace(base.data, repo_id=recipe["repo_id"], root=str(args.dataset.resolve())),
        weight_loader=CheckpointWeightLoader(str(args.base.resolve())),
        assets_base_dir=str(args.output.resolve()/"assets"),
        checkpoint_base_dir=str(args.output.resolve()/"checkpoints"),
        batch_size=t["batch_size"], fsdp_devices=t["fsdp_devices"], num_workers=t["num_workers"],
        num_train_steps=t["steps"], save_interval=t["save_interval"], keep_period=t["keep_period"],
        log_interval=t["log_interval"],
        seed=t["seed"], lr_schedule=dataclasses.replace(base.lr_schedule,
            warmup_steps=t["warmup_steps"], peak_lr=t["peak_lr"],
            decay_steps=t["steps"], decay_lr=t["final_lr"]),
        wandb_enabled=True, resume=args.resume, overwrite=False)


def validate(cfg):
    from openpi import transforms
    from openpi.training import data_loader
    import jax
    from openpi.models import model
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    if dc.norm_stats is None:
        raise ValueError("Compute statistics first")
    audit_prepared_masks(Path(cfg.data.root).parent,load_config()["observation_stride"])
    raw = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    prepared = data_loader.transform_dataset(raw, dc)
    restore = transforms.compose([transforms.Unnormalize(dc.norm_stats, use_quantiles=True), *dc.data_transforms.outputs])
    for i in sorted({0,len(raw)//2,len(raw)-1}):
        source, sample = raw[i], prepared[i]
        recovered = restore({"state":sample["state"].copy(),"actions":sample["actions"].copy()})
        np.testing.assert_allclose(recovered["actions"],np.asarray(source["action"]),rtol=1e-5,atol=2e-6)
        assert int(source["frame_index"]) % json.loads((Path(dc.root)/"meta/qspi_contract.json").read_text())["config"]["observation_stride"] == 0
    observation, actions = next(iter(data_loader.create_data_loader(cfg,num_batches=1)))
    assert actions.shape == (cfg.batch_size,50,32) and np.isfinite(np.asarray(actions)).all()
    assert np.asarray(observation.image_masks["base_0_rgb"]).all()
    assert np.asarray(observation.image_masks["right_wrist_0_rgb"]).all()
    assert not np.asarray(observation.image_masks["left_wrist_0_rgb"]).any()
    a = model.preprocess_observation(jax.random.key(42),observation,train=True)
    b = model.preprocess_observation(None,observation,train=False)
    for key in a.images: np.testing.assert_array_equal(a.images[key],b.images[key])
    print("PASS: cadence, 30 Hz action chunks, 8-D inverse labels, 2 cameras, train/inference preprocessing parity",flush=True)


def benchmark(args,cfg):
    """Measure real optimizer-step throughput without writing checkpoints."""
    import jax
    from openpi.training import data_loader,sharding
    if jax.default_backend()!="gpu" or jax.device_count()!=cfg.fsdp_devices:
        raise ValueError("Select exactly fsdp-devices CUDA devices before benchmarking")
    if not (args.base/"_METADATA").is_file():raise ValueError("Missing pi05 base params")
    if cfg.data.create(cfg.assets_dirs,cfg.model).norm_stats is None:raise ValueError("Missing normalization statistics")
    procs=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True)
    if {int(x) for x in procs.split() if x.strip()}-{os.getpid()}:
        raise RuntimeError("Other GPU jobs exist; benchmark not started")
    from qspi import train as legacy
    trainer=legacy.file_module("qspi_mainline_benchmark_openpi",OPENPI/"scripts/train.py")
    mesh=sharding.make_mesh(cfg.fsdp_devices)
    data_sharding=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    rng=jax.random.key(cfg.seed);train_rng,init_rng=jax.random.split(rng)
    state,state_sharding=trainer.init_train_state(cfg,init_rng,mesh,resume=False)
    jax.block_until_ready(state)
    rows=[]
    for batch_size in args.benchmark_batches:
        step_cfg=dataclasses.replace(cfg,batch_size=batch_size)
        update=jax.jit(functools.partial(trainer.train_step,step_cfg),
            in_shardings=(replicated,state_sharding,data_sharding),
            out_shardings=(state_sharding,replicated),donate_argnums=(1,))
        for workers in args.benchmark_workers:
            loader_cfg=dataclasses.replace(step_cfg,num_workers=workers)
            loader=data_loader.create_data_loader(loader_cfg,sharding=data_sharding,shuffle=True,num_batches=8)
            iterator=iter(loader);durations=[]
            for step in range(8):
                started=time.perf_counter();batch=next(iterator)
                with sharding.set_mesh(mesh):state,info=update(train_rng,state,batch)
                jax.block_until_ready(info["loss"])
                if not np.isfinite(float(info['loss'])):raise ValueError('Non-finite benchmark loss')
                if step>=2:durations.append(time.perf_counter()-started)
            iterator.close()
            torch_loader=loader._data_loader.torch_loader
            if workers and torch_loader._iterator is not None:
                torch_loader._iterator._shutdown_workers()
            del iterator,loader,torch_loader
            seconds=float(np.mean(durations))
            row={"batch_size":batch_size,"num_workers":workers,
                "examples_per_second":batch_size/seconds,"seconds_per_step":seconds}
            rows.append(row);print(json.dumps(row),flush=True)
            progress=args.output/(args.benchmark_report+'.progress.json')
            progress.parent.mkdir(parents=True,exist_ok=True)
            progress.write_text(json.dumps(rows,indent=2))
        del update
        jax.clear_caches()
    result={"gpu":jax.devices()[0].device_kind,"devices":jax.device_count(),
        "scope":"8 steps per setting; optimizer state is memory-only; no checkpoint saved",
        "results":rows,"recommended":max(rows,key=lambda x:x["examples_per_second"])}
    destination=args.output/args.benchmark_report
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("x") as f:json.dump(result,f,indent=2)
    print("RECOMMENDED",json.dumps(result["recommended"]),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("plan","stats","validate","benchmark","train"))
    p.add_argument("--config",type=Path,default=ROOT/"configs/mainline.json")
    p.add_argument("--dataset",type=Path,default=ROOT/"outputs/mainline_20261214/dataset_frozen_sam3_qwen4b_v1/train")
    p.add_argument("--output",type=Path,default=ROOT/"outputs/mainline_20261214/training_100k")
    p.add_argument("--base",type=Path,default=Path(os.environ.get("R1ARM_PI05_BASE_CKPT",str(ROOT/"models/pi05_base/params"))))
    p.add_argument("--experiment",default="single_distractor_segmented_v1")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--total-steps",type=int,help="Extend a resumed run's total budget without restarting its learning-rate schedule")
    p.add_argument("--benchmark-batches",type=int,nargs='+',default=[8,12,16])
    p.add_argument("--benchmark-workers",type=int,nargs='+',default=[0,2,4,8,16])
    p.add_argument("--benchmark-report",default="throughput_benchmark.json")
    args=p.parse_args()
    if any(b<=0 or b>16 or b%2 for b in args.benchmark_batches) or any(w<0 for w in args.benchmark_workers):
        raise ValueError("Benchmark requires even batches 2..16 and nonnegative worker counts")
    if len(Path(args.experiment).parts)!=1 or args.experiment in (".",".."):
        raise ValueError("Experiment must be a directory name")
    recipe=load_config(args.config)
    if not (args.dataset.parent/"READY.json").is_file():
        raise ValueError("Dataset preparation has not completed; no training permitted")
    contract=json.loads((args.dataset/"meta/qspi_contract.json").read_text())
    if contract["sha256"]!=fingerprint(recipe): raise ValueError("Recipe mismatch")
    info=json.loads((args.dataset/"meta/info.json").read_text())
    assert info["fps"]==30 and info["features"]["action"]["shape"]==[8]
    sys.path[:0]=[str(OPENPI/"src"),str(OPENPI/"packages/openpi-client/src")]
    from qspi import train as legacy
    legacy.OPENPI=OPENPI
    cfg=extend_training_budget(configuration(args,recipe),args.total_steps)
    install_contract(recipe,contract)
    print(json.dumps({"checkpoint":str(cfg.checkpoint_dir),"recipe":recipe,"dataset":str(args.dataset),
        "optimizer":dataclasses.asdict(cfg.optimizer),"ema_decay":cfg.ema_decay,
        "total_train_steps":cfg.num_train_steps,"lr_schedule":dataclasses.asdict(cfg.lr_schedule),
        "wandb_enabled":cfg.wandb_enabled,"batch_scope":"global across all FSDP devices"},indent=2),flush=True)
    if args.mode=="plan": return
    if args.mode=="stats": legacy.stats(dataclasses.replace(cfg,num_workers=0))
    elif args.mode=="validate": validate(cfg)
    elif args.mode=="benchmark": benchmark(args,cfg)
    else:
        import logging
        logging.basicConfig(level=logging.INFO)
        audit_prepared_masks(args.dataset.parent,recipe["observation_stride"])
        import jax, os, subprocess
        if jax.default_backend()!="gpu" or jax.device_count()!=cfg.fsdp_devices:
            raise ValueError("GPU count differs from configured FSDP devices")
        procs=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True)
        if {int(x) for x in procs.split()}-{os.getpid()}: raise RuntimeError("Other GPU jobs exist; not starting")
        if not (args.base/"_METADATA").is_file(): raise ValueError("Missing base params")
        if cfg.data.create(cfg.assets_dirs,cfg.model).norm_stats is None: raise ValueError("Missing stats")
        marker=args.output/(args.experiment+".launch.json")
        manifest={"config":recipe,"dataset_contract":contract,"base":str(args.base.resolve())}
        if args.resume:
            if not cfg.checkpoint_dir.exists() or json.loads(marker.read_text())!=manifest:
                raise ValueError("Resume contract mismatch")
        else:
            if cfg.checkpoint_dir.exists() or marker.exists(): raise FileExistsError("Existing experiment preserved")
            marker.parent.mkdir(parents=True,exist_ok=True)
            with marker.open("x") as f: json.dump(manifest,f,indent=2)
        legacy.file_module("qspi_mainline_openpi",OPENPI/"scripts/train.py").main(cfg)


if __name__=="__main__": main()
