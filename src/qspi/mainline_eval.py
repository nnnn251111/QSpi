"""Evaluate absolute action error on held-out segmented episodes; no robot execution."""
import argparse
import dataclasses
import json
from pathlib import Path
import sys
import numpy as np
from qspi.frontend import ROOT,load_config,fingerprint
from qspi.mainline_train import OPENPI,cadence_indices


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--dataset',type=Path,default=ROOT/'outputs/mainline_20261214/dataset_frozen_sam3_qwen4b_v1/validation')
    p.add_argument('--config',type=Path,default=ROOT/'configs/mainline.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples-per-episode',type=int,default=5)
    args=p.parse_args();recipe=load_config(args.config)
    if args.samples_per_episode<1:raise ValueError('Sample count must be positive')
    sys.path[:0]=[str(OPENPI/'src'),str(OPENPI/'packages/openpi-client/src')]
    from openpi.training import data_loader
    from openpi.training import config
    from openpi.policies import policy_config
    from openpi.transforms import compose
    saved=json.loads((args.checkpoint/'assets'/recipe['repo_id']/'qspi_contract.json').read_text())
    dataset_contract=json.loads((args.dataset/'meta/qspi_contract.json').read_text())
    if saved['sha256']!=fingerprint(recipe) or dataset_contract['sha256']!=saved['sha256']:
        raise ValueError('Checkpoint/data preprocessing differs')
    train_ids={x['source_episode_index'] for x in saved['source_mapping']}
    eval_ids={x['source_episode_index'] for x in dataset_contract['source_mapping']}
    if train_ids&eval_ids:raise ValueError('Training/validation episode leakage')
    cfg=config.get_config('pi05_r1arm_lora')
    cfg=dataclasses.replace(cfg,data=dataclasses.replace(cfg.data,repo_id=recipe['repo_id'],root=str(args.dataset.resolve())))
    policy=policy_config.create_trained_policy(cfg,args.checkpoint,default_prompt=recipe['task'],sample_kwargs={'num_steps':10})
    dc=dataclasses.replace(cfg.data,load_norm_stats=False).create(cfg.assets_dirs,cfg.model)
    raw=data_loader.create_torch_dataset(dc,50,cfg.model)
    repack=compose(dc.repack_transforms.inputs)
    rows=[];offset=0
    for line in (args.dataset/'meta/episodes.jsonl').read_text().splitlines():
        episode=json.loads(line);n=episode['length']
        candidates=list(range(0,n,recipe['observation_stride']))
        chosen=sorted({candidates[i] for i in np.linspace(0,len(candidates)-1,args.samples_per_episode,dtype=int)})
        for frame in chosen:
            sample=raw[offset+frame];obs=repack(sample)
            obs.pop('actions',None)
            actual=np.asarray(policy.infer(obs)['actions'])
            target=np.asarray(sample['action'])
            state=np.asarray(obs['state'])
            error=actual-target;baseline=np.broadcast_to(state,target.shape)-target
            rows.append(dict(episode=episode['episode_index'],frame=frame,
                joint_mse=float(np.mean(error[:,:7]**2)),gripper_mse=float(np.mean(error[:,7]**2)),
                hold_joint_mse=float(np.mean(baseline[:,:7]**2)),hold_gripper_mse=float(np.mean(baseline[:,7]**2))))
        offset+=n
    report=dict(checkpoint=str(args.checkpoint),samples=len(rows),
        joint_rmse_rad=float(np.sqrt(np.mean([x['joint_mse'] for x in rows]))),
        gripper_rmse=float(np.sqrt(np.mean([x['gripper_mse'] for x in rows]))),
        hold_joint_rmse_rad=float(np.sqrt(np.mean([x['hold_joint_mse'] for x in rows]))),
        hold_gripper_rmse=float(np.sqrt(np.mean([x['hold_gripper_mse'] for x in rows]))),
        note='Offline imitation error; not a robot success rate. Random action sampling remains stochastic.',rows=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))


if __name__=='__main__':main()
