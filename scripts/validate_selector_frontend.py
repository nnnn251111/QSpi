"""Run the trained selector through the deployed causal Qwen/SAM frontend."""
import argparse
import json
from pathlib import Path

import numpy as np

from qspi.frontend import Frontend, ROOT, load_config, load_qwen
from qspi.prepare import source_paths, video_frames
from selector_training import data_splits


RUN = ROOT / "outputs/mainline_20261214"
ADAPTER = RUN / "selector_qwen3vl4b_lora_hard_eval/adapter-best"
OUTPUT = RUN / "frontend_selector_validation_20261215"
MASK_ROOTS = [RUN / "hard_terminal_teacher_apple", RUN / "terminal_teacher_apple",
              RUN / "terminal_teacher_reserve_apple"]


def box_iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    area_a = np.maximum(0, a[2:] - a[:2]).prod()
    area_b = np.maximum(0, b[2:] - b[:2]).prod()
    return float(inter / max(area_a + area_b - inter, 1e-9))


def unpack_teacher_mask(record):
    episode = record["episode"]
    paths = [root.glob(f"shard_*/{episode}_candidates.json") for root in MASK_ROOTS]
    matches = next((found for group in paths if (found := list(group))), [])
    if len(matches) != 1:
        raise ValueError(f"Episode {episode}: expected one teacher record in its preferred source, got {len(matches)}")
    label_path = matches[0]
    label = json.loads(label_path.read_text())
    if label["target_id"] != record["target_id"] or label["destination_id"] != record["destination_id"]:
        raise ValueError(f"Episode {episode}: teacher identity differs from selector evaluation")
    candidate = next(c for c in label["candidates"] if c["id"] == label["target_id"])
    archive_path = label_path.with_name(f"{episode}_masks.npz")
    with np.load(archive_path) as archive:
        shape = tuple(int(x) for x in archive["shape"])
        packed = archive["packed"]
        masks = np.unpackbits(packed)[:np.prod(shape)].reshape(shape).astype(bool)
        indices = archive["frame_indices"].astype(int)
    return candidate["box"], dict(zip(indices.tolist(), masks, strict=True))


def run_episode(record, dataset, info, frontend, qwen_loaded, initial_only=False):
    episode = record["episode"]
    _, videos = source_paths(dataset, info, episode)
    frames = video_frames(videos["head_left"])
    first = next(frames)
    initial_error = None
    try:
        frontend.reset(first, qwen_loaded=qwen_loaded)
    except Exception as exc:
        initial_error = f"{type(exc).__name__}: {exc}"
    initial = getattr(frontend, "initial_result", None)
    if initial is None:
        return dict(episode=episode, candidate_count=0, target_candidate_recall_iou50=False,
            best_target_box_iou=0.0, selected_target_box_iou=0.0, selector_target_correct=False,
            mask_updates=0, target_masks_nonempty=0, forward_tracking_pass=False,
            tracking_error=initial_error, reacquisitions=[], teacher_mask_mean_iou=None,
            teacher_mask_first_iou=None, teacher_mask_iou_below_0_5=0, pixel_rule_checks=0,
            mask_frames=[])
    ids = initial["object_ids"].tolist()
    apple_ids = set(initial["prompt_to_obj_ids"].get("apple", []))
    candidate_rows = [i for i, oid in enumerate(ids) if oid in apple_ids and float(initial["scores"][i]) >= .5]
    boxes = initial["boxes"].cpu().numpy()
    target_box, teacher_masks = unpack_teacher_mask(record)
    recall_iou = max((box_iou(boxes[i], target_box) for i in candidate_rows), default=0.0)
    if initial_error:
        selection_iou = 0.0
    else:
        selected_box = np.asarray(frontend.plan["object_box"]) * [first.shape[1]/1000,
            first.shape[0]/1000, first.shape[1]/1000, first.shape[0]/1000]
        selection_iou = box_iou(selected_box, target_box)
    rows = []
    expected_rgb_checks = 0
    sample_index = 0
    reacquisitions = []

    def process(rgb, source_index):
        nonlocal sample_index, expected_rgb_checks
        enhanced, masks, meta = frontend.process(rgb, sample_index)
        reference = teacher_masks.get(source_index)
        if reference is not None:
            pred = masks["object"]
            union = np.logical_or(pred, reference).sum() if reference.any() else 0
            rows.append(dict(source_frame=source_index,
                target_mask_iou=float(np.logical_and(pred, reference).sum()/union) if union else None,
                target_mask_nonempty=bool(pred.any()), teacher_mask_nonempty=bool(reference.any()),
                visible=meta["objects"]["object"]["visible"]))
        keep = masks["object"] | masks["destination"]
        expected = np.floor(rgb.astype(np.float32)*frontend.config["background_scale"]).astype(np.uint8)
        expected[keep] = rgb[keep]
        if not np.array_equal(enhanced, expected):
            raise ValueError(f"Episode {episode}: enhanced image violates foreground/background pixel rule")
        expected_rgb_checks += 1
        for label, state in meta["objects"].items():
            if state.get("reacquired"):
                reacquisitions.append(dict(source_frame=source_index, label=label,
                    match_score=state.get("match_score"), mask_nonempty=bool(masks[label].any())))
        sample_index += 1
        return meta

    if not initial_only and not initial_error:
        process(first, 0)
    tracking_error = initial_error
    try:
        if not initial_only and not initial_error:
            for source_index, rgb in enumerate(frames, start=1):
                if source_index % frontend.config["observation_stride"] == 0:
                    process(rgb, source_index)
    except Exception as exc:
        tracking_error = f"{type(exc).__name__}: {exc}"
    ious = [r["target_mask_iou"] for r in rows if r["target_mask_iou"] is not None]
    return dict(episode=episode, candidate_count=len(candidate_rows),
        target_candidate_recall_iou50=recall_iou >= .5, best_target_box_iou=recall_iou,
        selected_target_box_iou=selection_iou, selector_target_correct=selection_iou >= .5,
        mask_updates=len(rows), target_masks_nonempty=sum(r["target_mask_nonempty"] for r in rows),
        forward_tracking_pass=tracking_error is None, tracking_error=tracking_error,
        reacquisitions=reacquisitions,
        teacher_mask_mean_iou=float(np.mean(ious)) if ious else None,
        teacher_mask_first_iou=ious[0] if ious else None,
        teacher_mask_iou_below_0_5=sum(i < .5 for i in ious),
        pixel_rule_checks=expected_rgb_checks, mask_frames=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--sam3-adapter",type=Path)
    parser.add_argument("--split",choices=("development","test","all"),default="all")
    parser.add_argument("--initial-only",action="store_true",help="Evaluate selector on the first frame only")
    args=parser.parse_args()
    if not ADAPTER.is_dir():
        raise FileNotFoundError(ADAPTER)
    output=args.output
    output.mkdir(parents=True, exist_ok=True)
    _, development, test = data_splits()
    records = development + test if args.split == "all" else development if args.split == "development" else test
    dataset = ROOT / "deploy_pi05/lerobot_datasets/small_red_apple_black_plate_20261210"
    info = json.loads((dataset / "meta/info.json").read_text())
    config = load_config()
    config["qwen_adapter"] = str(ADAPTER.relative_to(ROOT))
    if args.sam3_adapter:
        config["sam3_adapter"] = str(args.sam3_adapter.resolve().relative_to(ROOT))
    loaded = load_qwen(ROOT / "models" / config["qwen_model"], "cuda:0", ADAPTER)
    frontend = Frontend(config, ROOT / "models", "cuda:0")
    progress = output / "report.json"
    if progress.exists():
        previous = json.loads(progress.read_text())
        if previous.get("completed"):
            raise FileExistsError(progress)
        results = previous.get("episodes", [])
    else:
        results = []
    completed = {row["episode"] for row in results}
    try:
        for record in records:
            if record["episode"] in completed:
                continue
            row = run_episode(record, dataset, info, frontend, loaded, args.initial_only)
            results.append(row)
            (output / "report.json").write_text(json.dumps(dict(completed=False, episodes=results), indent=2)+"\n")
            print(json.dumps({k: v for k, v in row.items() if k != "mask_frames"}), flush=True)
    finally:
        del loaded, frontend
        import torch
        torch.cuda.empty_cache()
    summary = dict(total=len(results), candidate_recall=sum(r["target_candidate_recall_iou50"] for r in results),
        selector_correct=sum(r["selector_target_correct"] for r in results),
        forward_tracking_pass=sum(r["forward_tracking_pass"] for r in results),
        mask_updates=sum(r["mask_updates"] for r in results),
        empty_target_updates=sum(r["mask_updates"]-r["target_masks_nonempty"] for r in results),
        empty_teacher_mask_updates=sum(sum(not x["teacher_mask_nonempty"] for x in r["mask_frames"]) for r in results),
        successful_reacquisitions=sum(len(r["reacquisitions"]) for r in results),
        reacquisitions_with_nonempty_masks=sum(sum(x["mask_nonempty"] for x in r["reacquisitions"]) for r in results),
        mean_teacher_mask_iou=(float(np.mean([r["teacher_mask_mean_iou"] for r in results if r["teacher_mask_mean_iou"] is not None]))
            if any(r["teacher_mask_mean_iou"] is not None for r in results) else None),
        teacher_mask_iou_comparable_updates=sum(sum(x["target_mask_iou"] is not None for x in r["mask_frames"]) for r in results),
        low_teacher_mask_iou_updates=sum(r["teacher_mask_iou_below_0_5"] for r in results),
        acceptance="diagnostic consistency against SAM3 teacher masks; not pixel-ground-truth accuracy")
    report = dict(adapter=str(ADAPTER), sam3_adapter=str(args.sam3_adapter) if args.sam3_adapter else None,
        prompt=config["sam_prompts"][0], task=config["task"], initial_only=args.initial_only,
        split_counts=dict(development=len(development), final_test=len(test)), evaluated_split=args.split,
        summary=summary, episodes=results)
    report["completed"] = True
    (output / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
