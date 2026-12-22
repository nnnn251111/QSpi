"""Verify saved headless inference artifacts, without starting a server or moving a robot."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from qspi.contract import CAMERAS, ORDER, validate_actions, validate_plan, write_json


def verify(directory):
    directory = Path(directory)
    if (directory / "exit.code").read_text().strip() != "0":
        raise ValueError(f"Pipeline did not finish successfully: {directory}")
    demo = directory / "demo"
    plan = validate_plan(json.loads((demo / "plan.json").read_text()))
    load = json.loads((demo / "segmentation/loading.json").read_text())
    if not load["strict_state_dict"] or load["missing_keys"] or load["unexpected_keys"]:
        raise ValueError("SAM3 weights did not load strictly")
    scene_size = Image.open(demo / "scene.png").size
    masks = {}
    segmentation = json.loads((demo / "segmentation/segmentation.json").read_text())
    for label in ("object", "destination"):
        image = Image.open(demo / f"segmentation/{label}_mask.png")
        mask = np.asarray(image)
        if image.size != scene_size or not set(np.unique(mask)).issubset({0, 255}):
            raise ValueError("Invalid saved mask shape or values")
        pixels = int(np.count_nonzero(mask))
        if pixels <= 0 or pixels != segmentation[label]["mask_pixels"]:
            raise ValueError("Empty mask or inconsistent area")
        masks[label] = {"pixels": pixels, "score": segmentation[label]["score"]}
    with np.load(demo / "actions.npz", allow_pickle=False) as data:
        actions = validate_actions(data["actions"])
    if actions.shape != (50, 16):
        raise ValueError(f"Unexpected action horizon: {actions.shape}")
    peaks = {}
    for row in csv.DictReader((directory / "gpu.csv").open()):
        row = {k.strip(): v.strip() for k, v in row.items() if k}
        gpu = row["index"]
        memory = float(row["memory.used [MiB]"].split()[0])
        peaks[gpu] = max(peaks.get(gpu, 0), memory)
    return {"directory": str(directory), "pipeline_exit": 0, "plan": plan,
            "sam3_loading": load, "masks": masks, "image_size_wh": scene_size,
            "actions_shape": list(actions.shape), "actions_finite": True,
            "action_min_per_joint": actions.min(axis=0).tolist(),
            "action_max_per_joint": actions.max(axis=0).tolist(), "state_action_order": ORDER,
            "gpu_sampled_peak_mib": peaks,
            "qwen_metrics": json.loads((demo / "plan.json.metrics.json").read_text()),
            "sam3_metrics": json.loads((demo / "segmentation/metrics.json").read_text()),
            "policy_input": "three original RGB images and recorded 16-D state",
            "mask_role": "preflight gate and saved visualization; not pi05 conditioning",
            "scope": "offline recorded-frame inference; no physical robot, no GUI/server started"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = [verify(path) for path in args.directories]
    write_json(args.output, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
