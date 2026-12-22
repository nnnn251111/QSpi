"""Export one observation from the existing v2.1 dataset; no model/GPU needed."""
import argparse
from pathlib import Path

import numpy as np

from qspi.contract import CAMERAS, validate_observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(repo_id="local/red_apple_black_plate_dual_20261127", root=args.dataset, video_backend="pyav")
    item = ds[args.index]
    images = {key: np.clip(np.rint(np.asarray(item[f"observation.images.{key}"]).transpose(1, 2, 0) * 255),
                           0, 255).astype(np.uint8) for key in CAMERAS}
    obs = validate_observation({"state": np.asarray(item["observation.state"]), "images": images})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, state=obs["state"], **images)
    print(f"Exported frame {args.index}; replay data, not a live observation")


if __name__ == "__main__":
    main()
