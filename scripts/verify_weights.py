"""Read safetensors headers and verify official expected parameter counts, without GPU allocation."""
import argparse
import json
import math
from pathlib import Path

from safetensors import safe_open


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
args = parser.parse_args()
marker = json.loads((args.model / "download_complete.json").read_text())
expected = {"Qwen/Qwen2.5-VL-3B-Instruct": 3754622976, "facebook/sam3": 859922360}
keys = set()
parameters = 0
for shard in marker["weight_shards"]:
    with safe_open(args.model / shard, framework="pt", device="cpu") as tensors:
        for name in tensors.keys():
            if name in keys:
                raise ValueError(f"Duplicate tensor {name}")
            keys.add(name)
            parameters += math.prod(tensors.get_slice(name).get_shape())
if parameters != expected[marker["repo"]]:
    raise ValueError(f"Parameter count mismatch: {parameters}")
print(json.dumps({"repo": marker["repo"], "revision": marker["revision"],
                  "shards": len(marker["weight_shards"]), "tensors": len(keys),
                  "parameters": parameters, "headers_valid": True}, indent=2))
