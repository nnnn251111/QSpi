"""Download official, revision-pinned weights. Tokens remain on the caller's machine."""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

MODELS = {
    "qwen": ("Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3", "Qwen2.5-VL-3B-Instruct"),
    "sam3": ("facebook/sam3", "3c879f39826c281e95690f02c7821c4de09afae7", "SAM3"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    parser.add_argument("--local-auth", action="store_true", help="Use local cached HF login; do not use this flag on a server")
    args = parser.parse_args()
    repo, revision, folder = MODELS[args.model]
    target = args.models_dir / folder
    if (target / "download_complete.json").exists():
        raise FileExistsError(f"Complete model already exists: {target}")
    token = None if args.local_auth else False
    try:
        files = HfApi().list_repo_files(repo, revision=revision, token=token)
        wanted = [name for name in files if name.endswith((".json", ".safetensors", ".txt", ".md")) or name == "LICENSE"]
        snapshot_download(repo_id=repo, revision=revision, local_dir=target,
                          allow_patterns=wanted, token=token, max_workers=2)
        index = target / "model.safetensors.index.json"
        shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        for name in shards:
            if not (target / name).is_file() or (target / name).stat().st_size < 1024:
                raise RuntimeError(f"Missing/empty weight shard: {name}")
        with (target / "download_complete.json").open("x") as stream:
            json.dump({"repo": repo, "revision": revision, "weight_shards": sorted(shards)}, stream, indent=2)
        print(f"Downloaded {repo}@{revision} to {target}")
    except Exception as exc:
        print(f"Download failed: {type(exc).__name__}. For SAM3 accept the license and obtain access first. "
              "Use local HF login and --local-auth on the local computer; never upload tokens.")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
