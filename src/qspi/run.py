"""Sequential perception -> raw-image policy, with no motor access."""
import argparse
import html
import json
import os
from pathlib import Path
import subprocess
from PIL import Image

from qspi.contract import ORDER, TASK, load_observation, write_json

ROOT = Path(__file__).resolve().parents[2]
OPENPI = ROOT / "deploy_pi05/openpi-RLT"
POLICY_PYTHON = os.environ.get("QSPI_POLICY_PYTHON", str(ROOT / "deploy_pi05/envs/policy/bin/python"))


def environment():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(map(str, [ROOT / "src", OPENPI / "src",
        ROOT / "deploy_pi05/vendor/lerobot_v21", OPENPI / "packages/openpi-client/src"]))
    env["R1ARM_DUAL_LEROBOT_REPO"] = "local/red_apple_black_plate_dual_20261127"
    env.setdefault("R1ARM_DUAL_DATASET_DIR", str(ROOT / "data/dual_rgb_v21"))
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    return env


def model_ready(path):
    marker = path / "download_complete.json"
    if not (path / "config.json").is_file() or not marker.is_file():
        return False
    shards = json.loads(marker.read_text()).get("weight_shards", [])
    return bool(shards) and all((path / name).is_file() and (path / name).stat().st_size > 1024 for name in shards)


def preflight(args, out):
    models = ROOT / "models"
    for name in ("Qwen2.5-VL-3B-Instruct", "SAM3"):
        if not model_ready(models / name):
            raise FileNotFoundError(f"Missing model weights: {models / name}; see models/README.md")
    obs = load_observation(args.observation)
    out.mkdir(parents=True, exist_ok=False)
    Image.fromarray(obs["images"]["head_left"]).save(out / "scene.png")
    env = environment()
    # Qwen and SAM terminate before the next subprocess starts: no lingering CUDA allocator.
    qwen = [str(ROOT / ".venv-perception/bin/python"), "-m", "qspi.perception", "qwen",
            "--model", str(models / "Qwen2.5-VL-3B-Instruct"), "--image", str(out / "scene.png"),
            "--output", str(out / "plan.json"), "--instruction", args.instruction]
    subprocess.run(qwen, env=env, check=True)
    subprocess.run([str(ROOT / ".venv-perception/bin/python"), "-m", "qspi.perception", "sam",
                    "--model", str(models / "SAM3"), "--image", str(out / "scene.png"),
                    "--plan", str(out / "plan.json"), "--output", str(out / "segmentation")], env=env, check=True)
    plan = json.loads((out / "plan.json").read_text())
    write_json(out / "session.json", {"instruction": args.instruction, "task": TASK,
               "plan": plan, "state_order": ORDER, "policy_input": "three original RGB images",
               "mask_role": "startup gate and display; not policy conditioning"})
    (out / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>QSπ 红苹果放黑盘</title>'
        '<style>body{font:18px sans-serif;max-width:1000px;margin:30px auto}img{max-width:100%}</style>'
        '<h1>QSπ：红苹果 → 黑盘子</h1><p>' + html.escape(args.instruction) + '</p>'
        '<h2>Qwen 目标确认与 SAM3 分割</h2><img src="segmentation/overlay.png">'
        '<pre>' + html.escape(json.dumps(plan, ensure_ascii=False, indent=2)) + '</pre>'
        '<p>π0.5 接收原始三路 RGB。mask 用于执行前检查与展示；不声称提高动作成功率。</p>', encoding="utf-8")
    return obs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scene", "demo", "serve"))
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instruction", default="把红苹果放到黑盘子上")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.mode != "scene" and args.checkpoint is None:
        parser.error("demo/serve require a specific checkpoint step; no implicit latest checkpoint")
    out = args.output.resolve()
    preflight(args, out)
    if args.mode != "scene":
        command = [POLICY_PYTHON, "-m", "qspi.policy", "infer" if args.mode == "demo" else "serve",
                   "--checkpoint", str(args.checkpoint.resolve())]
        if args.mode == "demo":
            command += ["--observation", str(args.observation.resolve()), "--output", str(out / "actions.npz")]
        else:
            command += ["--host", args.host, "--port", str(args.port)]
        subprocess.run(command, env=environment(), check=True, cwd=OPENPI)


if __name__ == "__main__":
    main()
