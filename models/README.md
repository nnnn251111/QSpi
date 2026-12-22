# Obtain model assets separately

| Asset | Official source | Expected local location |
| --- | --- | --- |
| Qwen3-VL-4B-Instruct | https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct | `models/Qwen3-VL-4B-Instruct/` |
| SAM3 | https://huggingface.co/facebook/sam3 | `models/SAM3/` |
| π0.5 base | https://github.com/Physical-Intelligence/openpi | `models/pi05_base/params/` or `R1ARM_PI05_BASE_CKPT` |
| Trained candidate selector | Train from your own approved data; private weights not distributed | Path recorded in `configs/mainline.json` |
| R1Arm policy checkpoint | Train the matching RGB or segmented recipe; private weights not distributed | `CHECKPOINT` in `.env` |

Use the model publisher's access/license procedure (including SAM3 access approval where required). Record exact revisions and checksums for reproducibility. Do not bypass gating or redistribute licensed weights through this repository. Download scripts in `scripts/` are helpers; check their model names before use because some target historical experiments.

Base Qwen/π0.5 weights do not reproduce the private fine-tuned selector or robot policy. The local directory examples are intentionally incomplete and must never be used as ready checkpoints.
