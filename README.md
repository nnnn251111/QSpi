<div align="center">

# QSπ / QSpi

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Perception](https://img.shields.io/badge/Perception-SAM3%20%2B%20Qwen3--VL-FF9D00?style=for-the-badge&logo=huggingface&logoColor=white)
![Policy](https://img.shields.io/badge/Policy-%CF%800.5%20%2B%20RTC-0081CB?style=for-the-badge&logo=google&logoColor=white)

**Target-aware visual preprocessing and continuous policy execution for R1Arm manipulation.**

[Getting Started](#getting-started) · [Usage](#usage) · [Architecture](docs/ARCHITECTURE.md) · [Deployment](docs/DEPLOYMENT.md)

![Perception and execution paths](assets/workflow.svg)

</div>

## About the Project

QSπ studies two practical problems: choosing the intended small red apple among visually confusing distractors, and executing action chunks without unnecessary inference gaps. It combines SAM3 candidates, a Qwen3-VL candidate-ID selector, SAM3 tracking and a π0.5 policy. A separate RGB-policy execution path supports synchronous chunks, ordinary asynchronous chunks and guided real-time chunking (RTC).

The target is a **small round red apple**, with snake apples and tomatoes as distractors. The stored policy instruction is `pick up the small red apple and place it on the black plate`.

| Component | Current implementation |
| --- | --- |
| Candidate selection | Frozen SAM3 proposals → fine-tuned Qwen3-VL-4B candidate-ID selection |
| Tracking | Frozen SAM3 forward tracking and identity checks |
| Policy input | Head target/destination RGB retained, background ×0.1; original right-wrist RGB |
| Policy learning | Single-right-arm π0.5 LoRA; matching train/deploy preprocessing |
| Execution | RGB baseline: legacy / async / guided RTC; segmented policy: separate async path |
| Inspection | Headless operation by default, logs, optional dashboard and recordings |

## Tech Stack

| Layer | Technologies |
| --- | --- |
| Perception | SAM3, Qwen3-VL-4B, Transformers, PyTorch, PEFT |
| Policy | π0.5, OpenPI/JAX, LoRA, WebSocket transport |
| Data | MCAP, LeRobot v2.1, lossless head RGB preprocessing |
| Robot | R1Arm/Dex1, 30 Hz action timeline, 90 Hz control |

## Getting Started

### Prerequisites

Linux and Python 3.11. Use separate perception, JAX policy and robot environments. Supply the official base models, your own trained selector adapter and a matching policy checkpoint; none are bundled. Robot calibration and SDKs are provided externally through [R1-7A](https://github.com/unitreerobotics/R1-7A).

### Installation

```bash
git clone https://github.com/nnnn251111/QSpi.git
cd QSpi
cp .env.example .env
bash scripts/bootstrap.sh
```

Edit `.env`, install the policy/robot dependencies and obtain weights using [Getting Started](docs/GETTING_STARTED.md) and [Models](models/README.md).

## Configuration

| Entry | Required configuration |
| --- | --- |
| [`configs/mainline.json`](configs/mainline.json) | Task, SAM prompts, selector adapter, background scale and training cadence |
| [`.env.example`](.env.example) | Python interpreters, dataset/split paths, checkpoint, cameras and calibration |
| [`scripts/mainline.sh`](scripts/mainline.sh) | Data preparation, training, frontend, segmented service and evaluation |
| [`deploy_pi05/`](deploy_pi05/) | RGB RTC and segmented-policy robot launchers |

Segmented observations update at **2 Hz** (stride 15 on a 30 Hz source); action chunks retain **50 steps at 30 Hz**, with 8-D absolute outputs. This is distinct from the RGB RTC baseline's 10-step replanning configuration. See [architecture and cadence](docs/ARCHITECTURE.md).

## Usage

```bash
bash scripts/mainline.sh frontend --device cuda:0
```

The frontend is an HTTP perception service and does not command motors. Start the matching policy service and robot client in separate terminals following [the deployment guide](docs/DEPLOYMENT.md). Preparation, selector training and policy training commands are in [the training guide](docs/TRAINING.md).

## Results and Roadmap

Source reports document candidate-selection/tracking checks and training-input validation. RTC has offline and no-hardware service checks; these do not establish a matched real-robot success-rate improvement. [Validation scope](reports/VALIDATION.md) separates these evidence levels.

- [x] Target selection, tracking and matched segmented policy preprocessing.
- [x] RGB legacy/async/guided RTC execution and log comparison tooling.
- [ ] Complete matched physical-robot evaluations for recognition and execution continuity.
- [ ] Evaluate a combined segmented-policy + guided RTC configuration after cadence/contract validation.

## License and Acknowledgments

Project additions use [Apache-2.0](LICENSE); bundled dependency sources retain their licenses and model weights follow their own terms. See [third-party notices](THIRD_PARTY_NOTICES.md).

Built on [R1-7A](https://github.com/unitreerobotics/R1-7A), [OpenPI](https://github.com/Physical-Intelligence/openpi), [SAM3](https://huggingface.co/facebook/sam3), [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and [guided RTC](https://github.com/Physical-Intelligence/real-time-chunking-kinetix).
