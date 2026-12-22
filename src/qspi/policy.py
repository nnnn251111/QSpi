"""Policy-only subprocess; consumes original RGB, never startup masks."""
import argparse
from pathlib import Path

import numpy as np

from qspi.contract import TASK, load_observation, validate_actions, validate_observation


class TaskPolicy:
    def __init__(self, policy):
        self.policy = policy

    def infer(self, observation):
        if observation.get("prompt", TASK) != TASK:
            raise ValueError("This endpoint supports only the red-apple/black-plate task")
        output = self.policy.infer(validate_observation(observation))
        output["actions"] = validate_actions(output["actions"])
        return output

    def reset(self):
        self.policy.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("infer", "serve"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--observation", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not (args.checkpoint / "params").is_dir() or not (args.checkpoint / "assets").is_dir():
        parser.error("Checkpoint must be a saved step with params/ and assets/")
    if args.mode == "infer" and (args.observation is None or args.output is None):
        parser.error("infer requires observation and output")
    if args.output is not None and args.output.exists():
        raise FileExistsError(args.output)
    from openpi.training import data_loader  # noqa: F401: import order for Arrow/JAX
    from openpi.training import config
    from openpi.policies import policy_config
    policy = TaskPolicy(policy_config.create_trained_policy(
        config.get_config("pi05_r1arm_dual_lora"), args.checkpoint, default_prompt=TASK))
    if args.mode == "infer":
        result = policy.infer(load_observation(args.observation))
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, actions=result["actions"])
        print(f"Saved {result['actions'].shape} absolute actions; no robot was actuated")
    else:
        from openpi.serving.websocket_policy_server import WebsocketPolicyServer
        WebsocketPolicyServer(policy, host=args.host, port=args.port,
                              metadata={"task": TASK, "action_dim": 16, "fps": 30,
                                        "images": "original RGB; masks are preflight only"}).serve_forever()


if __name__ == "__main__":
    main()
