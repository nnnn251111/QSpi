"""Send a recorded/live snapshot to the policy endpoint; never sends motor commands."""
import argparse
from pathlib import Path

import numpy as np

from qspi.contract import load_observation, validate_actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    obs = load_observation(args.observation)
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
    policy = WebsocketClientPolicy(host=args.host, port=args.port)
    actions = validate_actions(policy.infer(obs)["actions"])
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, actions=actions)
    print(f"Received {actions.shape}; no motor commands sent")


if __name__ == "__main__":
    main()
