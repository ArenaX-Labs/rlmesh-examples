"""Evaluate the stack against the simulator, one line per episode.

uv run run.py            # the simulator served on 127.0.0.1:7447
uv run run.py --images   # the two images, as sandboxes
"""

import argparse

from bridge import Bridge
from rlmesh import SandboxEnv, SandboxModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--address", default="127.0.0.1:7447")
    parser.add_argument("--images", action="store_true", help="run the two images instead")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    seeds = range(args.seed, args.seed + args.episodes)
    if args.images:
        with (
            SandboxEnv("image://rlmesh-examples/external-stack-sim") as env,
            SandboxModel("image://rlmesh-examples/external-stack") as model,
        ):
            result = model.run(env, seeds=seeds)
    else:
        model = Bridge()
        try:
            result = model.run(args.address, seeds=seeds)
        finally:
            model.close()
    for episode in result.episodes:
        print(f"seed={episode.seed} steps={episode.steps} return={episode.reward:.4f}")


if __name__ == "__main__":
    main()
