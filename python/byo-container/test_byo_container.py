import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
AMD64 = ("--platform", "linux/amd64")


def build_labelled(docker_build, context: Path, target: str) -> str:
    first = docker_build(context, *AMD64)
    label = subprocess.run(
        ["docker", "run", "--rm", *AMD64, "--entrypoint", "rlmesh", first]
        + ["describe", target, "--label"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return docker_build(context, *AMD64, "--label", label)


@pytest.mark.docker
def test_labelled_model_image_runs_against_labelled_env_image(docker_build, run_script):
    env = build_labelled(docker_build, HERE / "env", "entrypoint:MyEnv")
    model = build_labelled(docker_build, HERE / "model", "entrypoint:MyPolicy")
    for image in (env, model):
        check = subprocess.run(
            [sys.executable, "-m", "rlmesh", "check-image", image], capture_output=True, text=True
        )
        assert check.returncode == 0, check.stdout + check.stderr
        assert "describe label generated on linux" in check.stdout, check.stdout
    out = run_script("run.py", "--env-image", env, "--model-image", model, cwd=HERE, timeout=600)
    assert "episodes=2 " in out
