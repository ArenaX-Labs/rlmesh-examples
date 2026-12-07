import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def test_returns_repeat_and_depend_on_algorithm_and_scenario(serve, monkeypatch):
    def start_sim(wind: str) -> str:
        args = ("-m", "rlmesh.serve", "--env", "sim:TrackerEnv", "--address", "127.0.0.1:0")
        ready = serve(*args, cwd=HERE, env={"WIND": wind}, ready="RLMesh serving env")
        return re.search(r"127\.0\.0\.1:\d+", ready)[0]

    def evaluate(address: str, version: str) -> str:
        monkeypatch.setenv("ALGORITHM_VERSION", version)
        command = [sys.executable, "run.py", "--address", address]
        result = subprocess.run(command, cwd=HERE, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
        steps = [int(n) for n in re.findall(r"steps=(\d+)", result.stdout)]
        assert len(steps) == 3
        assert f"stack v{version}: sent {sum(steps)} commands" in result.stderr
        return result.stdout

    calm, windy = start_sim("0.2"), start_sim("0.4")
    baseline = evaluate(calm, "1")
    assert evaluate(calm, "1") == baseline
    assert evaluate(calm, "2") != baseline
    assert evaluate(windy, "1") != baseline
