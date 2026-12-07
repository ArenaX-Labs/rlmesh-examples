"""An RLMesh model that answers each predict with the stack's command for that tick."""

import contextlib
import json
import os
import select
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model

STACK = [sys.executable, str(Path(__file__).with_name("stack.py"))]
TICK_TIMEOUT_S = 60


class Bridge(Model):
    spec = adapt.ModelSpec(
        input={
            "time": adapt.State("x/time", dim=1, dtype="float64", container="list"),
            "position": adapt.State("x/position", dim=2, dtype="float64", container="list"),
            "target": adapt.State("x/target", dim=2, dtype="float64", container="list"),
        },
        output=adapt.Action(adapt.Actuator("x/acceleration", dim=2)),
    )

    def load(self) -> None:
        self.stack = subprocess.Popen(
            STACK,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,  # Ctrl-C stops the run; close() stops the stack
        )

    def predict(self, observation, context):
        first = context["predict_index"] == 0
        if first:
            self.episode = context["episode_id"]
            if self.stack.poll() is not None:
                self._stop(wait=0)
                self.load()
        elif context["episode_id"] != self.episode:
            raise RuntimeError("another episode took over the stack, which runs one at a time")
        tick = {**observation, "time": observation["time"][0], "reset": first}
        with contextlib.suppress(BrokenPipeError):
            print(json.dumps(tick), file=self.stack.stdin, flush=True)
        if not select.select([self.stack.stdout], [], [], TICK_TIMEOUT_S)[0]:
            self._stop(wait=0)
            raise RuntimeError(f"the stack did not answer in {TICK_TIMEOUT_S} s")
        command = self.stack.stdout.readline()
        if not command:
            raise RuntimeError(f"the stack exited with status {self.stack.wait()}")
        return np.array(json.loads(command), dtype=np.float32)

    def close(self) -> None:
        self._stop(wait=10)

    def _stop(self, wait: float) -> None:
        try:
            self.stack.communicate(timeout=wait)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.stack.pid, signal.SIGKILL)
            self.stack.communicate()
