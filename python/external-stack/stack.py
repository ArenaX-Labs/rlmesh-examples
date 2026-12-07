"""A stand-in for your stack: its own process, loop and state, with no RLMesh in it.

It reads one JSON tick per line on stdin and answers each with one JSON command on stdout.
"""

import json
import os
import sys

PLAN_PERIOD = 0.2
MAX_COMMAND = 4.0


class Track:
    """Estimates position and velocity from noisy positions."""

    def __init__(self, time: float, position: list[float]) -> None:
        self.time = time
        self.position = position
        self.velocity = [0.0, 0.0]

    def update(self, time: float, measured: list[float]) -> None:
        dt = time - self.time
        self.time = time
        if dt == 0:
            return
        for axis in range(2):
            predicted = self.position[axis] + self.velocity[axis] * dt
            error = measured[axis] - predicted
            self.position[axis] = predicted + 0.5 * error
            self.velocity[axis] += 0.15 * error / dt


class Stack:
    def __init__(self, version: int, tick: dict) -> None:
        self.version = version
        self.own = Track(tick["time"], tick["position"])
        self.target = Track(tick["time"], tick["target"])
        self.next_plan = tick["time"]
        self.integral = [0.0, 0.0]

    def estimate(self, tick: dict) -> None:
        self.own.update(tick["time"], tick["position"])
        self.target.update(tick["time"], tick["target"])

    def plan(self, time: float) -> None:
        """Pick where to go. Version 2 leads the target, version 1 chases it."""
        if time < self.next_plan - 1e-6:
            return
        self.next_plan = time + PLAN_PERIOD
        self.planned_at = time
        self.goal = list(self.target.position)
        self.goal_velocity = list(self.target.velocity) if self.version >= 2 else [0.0, 0.0]

    def control(self, time: float, dt: float) -> list[float]:
        command = []
        for axis in range(2):
            goal = self.goal[axis] + self.goal_velocity[axis] * (time - self.planned_at)
            error = goal - self.own.position[axis]
            self.integral[axis] += error * dt
            wanted = (
                12.0 * error
                + 5.0 * (self.goal_velocity[axis] - self.own.velocity[axis])
                + 2.0 * self.integral[axis]
            )
            command.append(max(-MAX_COMMAND, min(MAX_COMMAND, wanted)))
        return command

    def tick(self, tick: dict) -> list[float]:
        dt = tick["time"] - self.own.time
        self.estimate(tick)
        self.plan(tick["time"])
        return self.control(tick["time"], dt)


def main() -> None:
    version = int(os.environ.get("ALGORITHM_VERSION", "1"))
    commands = 0
    for line in sys.stdin:
        tick = json.loads(line)
        if tick["reset"]:
            stack = Stack(version, tick)
        print(json.dumps(stack.tick(tick)), flush=True)
        commands += 1
    print(f"stack v{version}: sent {commands} commands", file=sys.stderr)


if __name__ == "__main__":
    main()
