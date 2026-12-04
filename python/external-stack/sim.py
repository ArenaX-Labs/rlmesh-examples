"""A point mass in gusty wind that has to follow a moving target, on a fixed time step."""

import os

import gymnasium as gym
import numpy as np
import rlmesh
import rlmesh.adapters as adapt

DT = 0.05
MAX_STEPS = 200


class Tracker(gym.Env):
    def __init__(self, wind: float) -> None:
        self.wind = wind
        self.observation_space = gym.spaces.Dict(
            {
                "time": gym.spaces.Box(0.0, np.inf, shape=(1,), dtype=np.float64),
                "position": gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float64),
                "target": gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float64),
            }
        )
        self.action_space = gym.spaces.Box(-4.0, 4.0, shape=(2,), dtype=np.float32)

    def _target(self) -> np.ndarray:
        angle = self.phase + 0.8 * self.steps * DT
        return np.array([np.cos(angle), np.sin(2 * angle)])

    def _obs(self) -> dict[str, np.ndarray]:
        noise = self.np_random.normal(scale=0.02, size=(2, 2))
        return {
            "time": np.array([self.steps * DT]),
            "position": self.position + noise[0],
            "target": self._target() + noise[1],
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.phase = self.np_random.uniform(0, 2 * np.pi)
        self.position = self.np_random.uniform(-0.5, 0.5, size=2)
        self.velocity = np.zeros(2)
        self.gust = np.zeros(2)
        return self._obs(), {}

    def step(self, action):
        self.gust = 0.95 * self.gust + self.wind * self.np_random.normal(size=2)
        self.velocity += (action + self.gust - 0.5 * self.velocity) * DT
        self.position += self.velocity * DT
        self.steps += 1
        distance = float(np.linalg.norm(self.position - self._target()))
        lost = distance > 3.0
        return self._obs(), max(0.0, 1.0 - distance), lost, self.steps >= MAX_STEPS, {}


class TrackerEnv(rlmesh.EnvFactory):
    tags = adapt.EnvTags(
        observation={
            "time": adapt.StateTag("x/time"),
            "position": adapt.StateTag("x/position"),
            "target": adapt.StateTag("x/target"),
        },
        action=adapt.Action(adapt.Actuator("x/acceleration", dim=2)),
    )

    def make(self) -> gym.Env:
        return Tracker(wind=float(os.environ.get("WIND", "0.2")))
