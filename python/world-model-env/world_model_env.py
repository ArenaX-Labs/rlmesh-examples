"""A LIBERO-10 task served by a world model instead of a simulator.

Each episode starts from a real LIBERO-10 demonstration frame. The env then collects the policy's
actions, 16 at a time, and asks an action-conditioned world model what the two cameras would show
after them. No physics runs: the world model's video is the env.
"""

import os

import numpy as np
import rlmesh
import rlmesh.adapters as adapt
import rlmesh.spaces as spaces

# The world model predicts 16 frames (0.8 s at 20 fps) per call, conditioned on 16 actions.
CHUNK = 16
IMAGE_SIZE = 256
STARTS_PATH = os.environ.get("WORLD_MODEL_STARTS", "/app/starts.npz")
# LIBERO's OSC_POSE controller scales a unit delta to 5 cm and 0.5 rad.
POS_SCALE, ROT_SCALE = 0.05, 0.5
GRIPPER_OPEN, GRIPPER_CLOSED = np.array([0.04, -0.04]), np.array([0.0, 0.0])


def rotvec_to_matrix(rotvec):
    """Rodrigues' formula: an axis-angle vector to a rotation matrix."""
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-8:
        return np.eye(3)
    x, y, z = np.asarray(rotvec) / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def matrix_to_quat_xyzw(m):
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return np.array([x, y, z, w], dtype=np.float32)


def to_world_model_actions(actions):
    """LIBERO's 7-D commands to the world model's 10-D ones: [dpos, rot6d, gripper in 0..1].

    rot6d is the rotation matrix's first two columns. The gripper is 1 for open (LIBERO -1).
    """
    out = np.empty((len(actions), 10), dtype=np.float32)
    for i, action in enumerate(actions):
        rot = rotvec_to_matrix(action[3:6])
        out[i, :3] = action[:3]
        out[i, 3:9] = rot[:, :2].T.reshape(6)
        out[i, 9] = (1 - action[6]) / 2
    return out


class WorldModelEnv:
    """One LIBERO-10 task: real start frames, world-model dynamics, no simulator."""

    # render() is what Managed records as render.raw when a request names "render" in its video.
    render_mode = "rgb_array"
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, predict, starts, instruction, max_steps):
        self.predict = predict
        self.starts = starts
        self.instruction = instruction
        self.max_steps = max_steps
        image = spaces.Box(0, 255, (IMAGE_SIZE, IMAGE_SIZE, 3), "uint8")
        self.observation_space = spaces.Dict(
            {
                "agentview_image": image,
                "robot0_eye_in_hand_image": image,
                "robot0_eef_pos": spaces.Box("-inf", "inf", (3,), "float32"),
                "robot0_eef_quat": spaces.Box("-inf", "inf", (4,), "float32"),
                "robot0_gripper_qpos": spaces.Box("-inf", "inf", (2,), "float32"),
                "instruction": spaces.Text(max_length=256),
            }
        )
        self.action_space = spaces.Box(-1.0, 1.0, (7,), "float32")

    def reset(self, *, seed=None, options=None):
        trial = rlmesh.trial_index(options) or 0
        agentview, wrist, state = self.starts[trial % len(self.starts)]
        self.frames = self.shown = (agentview, wrist)
        self.playback = []
        self.pos = state[:3].astype(np.float64)
        self.rot = rotvec_to_matrix(state[3:6])
        self.gripper = state[6:8].astype(np.float64)
        self.seed = 0 if seed is None else int(seed)
        self.pending, self.steps, self.chunks = [], 0, 0
        return self._obs(), {}

    def step(self, action):
        chunk = self.push(action)
        if chunk is not None:
            self.land(
                *self.predict(*self.frames, chunk, self.instruction, seed=self.seed + self.chunks)
            )
        return self.show()

    def push(self, action):
        """Take one action; return the 10-D chunk once 16 are in, for the world model to run."""
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.pending.append(action)
        # shortcut: the world model predicts pixels only, so proprio is dead-reckoned from the
        # commands; read it from the predicted frames if a policy leans on it.
        self.pos = self.pos + POS_SCALE * action[:3]
        self.rot = rotvec_to_matrix(ROT_SCALE * action[3:6]) @ self.rot
        self.gripper = GRIPPER_CLOSED if action[6] > 0 else GRIPPER_OPEN
        self.steps += 1
        if len(self.pending) < CHUNK:
            return None
        # Clear first, so a failed call cannot leave the buffer past CHUNK for good.
        actions, self.pending = to_world_model_actions(self.pending), []
        return actions

    def land(self, agentview, wrist):
        """The world model's 16 frames per camera for the chunk push() returned."""
        # Between calls the env repeats the last frames; run with maxActionChunk=16 so the
        # policy only looks when a fresh chunk has landed.
        self.frames = (agentview[-1], wrist[-1])
        self.playback = list(zip(agentview, wrist))
        self.chunks += 1

    def show(self):
        if self.playback:
            self.shown = self.playback.pop(0)
        # No simulator means no success check: episodes run to the step budget.
        return self._obs(), 0.0, False, self.steps >= self.max_steps, {}

    def render(self):
        """Both cameras side by side, playing each chunk's 16 generated frames one per step
        (one chunk behind the policy), so a recording shows the world model's own video."""
        return np.concatenate(self.shown, axis=1)

    def close(self):
        pass

    def _obs(self):
        return {
            "agentview_image": self.frames[0],
            "robot0_eye_in_hand_image": self.frames[1],
            "robot0_eef_pos": self.pos.astype(np.float32),
            "robot0_eef_quat": matrix_to_quat_xyzw(self.rot),
            "robot0_gripper_qpos": self.gripper.astype(np.float32),
            "instruction": self.instruction,
        }


class BatchedWorldModelEnv:
    """Several lanes served as one vector env, so every chunk that lands on the same step goes
    to the world model as one batch: one GPU pass for N lanes instead of N in turn.

    RLMesh steps a list of lanes one after another on one thread, so only a vector env can
    batch. Lanes reset themselves when their episode ends (NEXT_STEP autoreset), and each
    lane walks its own stride through the task's start frames.
    """

    render_mode = "rgb_array"
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20, "autoreset_mode": "NextStep"}

    def __init__(self, predict_batch, lanes):
        self.predict_batch, self.lanes = predict_batch, lanes
        self.num_envs = len(lanes)
        self.single_observation_space = lanes[0].observation_space
        self.single_action_space = lanes[0].action_space
        self.done = [False] * self.num_envs
        self.episodes = [0] * self.num_envs

    def _reset_lane(self, i):
        trial = i + self.num_envs * self.episodes[i]
        self.episodes[i] += 1
        self.done[i] = False
        return self.lanes[i].reset(seed=self.seed + trial, options={"trial_index": trial})[0]

    def reset(self, *, seed=None, options=None):
        self.seed = 0 if seed is None else int(seed)
        self.episodes = [0] * self.num_envs
        return self._stack([self._reset_lane(i) for i in range(self.num_envs)]), {}

    def step(self, actions):
        results, ready = [None] * self.num_envs, []
        for i, (lane, action) in enumerate(zip(self.lanes, actions)):
            if self.done[i]:
                # NEXT_STEP autoreset: the step after an episode ends starts the next one.
                results[i] = (self._reset_lane(i), 0.0, False, False)
                continue
            chunk = lane.push(action)
            if chunk is not None:
                ready.append((i, chunk))
        if ready:
            requests = [
                (
                    *self.lanes[i].frames,
                    chunk,
                    self.lanes[i].instruction,
                    self.lanes[i].seed + self.lanes[i].chunks,
                )
                for i, chunk in ready
            ]
            for (i, _), frames in zip(ready, self.predict_batch(requests)):
                self.lanes[i].land(*frames)
        for i, lane in enumerate(self.lanes):
            if results[i] is None:
                obs, reward, terminated, truncated, _ = lane.show()
                self.done[i] = terminated or truncated
                results[i] = (obs, reward, terminated, truncated)
        obs, rewards, terminated, truncated = zip(*results)
        return (
            self._stack(obs),
            np.array(rewards, dtype=np.float32),
            np.array(terminated),
            np.array(truncated),
            {},
        )

    def render(self):
        return np.stack([lane.render() for lane in self.lanes])

    def close(self):
        pass

    @staticmethod
    def _stack(observations):
        return {
            key: [o[key] for o in observations]
            if key == "instruction"
            else np.stack([o[key] for o in observations])
            for key in observations[0]
        }


def load_starts(task_id):
    """Start frames and states of one task's demonstrations, baked in by extract_starts.py."""
    data = np.load(STARTS_PATH)
    keep = data["task_index"] == task_id
    starts = list(zip(data["agentview"][keep], data["wrist"][keep], data["state"][keep]))
    return starts, str(data["instructions"][task_id])


_world_model = None


def world_model():
    """The one CosmosWorldModel of this process, loaded on first use."""
    global _world_model
    if _world_model is None:
        from cosmos_world_model import CosmosWorldModel

        _world_model = CosmosWorldModel()
    return _world_model


def has_gpu():
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


class WorldModelLibero(rlmesh.EnvFactory):
    tags = adapt.EnvTags(
        observation={
            # The demonstrations are stored upright, unlike LIBERO's raw upside-down render.
            "agentview_image": adapt.ImageTag(adapt.IMAGE_PRIMARY),
            "robot0_eye_in_hand_image": adapt.ImageTag(adapt.IMAGE_WRIST),
            "robot0_eef_pos": adapt.StateTag(adapt.EEF_POS),
            "robot0_eef_quat": adapt.StateTag(adapt.EEF_ROT, encoding="quat_xyzw"),
            "robot0_gripper_qpos": adapt.StateTag(adapt.GRIPPER_POS),
            "instruction": adapt.TextTag(adapt.INSTRUCTION),
        },
        action=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0)),
            clip=(-1.0, 1.0),
        ),
    )
    reset_options = ("trial_index",)

    params = rlmesh.ParamSpec(
        rlmesh.Param("task_id", type="int", description="Index of the LIBERO-10 task."),
        rlmesh.Param(
            "max_episode_steps", type="int", description="Steps before the episode truncates."
        ),
        rlmesh.Param(
            "num_steps", type="int", description="Denoising steps per 16-frame world-model call."
        ),
        # The settings LIBERO models bind on `libero`, so the same models bind here.
        rlmesh.Param(
            "action_type",
            type="enum",
            choices=("delta",),
            description="LIBERO's OSC delta, the only actions the world model was trained on.",
        ),
        rlmesh.Param(
            "wait_steps", type="int", description="Accepted and unused: no physics to settle."
        ),
        rlmesh.Param(
            "settle_gripper",
            type="float",
            description="Accepted and unused: no physics to settle.",
        ),
        rlmesh.Param(
            "init_states",
            type="bool",
            description="Accepted and unused: every episode starts from a demonstration frame.",
        ),
    )

    @classmethod
    def enumerate_variants(cls):
        instructions = np.load(STARTS_PATH)["instructions"]
        for task_id, instruction in enumerate(instructions):
            yield rlmesh.Variant(
                f"libero_10/{task_id}",
                {"task_id": task_id},
                name=f"libero_10/{task_id}",
                instruction=str(instruction),
            )

    def make(
        self,
        *,
        task_id=0,
        max_episode_steps=320,
        num_steps=30,
        action_type="delta",
        wait_steps=0,
        settle_gripper=0.0,
        init_states=True,
    ):
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be at least 1")
        starts, instruction = load_starts(task_id)
        if not starts:
            raise ValueError(f"no start frames for task_id {task_id}")
        # Load up front on a GPU so the first chunk does not stall on the 16 GB download;
        # `rlmesh describe` also calls make(), on a build host without one, for the spaces only.
        if has_gpu():
            world_model()

        def predict_batch(requests):
            return world_model().predict_batch(requests, num_steps=num_steps)

        def predict(agentview, wrist, actions, instruction, *, seed):
            return predict_batch([(agentview, wrist, actions, instruction, seed)])[0]

        lanes = int(os.environ.get("WORLD_MODEL_LANES", "1"))
        if lanes == 1:
            return WorldModelEnv(predict, starts, instruction, max_episode_steps)
        return BatchedWorldModelEnv(
            predict_batch,
            [WorldModelEnv(predict, starts, instruction, max_episode_steps) for _ in range(lanes)],
        )
