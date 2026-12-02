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

    # render() is what Managed records as render.raw whenever a request asks for video.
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
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.pending.append(action)
        # shortcut: the world model predicts pixels only, so proprio is dead-reckoned from the
        # commands; read it from the predicted frames if a policy leans on it.
        self.pos = self.pos + POS_SCALE * action[:3]
        self.rot = rotvec_to_matrix(ROT_SCALE * action[3:6]) @ self.rot
        self.gripper = GRIPPER_CLOSED if action[6] > 0 else GRIPPER_OPEN
        self.steps += 1
        if len(self.pending) == CHUNK:
            # Clear first, so a failed call cannot leave the buffer past CHUNK for good.
            actions, self.pending = to_world_model_actions(self.pending), []
            agentview, wrist = self.predict(
                *self.frames, actions, self.instruction, seed=self.seed + self.chunks
            )
            # Between calls the env repeats the last frames; run with maxActionChunk=16 so the
            # policy only looks when a fresh chunk has landed.
            self.frames = (agentview[-1], wrist[-1])
            self.playback = list(zip(agentview, wrist))
            self.chunks += 1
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

    def make(self, *, task_id=0, max_episode_steps=320, num_steps=30):
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be at least 1")
        starts, instruction = load_starts(task_id)
        if not starts:
            raise ValueError(f"no start frames for task_id {task_id}")
        # Load up front on a GPU so the first chunk does not stall on the 16 GB download;
        # `rlmesh describe` also calls make(), on a build host without one, for the spaces only.
        if has_gpu():
            world_model()

        def predict(*args, **kwargs):
            return world_model().predict(*args, num_steps=num_steps, **kwargs)

        return WorldModelEnv(predict, starts, instruction, max_episode_steps)
