"""A LIBERO-10 task served by a world model instead of a simulator.

Each episode starts from a real LIBERO-10 demonstration frame. The env then collects the policy's
actions, 16 at a time, and asks an action-conditioned world model what the two cameras would show
after them. No physics runs: the world model's video is the env.
"""

import os
import threading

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


def rotvec_to_quat_xyzw(rotvec):
    """An axis-angle vector to a quaternion, (axis * sin(angle / 2), cos(angle / 2)).

    Built from the vector, not from a matrix, so w keeps its sign: rlmesh reads a quaternion back
    as axis-angle with 2 * atan2(|xyz|, w), and a demonstration rotation past pi stays past pi.
    """
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.append(np.sin(angle / 2) * rotvec / angle, np.cos(angle / 2))


def quat_multiply(a, b):
    """The Hamilton product a * b of two xyzw quaternions: rotate by b, then by a."""
    (ax, ay, az, aw), (bx, by, bz, bw) = a, b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def to_world_model_actions(actions):
    """LIBERO's 7-D commands to the world model's 10-D ones: [dpos, rot6d, gripper in 0..1].

    rot6d is the rotation matrix's first two columns. The gripper is binary, as in training:
    1 for open, 0 for closed, with LIBERO's command closing above 0.
    """
    out = np.empty((len(actions), 10), dtype=np.float32)
    for i, action in enumerate(actions):
        rot = rotvec_to_matrix(action[3:6])
        out[i, :3] = action[:3]
        out[i, 3:9] = rot[:, :2].T.reshape(6)
        out[i, 9] = 0.0 if action[6] > 0 else 1.0
    return out


class WorldModelEnv:
    """One LIBERO-10 task: real start frames, world-model dynamics, no simulator."""

    # render() is what RLMesh Managed records as `render` when a request names it in its video.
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
        self.quat = rotvec_to_quat_xyzw(state[3:6])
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
        quat = quat_multiply(rotvec_to_quat_xyzw(ROT_SCALE * action[3:6]), self.quat)
        # Multiplying by a small step keeps the quaternion's sign, so the reported axis-angle does
        # not jump between angle and 2 pi - angle.
        self.quat = quat / np.linalg.norm(quat)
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
            "robot0_eef_quat": self.quat.astype(np.float32),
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
_world_model_lock = threading.Lock()


def world_model():
    """The one CosmosWorldModel of this process, loaded on first use."""
    global _world_model
    with _world_model_lock:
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
    # No simulator, so no horizon of its own: the paired model's LIBERO budget is the episode's
    # (`max_episode_steps`), and a run that binds none is refused before its first reset.
    requires_episode_cap = True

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
            "wait_steps", type="int", description="Accepted and unused. No physics to settle."
        ),
        rlmesh.Param(
            "settle_gripper",
            type="float",
            description="Accepted and unused. No physics to settle.",
        ),
        rlmesh.Param(
            "init_states",
            type="bool",
            description="Accepted and unused. Every episode starts from a demonstration frame.",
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
        # Load up front on a GPU so the first chunk does not stall on loading the model;
        # `rlmesh describe` also calls make(), on a build host without one, for the spaces only.
        if has_gpu():
            world_model()

        def predict(agentview, wrist, actions, instruction, *, seed):
            requests = [(agentview, wrist, actions, instruction, seed)]
            return world_model().predict_batch(requests, num_steps=num_steps)[0]

        return WorldModelEnv(predict, starts, instruction, max_episode_steps)
