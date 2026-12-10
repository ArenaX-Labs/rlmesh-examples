import dataclasses
import importlib.util
import itertools
import sys
import tomllib
import types
from pathlib import Path

import numpy as np
import pytest
import rlmesh.adapters as adapt

HERE = Path(__file__).parent
MODELS = HERE.parent / "vla-adapters/models"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Registered, so `import weights` in cosmos_world_model.py finds this copy.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


wm = load(HERE / "world_model_env.py", "world_model_env")
weights = load(HERE / "weights.py", "weights")
cosmos = load(HERE / "cosmos_world_model.py", "cosmos_world_model")
LIBERO_MODELS = {
    name: load(MODELS / f"{name}.py", f"{name}_spec").SPEC
    for name in ("smolvla", "xvla", "geovla", "act")
}
SMOLVLA = LIBERO_MODELS["smolvla"]
IDLE = [0, 0, 0, 0, 0, 0, 0]


# The conversion and dead reckoning the environment did by hand before it declared the world
# model's action, kept as the reference the adapter must match.
def rotvec_to_matrix(rotvec):
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-8:
        return np.eye(3)
    x, y, z = np.asarray(rotvec) / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def rotvec_to_quat_xyzw(rotvec):
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.append(np.sin(angle / 2) * rotvec / angle, np.cos(angle / 2))


def quat_multiply(a, b):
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
    out = np.empty((len(actions), 10), dtype=np.float32)
    for i, action in enumerate(actions):
        rot = rotvec_to_matrix(action[3:6])
        out[i, :3] = action[:3]
        out[i, 3:9] = rot[:, :2].T.reshape(6)
        out[i, 9] = 0.0 if action[6] > 0 else 1.0
    return out


class ReferenceProprio:
    def __init__(self, state):
        self.pos = state[:3].astype(np.float64)
        self.quat = rotvec_to_quat_xyzw(state[3:6])
        self.gripper = state[6:8].astype(np.float64)

    def step(self, command):
        action = np.clip(np.asarray(command, dtype=np.float64), -1.0, 1.0)
        self.pos = self.pos + wm.POS_SCALE * action[:3]
        quat = quat_multiply(rotvec_to_quat_xyzw(wm.ROT_SCALE * action[3:6]), self.quat)
        self.quat = quat / np.linalg.norm(quat)
        self.gripper = wm.GRIPPER_CLOSED if action[6] > 0 else wm.GRIPPER_OPEN

    def obs(self, like):
        return {
            **like,
            "robot0_eef_pos": self.pos.astype(np.float32),
            "robot0_eef_quat": self.quat.astype(np.float32),
            "robot0_gripper_qpos": self.gripper.astype(np.float32),
        }


class FakeWorldModel:
    """Records each call; answers with frames worth the call count, plus 100 for the wrist."""

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def __call__(self, agentview, wrist, actions, instruction, *, seed):
        self.calls.append((agentview, wrist, actions, instruction, seed))
        if self.fail:
            raise RuntimeError("out of memory")
        # Frame i of call c is worth 10 * c + i, so playback order is visible.
        frames = np.zeros((wm.CHUNK, 256, 256, 3), dtype=np.uint8)
        frames += (10 * len(self.calls) + np.arange(wm.CHUNK, dtype=np.uint8))[:, None, None, None]
        return frames, frames + 100


def start_state(rotvec):
    return np.array([0.1, 0.0, 0.7, *rotvec, 0.04, -0.04], dtype=np.float32)


def make_env(max_steps=40, fail=False, rotvec=(np.pi, 0.0, 0.0)):
    agentview, wrist = np.full((256, 256, 3), 7, np.uint8), np.full((256, 256, 3), 9, np.uint8)
    starts = [(agentview, wrist, start_state(rotvec))]
    model = FakeWorldModel(fail)
    return wm.WorldModelEnv(model, starts, "put the bowl on the plate", max_steps), model


def resolve(spec=SMOLVLA):
    env, _ = make_env()
    return adapt.resolve(wm.WorldModelLibero.tags, env.observation_space, env.action_space, spec)


ADAPTER = resolve()


def env_action(command, adapter=ADAPTER):
    """What the environment receives when a model outputs a command."""
    return np.asarray(adapter.transform_action(np.asarray(command, dtype=np.float32)))


def world_model_actions(commands, adapter=ADAPTER):
    """What the world model receives for 16 commands."""
    env, _ = make_env()
    env.reset(options={"trial_index": 0})
    for command in commands:
        chunk = env.push(env_action(command, adapter))
    return chunk


def world_model_action(command, adapter=ADAPTER):
    return world_model_actions([command] * wm.CHUNK, adapter)[0]


def step(env, command):
    return env.step(env_action(command))


def smolvla_state(obs):
    return np.array(ADAPTER.transform_obs(obs)["observation.state"])


GRID = [
    [*pos, *rot, gripper]
    for pos, rot, gripper in itertools.product(
        ([0, 0, 0], [1, -1, 1], [0.3, -0.02, 0.7], [1.7, -2.5, 1e3]),
        ([0, 0, 0], [1, -1, 1], [-1, 0, 0], [1e-4, 0, -1e-4], [0.4, -0.9, 0.2], [0, 0, 1]),
        (-1, -0.3, 0, 1e-6, 0.2, 1, 3, -3),
    )
]


def test_the_world_model_receives_what_the_hand_conversion_gave():
    for command in GRID:
        np.testing.assert_allclose(
            world_model_action(command),
            to_world_model_actions([np.clip(command, -1, 1)])[0],
            atol=1e-6,
            err_msg=str(command),
        )


def test_a_rotation_past_libero_range_reaches_the_world_model_unclipped():
    command = [0, 0, 0, 1.5, 0, 0, -1]
    np.testing.assert_allclose(
        world_model_action(command), to_world_model_actions([command])[0], atol=1e-6
    )


def test_actions_convert_to_rot6d_and_a_zero_to_one_gripper():
    identity_open = [0.1, -0.2, 0.3, 0.0, 0.0, 0.0, -1.0]
    half_radian_turn_closed = [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0]
    np.testing.assert_allclose(
        world_model_action(identity_open), [0.1, -0.2, 0.3, 1, 0, 0, 0, 1, 0, 1], atol=1e-6
    )
    # Half a radian about z sends x to (cos, sin) and y to (-sin, cos).
    c, s = np.cos(0.5), np.sin(0.5)
    np.testing.assert_allclose(
        world_model_action(half_radian_turn_closed), [0, 0, 0, c, s, 0, -s, c, 0, 0], atol=1e-6
    )


@pytest.mark.parametrize("name", LIBERO_MODELS)
def test_every_libero_model_drives_the_gripper_as_in_training(name):
    spec = LIBERO_MODELS[name]
    adapter = resolve(spec)
    values = (-1.0, -0.3, 0.0, 0.2, 1.0, 3.0, -3.0)
    commands = np.zeros((wm.CHUNK, spec.output.dim), dtype=np.float32)
    commands[: len(values), -1] = values
    gripper = world_model_actions(commands, adapter)[: len(values), 9].tolist()
    # LIBERO's -1 opens, and the world model was trained on 1 for open and 0 for closed.
    assert gripper == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]


#: Ways a LIBERO model declares its gripper, with the values it outputs for open and closed.
GRIPPERS = {
    "closes as it rises": (dict(range=(-1.0, 1.0)), -1.0, 1.0),
    "opens as it rises, snapped": (dict(range=(0.0, 1.0), invert=True, binary=True), 1.0, 0.0),
    "opens as it rises": (dict(range=(0.0, 1.0), invert=True), 1.0, 0.0),
    "closes as it rises from 0": (dict(range=(0.0, 1.0), binary=True), 0.0, 1.0),
}


@pytest.mark.parametrize("declared, opened, closed", GRIPPERS.values(), ids=list(GRIPPERS))
def test_the_world_model_gets_1_for_open_and_0_for_closed(declared, opened, closed):
    pos, rot, _ = SMOLVLA.output.components
    spec = dataclasses.replace(
        SMOLVLA,
        output=adapt.Action(pos, rot, adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, **declared)),
    )
    commands = [[0, 0, 0, 0, 0, 0, value] for value in [opened] * 8 + [closed] * 8]
    gripper = world_model_actions(commands, resolve(spec))[:, 9].tolist()
    assert gripper == [1.0] * 8 + [0.0] * 8


def test_a_model_that_binds_absolute_actions_is_refused():
    absolute = dataclasses.replace(
        SMOLVLA,
        output=adapt.Action(
            adapt.Actuator(adapt.ACTION_EEF_POS, dim=3),
            adapt.Actuator(adapt.ACTION_EEF_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0)),
        ),
    )
    with pytest.raises(adapt.AdapterResolutionError):
        resolve(absolute)


@pytest.mark.parametrize(
    "rotvec",
    [(0.3, -0.5, 1.1), (3.141, 0.002, -0.09), (np.pi - 0.05, 0.0, 0.0), (0.0, 0.0, 0.0)],
)
def test_smolvla_sees_the_state_the_hand_dead_reckoning_gave(rotvec):
    env, _ = make_env(max_steps=len(GRID) + 11, rotvec=rotvec)
    obs, _ = env.reset(options={"trial_index": 0})
    reference = ReferenceProprio(start_state(rotvec))
    np.testing.assert_allclose(smolvla_state(obs), smolvla_state(reference.obs(obs)), atol=1e-5)
    walk = [[0, 0, 0, 0.02, 0, 0, 0]] * 10
    for command in walk + GRID:
        obs, *_ = step(env, command)
        reference.step(command)
        np.testing.assert_allclose(obs["robot0_eef_quat"], reference.quat, atol=1e-5)
        np.testing.assert_allclose(
            smolvla_state(obs), smolvla_state(reference.obs(obs)), atol=1e-5, err_msg=str(command)
        )


def test_a_start_past_pi_reaches_the_model_as_the_demonstration_rotation():
    demo = np.array([3.141, 0.002, -0.09])
    assert np.linalg.norm(demo) > np.pi
    env, _ = make_env(rotvec=demo)
    obs, _ = env.reset(options={"trial_index": 0})
    np.testing.assert_allclose(smolvla_state(obs)[3:6], demo, atol=1e-5)


def test_the_quaternion_sign_stays_continuous_through_pi():
    env, _ = make_env(rotvec=(np.pi - 0.05, 0.0, 0.0))
    obs, _ = env.reset(options={"trial_index": 0})
    quats, angles = [obs["robot0_eef_quat"]], [smolvla_state(obs)[3]]
    for _ in range(10):
        obs, *_ = step(env, [0, 0, 0, 0.01 / wm.ROT_SCALE, 0, 0, 0])
        quats.append(obs["robot0_eef_quat"])
        angles.append(smolvla_state(obs)[3])
    assert all(np.dot(a, b) > 0 for a, b in zip(quats, quats[1:]))
    np.testing.assert_allclose(np.diff(angles), 0.01, atol=1e-4)
    assert angles[-1] > np.pi


def test_world_model_runs_once_per_chunk_of_16_actions():
    env, model = make_env()
    obs, _ = env.reset(seed=3, options={"trial_index": 0})
    assert env.observation_space.contains(obs)
    # Step i moves x by i/32 units, so the world model's actions must arrive in order.
    sent = [[i / 32, 0, 0, 0, 0, 0, -1] for i in range(wm.CHUNK)]
    for command in sent[:-1]:
        obs, *_ = step(env, command)
    assert not model.calls
    obs, reward, terminated, truncated, _ = step(env, sent[-1])
    agentview, wrist, actions, instruction, seed = model.calls[0]
    assert (agentview == 7).all() and (wrist == 9).all()
    np.testing.assert_array_equal(actions, [world_model_action(c) for c in sent])
    assert actions.shape == (wm.CHUNK, 10) and instruction == "put the bowl on the plate"
    assert seed == 3
    # The policy sees the chunk's last frame.
    assert (obs["agentview_image"] == 25).all() and (obs["robot0_eye_in_hand_image"] == 125).all()
    # At 5 cm per unit: 0.05 * (0 + 1 + ... + 15) / 32.
    np.testing.assert_allclose(obs["robot0_eef_pos"][0], 0.1 + 0.05 * 120 / 32, atol=1e-5)
    assert env.observation_space.contains(obs)
    assert (reward, terminated, truncated) == (0.0, False, False)


def test_episode_truncates_at_the_step_budget():
    env, model = make_env(max_steps=40)
    env.reset(options={"trial_index": 0})
    results = [step(env, IDLE) for _ in range(40)]
    assert [r[3] for r in results] == [False] * 39 + [True]
    assert len(model.calls) == 2


def test_smolvla_resolves_against_the_env_without_flipping_images():
    adapter = resolve()
    # The start frames are upright already; LIBERO's raw render would need "flip 180".
    explained = adapter.explain()
    assert "observation.images.image2" in explained and "flip" not in explained


def test_a_failed_world_model_call_does_not_wedge_the_next_chunk():
    env, model = make_env(fail=True)
    env.reset(options={"trial_index": 0})
    for i in range(2 * wm.CHUNK):
        try:
            step(env, IDLE)
        except RuntimeError:
            assert i % wm.CHUNK == wm.CHUNK - 1
    assert len(model.calls) == 2


def test_config_gains_only_the_keys_it_lacks():
    config = {"a": 1, "nested": {"x": 1}, "vae": {"_target_": "Wan", "path": "p"}}
    defaults = {"a": 2, "b": 3, "_type": "T", "nested": {"x": 2, "y": 4}, "vae": {"other": 5}}
    added = cosmos.fill_defaults(config, defaults)
    assert added == ["b", "nested.y"]
    assert config == {
        "a": 1,
        "b": 3,
        "nested": {"x": 1, "y": 4},
        "vae": {"_target_": "Wan", "path": "p"},
    }


def test_only_the_models_tokenizer_is_pointed_at_the_local_processor():
    hub = {"_target_": cosmos.PROCESSOR_TARGET, "repository": "org/repo", "revision": "main"}
    config = {
        "model": {"config": {"vlm_config": {"tokenizer": dict(hub, subdir="processor")}}},
        "dataloader_train": {"tokenizer_config": dict(hub)},
    }
    cosmos.use_local_processor(config, Path("/app/processor"))
    assert config["model"]["config"]["vlm_config"]["tokenizer"] == {
        "_target_": cosmos.PROCESSOR_TARGET,
        "tokenizer_type": "/app/processor",
    }
    assert config["dataloader_train"]["tokenizer_config"] == hub

    config["model"]["config"]["vlm_config"]["tokenizer"]["_target_"] = "another.builder"
    with pytest.raises(ValueError, match="another.builder"):
        cosmos.use_local_processor(config, Path("/app/processor"))


def test_render_plays_back_every_generated_frame_side_by_side():
    env, _ = make_env()
    env.reset(options={"trial_index": 0})
    shown = []
    for _ in range(2 * wm.CHUNK):
        step(env, IDLE)
        frame = env.render()
        assert frame.shape == (256, 512, 3)
        shown.append((int(frame[0, 0, 0]), int(frame[0, -1, 0])))
    # Before the first chunk lands: the start frames; then call 1's frames 10..25 in order.
    assert shown[: wm.CHUNK - 1] == [(7, 9)] * (wm.CHUNK - 1)
    assert shown[wm.CHUNK - 1 :] == [(10 + i, 110 + i) for i in range(wm.CHUNK)] + [(20, 120)]


def test_the_settings_libero_models_bind_make_an_env(tmp_path, monkeypatch):
    frames = np.zeros((1, 256, 256, 3), np.uint8)
    np.savez(
        tmp_path / "starts.npz",
        task_index=np.array([0]),
        agentview=frames,
        wrist=frames,
        state=np.zeros((1, 8), np.float32),
        instructions=np.array(["put the bowl on the plate"]),
    )
    monkeypatch.setattr(wm, "STARTS_PATH", str(tmp_path / "starts.npz"))
    monkeypatch.setattr(wm, "has_gpu", lambda: False)
    env = wm.WorldModelLibero().make(
        task_id=0,
        max_episode_steps=720,
        action_type="delta",
        wait_steps=0,
        settle_gripper=0.0,
        init_states=False,
    )
    assert env.max_steps == 720
    # A model that binds LIBERO's absolute actions is refused, never run on deltas.
    action_type = next(p for p in wm.WorldModelLibero.params.params if p.name == "action_type")
    assert action_type.choices == ("delta",)
    assert wm.WorldModelLibero.requires_episode_cap


def test_missing_weights_fail_naming_every_file(tmp_path, monkeypatch):
    present = tmp_path / "config.yaml"
    present.touch()
    monkeypatch.setattr(weights, "REQUIRED", [present, *weights.REQUIRED[1:]])
    with pytest.raises(FileNotFoundError) as error:
        weights.check()
    message = str(error.value)
    assert str(present) not in message
    for path in weights.REQUIRED[1:]:
        assert str(path) in message
    assert f"mount DIR at {weights.STORE}" in message
    assert "python weights.py checkpoints DIR" in message


def test_weights_are_read_and_downloaded_as_rlmesh_toml_declares(tmp_path, monkeypatch):
    package = tomllib.loads((HERE / "rlmesh.toml").read_text())
    assert package["requiresEpisodeCap"] is wm.WorldModelLibero.requires_episode_cap
    assert package["resetOptions"] == list(wm.WorldModelLibero.reset_options)
    # Every file the world model reads is one a declared artifact's patterns fetch into the store.
    for path in weights.REQUIRED[:-1]:
        assert any(
            path.match(f"{artifact['targetPath']}/{pattern}")
            for artifact in package["inputArtifacts"]
            for pattern in artifact["include"]
        ), path

    calls = []
    hub = types.SimpleNamespace(snapshot_download=lambda repo, **kw: calls.append((repo, kw)))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    weights.download_checkpoints(tmp_path)
    assert [(repo, kw["revision"], kw["local_dir"]) for repo, kw in calls] == [
        (
            "jiachenjiang/uniwam-libero-checkpoints",
            "1d073d9e6ea8728f90fa08159475067068253317",
            tmp_path / "jiachenjiang/uniwam-libero-checkpoints",
        ),
        (
            "Wan-AI/Wan2.2-TI2V-5B",
            "921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
            tmp_path / "Wan-AI/Wan2.2-TI2V-5B",
        ),
    ]
    assert calls[1][1]["allow_patterns"] == ["Wan2.2_VAE.pth"]
