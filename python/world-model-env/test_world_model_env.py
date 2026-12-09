import importlib.util
import sys
import tomllib
import types
from pathlib import Path

import numpy as np
import pytest
import rlmesh.adapters as adapt

HERE = Path(__file__).parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Registered, so `import weights` in cosmos_world_model.py finds this copy.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


wm = load(HERE / "world_model_env.py", "world_model_env")
smolvla = load(HERE.parent / "vla-adapters/models/smolvla.py", "smolvla_spec")
weights = load(HERE / "weights.py", "weights")
cosmos = load(HERE / "cosmos_world_model.py", "cosmos_world_model")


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


def make_env(max_steps=40, fail=False, rotvec=(np.pi, 0.0, 0.0)):
    state = np.array([0.1, 0.0, 0.7, *rotvec, 0.04, -0.04], dtype=np.float32)
    agentview, wrist = np.full((256, 256, 3), 7, np.uint8), np.full((256, 256, 3), 9, np.uint8)
    starts = [(agentview, wrist, state)]
    model = FakeWorldModel(fail)
    return wm.WorldModelEnv(model, starts, "put the bowl on the plate", max_steps), model


def test_actions_convert_to_rot6d_and_a_zero_to_one_gripper():
    identity_open = [0.1, -0.2, 0.3, 0.0, 0.0, 0.0, -1.0]
    quarter_turn_closed = [0.0, 0.0, 0.0, 0.0, 0.0, np.pi / 2, 1.0]
    out = wm.to_world_model_actions(np.array([identity_open, quarter_turn_closed]))
    np.testing.assert_allclose(out[0], [0.1, -0.2, 0.3, 1, 0, 0, 0, 1, 0, 1], atol=1e-6)
    # A quarter turn about z sends x to y and y to -x.
    np.testing.assert_allclose(out[1], [0, 0, 0, 0, 1, 0, -1, 0, 0, 0], atol=1e-6)


def test_the_gripper_is_binary_as_in_training():
    commands = [-1.0, -0.3, 0.0, 0.2, 1.0]
    actions = np.array([[0, 0, 0, 0, 0, 0, g] for g in commands])
    assert wm.to_world_model_actions(actions)[:, 9].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]


def quat_to_matrix(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def test_dead_reckoned_rotation_matches_the_rotation_matrices():
    env, _ = make_env(rotvec=(0.3, -0.5, 1.1))
    env.reset(options={"trial_index": 0})
    expected = wm.rotvec_to_matrix([0.3, -0.5, 1.1])
    for action in ([0, 0, 0, 0.4, 0.0, -0.2, 0], [0, 0, 0, -0.1, 0.7, 0.3, 0]):
        obs, *_ = env.step(np.array(action, dtype=np.float32))
        expected = wm.rotvec_to_matrix(wm.ROT_SCALE * np.array(action[3:6])) @ expected
    np.testing.assert_allclose(quat_to_matrix(obs["robot0_eef_quat"]), expected, atol=1e-5)


def adapter_state(env, obs):
    """observation.state as rlmesh hands it to SmolVLA: position, axis-angle, gripper."""
    adapter = adapt.resolve(
        wm.WorldModelLibero.tags, env.observation_space, env.action_space, smolvla.SPEC
    )
    return np.array(adapter.transform_obs(obs)["observation.state"])


def test_a_start_past_pi_reaches_the_model_as_the_demonstration_rotation():
    demo = np.array([3.141, 0.002, -0.09])
    assert np.linalg.norm(demo) > np.pi
    env, _ = make_env(rotvec=demo)
    obs, _ = env.reset(options={"trial_index": 0})
    np.testing.assert_allclose(adapter_state(env, obs)[3:6], demo, atol=1e-5)


def test_the_quaternion_sign_stays_continuous_through_pi():
    env, _ = make_env(rotvec=(np.pi - 0.05, 0.0, 0.0))
    obs, _ = env.reset(options={"trial_index": 0})
    quats, angles = [obs["robot0_eef_quat"]], [adapter_state(env, obs)[3]]
    step = np.array([0, 0, 0, 0.01 / wm.ROT_SCALE, 0, 0, 0], dtype=np.float32)
    for _ in range(10):
        obs, *_ = env.step(step)
        quats.append(obs["robot0_eef_quat"])
        angles.append(adapter_state(env, obs)[3])
    assert all(np.dot(a, b) > 0 for a, b in zip(quats, quats[1:]))
    np.testing.assert_allclose(np.diff(angles), 0.01, atol=1e-4)
    assert angles[-1] > np.pi


def test_world_model_runs_once_per_chunk_of_16_actions():
    env, model = make_env()
    obs, _ = env.reset(seed=3, options={"trial_index": 0})
    assert env.observation_space.contains(obs)
    # Step i moves x by i/32 units, so the world model's actions must arrive in order.
    sent = [np.array([i / 32, 0, 0, 0, 0, 0, -1], dtype=np.float32) for i in range(wm.CHUNK)]
    for action in sent[:-1]:
        obs, *_ = env.step(action)
    assert not model.calls
    obs, reward, terminated, truncated, _ = env.step(sent[-1])
    agentview, wrist, actions, instruction, seed = model.calls[0]
    assert (agentview == 7).all() and (wrist == 9).all()
    np.testing.assert_allclose(actions[:, 0], [a[0] for a in sent])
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
    results = [env.step(np.zeros(7, dtype=np.float32)) for _ in range(40)]
    assert [r[3] for r in results] == [False] * 39 + [True]
    assert len(model.calls) == 2


def test_smolvla_resolves_against_the_env_without_flipping_images():
    env, _ = make_env()
    adapter = adapt.resolve(
        wm.WorldModelLibero.tags, env.observation_space, env.action_space, smolvla.SPEC
    )
    # The start frames are upright already; LIBERO's raw render would need "flip 180".
    explained = adapter.explain()
    assert "observation.images.image2" in explained and "flip" not in explained


def test_a_failed_world_model_call_does_not_wedge_the_next_chunk():
    env, model = make_env(fail=True)
    env.reset(options={"trial_index": 0})
    for step in range(2 * wm.CHUNK):
        try:
            env.step(np.zeros(7, dtype=np.float32))
        except RuntimeError:
            assert step % wm.CHUNK == wm.CHUNK - 1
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
        env.step(np.zeros(7, dtype=np.float32))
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
