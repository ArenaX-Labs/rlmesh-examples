import importlib.util
from pathlib import Path

import numpy as np
import rlmesh.adapters as adapt

HERE = Path(__file__).parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wm = load(HERE / "world_model_env.py", "world_model_env")
smolvla = load(HERE.parent / "vla-adapters/models/smolvla.py", "smolvla_spec")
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


def make_env(max_steps=40, fail=False):
    state = np.array([0.1, 0.0, 0.7, np.pi, 0.0, 0.0, 0.04, -0.04], dtype=np.float32)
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


def test_quaternion_matches_axis_angle():
    rotvec = np.array([0.3, -0.5, 1.1])
    angle = np.linalg.norm(rotvec)
    expected = np.concatenate([np.sin(angle / 2) * rotvec / angle, [np.cos(angle / 2)]])
    np.testing.assert_allclose(
        wm.matrix_to_quat_xyzw(wm.rotvec_to_matrix(rotvec)), expected, atol=1e-6
    )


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


def make_batched(lanes=3, max_steps=wm.CHUNK):
    calls = []

    def predict_batch(requests):
        calls.append(requests)
        frames = np.full((wm.CHUNK, 256, 256, 3), len(calls), np.uint8)
        return [(frames, frames + 100) for _ in requests]

    state = np.array([0.1, 0.0, 0.7, np.pi, 0.0, 0.0, 0.04, -0.04], dtype=np.float32)
    # Start frame k is worth k, so a lane's trial index shows in its first observation.
    starts = [
        (np.full((256, 256, 3), k, np.uint8), np.full((256, 256, 3), k, np.uint8), state)
        for k in range(5)
    ]
    envs = [
        wm.WorldModelEnv(None, starts, "put the bowl on the plate", max_steps) for _ in range(lanes)
    ]
    return wm.BatchedWorldModelEnv(predict_batch, envs), calls


def test_lanes_share_one_world_model_call_per_chunk():
    env, calls = make_batched(lanes=3)
    obs, _ = env.reset(seed=5)
    assert obs["agentview_image"].shape == (3, 256, 256, 3)
    assert [int(f[0, 0, 0]) for f in obs["agentview_image"]] == [0, 1, 2]
    assert obs["instruction"] == ["put the bowl on the plate"] * 3
    for _ in range(wm.CHUNK):
        obs, rewards, terminated, truncated, _ = env.step(np.zeros((3, 7), np.float32))
    assert len(calls) == 1 and len(calls[0]) == 3
    assert [request[4] for request in calls[0]] == [5, 6, 7]  # each lane's own seed
    assert (obs["agentview_image"] == 1).all() and (obs["robot0_eye_in_hand_image"] == 101).all()
    assert truncated.tolist() == [True] * 3 and rewards.shape == (3,)


def test_a_finished_lane_restarts_on_its_next_step_from_its_next_start():
    env, calls = make_batched(lanes=3)
    env.reset()
    for _ in range(wm.CHUNK):
        env.step(np.zeros((3, 7), np.float32))
    obs, _, terminated, truncated, _ = env.step(np.zeros((3, 7), np.float32))
    # NEXT_STEP autoreset: the action is dropped and lane i starts trial i + 3, start (i + 3) % 5.
    assert [int(f[0, 0, 0]) for f in obs["agentview_image"]] == [3, 4, 0]
    assert not truncated.any() and not terminated.any() and len(calls) == 1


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
    monkeypatch.delenv("WORLD_MODEL_LANES", raising=False)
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
