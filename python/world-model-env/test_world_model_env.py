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


class FakeWorldModel:
    """Records each call and answers with frames whose value is the call count."""

    def __init__(self):
        self.calls = []

    def __call__(self, agentview, wrist, actions, instruction, *, seed):
        self.calls.append((actions, instruction, seed))
        frames = np.full((wm.CHUNK, 256, 256, 3), len(self.calls), dtype=np.uint8)
        return frames, frames


def make_env(max_steps=40):
    rng = np.random.default_rng(0)
    state = np.array([0.1, 0.0, 0.7, np.pi, 0.0, 0.0, 0.04, -0.04], dtype=np.float32)
    starts = [(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),) * 2 + (state,)]
    model = FakeWorldModel()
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
    action = np.array([0.5, 0, 0, 0, 0, 0, -1], dtype=np.float32)
    for _ in range(wm.CHUNK - 1):
        obs, *_ = env.step(action)
    assert not model.calls
    obs, reward, terminated, truncated, _ = env.step(action)
    actions, instruction, seed = model.calls[0]
    assert actions.shape == (wm.CHUNK, 10) and instruction == "put the bowl on the plate"
    assert seed == 3
    assert (obs["agentview_image"] == 1).all() and (obs["robot0_eye_in_hand_image"] == 1).all()
    # 16 steps of half a unit at 5 cm per unit.
    np.testing.assert_allclose(obs["robot0_eef_pos"][0], 0.1 + 16 * 0.5 * 0.05, atol=1e-5)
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
