"""`GpuEnv` (ADR-015, P2) contre l'env numpy de référence, sur un build RocketGPU **CPU** 1.4.1.

Lancer avec `ROCKETGPU_PY_DIR=vendor/build/rocketgpu-cpu-v141/python` et
`ROCKETGPU_COLLISION_MESH_DIR=vendor/collision_meshes`.
Deux simulateurs identiques (même kickoff, mêmes actions) : `GpuEnv` (torch) et `RocketGPUSimulator` + `obs.build_obs`
(numpy) doivent donner les mêmes observations step après step.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from env.gpu_env import GpuEnv, GpuSimUnavailableError  # noqa: E402
from env.sim_adapter import RocketGPUSimulator, SimulatorUnavailableError  # noqa: E402
from obs import build_obs  # noqa: E402


def _make(n_envs: int, team_size: int) -> tuple[GpuEnv, RocketGPUSimulator]:
    try:
        env = GpuEnv(n_envs, team_size, seed=0)
        ref = RocketGPUSimulator(n_envs, 2 * team_size)
    except (GpuSimUnavailableError, SimulatorUnavailableError) as exc:
        pytest.skip(f"RocketGPU CPU indisponible : {exc}")
    if env.cuda:
        pytest.skip("build CUDA : ce test compare deux simulateurs CPU")
    return env, ref


@pytest.mark.parametrize("team_size", [1, 3])
def test_gpu_env_obs_match_numpy_env_step_by_step(team_size: int) -> None:
    # Arrange : même kickoff (graine 1 des deux côtés : GpuEnv(seed=0) -> reset_to_kickoff(1)).
    env, ref = _make(n_envs=8, team_size=team_size)
    rng = np.random.default_rng(3)
    prev = np.full(env.n_agents, -1, dtype=np.int64)
    np.testing.assert_allclose(env.obs().numpy(), build_obs(ref.state(), prev), atol=2e-6, rtol=0)
    for _ in range(20):  # 20 steps = 1,33 s depuis le kickoff : aucun but possible, donc aucun reset
        act = rng.integers(0, 90, env.n_agents).astype(np.int64)
        # Act
        obs, reward, term, trunc, final_obs = env.step(torch.from_numpy(act))
        ref.step(act)
        # Assert : 2e-6 = écart float32 entre einsum (numpy) et matmul (torch), cf. tests/unit/test_obs_torch.py.
        np.testing.assert_allclose(obs.numpy(), build_obs(ref.state(), act), atol=2e-6, rtol=0)
        assert torch.equal(obs, final_obs)
        assert not term.any() and not trunc.any() and not reward.any()


def test_reset_arenas_restarts_only_selected_arenas() -> None:
    env, _ = _make(n_envs=4, team_size=1)
    for _ in range(30):
        env.step(torch.randint(0, 90, (env.n_agents,)))
    before = env.state()
    done = torch.tensor([True, False, False, True])
    # Act
    env.reset_arenas(done)
    after = env.state()
    # Assert : arènes 0 et 3 au kickoff (balle au centre, compteurs remis à 0), arènes 1 et 2 intactes.
    for e in (0, 3):
        assert torch.allclose(after.ball_pos[e, :2], torch.zeros(2), atol=1e-3)
        assert after.ball_vel[e].abs().max() < 1e-3
    for e in (1, 2):
        assert torch.equal(after.car_pos[e], before.car_pos[e]) and torch.equal(after.ball_pos[e], before.ball_pos[e])
    assert env.ep_ticks.tolist() == [0, 30 * 8, 30 * 8, 0]
    prev = env.prev_actions.view(4, 2)
    assert (prev[0] == -1).all() and (prev[3] == -1).all() and (prev[1] >= 0).all()


def test_no_reset_command_leaves_state_untouched() -> None:
    env, _ = _make(n_envs=3, team_size=2)
    for _ in range(10):
        env.step(torch.randint(0, 90, (env.n_agents,)))
    before = env.obs()
    env.reset_arenas(torch.zeros(3, dtype=torch.bool))
    assert torch.equal(env.obs(), before)


def test_goal_gives_zero_sum_reward_terminates_and_resets() -> None:
    # Balle posée devant le but orange (y > 0) et lancée dedans : le bleu marque au step suivant.
    env, _ = _make(n_envs=2, team_size=1)
    sim = env.sim
    balls = np.zeros(2, dtype=env._views.state_dtype("ball_states"))
    sim.download_state_array("ball_states", balls.ctypes.data, 2)
    balls["pos"][0] = (0.0, 4900.0, 300.0)
    balls["vel"][0] = (0.0, 3000.0, 0.0)
    sim.upload_state_array("ball_states", balls.ctypes.data, 2)
    # Act
    goal_seen = False
    for _ in range(10):
        obs, reward, term, trunc, final_obs = env.step(torch.zeros(env.n_agents, dtype=torch.long))
        if term.any():
            goal_seen = True
            break
    # Assert
    assert goal_seen
    assert term.tolist() == [True, True, False, False] and not trunc.any()
    assert reward.tolist() == [1.0, -1.0, 0.0, 0.0]  # bleu (slot 0) +1, orange (slot 1) -1
    assert not torch.equal(obs[:2], final_obs[:2]) and torch.equal(obs[2:], final_obs[2:])
    assert env.ep_ticks[0] == 0


NOOP = 8  # ligne nulle de la table d'actions (`actions.table.ACTION_TABLE[8]`)


def test_idle_cars_are_truncated_by_no_touch_after_exactly_20_s() -> None:
    try:
        env = GpuEnv(3, 1, no_touch_s=20.0, episode_s=120.0, seed=0)
    except GpuSimUnavailableError as exc:
        pytest.skip(f"RocketGPU CPU indisponible : {exc}")
    noop = torch.full((env.n_agents,), NOOP, dtype=torch.long)
    # Act : voitures immobiles, personne ne touche la balle ; 20 s = 2 400 ticks = 300 steps de 8 ticks.
    for _ in range(299):
        _, _, term, trunc, _ = env.step(noop)
        assert not term.any() and not trunc.any()
    _, reward, term, trunc, _ = env.step(noop)
    # Assert
    assert trunc.all() and not term.any() and not reward.any()
    assert env.last_no_touch.all() and (env.ticks_since_touch == 0).all() and (env.ep_ticks == 0).all()


def test_ball_dropped_on_a_car_counts_as_a_touch() -> None:
    try:
        env = GpuEnv(2, 1, no_touch_s=20.0, seed=0)
    except GpuSimUnavailableError as exc:
        pytest.skip(f"RocketGPU CPU indisponible : {exc}")
    noop = torch.full((env.n_agents,), NOOP, dtype=torch.long)
    for _ in range(10):
        env.step(noop)
    assert (env.ticks_since_touch == 80).all()
    cars = np.zeros(env.n_agents, dtype=env._views.state_dtype("car_states"))
    env.sim.download_state_array("car_states", cars.ctypes.data, env.n_agents)
    balls = np.zeros(2, dtype=env._views.state_dtype("ball_states"))
    env.sim.download_state_array("ball_states", balls.ctypes.data, 2)
    balls["pos"][0] = cars["pos"][0] + np.array([0.0, 0.0, 160.0], dtype=np.float32)  # arène 0, sur la voiture 0
    balls["vel"][0] = (0.0, 0.0, -500.0)
    env.sim.upload_state_array("ball_states", balls.ctypes.data, 2)
    # Act
    touched_at = None
    for i in range(10):
        env.step(noop)
        if env.ticks_since_touch[0] == 0:
            touched_at = i
            break
    # Assert : arène 0 touchée, arène 1 (balle au centre, voitures immobiles) toujours sans touche.
    assert touched_at is not None
    assert env.ticks_since_touch[1] == 80 + 8 * (touched_at + 1)


def test_forced_truncation_resets_only_requested_arenas_without_reward() -> None:
    try:
        env = GpuEnv(3, 2, seed=0)
    except GpuSimUnavailableError as exc:
        pytest.skip(f"RocketGPU CPU indisponible : {exc}")
    for _ in range(5):
        env.step(torch.randint(0, 90, (env.n_agents,)))
    # Act
    _, reward, term, trunc, _ = env.step(
        torch.randint(0, 90, (env.n_agents,)), force_trunc=torch.tensor([False, True, False])
    )
    # Assert
    assert trunc.tolist() == [False] * 4 + [True] * 4 + [False] * 4
    assert not term.any() and not reward.any()
    assert env.ep_ticks.tolist() == [48, 0, 48]


def test_obs_v2_is_token_layout_of_v1() -> None:
    try:
        v1 = GpuEnv(4, 3, seed=0)
        v2 = GpuEnv(4, 3, seed=0, obs_version=2)
    except GpuSimUnavailableError as exc:
        pytest.skip(f"RocketGPU CPU indisponible : {exc}")
    from obs.tokens import SELF_DIM, TOKEN_OBS_DIM

    act = torch.randint(0, 90, (v1.n_agents,))
    o1, *_ = v1.step(act)
    o2, *_ = v2.step(act)
    assert o2.shape == (v1.n_agents, TOKEN_OBS_DIM)
    assert torch.equal(o2[:, :SELF_DIM], o1[:, :SELF_DIM])
