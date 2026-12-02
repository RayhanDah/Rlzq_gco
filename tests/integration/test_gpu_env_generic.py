"""États initiaux génériques de `GpuEnv` (spec §2.3, ADR-018), sur un build RocketGPU **CPU** 1.4.1.

Lancer avec `ROCKETGPU_PY_DIR=vendor/build/rocketgpu-cpu-v141/python` et
`ROCKETGPU_COLLISION_MESH_DIR=vendor/collision_meshes`.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from env.gpu_env import GpuEnv, GpuSimUnavailableError  # noqa: E402


def _env(n_envs: int, team_size: int, p_kick: float, seed: int = 0) -> GpuEnv:
    try:
        env = GpuEnv(n_envs, team_size, seed=seed, p_kick=p_kick, no_touch_s=20.0, episode_s=120.0)
    except GpuSimUnavailableError as exc:
        pytest.skip(f"RocketGPU CPU indisponible : {exc}")
    if env.cuda:
        pytest.skip("build CUDA : test local sur build CPU")
    return env


def _raw(env: GpuEnv) -> tuple[np.ndarray, np.ndarray]:
    cars = env._download("car_states", env._car_dtype, env.n_agents)
    balls = env._download("ball_states", env._ball_dtype, env.n_envs)
    return cars, balls


@pytest.mark.parametrize("team_size", [1, 3])
def test_generic_reset_leaves_other_arenas_bit_identical(team_size: int) -> None:
    # Arrange : deux envs identiques ; seul A pose un état générique sur l'arène 0 (p_kick = 0).
    a, b = _env(4, team_size, p_kick=0.0), _env(4, team_size, p_kick=1.0)
    rng = np.random.default_rng(0)
    force = torch.tensor([True, False, False, False])
    acts = [torch.from_numpy(rng.integers(0, 90, a.n_agents).astype(np.int64)) for _ in range(40)]
    # Act
    a.step(acts[0], force_trunc=force)
    b.step(acts[0], force_trunc=force)
    for act in acts[1:]:
        a.step(act)
        b.step(act)
    # Assert : arènes 1 à 3 identiques octet pour octet (structures brutes), arène 0 différente.
    (ca, ba), (cb, bb) = _raw(a), _raw(b)
    c = a.n_cars
    assert ca[c:].tobytes() == cb[c:].tobytes()
    assert ba[1:].tobytes() == bb[1:].tobytes()
    assert ba[0].tobytes() != bb[0].tobytes()
    # l'arène 0 peut finir un 2e épisode en 40 steps (état générique près d'un but) : au moins 1 départ générique
    assert a.generic_starts >= 1 and b.generic_starts == 0


def test_generic_reset_places_the_sampled_state() -> None:
    env = _env(3, 2, p_kick=0.0, seed=5)
    state = env.sampler.state_dict()  # même tirage que l'env : copie de l'état du générateur
    from env.initial_states import InitialStateSampler

    twin = InitialStateSampler(env.n_cars, 0.0, seed=0)
    twin.load_state_dict(state)
    expected = twin.sample(3).generic
    assert expected is not None
    # Act
    env.reset_arenas(torch.ones(3, dtype=torch.bool))
    # Assert : état public lu = état tiré (positions à l'arrondi bt près), compteurs remis à zéro.
    s = env.state()
    np.testing.assert_allclose(s.ball_pos.numpy(), expected.ball_pos, atol=1e-3)
    np.testing.assert_allclose(s.car_pos.numpy(), expected.car_pos, atol=1e-3)
    np.testing.assert_allclose(s.car_vel.numpy(), expected.car_vel, atol=1e-3)
    np.testing.assert_allclose(s.car_boost.numpy(), expected.car_boost, atol=1e-4)
    q, qe = s.car_quat.numpy(), expected.car_quat
    assert np.allclose(np.abs((q * qe).sum(-1)), 1.0, atol=1e-4)  # même rotation (q ~ -q)
    assert int(env.ep_ticks.sum()) == 0 and int(env.ticks_since_touch.sum()) == 0
    assert env.generic_starts == 3


def test_generic_episodes_step_without_nan_and_end() -> None:
    env = _env(16, 1, p_kick=0.0, seed=2)
    env.reset_all()
    ends = 0
    for _ in range(400):  # ≈ 27 s de jeu : la troncature no-touch (20 s) finit au moins les arènes sans touche
        obs, _reward, term, trunc, _f = env.step(torch.randint(0, 90, (env.n_agents,)))
        assert torch.isfinite(obs).all()
        ends += int((term | trunc).sum()) // env.n_cars
    assert ends > 0
    assert env.generic_starts == 16 + ends


def test_p_kick_one_keeps_gco_s_path_unchanged() -> None:
    # Arrange : le chemin GCO-S ne tire rien (générateur intact) et reste identique à un env sans option.
    a, b = _env(4, 1, p_kick=1.0), _env(4, 1, p_kick=1.0)
    before = a.sampler.state_dict()["rng"]
    force = torch.tensor([True, True, False, False])
    # Act
    for _ in range(5):
        act = torch.randint(0, 90, (a.n_agents,))
        a.step(act, force_trunc=force)
        b.step(act, force_trunc=force)
    # Assert
    assert a.sampler.state_dict()["rng"] == before
    assert _raw(a)[0].tobytes() == _raw(b)[0].tobytes()
    assert a.generic_starts == 0


def test_sampler_state_round_trip_reproduces_draws() -> None:
    a = _env(2, 1, p_kick=0.3, seed=9)
    saved = a.sampler.state_dict()
    first = a.sampler.sample(8)
    a.sampler.load_state_dict(saved)
    again = a.sampler.sample(8)
    assert np.array_equal(first.generic_mask, again.generic_mask)
