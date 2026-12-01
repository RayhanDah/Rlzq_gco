"""Parité du builder d'obs torch (ADR-015, env tout GPU) avec le builder numpy de référence."""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from obs.builder import build_obs  # noqa: E402
from obs.schema import obs_dim  # noqa: E402
from obs.state import BatchState  # noqa: E402
from obs.torch_builder import TorchObsBuilder, TorchState  # noqa: E402


def random_state(n_envs: int, n_cars: int, seed: int) -> BatchState:
    """État valide aléatoire : quaternions unitaires, booléens 0/1, pads mi-actifs, cooldowns parfois légèrement < 0."""
    rng = np.random.default_rng(seed)
    st = BatchState.zeros(n_envs, n_cars)
    f32 = lambda *s: rng.normal(size=s).astype(np.float32)  # noqa: E731
    q = f32(n_envs, n_cars, 4)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    vals = {
        "ball_pos": f32(n_envs, 3) * 2000,
        "ball_vel": f32(n_envs, 3) * 1000,
        "ball_ang_vel": f32(n_envs, 3) * 3,
        "car_pos": f32(n_envs, n_cars, 3) * 2000,
        "car_vel": f32(n_envs, n_cars, 3) * 1000,
        "car_ang_vel": f32(n_envs, n_cars, 3) * 3,
        "car_quat": q,
        "car_boost": rng.uniform(0, 100, (n_envs, n_cars)).astype(np.float32),
        "car_air_time_since_jump": rng.uniform(0, 2, (n_envs, n_cars)).astype(np.float32),
        "pad_cooldown": rng.uniform(-0.01, 10, (n_envs, 34)).astype(np.float32),
    }
    for name in ("car_on_ground", "car_has_jumped", "car_has_double_jumped", "car_has_flipped", "car_is_demoed"):
        vals[name] = rng.integers(0, 2, (n_envs, n_cars)).astype(np.uint8)
    vals["pad_active"] = rng.integers(0, 2, (n_envs, 34)).astype(np.uint8)
    for name, v in vals.items():
        getattr(st, name)[...] = v
    return st


def to_torch(st: BatchState) -> TorchState:
    return TorchState(**{f.name: torch.from_numpy(np.ascontiguousarray(getattr(st, f.name))) for f in fields(st)})


@pytest.mark.parametrize("n_cars", [2, 4, 6])
def test_torch_obs_matches_numpy_reference(n_cars: int) -> None:
    # Arrange
    st = random_state(n_envs=7, n_cars=n_cars, seed=n_cars)
    prev = np.random.default_rng(1).integers(-1, 90, 7 * n_cars).astype(np.int64)
    builder = TorchObsBuilder(n_cars, st.car_team, "cpu")
    # Act
    ref = build_obs(st, prev)
    got = builder.build(to_torch(st), torch.from_numpy(prev)).numpy()
    # Assert : mêmes formules en float32 ; 2e-6 absorbe l'ordre des opérations (einsum vs matmul, ~1 ulp sur O(1)).
    assert got.shape == ref.shape == (7 * n_cars, obs_dim(n_cars))
    np.testing.assert_allclose(got, ref, rtol=0, atol=2e-6)


def test_torch_obs_rejects_wrong_car_count() -> None:
    st = random_state(n_envs=2, n_cars=4, seed=0)
    builder = TorchObsBuilder(2, np.array([0, 1]), "cpu")
    with pytest.raises(ValueError):
        builder.build(to_torch(st), torch.zeros(8, dtype=torch.long))


def test_kickoff_seeds_are_positive_deterministic_and_distinct() -> None:
    from env.gpu_env import kickoff_seeds

    idx = torch.arange(4096)
    a = kickoff_seeds(7, idx, torch.zeros(4096, dtype=torch.long))
    assert (a > 0).all() and (a < 2**62 + 1).all()
    assert torch.equal(a, kickoff_seeds(7, idx, torch.zeros(4096, dtype=torch.long)))
    assert a.unique().numel() == 4096
    b = kickoff_seeds(7, idx, torch.ones(4096, dtype=torch.long))
    assert not torch.equal(a, b) and not torch.equal(a, kickoff_seeds(8, idx, torch.zeros(4096, dtype=torch.long)))
