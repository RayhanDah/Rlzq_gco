"""Obs v2 à jetons (ADR-016 D1) : cohérence avec l'obs v1, jetons absents nuls, invariance des features relatives."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_obs_torch import random_state, to_torch  # noqa: E402

from obs import schema as S  # noqa: E402
from obs.builder import _others_index, _rotation_matrices, build_obs  # noqa: E402
from obs.tokens import (  # noqa: E402
    MAX_OTHERS,
    SELF_DIM,
    TOK_CAR,
    TOK_PRESENT,
    TOK_REL_POS,
    TOK_REL_VEL,
    TOK_TEAMMATE,
    TOKEN_DIM,
    TOKEN_OBS_DIM,
    TokenObsBuilder,
    split_tokens,
)


def _build(n_cars: int, seed: int) -> tuple[np.ndarray, np.ndarray, object, np.ndarray]:
    st = random_state(n_envs=5, n_cars=n_cars, seed=seed)
    prev = np.random.default_rng(seed + 100).integers(-1, 90, 5 * n_cars).astype(np.int64)
    got = TokenObsBuilder(n_cars, st.car_team, "cpu").build(to_torch(st), torch.from_numpy(prev)).numpy()
    return got, build_obs(st, prev), st, prev


@pytest.mark.parametrize("n_cars", [2, 4, 6])
def test_self_and_car_blocks_match_v1(n_cars: int) -> None:
    # Arrange / Act
    got, v1, _, _ = _build(n_cars, seed=n_cars)
    k = n_cars - 1
    tok = got[:, SELF_DIM:].reshape(-1, MAX_OTHERS, TOKEN_DIM)
    # Assert : même calcul torch que l'obs v1 (2e-6 : einsum numpy vs matmul torch, cf. test_obs_torch).
    assert got.shape == (5 * n_cars, TOKEN_OBS_DIM)
    np.testing.assert_allclose(got[:, :SELF_DIM], v1[:, : S.OTHERS_START], rtol=0, atol=2e-6)
    v1_cars = v1[:, S.OTHERS_START :].reshape(-1, k, S.CAR_DIM)
    np.testing.assert_allclose(tok[:, :k, TOK_CAR], v1_cars, rtol=0, atol=2e-6)
    assert (tok[:, :k, TOK_PRESENT] == 1).all()
    assert (tok[:, k:] == 0).all()  # jetons absents entièrement nuls


@pytest.mark.parametrize("n_cars", [2, 4, 6])
def test_teammate_flags_follow_teams(n_cars: int) -> None:
    got, _, st, _ = _build(n_cars, seed=1)
    tok = got[:, SELF_DIM:].reshape(5, n_cars, MAX_OTHERS, TOKEN_DIM)
    idx = _others_index(n_cars, st.car_team)
    for a in range(n_cars):
        want = (st.car_team[idx[a]] == st.car_team[a]).astype(np.float32)
        assert (tok[:, a, : n_cars - 1, TOK_TEAMMATE] == want).all()
    half = n_cars // 2
    assert tok[0, 0, : n_cars - 1, TOK_TEAMMATE].sum() == half - 1  # coéquipiers d'abord
    assert (tok[0, 0, : half - 1, TOK_TEAMMATE] == 1).all()


@pytest.mark.parametrize("n_cars", [2, 6])
def test_relative_features_match_independent_numpy(n_cars: int) -> None:
    got, _, st, _ = _build(n_cars, seed=7)
    tok = got[:, SELF_DIM:].reshape(5, n_cars, MAX_OTHERS, TOKEN_DIM)
    rt = np.swapaxes(_rotation_matrices(st.car_quat), -1, -2)  # (E, C, 3, 3) monde -> local
    idx = _others_index(n_cars, st.car_team)
    for a in range(n_cars):
        for j, o in enumerate(idx[a]):
            dp = st.car_pos[:, o] - st.car_pos[:, a]
            dv = st.car_vel[:, o] - st.car_vel[:, a]
            want_p = np.einsum("eij,ej->ei", rt[:, a], dp) / S.LOCAL_POS_SCALE
            want_v = np.einsum("eij,ej->ei", rt[:, a], dv) / S.VEL_SCALE
            # positions ~2000 uu : 1 ulp float32 relatif après normalisation -> 1e-5 absolu.
            np.testing.assert_allclose(tok[:, a, j, TOK_REL_POS], want_p, rtol=0, atol=1e-5)
            np.testing.assert_allclose(tok[:, a, j, TOK_REL_VEL], want_v, rtol=0, atol=1e-5)


def test_relative_features_invariant_under_mirror_rotation() -> None:
    # Arrange : rotation de 180° autour de z de tout l'état (le miroir orange d'ADR-003) ; q' = (0,0,0,1) ⊗ q.
    st = random_state(n_envs=4, n_cars=6, seed=3)
    prev = np.full(24, -1, dtype=np.int64)
    b = TokenObsBuilder(6, st.car_team, "cpu")
    ref = b.build(to_torch(st), torch.from_numpy(prev)).numpy()
    m = np.array([-1.0, -1.0, 1.0], dtype=np.float32)
    st.car_pos[...] *= m
    st.car_vel[...] *= m
    w, x, y, z = (st.car_quat[..., i].copy() for i in range(4))
    st.car_quat[...] = np.stack([-z, -y, x, w], -1)
    # Act
    got = b.build(to_torch(st), torch.from_numpy(prev)).numpy()
    # Assert
    t_ref = ref[:, SELF_DIM:].reshape(-1, MAX_OTHERS, TOKEN_DIM)
    t_got = got[:, SELF_DIM:].reshape(-1, MAX_OTHERS, TOKEN_DIM)
    for sl in (TOK_REL_POS, TOK_REL_VEL):
        np.testing.assert_allclose(t_got[..., sl], t_ref[..., sl], rtol=0, atol=1e-5)


def test_split_tokens_shapes_and_mask() -> None:
    got, _, _, _ = _build(4, seed=2)
    me, tok, present = split_tokens(torch.from_numpy(got))
    assert me.shape == (20, SELF_DIM) and tok.shape == (20, MAX_OTHERS, TOKEN_DIM)
    assert present.sum(1).tolist() == [3] * 20


def test_rejects_unsupported_car_count() -> None:
    with pytest.raises(ValueError):
        TokenObsBuilder(8, np.array([0] * 4 + [1] * 4), "cpu")
