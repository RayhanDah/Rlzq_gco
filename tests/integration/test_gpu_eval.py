"""Éval des politiques v2 (ADR-017 D5) sur le build CPU de RocketGPU : conversion v1 -> v2, tête-à-tête, contre
l'aléatoire. Lancer avec `ROCKETGPU_PY_DIR` et `ROCKETGPU_COLLISION_MESH_DIR` (comme `test_gpu_run.py`)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from env.gpu_env import GpuEnv, GpuSimUnavailableError  # noqa: E402
from eval.gpu_eval import load_v2_policy, play_vs_random, v1_to_v2_1v1  # noqa: E402
from eval.match import load_policy  # noqa: E402
from models.attention import AttentionPolicy  # noqa: E402
from training.gpu_run import GpuTrainConfig, train  # noqa: E402


@pytest.fixture
def sim_ok() -> None:
    try:
        GpuEnv(1, 1)
    except GpuSimUnavailableError as exc:
        pytest.skip(f"RocketGPU CPU indisponible : {exc}")


def _advance(env: GpuEnv, n: int, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        env.step(torch.randint(0, 90, (env.n_agents,), generator=g))


def test_v1_to_v2_matches_token_builder(sim_ok: None) -> None:
    # Arrange : mêmes arènes, même suite d'actions, une env en obs v1 et une en obs v2 ; états variés (60 steps).
    e1, e2 = GpuEnv(16, 1, obs_version=1, seed=3), GpuEnv(16, 1, obs_version=2, seed=3)
    _advance(e1, 60, 0)
    _advance(e2, 60, 0)
    # Act
    got = v1_to_v2_1v1(e1.obs())
    # Assert : positions repassées par l'échelle v1 (÷ puis × POS_SCALE en fp32) : quelques ulp d'écart.
    torch.testing.assert_close(got, e2.obs(), rtol=0, atol=2e-5)


def _snapshot(tmp_path: Path) -> Path:
    cfg = GpuTrainConfig(
        name="t", total_iterations=2, arenas={"1": 4}, steps=8, width=32, minibatch_size=256, eval_snapshot_every=2,
        checkpoint_every_s=0.0,
    )  # fmt: skip
    train(cfg, GpuEnv, tmp_path / "run", tmp_path / "ck", log=lambda m: None)
    return tmp_path / "ck" / "eval_snapshots" / "pi_it00000002.pt"


def test_snapshot_and_checkpoint_load_the_same_policy(sim_ok: None, tmp_path: Path) -> None:
    snap = _snapshot(tmp_path)
    pi, info = load_v2_policy(snap)
    ck = sorted((tmp_path / "ck").glob("ckpt_*.pt"))[-1]
    pi2, info2 = load_v2_policy(ck)
    obs = torch.randn(8, 265)
    obs[:, 80 + 36] = 1.0  # premier jeton présent
    with torch.no_grad():
        torch.testing.assert_close(pi(obs), pi2(obs), rtol=0, atol=0)
    assert info.iteration == info2.iteration == 2 and isinstance(pi, AttentionPolicy)


def test_v2_policy_plays_through_match_loader(sim_ok: None, tmp_path: Path) -> None:
    snap = _snapshot(tmp_path)
    pol, info = load_policy(f"v2:{snap}", mode="argmax", seed=0, obs_dim=109, tick_skip=8)
    acts = pol(np.zeros((5, 109), dtype=np.float32))
    assert acts.shape == (5,) and acts.dtype == np.int64 and info.kind == "checkpoint_v2" and info.mode == "argmax"
    with pytest.raises(Exception, match="1v1"):
        load_policy(f"v2:{snap}", mode="argmax", seed=0, obs_dim=167, tick_skip=8)


@pytest.mark.parametrize("team_size", [1, 3])
def test_vs_random_counts_every_episode_once(sim_ok: None, team_size: int) -> None:
    torch.manual_seed(0)
    res = play_vs_random(AttentionPolicy(width=32, tok_width=16), GpuEnv, team_size, n_envs=4, episodes_per_env=2)
    s = res.summary()
    assert res.episodes == 8 and res.wins + res.draws + res.losses == 8
    assert 0 <= res.touched <= 8 and s["mode"] == f"{team_size}v{team_size}"
    assert dataclasses.asdict(res)["steps"] == res.steps > 0
