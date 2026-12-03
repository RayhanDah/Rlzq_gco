"""Learner et collecteur « tout GPU » (ADR-016 D5), sur CPU : parité avec `training.ppo.Learner`, bookkeeping du lot."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _helpers import assert_close  # noqa: E402
from test_ppo import Corridor, _ManualAdam, _small_cfg  # noqa: E402

from models import PolicyNet, ValueNet  # noqa: E402
from training import Collector, Learner  # noqa: E402
from training.gpu_ppo import GpuBatch, GpuCollector, GpuLearner  # noqa: E402

CPU = torch.device("cpu")


def _to_gpu_batch(b: Any) -> GpuBatch:
    t = torch.from_numpy
    return GpuBatch(
        obs=t(b.obs), act=t(b.act), logp=t(b.logp), rew=t(b.rew), term=t(b.term), trunc=t(b.trunc),
        final_obs=t(b.final_obs), final_t=t(b.final_t), final_agent=t(b.final_agent), last_obs=t(b.last_obs),
        learn_mask=t(b.learn_mask), policy_version=b.policy_version,
    )  # fmt: skip


@pytest.mark.parametrize("masked", [False, True])
def test_gpu_learner_matches_reference_learner_in_fp32(masked: bool) -> None:
    # Arrange : même lot (troncatures et terminaux présents), mêmes poids, même Adam, même graine de permutation.
    torch.manual_seed(0)
    cfg = _small_cfg(minibatch_size=64, target_batch_size=192)
    env = Corridor(24, horizon=3)
    pol, val = PolicyNet(7, 3, (16,)), ValueNet(7, (16,))
    actor = copy.deepcopy(pol)
    mask = np.arange(24) % 3 != 0 if masked else None
    batch = Collector(env, actor, cfg.rollout_steps(24), CPU, seed=1, learn_mask=mask).collect(0)
    assert batch.term.any() and (batch.trunc & ~batch.term).any()
    pol2, val2 = copy.deepcopy(pol), copy.deepcopy(val)
    ref = Learner(pol, val, cfg, CPU, _ManualAdam([*pol.parameters(), *val.parameters()], 1e-2), seed=5)
    gpu = GpuLearner(
        pol2, val2, cfg, CPU, amp=True, seed=5, optimizer=_ManualAdam([*pol2.parameters(), *val2.parameters()], 1e-2)
    )
    # Act : deux mises à jour (la seconde avec staleness 0 après la première)
    s_ref = ref.update(batch)
    s_gpu = gpu.update(_to_gpu_batch(batch))
    # Assert : amp ignoré sur CPU ; mêmes opérations, à l'ordre près des réductions.
    assert not gpu.amp
    for a, b in zip([*pol.parameters(), *val.parameters()], [*pol2.parameters(), *val2.parameters()], strict=True):
        assert_close(b, a, rtol=0, atol=1e-6)
    for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "explained_variance"):
        assert s_gpu[k] == pytest.approx(getattr(s_ref, k), abs=1e-5), k
    assert s_gpu["n_samples"] == s_ref.n_samples and gpu.version == ref.version == 1


def test_gpu_learner_rejects_stale_batch() -> None:
    cfg = _small_cfg()
    pol, val = PolicyNet(7, 3, (8,)), ValueNet(7, (8,))
    gpu = GpuLearner(pol, val, cfg, CPU, optimizer=_ManualAdam([*pol.parameters(), *val.parameters()], 1e-2))
    gpu.version = 3
    z = torch.zeros
    b = GpuBatch(
        z(2, 4, 7), z(2, 4, dtype=torch.long), z(2, 4), z(2, 4), z(2, 4, dtype=torch.bool), z(2, 4, dtype=torch.bool),
        z(0, 7), z(0, dtype=torch.long), z(0, dtype=torch.long), z(4, 7), torch.ones(4, dtype=torch.bool), 1,
    )  # fmt: skip
    with pytest.raises(ValueError, match="staleness"):
        gpu.update(b)


class FakeEnv:
    """Env torch minimal au contrat de `GpuEnv` : chaque arène finit au step `horizon` (but bleu si arène paire,
    troncature no-touch sinon). obs = (index d'arène, step) répété."""

    def __init__(self, n_envs: int, n_cars: int, horizon: int, offset: float) -> None:
        self.device, self.obs_dim = CPU, 3
        self.n_envs, self.n_cars, self.n_agents, self.horizon, self.offset = (
            n_envs,
            n_cars,
            n_envs * n_cars,
            horizon,
            offset,
        )
        self.t = torch.zeros(n_envs, dtype=torch.long)
        self.last_goal = torch.zeros(n_envs, dtype=torch.long)
        self.last_no_touch = torch.zeros(n_envs, dtype=torch.bool)
        self.forced: list[Any] = []

    def obs(self) -> Any:
        e = torch.arange(self.n_envs, dtype=torch.float32) + self.offset
        o = torch.stack([e, self.t.float(), torch.zeros(self.n_envs)], -1)
        return o.repeat_interleave(self.n_cars, 0)

    def step(self, a: Any, force: Any = None) -> tuple[Any, ...]:
        assert a.shape == (self.n_agents,)
        self.forced.append(force)
        self.t += 1
        end = self.t >= self.horizon
        goal = end & (torch.arange(self.n_envs) % 2 == 0)
        self.last_goal = goal.long()
        self.last_no_touch = end & ~goal
        final = self.obs()
        self.t = torch.where(end, 0, self.t)
        rew = (goal.float()[:, None] * torch.tensor([1.0, -1.0]).repeat(self.n_cars // 2)[None]).reshape(-1)
        c = self.n_cars
        return self.obs(), rew, goal.repeat_interleave(c), (end & ~goal).repeat_interleave(c), final


def test_collector_concatenates_modes_and_indexes_truncations() -> None:
    # Arrange : 1v1 (3 arènes) + 2v2 (2 arènes), fin d'épisode au 3e step.
    envs = [FakeEnv(3, 2, 3, 0.0), FakeEnv(2, 4, 3, 10.0)]
    col = GpuCollector(envs, torch.nn.Linear(3, 90), steps=4, amp=False, seed=0)
    # Act
    b = col.collect()
    # Assert
    assert b.obs.shape == (4, 14, 3) and col.n_agents == 14
    want_trunc = torch.zeros(4, 14, dtype=torch.bool)
    want_trunc[2, 2:4] = True  # 1v1, arène 1 (impaire) : no-touch au step d'indice 2
    want_trunc[2, 10:14] = True  # 2v2, arène 1
    assert torch.equal(b.trunc, want_trunc)
    assert b.term[2].sum() == 2 * 2 + 4 and not b.term[[0, 1, 3]].any()
    assert b.final_t.tolist() == [2] * 6 and b.final_agent.tolist() == [2, 3, 10, 11, 12, 13]
    assert b.final_obs[:, 1].tolist() == [3.0] * 6  # obs de s' avant reset (step 3)
    assert b.obs[3, :, 1].tolist() == [0.0] * 14  # après reset
    assert col.pop_stats() == {"goals": 3, "no_touch": 2, "time_or_forced": 0, "episodes": 5}
    assert col.pop_stats()["episodes"] == 0
