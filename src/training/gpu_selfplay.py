"""Self-play à voies, entièrement sur le device (ADR-016 D4).

Arènes « passé » : `training.selfplay.make_layout` dans chaque mode (fraction fixe, réparties régulièrement, camp gelé
alterné). Les agents gelés jouent un instantané passé et sont exclus de la perte (`learn_mask`).

K voies résidentes (`n_lanes`) : chacune tient un instantané (copie de la politique). Chaque arène « passé » joue une
voie, tirée sur le device à chaque début d'épisode avec p ∝ exp(q) des instantanés résidents (règle de Five restreinte
aux voies). L'inférence évalue les K réseaux sur toutes les lignes gelées et garde, par ligne, la sortie de sa voie :
aucune synchronisation hôte par step.

Pool (`training.selfplay.QualityPool`, inchangé) : un instantané toutes les `snapshot_every` itérations ; toutes les
`refresh_every` itérations, une voie (à tour de rôle) reçoit un tirage du pool : ses arènes sont tronquées au step
suivant (bootstrap), joué encore par l'ancien instantané, et les nouveaux poids sont chargés juste après ce step. Aucun
adversaire ne change donc en cours d'épisode. Bilans (victoires, nuls, défaites de la politique
courante) cumulés par voie sur le device, lus une fois par itération ; `record_win` est appliqué sur le CPU.
Aucune récompense ajoutée (GCO strict) : seul l'adversaire change.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from training.selfplay import QualityPool, make_layout


@dataclass(frozen=True)
class ModeSpec:
    """Un mode dans la concaténation des envs : `n_envs` arènes de `n_cars` voitures, premier agent global
    `agent_offset`, première arène globale `arena_offset`."""

    n_envs: int
    n_cars: int
    agent_offset: int
    arena_offset: int


def mode_specs(modes: Sequence[tuple[int, int]]) -> list[ModeSpec]:
    """[(n_envs, n_cars), ...] -> offsets cumulés."""
    out, a, g = [], 0, 0
    for n_envs, n_cars in modes:
        out.append(ModeSpec(n_envs, n_cars, a, g))
        a += n_envs * n_cars
        g += n_envs
    return out


class LaneSelfPlay:
    def __init__(
        self,
        modes: Sequence[ModeSpec],
        make_policy: Callable[[], nn.Module],
        device: torch.device,
        *,
        past_fraction: float = 0.2,
        n_lanes: int = 4,
        max_size: int = 100,
        quality_lr: float = 0.01,
        snapshot_every: int = 50,
        refresh_every: int = 10,
        seed: int = 0,
    ) -> None:
        if n_lanes < 1 or snapshot_every < 1 or refresh_every < 1:
            raise ValueError("n_lanes, snapshot_every et refresh_every >= 1")
        self.device = device
        self.n_lanes, self.snapshot_every, self.refresh_every = n_lanes, snapshot_every, refresh_every
        n_agents = sum(m.n_envs * m.n_cars for m in modes)
        self.n_arenas = sum(m.n_envs for m in modes)
        mask = np.ones(n_agents, dtype=np.bool_)
        arenas: list[int] = []
        frozen_team: list[int] = []
        rows: list[int] = []
        row_arena: list[int] = []
        for m in modes:
            lay = make_layout(m.n_envs, m.n_cars, past_fraction)
            p0 = len(arenas)
            arenas += (lay.arenas + m.arena_offset).tolist()
            frozen_team += lay.frozen_team.tolist()
            fa = lay.frozen_agents + m.agent_offset  # (P_m, C/2)
            rows += fa.reshape(-1).tolist()
            row_arena += np.repeat(np.arange(lay.n_past) + p0, fa.shape[1]).tolist()
            mask[fa.reshape(-1)] = False

        def t(x: Any, dtype: torch.dtype) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)

        self.learn_mask = t(mask, torch.bool)  # (N,)
        self.past_arenas = t(arenas, torch.long)  # (P,) indices globaux d'arène
        self.frozen_team = t(frozen_team, torch.long)  # (P,)
        self.frozen_rows = t(rows, torch.long)  # (F,) agents gelés
        self.row_arena = t(row_arena, torch.long)  # (F,) arène « passé » (0..P-1) de chaque ligne gelée
        self.n_past = len(arenas)
        # Le camp gelé perd si le but est dans son filet : gelé bleu -> l'orange marque (last_goal = -1).
        self.win_goal = torch.where(self.frozen_team == 0, -1, 1)

        self.pool = QualityPool(max_size, quality_lr, seed)
        self.weights: dict[int, dict[str, torch.Tensor]] = {}  # uid -> poids CPU
        self.lanes = [make_policy().to(device).eval() for _ in range(n_lanes)]
        for net in self.lanes:
            net.requires_grad_(False)
        self.lane_uid = [-1] * n_lanes
        self.lane_probs = torch.full((n_lanes,), 1.0 / n_lanes, device=device)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed + 1)
        self.lane_of = self._draw()  # une voie tirée par arène dès le premier épisode
        self.next_refresh = 0
        self._counts = torch.zeros(3, n_lanes, dtype=torch.long, device=device)  # victoires, nuls, défaites
        self._flushed = [0, 0, 0]  # bilans déjà crédités pendant l'itération (rafraîchissement)
        self.totals = {"wins": 0, "draws": 0, "losses": 0}
        self._force: torch.Tensor | None = None
        self._pending: tuple[int, int] | None = None  # (voie, uid) chargé après le step tronqué
        self._last_force: torch.Tensor | None = None  # troncature forcée du step en cours (exclue des bilans)

    def _draw(self) -> torch.Tensor:
        return torch.multinomial(self.lane_probs, self.n_past, replacement=True, generator=self.generator)

    # -- instantanés et voies

    def add_snapshot(self, policy: nn.Module, iteration: int) -> int:
        uid, evicted = self.pool.add(iteration)
        self.weights[uid] = {k: v.detach().to("cpu", copy=True) for k, v in policy.state_dict().items()}
        if (
            evicted is not None
            and evicted not in self.lane_uid
            and (self._pending is None or evicted != self._pending[1])
        ):
            del self.weights[evicted]
        if all(u < 0 for u in self.lane_uid):  # premier instantané : toutes les voies
            for j in range(self.n_lanes):
                self._load_lane(j, uid)
        return uid

    def _load_lane(self, j: int, uid: int) -> None:
        old = self.lane_uid[j]
        self.lanes[j].load_state_dict(self.weights[uid])
        self.lane_uid[j] = uid
        if old >= 0 and old not in self.pool.q and old not in self.lane_uid:
            self.weights.pop(old, None)  # évincé du pool et plus résident
        self._update_probs()

    def _update_probs(self) -> None:
        q = np.array([self.pool.q.get(u, -np.inf) if u >= 0 else -np.inf for u in self.lane_uid], dtype=np.float64)
        if np.isneginf(q).all():
            p = np.full(self.n_lanes, 1.0 / self.n_lanes)
        else:
            e = np.exp(q - float(np.max(q[np.isfinite(q)])))
            p = e / e.sum()
            p = np.where(p > 0, p, 0.0)
            if p.sum() == 0:  # toutes les voies évincées : tirage uniforme
                p = np.full(self.n_lanes, 1.0 / self.n_lanes)
        self.lane_probs = torch.as_tensor(p / p.sum(), dtype=torch.float32, device=self.device)

    # -- crochets du collecteur

    def override_logits(self, obs: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Remplace en place les logits des agents gelés par ceux de la voie de leur arène."""
        x = obs.index_select(0, self.frozen_rows)
        outs = torch.stack([net(x).to(logits.dtype) for net in self.lanes])  # (K, F, A)
        lane = self.lane_of.index_select(0, self.row_arena)  # (F,)
        sel = outs.gather(0, lane.view(1, -1, 1).expand(1, -1, outs.shape[-1])).squeeze(0)
        logits.index_copy_(0, self.frozen_rows, sel)
        return logits

    def force_trunc(self) -> torch.Tensor | None:
        """(G,) bool : arènes à tronquer au prochain step (voie rafraîchie), puis remis à None."""
        f, self._force = self._force, None
        self._last_force = f
        return f

    def after_step(self, done: torch.Tensor, last_goal: torch.Tensor) -> None:
        """`done`, `last_goal` (G,) par arène globale. Bilan des arènes « passé » finies, nouveau tirage de voie."""
        d = done.index_select(0, self.past_arenas)
        g = last_goal.index_select(0, self.past_arenas)
        counted = d
        if self._last_force is not None:  # épisode coupé par le rafraîchissement, sans but : ni nul ni défaite
            counted = d & ~(self._last_force.index_select(0, self.past_arenas) & (g == 0))
            self._last_force = None
        win = counted & (g == self.win_goal)
        draw = counted & (g == 0)
        loss = counted & ~win & ~draw
        for i, m in enumerate((win, draw, loss)):
            self._counts[i].index_add_(0, self.lane_of, m.long())
        if self._pending is not None:  # le step tronqué vient d'être joué par l'ancien instantané
            self._apply_pending()
        self.lane_of = torch.where(d, self._draw(), self.lane_of)

    def _flush_lane(self, j: int) -> None:
        """Bilans de la voie j crédités à son instantané résident (une lecture hôte)."""
        w, dr, lo = (int(x) for x in self._counts[:, j].tolist())
        self._counts[:, j] = 0
        for _ in range(w):
            self.pool.record_win(self.lane_uid[j])
        for i, x in enumerate((w, dr, lo)):
            self._flushed[i] += x

    def _apply_pending(self) -> None:
        assert self._pending is not None
        j, uid = self._pending
        self._pending = None
        self._flush_lane(j)  # victoires du step forcé : créditées à l'ancien instantané, qui l'a joué
        self._load_lane(j, uid)

    def restart_episodes(self) -> None:
        """Toutes les arènes viennent de repartir au kickoff (reprise, restauration) : rafraîchissement en attente
        appliqué, troncature forcée annulée, nouveau tirage de voie partout."""
        if self._pending is not None:
            self._apply_pending()
        self._force = self._last_force = None
        self.lane_of = self._draw()

    def end_iteration(self, iteration: int, policy: nn.Module) -> dict[str, float]:
        """Une lecture hôte : bilans -> `record_win` ; instantané et rafraîchissement d'une voie selon le calendrier.
        `iteration` = numéro de l'itération qui vient de finir (0, 1, ...)."""
        for j in range(self.n_lanes):
            self._flush_lane(j)
        wins, draws, losses = self._flushed
        self._flushed = [0, 0, 0]
        self.totals["wins"] += wins
        self.totals["draws"] += draws
        self.totals["losses"] += losses
        n_eps = wins + draws + losses
        if (iteration + 1) % self.snapshot_every == 0:
            self.add_snapshot(policy, iteration + 1)
        if (iteration + 1) % self.refresh_every == 0 and len(self.pool) > 0:
            j = self.next_refresh
            self.next_refresh = (j + 1) % self.n_lanes
            uid = int(self.pool.sample(1)[0])
            if uid != self.lane_uid[j]:
                self._pending = (j, uid)
                force = torch.zeros(self.n_arenas, dtype=torch.bool, device=self.device)
                force.index_fill_(0, self.past_arenas[self.lane_of == j], True)
                self._force = force
        self._update_probs()
        n = max(1, n_eps)
        return {
            "sp_win_rate": wins / n,
            "sp_draw_rate": draws / n,
            "sp_episodes": float(n_eps),
            "sp_pool": float(len(self.pool)),
        }

    # -- reprise

    def state_dict(self) -> dict[str, Any]:
        return {
            "pool": self.pool.state_dict(),
            "weights": copy.deepcopy(self.weights),
            "lane_uid": list(self.lane_uid),
            "lane_of": self.lane_of.cpu(),
            "generator": self.generator.get_state(),
            "next_refresh": self.next_refresh,
            "counts": self._counts.cpu(),
            "flushed": list(self._flushed),
            "totals": dict(self.totals),
            "force": None if self._force is None else self._force.cpu(),
            "pending": self._pending,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.pool.load_state_dict(state["pool"])
        self.weights = {int(k): v for k, v in state["weights"].items()}
        for j, uid in enumerate(state["lane_uid"]):
            if uid >= 0:
                self.lanes[j].load_state_dict(self.weights[uid])
            self.lane_uid[j] = int(uid)
        self.lane_of = state["lane_of"].to(self.device)
        self.generator.set_state(state["generator"])
        self.next_refresh = int(state["next_refresh"])
        self._counts = state["counts"].to(self.device)
        self._flushed = [int(x) for x in state["flushed"]]
        self.totals = dict(state["totals"])
        self._force = None if state["force"] is None else state["force"].to(self.device)
        self._pending = None if state["pending"] is None else (int(state["pending"][0]), int(state["pending"][1]))
        self._update_probs()
