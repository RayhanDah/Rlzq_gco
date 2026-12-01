"""PPO « tout GPU » (ADR-016 D5) : collecteur multi-modes sur le device de la sim, learner fp16 sur son propre device.

Même algorithme que `training.ppo.Learner` en GCO-S (sans SIL ni tâche auxiliaire) : `PPOConfig`, GAE avec bootstrap
des troncatures sur `final_obs` (`training.gae`), avantages recalculés à chaque epoch et normalisés par minibatch,
clip 0,2, gradient clippé (norme globale π + V), LR et entropie linéaires, permutations d'un générateur CPU propre.
En plus : autocast fp16 + GradScaler (`amp=True`, indispensable sur T4, P2) ; lot en tenseurs device ; une seule
lecture hôte par itération côté learner (statistiques) et côté collecteur (indices des troncatures, bilans).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from models.policy import log_prob_entropy
from training.gae import bootstrap_values, gae
from training.ppo import PPOConfig, make_optimizer


@dataclass(frozen=True)
class GpuBatch:
    """T steps × N agents, tenseurs sur un même device. `final_*` : transitions tronquées non terminales (K)."""

    obs: torch.Tensor  # (T, N, D) f32
    act: torch.Tensor  # (T, N) i64
    logp: torch.Tensor  # (T, N) f32
    rew: torch.Tensor  # (T, N) f32
    term: torch.Tensor  # (T, N) bool
    trunc: torch.Tensor  # (T, N) bool
    final_obs: torch.Tensor  # (K, D)
    final_t: torch.Tensor  # (K,) i64
    final_agent: torch.Tensor  # (K,) i64
    last_obs: torch.Tensor  # (N, D)
    learn_mask: torch.Tensor  # (N,) bool
    policy_version: int

    def to(self, device: torch.device) -> GpuBatch:
        kw: dict[str, Any] = {
            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in vars(self).items()
        }
        return GpuBatch(**kw)


def _autocast(device: torch.device, amp: bool) -> AbstractContextManager[Any]:
    if amp and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


class GpuLearner:
    """Mise à jour PPO-clip sur un `GpuBatch`. `amp` n'agit que sur CUDA (sur CPU : fp32, pour la parité)."""

    def __init__(
        self,
        policy: nn.Module,
        value: nn.Module,
        cfg: PPOConfig,
        device: torch.device,
        *,
        amp: bool = True,
        seed: int = 0,
        optimizer: Any = None,
        compile: bool = False,
    ) -> None:
        self.cfg, self.device = cfg, device
        self.amp = amp and device.type == "cuda"
        self.policy, self.value = policy.to(device), value.to(device)
        self.params = [*self.policy.parameters(), *self.value.parameters()]
        self.optimizer = optimizer if optimizer is not None else make_optimizer(self.params, cfg, device)
        # `compile` : passes du learner compilées (`torch.compile`) ; les modules d'origine portent les poids
        # (state_dict, copie vers la collecte), les versions compilées les partagent.
        self._pi: Any = torch.compile(self.policy) if compile else self.policy
        self._v: Any = torch.compile(self.value) if compile else self.value
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)
        self.version = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "generator": self.generator.get_state(),
            "policy": self.policy.state_dict(),
            "value": self.value.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.policy.load_state_dict(state["policy"])
        self.value.load_state_dict(state["value"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.generator.set_state(state["generator"].cpu())
        self.version = int(state["version"])

    def _values(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[0] == 0:
            return torch.zeros(0, device=self.device)
        with _autocast(self.device, self.amp):
            return torch.cat([self._v(c).float() for c in torch.split(obs, self.cfg.minibatch_size)])

    def update(self, batch: GpuBatch) -> dict[str, float]:
        cfg, dev = self.cfg, self.device
        staleness = self.version - batch.policy_version
        if not 0 <= staleness <= cfg.max_staleness:
            raise ValueError(
                f"lot de version {batch.policy_version}, π en version {self.version} : staleness hors borne"
            )
        b = batch if batch.obs.device == dev else batch.to(dev)
        lr, ent_coef = cfg.lr_at(self.version), cfg.ent_coef_at(self.version)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        t_len, n, d = b.obs.shape
        obs = b.obs.reshape(t_len * n, d)
        cols = None if bool(b.learn_mask.all()) else b.learn_mask.nonzero().squeeze(1)

        def select(x: torch.Tensor) -> torch.Tensor:
            if cols is not None:
                x = x.index_select(1, cols)
            return x.reshape(-1, *x.shape[2:])

        obs_l, act_l, old_logp_l = select(b.obs), select(b.act), select(b.logp)
        n_samples = int(obs_l.shape[0])
        if n_samples < 2:
            raise ValueError("au moins 2 échantillons appris sont nécessaires (normalisation des avantages)")
        n_mb = max(1, math.ceil(n_samples / cfg.minibatch_size))

        def advantages() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            with torch.no_grad():
                v = self._values(obs).view(t_len, n)
                last_v = self._values(b.last_obs)
                v_next = bootstrap_values(v, last_v, self._values(b.final_obs), b.final_t, b.final_agent, b.term)
                adv, ret = gae(b.rew, v, v_next, b.term, b.trunc, cfg.gamma, cfg.gae_lambda)
            return select(adv), select(ret), select(v)

        acc = torch.zeros(6, device=dev)
        first: torch.Tensor | None = None
        for epoch in range(cfg.epochs):
            if epoch == 0 or cfg.recompute_advantages:
                adv, ret, v_old = advantages()
                if epoch == 0:
                    first = torch.stack(
                        [1.0 - (ret - v_old).var() / ret.var().clamp_min(1e-12), adv.mean(), adv.std(), v_old.mean()]
                    )
            perm = torch.randperm(n_samples, generator=self.generator).to(dev)
            for idx in perm.tensor_split(n_mb):
                mb_adv = adv.index_select(0, idx)
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + cfg.adv_norm_eps)
                mb_obs = obs_l.index_select(0, idx)
                with _autocast(dev, self.amp):
                    logits = self._pi(mb_obs)
                    v_pred = self._v(mb_obs)
                logp, entropy = log_prob_entropy(logits.float(), act_l.index_select(0, idx))
                logratio = logp - old_logp_l.index_select(0, idx)
                ratio = logratio.exp()
                pg_loss = -torch.min(ratio * mb_adv, ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * mb_adv).mean()
                v_loss = 0.5 * (v_pred.float() - ret.index_select(0, idx)).pow(2).mean()
                ent = entropy.mean()
                loss = pg_loss + cfg.vf_coef * v_loss - ent_coef * ent
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                with torch.no_grad():
                    kl = ((ratio - 1.0) - logratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > cfg.clip).float().mean()
                    acc += torch.stack([pg_loss.detach(), v_loss.detach(), ent.detach(), kl, clip_frac, grad_norm])
        assert first is not None
        vals = torch.cat([acc / (cfg.epochs * n_mb), first]).tolist()  # une lecture hôte
        self.version += 1
        keys = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "grad_norm")
        out = dict(zip(keys, vals[:6], strict=True))
        out.update(explained_variance=vals[6], adv_mean=vals[7], adv_std=vals[8], value_mean=vals[9])
        out.update(lr=lr, ent_coef=ent_coef, n_samples=float(n_samples), staleness=float(staleness))
        out.update(loss_scale=float(self.scaler.get_scale()) if self.amp else 1.0)
        return out


class GpuCollector:
    """T steps sur une liste d'envs (`env.gpu_env.GpuEnv`, même device, même dimension d'obs), agents concaténés.

    `selfplay` (optionnel, `training.gpu_selfplay.LaneSelfPlay`) : logits des agents gelés remplacés, bilans par
    arène, troncatures forcées. La politique de collecte est une copie (`sync_weights`) sur le device des envs."""

    def __init__(
        self,
        envs: Sequence[Any],
        policy: nn.Module,
        steps: int,
        *,
        selfplay: Any = None,
        amp: bool = True,
        seed: int = 0,
    ) -> None:
        if not envs:
            raise ValueError("au moins un env")
        self.envs = list(envs)
        self.device = self.envs[0].device
        dims = {e.obs_dim for e in self.envs}
        if len(dims) != 1 or any(e.device != self.device for e in self.envs):
            raise ValueError("envs : même dimension d'obs et même device attendus")
        self.obs_dim = dims.pop()
        self.n_agents = sum(e.n_agents for e in self.envs)
        self.steps, self.selfplay = steps, selfplay
        self.amp = amp and self.device.type == "cuda"
        self.policy = policy.to(self.device).eval()
        self.policy.requires_grad_(False)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed)
        self.policy_version = 0
        self._splits = [e.n_agents for e in self.envs]
        dev, t, n, d = self.device, steps, self.n_agents, self.obs_dim
        self._buf = {
            "obs": torch.empty((t, n, d), device=dev),
            "final": torch.empty((t, n, d), device=dev),
            "act": torch.empty((t, n), dtype=torch.long, device=dev),
            "logp": torch.empty((t, n), device=dev),
            "rew": torch.empty((t, n), device=dev),
            "term": torch.empty((t, n), dtype=torch.bool, device=dev),
            "trunc": torch.empty((t, n), dtype=torch.bool, device=dev),
        }
        self._stats = torch.zeros(4, dtype=torch.long, device=dev)  # buts, no-touch, autres troncatures, épisodes
        self.obs = torch.cat([e.obs() for e in self.envs])
        all_learn = torch.ones(n, dtype=torch.bool, device=dev)
        self.learn_mask = selfplay.learn_mask if selfplay is not None else all_learn

    def restart(self) -> None:
        """Toutes les arènes au kickoff ; obs relue ; self-play prévenu (nouveaux épisodes partout)."""
        for env in self.envs:
            env.reset_all()
        self.obs = torch.cat([e.obs() for e in self.envs])
        if self.selfplay is not None:
            self.selfplay.restart_episodes()

    def sync_weights(self, policy: nn.Module, version: int) -> None:
        with torch.no_grad():
            for dst, src in zip(self.policy.parameters(), policy.parameters(), strict=True):
                dst.copy_(src, non_blocking=True)
        self.policy_version = version

    def _step(self, act: torch.Tensor, force: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
        outs, done, goal, no_touch = [], [], [], []
        f_off = 0
        for env, a in zip(self.envs, torch.split(act, self._splits), strict=True):
            f = None if force is None else force[f_off : f_off + env.n_envs]
            f_off += env.n_envs
            o, r, te, tr, fo = env.step(a, f)
            outs.append((o, r, te, tr, fo))
            c = env.n_cars
            done.append((te | tr).view(env.n_envs, c)[:, 0])
            goal.append(env.last_goal)
            no_touch.append(env.last_no_touch)
        cat = [torch.cat(x) for x in zip(*outs, strict=True)]
        return (*cat, torch.cat(done), torch.cat(goal), torch.cat(no_touch))

    @torch.no_grad()  # pas inference_mode : le lot sert ensuite d'entrée à des passes avec autograd
    def collect(self) -> GpuBatch:
        buf = self._buf
        for t in range(self.steps):
            obs = self.obs
            with _autocast(self.device, self.amp):
                logits = self.policy(obs).float()
                if self.selfplay is not None:
                    logits = self.selfplay.override_logits(obs, logits)
            probs = torch.softmax(logits, -1)
            act = torch.multinomial(probs, 1, generator=self.generator).squeeze(-1)
            logp, _ = log_prob_entropy(logits, act)
            force = self.selfplay.force_trunc() if self.selfplay is not None else None
            nxt, rew, term, trunc, final, done, goal, no_touch = self._step(act, force)
            buf["obs"][t] = obs
            buf["final"][t] = final
            buf["act"][t], buf["logp"][t], buf["rew"][t] = act, logp, rew
            buf["term"][t], buf["trunc"][t] = term, trunc
            if self.selfplay is not None:
                self.selfplay.after_step(done, goal)
            self._stats += torch.stack(
                [(goal != 0).sum(), no_touch.sum(), (done & (goal == 0) & ~no_touch).sum(), done.sum()]
            )
            self.obs = nxt
        trunc_only = buf["trunc"] & ~buf["term"]
        idx = trunc_only.nonzero()  # (K, 2) : une synchronisation par itération
        final_t, final_agent = idx[:, 0].contiguous(), idx[:, 1].contiguous()
        return GpuBatch(
            obs=buf["obs"].clone(),
            act=buf["act"].clone(),
            logp=buf["logp"].clone(),
            rew=buf["rew"].clone(),
            term=buf["term"].clone(),
            trunc=buf["trunc"].clone(),
            final_obs=buf["final"][final_t, final_agent],
            final_t=final_t,
            final_agent=final_agent,
            last_obs=self.obs.clone(),
            learn_mask=self.learn_mask,
            policy_version=self.policy_version,
        )

    def pop_stats(self) -> dict[str, float]:
        """Fins d'épisode depuis le dernier appel (une lecture hôte)."""
        g, nt, other, eps = self._stats.tolist()
        self._stats.zero_()
        return {"goals": g, "no_touch": nt, "time_or_forced": other, "episodes": eps}
