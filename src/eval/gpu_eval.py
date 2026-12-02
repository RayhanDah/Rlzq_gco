"""Éval des politiques v2 (obs à jetons, attention, ADR-016) : ADR-017 D5.

- `load_v2_policy` : π d'un instantané d'éval (`eval_snapshots/pi_it*.pt`, écrit par `training.gpu_run`) ou d'un
  checkpoint de `gpu_run` ; largeurs lues dans la config enregistrée.
- `v1_to_v2_1v1` : obs v2 d'un agent en 1v1 reconstruite à partir de son obs v1 (109). Les colonnes « soi » et le bloc
  voiture sont identiques par construction (ADR-016 D1) ; la position et la vitesse relatives se recalculent depuis les
  blocs v1 (position, vitesse, avant et haut, tous miroités ; le repère relatif est invariant par le miroir). Sert au
  tête-à-tête v1 ↔ v2 de `scripts/eval.py` (critère de succès d'ADR-017).
- `play_vs_random` : la politique v2 contre l'aléatoire dans un mode (1v1, 2v2, 3v3), épisodes GCO-S sur `GpuEnv`
  (kickoff, but terminal, no-touch 20 s, 120 s) ; victoires, nuls, défaites et taux de touche.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from actions import N_ACTIONS
from eval.match import PolicyInfo
from eval.rating import wilson_interval
from models.attention import AttentionPolicy
from models.policy import sample_actions
from obs import schema as S
from obs.tokens import MAX_OTHERS, TOKEN_DIM, TOKEN_OBS_DIM

OBS_V1_1V1 = S.obs_dim(2)  # 109


def load_v2_policy(path: str | Path) -> tuple[AttentionPolicy, PolicyInfo]:
    """π (mode eval) et identité. Accepte un instantané d'éval ou un checkpoint de `gpu_run`."""
    from training.checkpoint import CheckpointManager

    p = Path(path)
    raw = p.read_bytes()
    if p.name.startswith("pi_it"):
        blob = torch.load(p, map_location="cpu", weights_only=True)
        weights, cfg, it = blob["policy"], blob["train_config"], int(blob["iteration"])
    else:
        state = CheckpointManager.load(p)
        weights, cfg, it = state["learner"]["policy"], state["train_config"], int(state["iteration"])
    pi = AttentionPolicy(width=int(cfg["width"]), heads=int(cfg["heads"]), tok_width=int(cfg["tok_width"]))
    pi.load_state_dict(weights)
    pi.eval()
    info = PolicyInfo(kind="checkpoint_v2", path=str(p), sha256=hashlib.sha256(raw).hexdigest(), iteration=it)
    return pi, info


def v1_to_v2_1v1(obs: torch.Tensor) -> torch.Tensor:
    """`(B, 109)` obs v1 1v1 -> `(B, 265)` obs v2, même agent, même état."""
    if obs.ndim != 2 or obs.shape[1] != OBS_V1_1V1:
        raise ValueError(f"obs v1 1v1 (B, {OBS_V1_1V1}) attendue, reçu {tuple(obs.shape)}")
    b = obs.shape[0]
    me, other = obs[:, S.SELF], obs[:, S.OTHERS_START : S.OTHERS_START + S.CAR_DIM]
    scale = torch.as_tensor(S.POS_SCALE, dtype=obs.dtype, device=obs.device)
    d_pos = (other[:, S.CAR_POS] - me[:, S.CAR_POS]) * scale
    d_vel = (other[:, S.CAR_VEL] - me[:, S.CAR_VEL]) * float(S.VEL_SCALE)
    fwd, up = me[:, S.CAR_FWD], me[:, S.CAR_UP]
    right = torch.linalg.cross(up, fwd)  # repère (avant, droite, haut) de `obs.tokens`
    rt = torch.stack([fwd, right, up], 1)  # (B, 3, 3)
    rel_pos = (rt @ d_pos.unsqueeze(-1)).squeeze(-1) / float(S.LOCAL_POS_SCALE)
    rel_vel = (rt @ d_vel.unsqueeze(-1)).squeeze(-1) / float(S.VEL_SCALE)
    flags = torch.tensor([0.0, 1.0], dtype=obs.dtype, device=obs.device).expand(b, 2)  # adversaire, présent
    tok = torch.cat([other, rel_pos, rel_vel, flags], 1)
    pad = torch.zeros((b, (MAX_OTHERS - 1) * TOKEN_DIM), dtype=obs.dtype, device=obs.device)
    out = torch.cat([obs[:, : S.OTHERS_START], tok, pad], 1)
    assert out.shape[1] == TOKEN_OBS_DIM
    return out


class V2From1v1Policy:
    """Politique v2 jouable par `eval.match` (obs v1 1v1 en entrée, protocole `Policy`)."""

    def __init__(self, pi: AttentionPolicy, mode: Literal["sample", "argmax"], seed: int) -> None:
        if mode not in ("sample", "argmax"):
            raise ValueError(f"mode '{mode}' : 'sample' ou 'argmax' attendu")
        self.pi, self.mode = pi.eval(), mode
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            logits = self.pi(v1_to_v2_1v1(torch.from_numpy(obs)))
            act = sample_actions(logits, self.generator)[0] if self.mode == "sample" else logits.argmax(-1)
        return act.numpy().astype(np.int64, copy=False)


@dataclass(frozen=True)
class VsRandomResult:
    team_size: int
    episodes: int
    wins: int
    draws: int
    losses: int
    touched: int  # épisodes où l'équipe évaluée a touché la balle au moins une fois
    steps: int

    def summary(self) -> dict[str, Any]:
        n = self.episodes
        lo, hi = wilson_interval(self.wins, n)
        tlo, thi = wilson_interval(self.touched, n)
        return {
            "mode": f"{self.team_size}v{self.team_size}",
            "episodes": n,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "win_rate": self.wins / n,
            "win_rate_ci95": [lo, hi],
            "touch_rate": self.touched / n,
            "touch_rate_ci95": [tlo, thi],
            "steps": self.steps,
        }


def play_vs_random(
    pi: AttentionPolicy,
    make_env: Any,
    team_size: int,
    n_envs: int,
    episodes_per_env: int,
    *,
    seed: int = 0,
    mode: Literal["sample", "argmax"] = "sample",
    max_steps: int = 1_000_000,
) -> VsRandomResult:
    """π contre l'aléatoire uniforme, `episodes_per_env` épisodes complets par arène (les suivants sont ignorés : aucun
    biais vers les épisodes courts). π joue en bleu dans les arènes paires, en orange dans les impaires.
    `make_env(n_envs, team_size, **kw)` -> `GpuEnv` (obs v2, épisodes GCO-S)."""
    env = make_env(n_envs, team_size, episode_s=120.0, no_touch_s=20.0, obs_version=2, seed=seed)
    dev, e, c = env.device, env.n_envs, env.n_cars
    team = torch.as_tensor(env.car_team, device=dev)  # (C,) 0 bleu, 1 orange
    pi_side = (torch.arange(e, device=dev) % 2).long()  # équipe de π par arène
    is_pi = team[None, :] == pi_side[:, None]  # (E, C)
    flat_pi = is_pi.reshape(-1)
    g = torch.Generator(device=dev).manual_seed(seed + 1)
    pi = pi.to(dev).eval()
    obs = env.obs()
    done_eps = torch.zeros(e, dtype=torch.long, device=dev)
    touched = torch.zeros(e, dtype=torch.bool, device=dev)
    w = d = lo = t = 0
    steps = 0
    while bool((done_eps < episodes_per_env).any()):
        if steps >= max_steps:
            raise RuntimeError(f"{max_steps} steps sans finir les épisodes demandés")
        with torch.inference_mode():
            logits = pi(obs)
            act = sample_actions(logits, g)[0] if mode == "sample" else logits.argmax(-1)
        rnd = torch.randint(0, N_ACTIONS, (e * c,), generator=g, device=dev)
        actions = torch.where(flat_pi, act, rnd)
        obs, _, term, trunc, _ = env.step(actions)
        steps += 1
        touched |= (env.last_touch & is_pi).any(1)
        ended = (term | trunc).reshape(e, c)[:, 0]
        counted = ended & (done_eps < episodes_per_env)
        if bool(counted.any()):
            pi_sign = torch.where(pi_side == 0, 1, -1)
            res = env.last_goal * pi_sign  # +1 π a marqué, -1 π a encaissé, 0 troncature
            w += int((counted & (res > 0)).sum())
            lo += int((counted & (res < 0)).sum())
            d += int((counted & (res == 0)).sum())
            t += int((counted & touched).sum())
        done_eps += ended.long()
        touched &= ~ended
    return VsRandomResult(team_size, e * episodes_per_env, w, d, lo, t, steps)
