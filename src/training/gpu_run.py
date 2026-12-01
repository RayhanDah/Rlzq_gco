"""Boucle d'entraînement PPO « tout GPU » multi-modes (ADR-016) : collecte, self-play à voies, learner fp16, overlap,
checkpoints atomiques, gardes NaN/Inf et KL, journal JSONL.

Ordre d'une itération i (overlap) : collecte du lot i (politique de version v) ; attente de la mise à jour du lot i-1 ;
copie des poids (v+1) vers la collecte ; mise à jour du lot i lancée dans un thread (staleness 1). Sans overlap : la
mise à jour suit la collecte (staleness 0). Une seule lecture hôte groupée par itération côté collecte.

Reprise (ADR-016 D6) : π, V, Adam, GradScaler, générateurs, pool et voies du self-play, compteurs. L'état physique des
arènes n'est pas sauvegardé : à la reprise, toutes les arènes repartent au kickoff (épisodes en cours perdus).
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from models.attention import AttentionPolicy, AttentionValue
from training.checkpoint import CheckpointManager, git_commit, hash_config
from training.gpu_ppo import GpuCollector, GpuLearner
from training.gpu_selfplay import LaneSelfPlay, mode_specs
from training.logging import append_jsonl
from training.ppo import PPOConfig

REWARD_ID = "gco-s-strict-v1"  # spec §2.1 : ±1 par équipe au but, aucun autre terme


@dataclass
class GpuTrainConfig:
    name: str
    total_iterations: int
    arenas: dict[str, int] = field(default_factory=lambda: {"1": 1024, "2": 512, "3": 342})  # mode -> arènes
    steps: int = 32
    tick_skip: int = 8
    episode_s: float = 120.0  # spec §2.2
    no_touch_s: float = 20.0  # spec §2.2
    width: int = 256  # ADR-016 D2
    heads: int = 4
    tok_width: int = 128  # encodeur de jetons (π et V), ADR-016 D8 : mesuré sur T4 (t4_p3_loop.md, sonde P3l)
    value_width: int = 128  # largeur de V, ADR-016 D8 : learner 1,85 s -> 1,24 s par mise à jour (mélange P3)
    compile: bool = False  # torch.compile des passes du learner
    amp: bool = True
    learner_device: str = "same"  # "same" ou "cuda:1"
    overlap: bool = False
    seed: int = 0
    # PPO (docs/01_papers.md §2, `PPOConfig`)
    gamma: float = 0.995
    gae_lambda: float = 0.95
    lr_start: float = 2e-4
    lr_end: float = 5e-5
    ent_coef_start: float = 0.01
    ent_coef_end: float = 0.002
    epochs: int = 2
    minibatch_size: int = 65_536  # P2 (bench_gpu_e2e)
    # Self-play (ADR-005 D5, ADR-016 D4)
    past_fraction: float = 0.2
    n_lanes: int = 4
    pool_max_size: int = 100
    quality_lr: float = 0.01
    snapshot_every: int = 50
    refresh_every: int = 10
    # Gardes (.claude/rules/training.md)
    kl_threshold: float = 0.05
    kl_patience: int = 5
    max_restores: int = 3
    checkpoint_every_s: float = 1200.0  # ≤ 20 min (Kaggle)
    max_hours: float = 0.0  # 0 : pas de limite horaire

    def ppo(self) -> PPOConfig:
        return PPOConfig(
            total_iterations=self.total_iterations,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            lr_start=self.lr_start,
            lr_end=self.lr_end,
            ent_coef_start=self.ent_coef_start,
            ent_coef_end=self.ent_coef_end,
            epochs=self.epochs,
            minibatch_size=self.minibatch_size,
        )


RUNTIME_ONLY = ("max_hours", "checkpoint_every_s")
"""Champs qui changent d'une session à l'autre sans changer l'expérience : exclus du hash de reprise."""


def config_hash(cfg: GpuTrainConfig) -> str:
    data = {k: v for k, v in dataclasses.asdict(cfg).items() if k not in RUNTIME_ONLY}
    return hash_config(data)


class TrainingAborted(RuntimeError):
    """Garde déclenchée sans restauration possible."""


def _seed_all(seed: int) -> None:
    random.seed(seed)  # numpy : aucun tirage global dans ce chemin (générateurs torch explicites)
    torch.manual_seed(seed)


def build(cfg: GpuTrainConfig, make_env: Callable[..., Any]) -> tuple[GpuCollector, GpuLearner, LaneSelfPlay]:
    """Envs (un par mode actif), collecteur, learner et self-play. `make_env(n_envs, team_size, **kw)` -> `GpuEnv`."""
    _seed_all(cfg.seed)
    envs = []
    for k, (mode, n) in enumerate(sorted(cfg.arenas.items())):
        if n > 0:
            envs.append(
                make_env(
                    n,
                    int(mode),
                    tick_skip=cfg.tick_skip,
                    episode_s=cfg.episode_s,
                    no_touch_s=cfg.no_touch_s,
                    obs_version=2,
                    seed=cfg.seed * 7919 + k,
                )
            )
    dev = envs[0].device
    l_dev = dev if cfg.learner_device == "same" else torch.device(cfg.learner_device)

    def make_policy() -> AttentionPolicy:
        return AttentionPolicy(width=cfg.width, heads=cfg.heads, tok_width=cfg.tok_width)

    policy, actor = make_policy(), make_policy()
    value = AttentionValue(width=cfg.value_width, heads=cfg.heads, tok_width=min(cfg.tok_width, cfg.value_width))
    actor.load_state_dict(policy.state_dict())
    sp = LaneSelfPlay(
        mode_specs([(e.n_envs, e.n_cars) for e in envs]),
        make_policy,
        dev,
        past_fraction=cfg.past_fraction,
        n_lanes=cfg.n_lanes,
        max_size=cfg.pool_max_size,
        quality_lr=cfg.quality_lr,
        snapshot_every=cfg.snapshot_every,
        refresh_every=cfg.refresh_every,
        seed=cfg.seed,
    )
    sp.add_snapshot(policy, 0)
    col = GpuCollector(envs, actor, cfg.steps, selfplay=sp, amp=cfg.amp, seed=cfg.seed + 1)
    learner = GpuLearner(policy, value, cfg.ppo(), l_dev, amp=cfg.amp, seed=cfg.seed + 2, compile=cfg.compile)
    return col, learner, sp


def _state(cfg: GpuTrainConfig, it: int, steps: int, col: GpuCollector, learner: GpuLearner, sp: LaneSelfPlay) -> Any:
    py_state = random.getstate()
    return {
        "iteration": it,
        "agent_steps": steps,
        "train_config": dataclasses.asdict(cfg),
        "train_config_hash": config_hash(cfg),
        "identity": {"reward_config_hash": REWARD_ID, "commit": git_commit(Path(__file__).resolve().parents[2])},
        "learner": learner.state_dict(),
        "selfplay": sp.state_dict(),
        "collector": {
            "generator": col.generator.get_state(),
            "policy_version": col.policy_version,
            "kickoff_resets": [e._resets for e in col.envs],  # suite des graines de kickoff, par mode
        },
        "rng": {"torch": torch.get_rng_state(), "python_v": py_state[0], "python": list(py_state[1])},
    }


def _restore(state: Any, col: GpuCollector, learner: GpuLearner, sp: LaneSelfPlay) -> tuple[int, int]:
    """État d'apprentissage restauré ; toutes les arènes repartent au kickoff (ADR-016 D6), avec la suite des graines
    de kickoff et les générateurs du checkpoint."""
    learner.load_state_dict(state["learner"])
    sp.load_state_dict(state["selfplay"])
    col.generator.set_state(state["collector"]["generator"].cpu())  # set_state n'accepte qu'un ByteTensor CPU
    for env, resets in zip(col.envs, state["collector"]["kickoff_resets"], strict=True):
        env._resets.copy_(resets.to(env.device))
    torch.set_rng_state(state["rng"]["torch"].cpu())
    random.setstate((int(state["rng"]["python_v"]), tuple(int(x) for x in state["rng"]["python"]), None))
    col.sync_weights(learner.policy, learner.version)
    col.restart()
    return int(state["iteration"]), int(state["agent_steps"])


def _healthy(stats: dict[str, float], learner: GpuLearner) -> bool:
    """Checkpoint « sain » : statistiques finies (hors grad_norm, inf quand le GradScaler saute un pas) et poids
    finis."""
    if any(not math.isfinite(v) for k, v in stats.items() if k != "grad_norm"):
        return False
    return all(bool(torch.isfinite(p).all()) for p in learner.params)


def train(
    cfg: GpuTrainConfig,
    make_env: Callable[..., Any],
    run_dir: Path,
    ckpt_dir: Path,
    *,
    resume: bool = True,
    log: Callable[[str], None] = print,
    stop: Callable[[int], bool] | None = None,
) -> dict[str, Any]:
    """Entraîne jusqu'à `total_iterations`, ou jusqu'à un arrêt demandé : `max_hours` dépassé, fichier
    `run_dir/STOP`, ou `stop(itération)` vrai. Un arrêt demandé écrit un checkpoint avant de rendre la main. Rend le
    dernier enregistrement du journal."""
    run_dir.mkdir(parents=True, exist_ok=True)
    col, learner, sp = build(cfg, make_env)
    mgr = CheckpointManager(ckpt_dir, keep=3)
    it, steps = 0, 0
    if resume and (found := mgr.load_latest(healthy_only=True)) is not None:
        path, state = found
        if state["train_config_hash"] != config_hash(cfg):
            raise ValueError(f"{path.name} : configuration différente (hash) ; reprise refusée")
        it, steps = _restore(state, col, learner, sp)
        log(f"reprise de {path.name} : itération {it}, {steps} pas agents")
    elif not mgr.checkpoints():  # point de restauration sain avant tout apprentissage (gardes des premières minutes)
        mgr.save(_state(cfg, 0, 0, col, learner, sp))
    (run_dir / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1), encoding="utf-8")
    log_path = run_dir / "train.jsonl"
    n_learn = int(col.learn_mask.sum())
    t_start = time.monotonic()
    last_ckpt = t_start
    kl_streak, restores = 0, 0
    pending: dict[str, Any] = {}
    thread: threading.Thread | None = None
    rec: dict[str, Any] = {}

    def learn(batch: Any) -> None:
        try:
            pending["stats"] = learner.update(batch)
            if learner.device.type == "cuda":
                torch.cuda.synchronize(learner.device)
        except BaseException as exc:  # relevée au join
            pending["error"] = exc

    def join() -> dict[str, float]:
        nonlocal thread
        if thread is not None:
            thread.join()
            thread = None
        if "error" in pending:
            raise RuntimeError("échec du learner") from pending.pop("error")
        out: dict[str, float] = pending.pop("stats", {})
        return out

    while it < cfg.total_iterations:
        why = None
        if cfg.max_hours and time.monotonic() - t_start > cfg.max_hours * 3600:
            why = "limite horaire atteinte"
        elif (run_dir / "STOP").exists():
            why = "fichier STOP"
        elif stop is not None and stop(it):
            why = "arrêt demandé"
        if why is not None:
            if thread is not None:
                pending["stats"] = join()
                col.sync_weights(learner.policy, learner.version)
            mgr.save(_state(cfg, it, steps, col, learner, sp))
            log(f"{why} : checkpoint itération {it}")
            break
        t0 = time.perf_counter()
        batch = col.collect()
        ep = col.pop_stats()
        sp_stats = sp.end_iteration(it, col.policy)
        t_col = time.perf_counter() - t0
        if cfg.overlap:
            stats = join()
            col.sync_weights(learner.policy, learner.version)
            thread = threading.Thread(target=learn, args=(batch,), daemon=True)
            thread.start()
        else:
            learn(batch)
            stats = join()
            col.sync_weights(learner.policy, learner.version)
        steps += n_learn * cfg.steps
        wall = time.perf_counter() - t0
        rec = {"iteration": it, "agent_steps": steps, "collect_s": t_col, "wall_s": wall}
        rec["learned_sps"] = n_learn * cfg.steps / wall
        rec.update(ep)
        rec.update(sp_stats)
        rec.update(stats)
        it += 1

        bad = [k for k, v in stats.items() if not math.isfinite(v) and k != "grad_norm"]  # grad_norm inf : pas sauté
        kl_streak = kl_streak + 1 if stats.get("approx_kl", 0.0) > cfg.kl_threshold else 0
        if bad or kl_streak >= cfg.kl_patience:
            reason = f"non fini : {bad}" if bad else f"KL > {cfg.kl_threshold} pendant {kl_streak} itérations"
            rec["guard"] = reason
            append_jsonl(log_path, rec)
            if thread is not None:
                join()
            found = mgr.load_latest(healthy_only=True)
            restores += 1
            if found is None or restores > cfg.max_restores:
                raise TrainingAborted(f"garde : {reason} ; aucune restauration possible ({restores})")
            it, steps = _restore(found[1], col, learner, sp)
            kl_streak = 0
            log(f"garde : {reason} ; restauration de {found[0].name}")
            continue
        append_jsonl(log_path, rec, fsync=False)
        if time.monotonic() - last_ckpt >= cfg.checkpoint_every_s or it == cfg.total_iterations:
            stats_late: dict[str, float] = {}
            pending_stats: dict[str, float] | None = None
            if thread is not None:
                stats_late = join()  # le checkpoint doit contenir π après la dernière mise à jour lancée
                col.sync_weights(learner.policy, learner.version)
                pending_stats = stats_late
            # Sain si la dernière mise à jour (vue ici en overlap, par la garde sinon) et les poids sont finis.
            mgr.save(_state(cfg, it, steps, col, learner, sp), healthy=_healthy(stats_late, learner))
            last_ckpt = time.monotonic()
            if pending_stats is not None:
                pending["stats"] = pending_stats
            log(f"checkpoint itération {it}")
    if thread is not None:
        join()
    return rec
