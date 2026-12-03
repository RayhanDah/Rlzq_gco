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
from training.guards import Action, GuardConfig, GuardObservation, GuardState, evaluate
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
    # Gardes (.claude/rules/training.md ; K2–K5 d'ADR-005 D6 via `training.guards`, ADR-017 C6)
    kl_threshold: float = 0.05
    kl_patience: int = 5
    max_restores: int = 3  # restaurations cumulées sur tout le run (sauvegardées dans le checkpoint)
    max_consecutive_restores: int = 2
    entropy_floor_frac: float = 0.10  # K2 : STOP avant le jalon d'armement de K3
    entropy_alert_frac: float = 0.50  # K2 : alerte journalisée
    ev_floor: float = 0.0  # K3
    ev_patience: int = 50  # K3
    ev_arm_steps: int = 1_000_000_000  # K3 armé (et STOP d'entropie coupé) après 1B pas appris (ADR-017 D4)
    checkpoint_every_s: float = 1200.0  # ≤ 20 min (Kaggle)
    max_hours: float = 0.0  # 0 : pas de limite horaire
    eval_snapshot_every: int = 0  # instantané de π pour l'éval hors ligne toutes les N itérations (0 : aucun)
    # États initiaux génériques (spec §2.3, GCO-std ; ADR-018) : à partir de l'itération `generic_from_it` (0 : jamais,
    # GCO-S), p_kick va linéairement de `p_kick_start` à `p_kick_end` à la dernière itération ; à partir de
    # `generic_until_it` (0 : pas de fin), retour au GCO-S (p_kick = 1).
    generic_from_it: int = 0
    generic_until_it: int = 0
    p_kick_start: float = 0.2
    p_kick_end: float = 0.8
    # Prolongation (ADR-019) : le run continue jusqu'à `extend_to_it` ; à partir de `extend_from_it` (0 : aucune),
    # LR et entropie repartent de `extend_lr_start` / `extend_ent_start` vers leurs valeurs finales (`PPOConfig`).
    extend_from_it: int = 0
    extend_to_it: int = 0
    extend_lr_start: float = 0.0
    extend_ent_start: float = 0.0

    @property
    def last_iteration(self) -> int:
        """Nombre total d'itérations du run, prolongation comprise."""
        return self.extend_to_it if self.extend_from_it else self.total_iterations

    def p_kick(self, it: int) -> float:
        """Proportion de kickoffs parmi les départs d'épisode à l'itération `it`."""
        g = self.generic_from_it
        if g <= 0 or it < g or 0 < self.generic_until_it <= it:
            return 1.0
        frac = min(1.0, (it - g) / max(1, self.total_iterations - g))
        return self.p_kick_start + (self.p_kick_end - self.p_kick_start) * frac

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
            extend_from=self.extend_from_it,
            extend_to=self.extend_to_it,
            extend_lr_start=self.extend_lr_start,
            extend_ent_start=self.extend_ent_start,
        )

    def guards(self) -> GuardConfig:
        return GuardConfig(
            kl_threshold=self.kl_threshold,
            kl_patience=self.kl_patience,
            entropy_floor_frac=self.entropy_floor_frac,
            entropy_alert_frac=self.entropy_alert_frac,
            ev_floor=self.ev_floor,
            ev_patience=self.ev_patience,
            max_restores=self.max_restores,
            max_consecutive_restores=self.max_consecutive_restores,
        )


RUNTIME_ONLY = ("max_hours", "checkpoint_every_s", "eval_snapshot_every")
GENERIC_FIELDS = ("generic_from_it", "generic_until_it", "p_kick_start", "p_kick_end")
"""Champs d'ADR-018 : hors du hash tant que `generic_from_it` = 0, pour que les runs GCO-S d'avant gardent leur hash ;
`generic_until_it` aussi tant qu'il vaut 0, pour que les checkpoints d'un amendement sans fin gardent le leur."""
EXTEND_FIELDS = ("extend_from_it", "extend_to_it", "extend_lr_start", "extend_ent_start")
"""Champs d'ADR-019 : hors du hash tant que `extend_from_it` = 0, pour que les checkpoints d'avant gardent leur hash."""
KILLED = "KILLED"
"""Fichier écrit dans le dossier du run par un STOP de garde (K2, K3, K5) : la reprise est refusée tant qu'il existe
(décision humaine requise, ADR-014 D4 / ADR-017 D4)."""
"""Champs qui changent d'une session à l'autre sans changer l'expérience : exclus du hash de reprise."""


def config_hash(cfg: GpuTrainConfig) -> str:
    data = {k: v for k, v in dataclasses.asdict(cfg).items() if k not in RUNTIME_ONLY}
    if cfg.generic_from_it == 0:
        for k in GENERIC_FIELDS:
            data.pop(k)
    elif cfg.generic_until_it == 0:
        data.pop("generic_until_it")
    if cfg.extend_from_it == 0:
        for k in EXTEND_FIELDS:
            data.pop(k)
    return hash_config(data)


def _resume_allowed(cfg: GpuTrainConfig, saved_hash: str, it: int) -> bool:
    """Reprise permise : même configuration, ou amendement d'ADR-018 (seuls les champs `GENERIC_FIELDS` diffèrent
    d'un run GCO-S, et les états génériques commencent au plus tôt à l'itération du checkpoint : le passé est
    inchangé)."""
    if saved_hash == config_hash(cfg):
        return True
    if _starts_extension(cfg, saved_hash, it):
        return True
    if _ends_generic_window(cfg, saved_hash, it):
        return True
    base = dataclasses.replace(cfg, generic_from_it=0, generic_until_it=0)
    return cfg.generic_from_it >= it and saved_hash == config_hash(base)


def _ends_generic_window(cfg: GpuTrainConfig, saved_hash: str, it: int) -> bool:
    """Fin des états génériques (ADR-018) : checkpoint d'un amendement sans fin, fenêtre close au plus tôt à son
    itération (le passé est inchangé)."""
    u = cfg.generic_until_it
    return u >= it > 0 and u > 0 and saved_hash == config_hash(dataclasses.replace(cfg, generic_until_it=0))


def _unextended(cfg: GpuTrainConfig) -> GpuTrainConfig:
    return dataclasses.replace(cfg, extend_from_it=0, extend_to_it=0, extend_lr_start=0.0, extend_ent_start=0.0)


def _starts_extension(cfg: GpuTrainConfig, saved_hash: str, it: int) -> bool:
    """Début d'une prolongation (ADR-019) : checkpoint du run non prolongé, prolongation commencée au plus tôt à son
    itération (le passé est inchangé)."""
    return cfg.extend_from_it >= it > 0 and saved_hash == config_hash(_unextended(cfg))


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
    if cfg.generic_from_it:
        for env in envs:
            env.prepare_generic()
    learner = GpuLearner(policy, value, cfg.ppo(), l_dev, amp=cfg.amp, seed=cfg.seed + 2, compile=cfg.compile)
    return col, learner, sp


def _state(
    cfg: GpuTrainConfig,
    it: int,
    steps: int,
    col: GpuCollector,
    learner: GpuLearner,
    sp: LaneSelfPlay,
    guards: GuardState | None = None,
) -> Any:
    py_state = random.getstate()
    return {
        "iteration": it,
        "agent_steps": steps,
        "guards": dataclasses.asdict(guards or GuardState()),
        "train_config": dataclasses.asdict(cfg),
        "train_config_hash": config_hash(cfg),
        "identity": {"reward_config_hash": REWARD_ID, "commit": git_commit(Path(__file__).resolve().parents[2])},
        "learner": learner.state_dict(),
        "selfplay": sp.state_dict(),
        "collector": {
            "generator": col.generator.get_state(),
            "policy_version": col.policy_version,
            "kickoff_resets": [e._resets for e in col.envs],  # suite des graines de kickoff, par mode
            "initial_samplers": [e.sampler.state_dict() for e in col.envs],  # états génériques (ADR-018)
            "generic_starts": [e.generic_starts for e in col.envs],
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
    for env, sampler in zip(col.envs, state["collector"].get("initial_samplers", []), strict=False):
        p_kick = env.sampler.p_kick  # fixé par le calendrier de l'appelant, pas par le checkpoint
        env.sampler.load_state_dict(sampler)
        env.sampler.set_p_kick(p_kick)
    for env, n in zip(col.envs, state["collector"].get("generic_starts", []), strict=False):
        env.generic_starts = int(n)
    torch.set_rng_state(state["rng"]["torch"].cpu())
    random.setstate((int(state["rng"]["python_v"]), tuple(int(x) for x in state["rng"]["python"]), None))
    col.sync_weights(learner.policy, learner.version)
    col.restart()
    return int(state["iteration"]), int(state["agent_steps"])


def _set_p_kick(col: GpuCollector, p_kick: float) -> None:
    for env in col.envs:
        env.sampler.set_p_kick(p_kick)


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
    """Entraîne jusqu'à `last_iteration` (fin d'origine ou de la prolongation), ou jusqu'à un arrêt demandé :
    `max_hours` dépassé, fichier `run_dir/STOP`, ou `stop(itération)` vrai. Un arrêt demandé écrit un checkpoint avant
    de rendre la main. Rend le dernier enregistrement du journal."""
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / KILLED).exists():
        raise TrainingAborted(f"{run_dir / KILLED} : run arrêté par une garde ; reprise refusée sans décision humaine")
    col, learner, sp = build(cfg, make_env)
    mgr = CheckpointManager(ckpt_dir, keep=3)
    gcfg = cfg.guards()
    gstate = GuardState()
    it, steps = 0, 0
    if resume and (found := mgr.load_latest(healthy_only=True)) is not None:
        path, state = found
        if not _resume_allowed(cfg, state["train_config_hash"], int(state["iteration"])):
            raise ValueError(f"{path.name} : configuration différente (hash) ; reprise refusée")
        if _starts_extension(cfg, state["train_config_hash"], int(state["iteration"])):
            log(
                f"ADR-019 : prolongation jusqu'à l'itération {cfg.extend_to_it}, LR {cfg.extend_lr_start:g} et "
                f"entropie {cfg.extend_ent_start:g} à partir de l'itération {cfg.extend_from_it}"
            )
        elif _ends_generic_window(cfg, state["train_config_hash"], int(state["iteration"])):
            log(f"ADR-018 : fin des états génériques à l'itération {cfg.generic_until_it}, retour au GCO-S")
        elif state["train_config_hash"] != config_hash(cfg):
            log(f"amendement ADR-018 : états génériques à partir de l'itération {cfg.generic_from_it}")
        _set_p_kick(col, cfg.p_kick(int(state["iteration"])))
        it, steps = _restore(state, col, learner, sp)
        gstate = GuardState(**state.get("guards", {}))  # restaurations cumulées sur tout le run
        log(f"reprise de {path.name} : itération {it}, {steps} pas agents")
    elif not mgr.checkpoints():  # point de restauration sain avant tout apprentissage (gardes des premières minutes)
        mgr.save(_state(cfg, 0, 0, col, learner, sp, gstate))
    snap_dir = ckpt_dir / "eval_snapshots"
    (run_dir / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1), encoding="utf-8")
    log_path = run_dir / "train.jsonl"
    n_learn = int(col.learn_mask.sum())
    t_start = time.monotonic()
    last_ckpt = t_start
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

    def _ckpt_healthy(late: dict[str, float]) -> bool:
        """Checkpoint « sain » : poids finis, statistiques finies de la dernière mise à jour (`late` : non encore vue
        par la garde, en overlap), aucune série KL en cours et KL de `late` sous le seuil."""
        kl_ok = late.get("approx_kl", 0.0) <= cfg.kl_threshold
        return _healthy(late, learner) and gstate.kl_streak == 0 and kl_ok

    def join() -> dict[str, float]:
        nonlocal thread
        if thread is not None:
            thread.join()
            thread = None
        if "error" in pending:
            raise RuntimeError("échec du learner") from pending.pop("error")
        out: dict[str, float] = pending.pop("stats", {})
        return out

    while it < cfg.last_iteration:
        why = None
        if cfg.max_hours and time.monotonic() - t_start > cfg.max_hours * 3600:
            why = "limite horaire atteinte"
        elif (run_dir / "STOP").exists():
            why = "fichier STOP"
        elif stop is not None and stop(it):
            why = "arrêt demandé"
        if why is not None:
            stats_stop: dict[str, float] = dict(pending.get("stats", {}))  # déjà jointe par un checkpoint (M6)
            if thread is not None:
                stats_stop = join()  # mise à jour en vol : jamais vue par la garde (revue B1)
                col.sync_weights(learner.policy, learner.version)
            mgr.save(_state(cfg, it, steps, col, learner, sp, gstate), healthy=_ckpt_healthy(stats_stop))
            log(f"{why} : checkpoint itération {it}")
            break
        p_kick = cfg.p_kick(it)
        _set_p_kick(col, p_kick)
        generic_before = sum(e.generic_starts for e in col.envs)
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
        if cfg.generic_from_it:
            rec["p_kick"] = p_kick
            rec["generic_starts"] = sum(e.generic_starts for e in col.envs) - generic_before
        rec.update(ep)
        rec.update(sp_stats)
        rec.update(stats)
        it += 1

        # Gardes (`training.guards`) sur les stats de la mise à jour qui vient de finir (en overlap : celle du lot
        # précédent ; aucune à la 1re itération). grad_norm infini = pas sauté par le GradScaler, pas une divergence.
        action = Action.CONTINUE
        if stats:
            obs = GuardObservation(
                stats={k: v for k, v in stats.items() if k != "grad_norm"},
                s1_reached=steps >= cfg.ev_arm_steps,
            )
            gstate, dec = evaluate(gcfg, gstate, obs)
            action = dec.action
            if dec.alerts:
                rec["alerts"] = list(dec.alerts)
            if action is not Action.CONTINUE:
                rec["guard"] = f"{dec.rule} : {dec.reason}"
        if action is Action.STOP:
            append_jsonl(log_path, rec)
            if thread is not None:
                join()
            (run_dir / KILLED).write_text(json.dumps({"iteration": it, "guard": rec["guard"]}), encoding="utf-8")
            mgr.save(_state(cfg, it, steps, col, learner, sp, gstate), healthy=False)
            raise TrainingAborted(f"garde : {rec['guard']} ; STOP (fichier {KILLED})")
        if action is Action.RESTORE:
            append_jsonl(log_path, rec)
            if thread is not None:
                join()
            found = mgr.load_latest(healthy_only=True)
            if found is None:
                raise TrainingAborted(f"garde : {rec['guard']} ; aucun checkpoint sain")
            _set_p_kick(col, cfg.p_kick(int(found[1]["iteration"])))
            it, steps = _restore(found[1], col, learner, sp)  # gstate garde les compteurs de restauration
            log(f"garde : {rec['guard']} ; restauration de {found[0].name}")
            continue
        append_jsonl(log_path, rec, fsync=False)
        if cfg.eval_snapshot_every and (
            it % cfg.eval_snapshot_every == 0 or it in (cfg.total_iterations, cfg.last_iteration)
        ):
            snap_dir.mkdir(parents=True, exist_ok=True)
            tmp = snap_dir / f"pi_it{it:08d}.pt.tmp"
            meta = {"iteration": it, "agent_steps": steps, "policy_version": col.policy_version}
            torch.save({"policy": col.policy.state_dict(), "train_config": dataclasses.asdict(cfg), **meta}, tmp)
            tmp.replace(snap_dir / f"pi_it{it:08d}.pt")
        if time.monotonic() - last_ckpt >= cfg.checkpoint_every_s or it in (cfg.total_iterations, cfg.last_iteration):
            stats_late: dict[str, float] = {}
            pending_stats: dict[str, float] | None = None
            if thread is not None:
                stats_late = join()  # le checkpoint doit contenir π après la dernière mise à jour lancée
                col.sync_weights(learner.policy, learner.version)
                pending_stats = stats_late
            # Sain si la dernière mise à jour (vue ici en overlap, par la garde sinon) et les poids sont finis.
            mgr.save(_state(cfg, it, steps, col, learner, sp, gstate), healthy=_ckpt_healthy(stats_late))
            last_ckpt = time.monotonic()
            if pending_stats is not None:
                pending["stats"] = pending_stats
            log(f"checkpoint itération {it}")
    if thread is not None:
        join()
    return rec
