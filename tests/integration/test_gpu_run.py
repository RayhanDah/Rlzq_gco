"""Boucle `training.gpu_run` (ADR-016), build **CPU** de RocketGPU 1.4.1 : reprise, état restauré, overlap, gardes.

Lancer avec `ROCKETGPU_PY_DIR=vendor/build/rocketgpu-cpu-v141/python` et
`ROCKETGPU_COLLISION_MESH_DIR=vendor/collision_meshes`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from env.gpu_env import GpuEnv, GpuSimUnavailableError  # noqa: E402
from training.checkpoint import CheckpointManager  # noqa: E402
from training.gpu_run import KILLED, GpuTrainConfig, TrainingAborted, _restore, build, config_hash, train  # noqa: E402


def _cfg(iters: int) -> GpuTrainConfig:
    return GpuTrainConfig(
        name="t",
        total_iterations=iters,
        arenas={"1": 5, "2": 0, "3": 5},
        steps=8,
        width=32,
        minibatch_size=1024,
        snapshot_every=1,
        refresh_every=1,
        checkpoint_every_s=0.0,
        lr_start=1e-3,
        lr_end=1e-3,
    )


@pytest.fixture
def sim_ok() -> None:
    try:
        GpuEnv(1, 1)
    except GpuSimUnavailableError as exc:
        pytest.skip(f"RocketGPU CPU indisponible : {exc}")


def _iters(run: Path) -> list[int]:
    lines = (run / "train.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(x)["iteration"] for x in lines]


def test_resume_continues_from_last_checkpoint(sim_ok: None, tmp_path: Path) -> None:
    run, ck = tmp_path / "run", tmp_path / "ck"
    train(_cfg(3), GpuEnv, run, ck, log=lambda m: None)
    # Act : nouvelle session, même expérience ; seuls des champs de session changent (limite horaire, cadence).
    session = dataclasses.replace(_cfg(3), max_hours=11.5, checkpoint_every_s=600.0)
    rec = train(session, GpuEnv, run, ck, log=lambda m: None)
    # Assert : reprise à l'itération 3, déjà la dernière ; une autre expérience (longueur) est refusée.
    assert rec == {} and _iters(run) == [0, 1, 2]
    with pytest.raises(ValueError, match="hash"):
        train(_cfg(5), GpuEnv, run, ck, log=lambda m: None)


def test_interrupted_run_resumes_at_next_iteration(sim_ok: None, tmp_path: Path) -> None:
    run, ck = tmp_path / "run", tmp_path / "ck"
    cfg = dataclasses.replace(_cfg(4), checkpoint_every_s=1e9)  # aucun checkpoint périodique
    # Act : arrêt demandé avant l'itération 2 (checkpoint écrit à l'arrêt), puis nouvelle session.
    train(cfg, GpuEnv, run, ck, log=lambda m: None, stop=lambda it: it >= 2)
    saved = [r.iteration for r in CheckpointManager(ck).checkpoints()]
    train(cfg, GpuEnv, run, ck, log=lambda m: None)
    # Assert
    assert saved == [0, 2] and _iters(run) == [0, 1, 2, 3]  # 0 : point de restauration initial


def test_restored_learning_state_is_exact(sim_ok: None, tmp_path: Path) -> None:
    run, ck = tmp_path / "run", tmp_path / "ck"
    train(_cfg(2), GpuEnv, run, ck, log=lambda m: None)
    _, state = CheckpointManager(ck).load_latest(healthy_only=True) or (None, None)
    assert state is not None and state["iteration"] == 2 and state["learner"]["version"] == 2
    col, learner, sp = build(_cfg(2), GpuEnv)
    # Act
    it, steps = _restore(state, col, learner, sp)
    # Assert : poids, Adam, pool et voies, générateurs identiques à l'état sauvegardé.
    assert (it, steps) == (2, state["agent_steps"])
    for k, v in learner.policy.state_dict().items():
        assert torch.equal(v, state["learner"]["policy"][k])
    for k, v in learner.optimizer.state_dict()["state"].items():
        assert torch.equal(v["exp_avg"], state["learner"]["optimizer"]["state"][k]["exp_avg"])
    assert sp.lane_uid == state["selfplay"]["lane_uid"] and len(sp.pool) == len(state["selfplay"]["pool"]["uids"])
    for a, b in zip(col.policy.parameters(), learner.policy.parameters(), strict=True):
        assert torch.equal(a, b)
    assert torch.equal(col.generator.get_state(), state["collector"]["generator"])
    assert dataclasses.asdict(_cfg(2)) == state["train_config"]


def test_overlap_mode_learns_one_version_behind(sim_ok: None, tmp_path: Path) -> None:
    run = tmp_path / "run"
    train(dataclasses.replace(_cfg(4), overlap=True), GpuEnv, run, tmp_path / "ck", log=lambda m: None)
    lines = [json.loads(x) for x in (run / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    # Itération 0 : aucune mise à jour terminée ; ensuite staleness 1 (sauf après un checkpoint : join, staleness 0).
    assert lines[0].get("staleness") is None
    assert all(r["staleness"] in (0.0, 1.0) for r in lines[1:]) and len(lines) == 4
    state = CheckpointManager(tmp_path / "ck").load_latest()
    assert state is not None and state[1]["learner"]["version"] == 4  # toutes les mises à jour faites avant la fin


def test_nan_guard_restores_last_healthy_checkpoint(sim_ok: None, tmp_path: Path, monkeypatch) -> None:
    from training import gpu_ppo

    real = gpu_ppo.GpuLearner.update
    calls = {"n": 0}

    def flaky(self, batch):
        calls["n"] += 1
        out = real(self, batch)
        if calls["n"] == 3:
            out["policy_loss"] = float("nan")
        return out

    monkeypatch.setattr(gpu_ppo.GpuLearner, "update", flaky)
    logs: list[str] = []
    run = tmp_path / "run"
    train(_cfg(4), GpuEnv, run, tmp_path / "ck", log=logs.append)
    lines = [json.loads(x) for x in (run / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["iteration"] for r in lines] == [0, 1, 2, 2, 3]  # l'itération 2 est rejouée après restauration
    assert "non fini" in lines[2]["guard"] and any("restauration" in m for m in logs)


class _CudaLikeGenerator:
    """Générateur qui, comme un `torch.Generator` CUDA, n'accepte qu'un état sur CPU (régression B1)."""

    device = torch.device("cuda")

    def __init__(self) -> None:
        self.state = torch.zeros(16, dtype=torch.uint8)

    def get_state(self) -> torch.Tensor:
        return self.state

    def set_state(self, s: torch.Tensor) -> None:
        assert s.device.type == "cpu", "RNG state must be a torch.ByteTensor (CPU)"
        self.state = s


def test_restore_restarts_arenas_and_feeds_cpu_rng_state(sim_ok: None, tmp_path: Path) -> None:
    run, ck = tmp_path / "run", tmp_path / "ck"
    train(_cfg(2), GpuEnv, run, ck, log=lambda m: None)
    _, state = CheckpointManager(ck).load_latest(healthy_only=True) or (None, None)
    assert state is not None
    col, learner, sp = build(_cfg(2), GpuEnv)
    col.collect()  # arènes en cours d'épisode
    assert all(bool((e.ep_ticks > 0).all()) for e in col.envs)
    col.generator = _CudaLikeGenerator()  # type: ignore[assignment]
    # Act
    _restore(state, col, learner, sp)
    # Assert : toutes les arènes au kickoff, obs relue, suite des kickoffs reprise.
    assert all(bool((e.ep_ticks == 0).all()) and bool((e.prev_actions == -1).all()) for e in col.envs)
    want = [r.tolist() for r in state["collector"]["kickoff_resets"]]
    assert [(e._resets - 1).tolist() for e in col.envs] == want  # +1 : reset_all de la reprise
    assert torch.equal(col.obs, torch.cat([e.obs() for e in col.envs]))


def test_first_checkpoint_is_written_before_learning(sim_ok: None, tmp_path: Path) -> None:
    ck = tmp_path / "ck"
    train(dataclasses.replace(_cfg(1), checkpoint_every_s=1e9), GpuEnv, tmp_path / "run", ck, log=lambda m: None)
    refs = CheckpointManager(ck).checkpoints()
    assert [r.iteration for r in refs] == [0, 1]
    first = CheckpointManager.load(refs[0].path)
    assert first["learner"]["version"] == 0


def test_light_learner_widths_are_consistent_across_policy_copies(sim_ok: None) -> None:
    cfg = dataclasses.replace(_cfg(1), width=32, tok_width=16, value_width=16)
    col, learner, sp = build(cfg, GpuEnv)
    assert learner.policy.tok_width == 16 and learner.value.width == 16 and learner.value.tok_width == 16
    col.sync_weights(learner.policy, 0)  # zip strict : mêmes formes
    for lane in sp.lanes:
        lane.load_state_dict(learner.policy.state_dict())  # strict
    b = col.collect()
    assert learner.update(b)["n_samples"] > 0


def _patch_stats(monkeypatch, **override: float) -> None:
    """Chaque mise à jour rend ses vraies statistiques, puis `override` (simule une dérive mesurée par la garde)."""
    from training import gpu_ppo

    real = gpu_ppo.GpuLearner.update

    def patched(self, batch):
        return {**real(self, batch), **override}

    monkeypatch.setattr(gpu_ppo.GpuLearner, "update", patched)


def test_entropy_collapse_stops_and_blocks_resume(sim_ok: None, tmp_path: Path, monkeypatch) -> None:
    # Arrange : entropie à 0,1 (< 10 % de ln 90 ≈ 0,45), avant le jalon d'armement de K3 (K2 d'ADR-005 D6).
    _patch_stats(monkeypatch, entropy=0.1)
    run, ck = tmp_path / "run", tmp_path / "ck"
    # Act / Assert : STOP à la 1re statistique vue, fichier KILLED, puis reprise refusée.
    with pytest.raises(TrainingAborted, match="entropy"):
        train(_cfg(4), GpuEnv, run, ck, log=lambda m: None)
    killed = json.loads((run / KILLED).read_text(encoding="utf-8"))
    assert "entropy" in killed["guard"]
    with pytest.raises(TrainingAborted, match="reprise refusée"):
        train(_cfg(4), GpuEnv, run, ck, log=lambda m: None)


def test_negative_ev_stops_only_after_arming(sim_ok: None, tmp_path: Path, monkeypatch) -> None:
    _patch_stats(monkeypatch, explained_variance=-1.0)
    # Non armée (jalon 1B jamais atteint) : le run va au bout.
    rec = train(_cfg(3), GpuEnv, tmp_path / "a", tmp_path / "cka", log=lambda m: None)
    assert rec["iteration"] == 2
    # Armée dès 0 pas, patience 2 : STOP.
    cfg = dataclasses.replace(_cfg(5), ev_arm_steps=0, ev_patience=2)
    with pytest.raises(TrainingAborted, match="explained_variance"):
        train(cfg, GpuEnv, tmp_path / "b", tmp_path / "ckb", log=lambda m: None)


def test_repeated_divergence_stops_after_consecutive_restores(sim_ok: None, tmp_path: Path, monkeypatch) -> None:
    # Toute mise à jour est non finie : 2 restaurations de suite, puis STOP (K5).
    _patch_stats(monkeypatch, policy_loss=float("nan"))
    logs: list[str] = []
    with pytest.raises(TrainingAborted, match="max_consecutive_restores"):
        train(_cfg(6), GpuEnv, tmp_path / "run", tmp_path / "ck", log=logs.append)
    assert sum("restauration" in m for m in logs) == 2


def test_restore_count_survives_a_new_session(sim_ok: None, tmp_path: Path, monkeypatch) -> None:
    from training import gpu_ppo

    real = gpu_ppo.GpuLearner.update
    calls = {"n": 0}

    def flaky(self, batch):
        calls["n"] += 1
        out = real(self, batch)
        if calls["n"] == 3:
            out["policy_loss"] = float("nan")
        return out

    monkeypatch.setattr(gpu_ppo.GpuLearner, "update", flaky)
    run, ck = tmp_path / "run", tmp_path / "ck"
    train(_cfg(4), GpuEnv, run, ck, log=lambda m: None)
    state = CheckpointManager(ck).load_latest(healthy_only=True)
    assert state is not None and state[1]["guards"]["restores_total"] == 1


def test_eval_snapshots_are_written_every_n_iterations(sim_ok: None, tmp_path: Path) -> None:
    cfg = dataclasses.replace(_cfg(4), eval_snapshot_every=2)
    train(cfg, GpuEnv, tmp_path / "run", tmp_path / "ck", log=lambda m: None)
    snaps = sorted(p.name for p in (tmp_path / "ck" / "eval_snapshots").iterdir())
    assert snaps == ["pi_it00000002.pt", "pi_it00000004.pt"]  # la dernière (4) est aussi la finale
    blob = torch.load(tmp_path / "ck" / "eval_snapshots" / snaps[-1], weights_only=False)
    assert blob["iteration"] == 4 and "policy" in blob and blob["train_config"]["width"] == 32


def test_stop_checkpoint_after_a_diverged_update_is_not_healthy(sim_ok: None, tmp_path: Path, monkeypatch) -> None:
    # Régression B1 (revue du 2026-12-02) : en overlap, la mise à jour en vol au moment de l'arrêt (fin de session)
    # rend des stats NaN ; le checkpoint d'arrêt était marqué sain et seul transmis à la session suivante.
    from training import gpu_ppo

    real = gpu_ppo.GpuLearner.update
    calls = {"n": 0}

    def flaky(self, batch):
        calls["n"] += 1
        out = real(self, batch)
        if calls["n"] == 3:  # mise à jour du lot de l'itération 2, encore en vol à l'itération 3
            out["policy_loss"] = float("nan")
        return out

    monkeypatch.setattr(gpu_ppo.GpuLearner, "update", flaky)
    cfg = dataclasses.replace(_cfg(10), overlap=True, checkpoint_every_s=1e9)
    train(cfg, GpuEnv, tmp_path / "run", tmp_path / "ck", log=lambda m: None, stop=lambda it: it >= 3)
    mgr = CheckpointManager(tmp_path / "ck")
    assert mgr.load_latest()[1]["iteration"] == 3  # checkpoint d'arrêt écrit...
    assert mgr.load_latest(healthy_only=True)[1]["iteration"] == 0  # ... mais pas sain


def test_final_eval_snapshot_is_written_off_cadence(sim_ok: None, tmp_path: Path) -> None:
    # Revue M3 : 56 516 n'est pas multiple de 2 826 ; l'instantané final doit exister quand même.
    cfg = dataclasses.replace(_cfg(5), eval_snapshot_every=2)
    train(cfg, GpuEnv, tmp_path / "run", tmp_path / "ck", log=lambda m: None)
    snaps = sorted(p.name for p in (tmp_path / "ck" / "eval_snapshots").iterdir())
    assert snaps == ["pi_it00000002.pt", "pi_it00000004.pt", "pi_it00000005.pt"]


def test_stop_right_after_a_periodic_checkpoint_sees_the_joined_stats(
    sim_ok: None, tmp_path: Path, monkeypatch
) -> None:
    # Régression M6 (re-revue) : le checkpoint périodique a déjà joint la mise à jour NaN (stats mises en attente) ;
    # l'arrêt qui suit ne doit pas écrire un checkpoint « sain » à la même itération.
    from training import gpu_ppo

    real = gpu_ppo.GpuLearner.update
    calls = {"n": 0}

    def flaky(self, batch):
        calls["n"] += 1
        out = real(self, batch)
        if calls["n"] == 3:
            out["policy_loss"] = float("nan")
        return out

    monkeypatch.setattr(gpu_ppo.GpuLearner, "update", flaky)
    cfg = dataclasses.replace(_cfg(10), overlap=True, checkpoint_every_s=0.0)
    train(cfg, GpuEnv, tmp_path / "run", tmp_path / "ck", log=lambda m: None, stop=lambda it: it >= 3)
    healthy = CheckpointManager(tmp_path / "ck").load_latest(healthy_only=True)
    assert healthy is not None and healthy[1]["iteration"] < 3


def test_gco_s_config_hash_is_unchanged_by_generic_fields() -> None:
    # Les runs GCO-S d'avant ADR-018 (gco_mm_s0) doivent garder leur hash : champs génériques (et de prolongation,
    # ADR-019) hors hash à 0.
    from training.checkpoint import hash_config
    from training.gpu_run import EXTEND_FIELDS, GENERIC_FIELDS, RUNTIME_ONLY, config_hash

    cfg = _cfg(3)
    new = (*RUNTIME_ONLY, *GENERIC_FIELDS, *EXTEND_FIELDS)
    data = {k: v for k, v in dataclasses.asdict(cfg).items() if k not in new}
    assert config_hash(cfg) == hash_config(data)
    assert config_hash(dataclasses.replace(cfg, generic_from_it=2)) != config_hash(cfg)


def test_p_kick_schedule_is_one_before_switch_then_linear() -> None:
    cfg = dataclasses.replace(_cfg(10), generic_from_it=4, p_kick_start=0.2, p_kick_end=0.8)
    assert [cfg.p_kick(i) for i in (0, 3)] == [1.0, 1.0]
    assert cfg.p_kick(4) == pytest.approx(0.2)
    assert cfg.p_kick(7) == pytest.approx(0.5)
    assert cfg.p_kick(10) == pytest.approx(0.8)
    assert _cfg(10).p_kick(9) == 1.0


def test_generic_amendment_resumes_a_gco_s_run_only_from_its_checkpoint(sim_ok: None, tmp_path: Path) -> None:
    # Arrange : run GCO-S arrêté à l'itération 2.
    run, ck = tmp_path / "run", tmp_path / "ck"
    train(_cfg(6), GpuEnv, run, ck, log=lambda m: None, stop=lambda it: it >= 2)
    # Act / Assert : un amendement qui réécrirait le passé (génériques dès l'it. 1) est refusé.
    with pytest.raises(ValueError, match="hash"):
        train(dataclasses.replace(_cfg(6), generic_from_it=1), GpuEnv, run, ck, log=lambda m: None)
    # Act : amendement dès l'itération du checkpoint (2) ; puis une session de plus avec la même config amendée.
    amended = dataclasses.replace(_cfg(6), generic_from_it=2, p_kick_start=0.0, p_kick_end=0.0)
    logs: list[str] = []
    train(amended, GpuEnv, run, ck, log=logs.append, stop=lambda it: it >= 4)
    rec = train(amended, GpuEnv, run, ck, log=lambda m: None)
    # Assert : reprise acceptée et journalisée, départs génériques comptés, run mené au bout sans trou.
    assert any("amendement ADR-018" in m for m in logs)
    lines = [json.loads(x) for x in (run / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["iteration"] for x in lines] == [0, 1, 2, 3, 4, 5]
    assert all("p_kick" not in x for x in lines[:2])
    assert all(x["p_kick"] == 0.0 for x in lines[2:])
    assert all(x["generic_starts"] >= 0 for x in lines[2:])
    # épisodes trop courts pour finir en 4 it. de test : les départs génériques sont ceux du redémarrage de reprise
    _p, state = CheckpointManager(ck, keep=3).load_latest(healthy_only=True)
    assert sum(state["collector"]["generic_starts"]) > 0
    assert rec["iteration"] == 5


def test_initial_sampler_state_is_restored_exactly(sim_ok: None, tmp_path: Path) -> None:
    run, ck = tmp_path / "run", tmp_path / "ck"
    cfg = dataclasses.replace(_cfg(3), generic_from_it=1, p_kick_start=0.5, p_kick_end=0.5)
    train(cfg, GpuEnv, run, ck, log=lambda m: None)
    _path, state = CheckpointManager(ck, keep=3).load_latest(healthy_only=True)
    col, learner, sp = build(cfg, GpuEnv)
    # Act
    _restore(state, col, learner, sp)
    # Assert : générateurs des états génériques = ceux du checkpoint (p_kick = 1 à la construction : le kickoff de
    # restauration ne tire rien), compteurs repris.
    saved = state["collector"]["initial_samplers"]
    assert [e.sampler.state_dict()["rng"] for e in col.envs] == [x["rng"] for x in saved]
    assert [e.generic_starts for e in col.envs] == state["collector"]["generic_starts"]
    assert sum(state["collector"]["generic_starts"]) > 0


@pytest.mark.parametrize("generic_from_it", [0, 3])
def test_scratch_sim_is_allocated_at_build_when_generic_is_scheduled(sim_ok: None, generic_from_it: int) -> None:
    # Revue ADR-018 M2 : la sim auxiliaire doit exister dès la construction (OOM au démarrage, pas à l'itération N).
    cfg = dataclasses.replace(_cfg(6), generic_from_it=generic_from_it)
    # Act
    col, _learner, _sp = build(cfg, GpuEnv)
    # Assert
    assert all((e._scratch is not None) == bool(generic_from_it) for e in col.envs)


def test_p_kick_returns_to_one_from_generic_until_it() -> None:
    cfg = dataclasses.replace(_cfg(10), generic_from_it=4, generic_until_it=6, p_kick_start=0.2, p_kick_end=0.8)
    assert [cfg.p_kick(i) for i in (3, 6, 9)] == [1.0, 1.0, 1.0]
    assert cfg.p_kick(5) == pytest.approx(0.2 + 0.6 / 6)
    # le hash d'un amendement sans fin (until = 0) reste celui des checkpoints déjà écrits
    amended = dataclasses.replace(_cfg(10), generic_from_it=4)
    assert config_hash(dataclasses.replace(amended, generic_until_it=0)) == config_hash(amended)
    assert config_hash(dataclasses.replace(amended, generic_until_it=6)) != config_hash(amended)


def test_generic_window_ends_at_its_checkpoint_and_run_goes_back_to_gco_s(sim_ok: None, tmp_path: Path) -> None:
    # Arrange : run amendé (génériques dès l'it. 1) arrêté à l'itération 3.
    run, ck = tmp_path / "run", tmp_path / "ck"
    amended = dataclasses.replace(_cfg(6), generic_from_it=1, p_kick_start=0.0, p_kick_end=0.0)
    train(amended, GpuEnv, run, ck, log=lambda m: None, stop=lambda it: it >= 3)
    # Act / Assert : finir la fenêtre avant le checkpoint réécrirait le passé : refusé.
    with pytest.raises(ValueError, match="hash"):
        train(dataclasses.replace(amended, generic_until_it=2), GpuEnv, run, ck, log=lambda m: None)
    # Act : fin des états génériques à l'itération du checkpoint (3), puis une session de plus avec la même config.
    ended = dataclasses.replace(amended, generic_until_it=3)
    logs: list[str] = []
    train(ended, GpuEnv, run, ck, log=logs.append, stop=lambda it: it >= 4)
    rec = train(ended, GpuEnv, run, ck, log=lambda m: None)
    # Assert : reprise journalisée, GCO-S (p_kick = 1, aucun départ générique) à partir de l'it. 3, run sans trou.
    assert any("fin des états génériques" in m for m in logs)
    lines = [json.loads(x) for x in (run / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["iteration"] for x in lines] == [0, 1, 2, 3, 4, 5]
    assert all(x["p_kick"] == 0.0 for x in lines[1:3])
    assert all(x["p_kick"] == 1.0 and x["generic_starts"] == 0 for x in lines[3:])
    assert rec["iteration"] == 5


def test_extension_fields_leave_the_config_hash_unchanged_when_unused() -> None:
    # Arrange
    cfg = _cfg(6)
    # Act / Assert : hash d'avant ADR-019 inchangé ; une prolongation le change.
    assert config_hash(cfg) == config_hash(dataclasses.replace(cfg, extend_lr_start=3e-4))
    assert config_hash(cfg) != config_hash(_extended(cfg, 3, 9))
    assert cfg.last_iteration == 6 and _extended(cfg, 3, 9).last_iteration == 9


def _extended(cfg: GpuTrainConfig, start: int, end: int) -> GpuTrainConfig:
    return dataclasses.replace(
        cfg, extend_from_it=start, extend_to_it=end, extend_lr_start=2e-3, extend_ent_start=0.004
    )


def test_extension_resumes_from_its_checkpoint_and_trains_past_the_old_total(sim_ok: None, tmp_path: Path) -> None:
    # Arrange : run de 6 it. arrêté à l'it. 3.
    run, ck = tmp_path / "run", tmp_path / "ck"
    base = _cfg(6)
    train(base, GpuEnv, run, ck, log=lambda m: None, stop=lambda it: it >= 3)
    # Act / Assert : une prolongation qui commencerait avant le checkpoint réécrirait le passé : refusée.
    with pytest.raises(ValueError, match="hash"):
        train(_extended(base, 2, 9), GpuEnv, run, ck, log=lambda m: None)
    # Act : prolongation à 9 it. à partir de l'it. 3, en deux sessions.
    ext = _extended(base, 3, 9)
    logs: list[str] = []
    train(ext, GpuEnv, run, ck, log=logs.append, stop=lambda it: it >= 5)
    rec = train(ext, GpuEnv, run, ck, log=lambda m: None)
    # Assert : reprise journalisée, run sans trou jusqu'à la nouvelle fin, LR remonté à l'it. 3.
    assert any("prolongation" in m for m in logs)
    lines = [json.loads(x) for x in (run / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["iteration"] for x in lines] == list(range(9))
    assert rec["iteration"] == 8
    assert lines[3]["lr"] == pytest.approx(ext.ppo().lr_at(3)) and ext.ppo().lr_at(3) == pytest.approx(2e-3)
