"""Relais du run multi-modes (ADR-017) : profil `gco_mm_s0` de `scripts/kaggle_long.py` et `kaggle/train/gpu_kernel.py`.
Aucun appel réseau."""

from __future__ import annotations

import importlib.util
import json
import tarfile
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from training import CheckpointManager

ROOT = Path(__file__).resolve().parents[2]


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def kl(tmp_path: Path) -> Iterator[ModuleType]:
    mod = _load(ROOT / "scripts" / "kaggle_long.py", "kaggle_long_gpu")
    mod.select_profile("gco_mm_s0")
    mod.BUILD = tmp_path / "build"
    yield mod


def test_profile_rebinds_run_dataset_and_template(kl: ModuleType) -> None:
    assert kl.RUN == "gco_mm_s0" and kl.DATASET_SLUG == "rlgco-gco-mm-s0" and kl.TEMPLATE.name == "gpu_kernel.py"
    meta = kl.kernel_metadata("alice", False)
    assert meta["id"] == "alice/rlgco-gco-mm-s0-t4" and meta["code_file"] == "gpu_kernel.py"
    assert meta["dataset_sources"] == ["alice/rlgco-gco-mm-s0"] and meta["machine_shape"] == "NvidiaTeslaT4"
    # Le profil par défaut reste celui du run long (ADR-014), inchangé.
    other = _load(ROOT / "scripts" / "kaggle_long.py", "kaggle_long_default")
    assert other.RUN == "long_s0" and other.kernel_slug(False) == "rlgco-long-s0-t4"


def test_train_args_fix_the_adr017_budget(kl: ModuleType) -> None:
    args = list(kl.GCO_MM_TRAIN_ARGS)

    def get(flag: str) -> str:
        return str(args[args.index(flag) + 1])

    assert get("--iters") == "56516" and 56516 * 353_888 >= 20e9 > 56515 * 353_888
    assert get("--arenas") == "1:2048,2:1024,3:683" and get("--learner-device") == "cuda:1" and "--overlap" in args
    assert get("--eval-snapshot-every") == "2826" and get("--name") == "gco_mm_s0"
    # ADR-018 : états génériques à partir du pack de fin de session 2 (it. 44 414), calendrier de la spec §2.3.
    assert get("--generic-from-it") == "44414" and get("--p-kick-start") == "0.2" and get("--p-kick-end") == "0.8"
    assert get("--generic-until-it") == "45513"  # retour au GCO-S après le crash de la session 3
    # ADR-019 : prolongation à 100B depuis le pack de fin de session 4, LR remonté à 8e-5, entropie continue.
    assert get("--extend-from-it") == "51281" and get("--extend-to-it") == "282576"
    assert 282576 * 353_888 >= 100e9 > 282575 * 353_888
    assert get("--extend-lr-start") == "8e-05" and get("--extend-ent-start") == "0.002741"


def test_fresh_pack_is_empty_and_refused_when_run_exists(kl: ModuleType, tmp_path: Path) -> None:
    rec = kl.pack(tmp_path / "r", tmp_path / "c", kl.BUILD / "data", "alice", "c0ffee", 0.0, fresh=True)
    assert rec["iteration"] == 0 and rec["fresh"] is True and rec["files"] == {} and rec["local_fingerprint"] == {}
    with tarfile.open(kl.BUILD / "data" / kl.BUNDLE_TAR) as tf:
        assert tf.getmembers() == []
    (tmp_path / "r" / "gco_mm_s0").mkdir(parents=True)
    with pytest.raises(kl.LongRelayError, match="neuf refusé"):
        kl.pack(tmp_path / "r", tmp_path / "c", kl.BUILD / "data", "alice", "c0ffee", 0.0, fresh=True)


def test_rendered_gpu_kernel_compiles_and_carries_train_args(kl: ModuleType) -> None:
    cfg = kl.kernel_config("https://github.com/o/r.git", "abc1234", False, "f" * 64)
    src = kl.render_kernel(cfg)
    ns: dict[str, Any] = {"__name__": "rendu"}
    exec(compile(src, "gpu_kernel.py", "exec"), ns)
    assert ns["CONFIG"]["train_args"] == list(kl.GCO_MM_TRAIN_ARGS) and ns["CONFIG"]["run"] == "gco_mm_s0"
    assert "--patch" in src and "sm75p" in src and not kl.kr.SECRET_RE.search(src)
    trial = kl.kernel_config("https://github.com/o/r.git", "abc", False, "f" * 64, max_iterations=30)
    assert trial["session_s"] == 30 * 60 and trial["max_iterations"] == 30


def test_preflight_smoke_exercises_the_generic_states_and_the_extension() -> None:
    # Arrange
    k = _load(ROOT / "kaggle" / "train" / "gpu_kernel.py", "gpu_kernel_smoke_args")
    args = list(k.SMOKE_ARGS)

    def get(flag: str) -> int:
        return int(args[args.index(flag) + 1])

    # Act / Assert : génériques (ADR-018) puis prolongation (ADR-019) avant la fin du smoke, sur le même commit.
    assert get("--generic-from-it") < get("--iters") < get("--extend-to-it")
    assert get("--generic-from-it") < get("--extend-from-it") < get("--extend-to-it") - 1
    assert "--extend-lr-start" in args and "--extend-ent-start" in args


def _kernel(tmp_path: Path, record: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    k = _load(ROOT / "kaggle" / "train" / "gpu_kernel.py", "gpu_kernel_test")
    monkeypatch.setattr(k, "INPUT", tmp_path / "input")
    monkeypatch.setattr(k, "RELAY", tmp_path / "relay")
    monkeypatch.setattr(k, "WORK", tmp_path / "work")
    monkeypatch.setattr(k, "CONFIG", {"run": "gco_mm_s0", "bundle_sha256": record["sha256"]})
    return k


@pytest.mark.parametrize("mount", ["archive", "dossier vide", "rien"])
def test_kernel_starts_from_a_fresh_pack(
    kl: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mount: str
) -> None:
    # Arrange : pack neuf monté tel quel, décompressé en dossier vide, ou réduit au manifest (archive vide ignorée).
    rec = kl.pack(tmp_path / "r", tmp_path / "c", kl.BUILD / "data", "alice", "c0ffee", 0.0, fresh=True)
    ds = tmp_path / "input" / "rlgco-gco-mm-s0"
    ds.mkdir(parents=True)
    (ds / kl.BUNDLE_MANIFEST).write_bytes((kl.BUILD / "data" / kl.BUNDLE_MANIFEST).read_bytes())
    if mount == "archive":
        (ds / kl.BUNDLE_TAR).write_bytes((kl.BUILD / "data" / kl.BUNDLE_TAR).read_bytes())
    elif mount == "dossier vide":
        (ds / "bundle").mkdir()
    k = _kernel(tmp_path, rec, monkeypatch)
    # Act
    manifest = k.restore_bundle()
    # Assert : rien de restauré, itération 0, empreinte d'entrée transmise à `sync`.
    assert manifest["iteration"] == 0 and k.REPORT["start_sha256"] == rec["sha256"]
    assert not any((tmp_path / "relay").rglob("*.pt"))


def test_first_sync_writes_a_run_that_did_not_exist(kl: ModuleType, tmp_path: Path) -> None:
    r_root, c_root = tmp_path / "r", tmp_path / "c"
    rec = kl.pack(r_root, c_root, kl.BUILD / "data", "alice", "c0ffee", 0.0, fresh=True)
    out, work = tmp_path / "out", tmp_path / "work"
    rd, cd = work / "runs" / "gco_mm_s0", work / "checkpoints" / "gco_mm_s0"
    rd.mkdir(parents=True)
    (rd / "train.jsonl").write_text(json.dumps({"iteration": 0}) + "\n", encoding="utf-8")
    CheckpointManager(cd).save({"iteration": 30, "train_config_hash": "h", "identity": {"reward_config_hash": "r"}})
    out.mkdir()
    with tarfile.open(out / kl.BUNDLE_TAR, "w") as tf:
        tf.add(rd, arcname="runs/gco_mm_s0")
        tf.add(cd, arcname="checkpoints/gco_mm_s0")
    sha = kl.kr.sha256_file(out / kl.BUNDLE_TAR)
    rep = {"status": "paused", "start_sha256": rec["sha256"], "bundle": {"file": kl.BUNDLE_TAR, "sha256": sha}}
    (out / "relay-out.json").write_text(json.dumps(rep), encoding="utf-8")
    summary = kl.sync(out, r_root, c_root, rec, apply=True, stamp="t", echo=lambda m: None)
    assert summary["iteration_after"] == 30 and (r_root / "gco_mm_s0" / "train.jsonl").is_file()
    latest = CheckpointManager(c_root / "gco_mm_s0").load_latest(healthy_only=True)
    assert latest is not None and latest[1]["iteration"] == 30


@pytest.mark.parametrize("smoke_ok", [True, False])
def test_training_session_runs_a_preflight_smoke_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke_ok: bool
) -> None:
    # Arrange : session d'entraînement (pas de mode smoke) ; setup, bundle et commandes simulés.
    k = _kernel(tmp_path, {"sha256": None}, monkeypatch)
    cfg = {"run": "gco_mm_s0", "commit": "c0ffee", "smoke": False, "session_s": 3600, "margin_s": 300,
           "train_args": ["--name", "gco_mm_s0"]}  # fmt: skip
    monkeypatch.setattr(k, "CONFIG", cfg)
    monkeypatch.setattr(k, "setup", lambda: {})
    monkeypatch.setattr(k, "restore_bundle", lambda: {"iteration": 7})
    monkeypatch.setattr(k, "archive_run", lambda: None)
    calls: list[tuple[str, list[str]]] = []

    def fake_step(name: str, cmd: list[str], *_a: Any, **_kw: Any) -> bool:
        calls.append((name, cmd))
        return smoke_ok if name == "smoke" else True

    monkeypatch.setattr(k, "step", fake_step)
    # Act
    assert k.main() == 0
    # Assert : smoke (hors du relais) avant l'entraînement ; un smoke rouge empêche la session.
    names = [n for n, _ in calls]
    assert names[0] == "smoke" and str(k.WORK) in " ".join(calls[0][1])
    smoke_cmd = calls[0][1]
    assert smoke_cmd[len(smoke_cmd) - smoke_cmd[::-1].index("--ckpt-root")].startswith(str(k.WORK))
    if smoke_ok:
        assert names == ["smoke", "train_gpu"] and k.REPORT["status"] == "paused"
    else:
        assert names == ["smoke"] and k.REPORT["status"] == "error"
