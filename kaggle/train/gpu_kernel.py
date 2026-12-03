"""Kernel Kaggle 2 × T4 du run multi-modes (ADR-017) : une session du run `gco_mm_s0`, relayée de session en session.

Rendu par `scripts/kaggle_long.py --run gco_mm_s0 start`, qui remplace CONFIG (commit, run, arguments d'entraînement,
durée de session, mode essai). Le kernel ne possède aucun identifiant Kaggle et ne publie rien :
1. clone le dépôt public au commit donné, installe cmake/ninja/pybind11, télécharge les meshes (RLGym, commit épinglé),
   compile RocketGPU 1.4.1 en CUDA sm_75 avec le correctif maison (ADR-015 P0 ; ≈ 16 min mesurées à la sonde P3) ;
2. restaure le run depuis le dataset privé monté en entrée (`bundle.tar` + `long-bundle.json`, écrits par
   `kaggle_long.py pack`), en vérifiant l'empreinte annoncée ; un pack « neuf » (itération 0, aucun fichier) démarre
   le run ;
3. lance `scripts/train_gpu.py <train_args> --max-hours H` (H calculé pour finir avant le timeout ; en essai,
   `--stop-at N`) ; un SIGINT déclenche un checkpoint propre ;
4. quoi qu'il arrive, archive le run dans /kaggle/working/bundle.tar et écrit relay-out.json (empreinte, itération,
   statut), récupérés par `kaggle_long.py fetch`.
Toute session d'entraînement commence par ce smoke (≈ 3 min, estimé) et s'arrête s'il échoue.
Mode smoke (CONFIG["smoke"]) : build CUDA puis 70 itérations du mélange réel sur 2 T4 (états génériques dès la 30e,
ADR-018 ; calendrier prolongé dès la 45e, ADR-019), sans dataset ni reprise.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

CONFIG: dict[str, object] = {}  # remplacé au rendu par kaggle_long.py
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
APP = Path("/tmp/rlgco")  # code, meshes et binaires : hors des sorties
RELAY = Path("/tmp/relay")  # runs/ et checkpoints/ du run pendant la session (archivés à la fin)
BUNDLE_MANIFEST = "long-bundle.json"
RG141 = "506bb8ab02909beedaab4cf6e510e1b59254e197"  # RocketGPU 1.4.1 (miroir de kaggle/probe/probe_kernel.py)
RG141_PATCH = "kaggle/probe/patches/rocketgpu-1.4.1-sm75-assume-aligned.patch"
# Mélange réel d'ADR-017 ; it. 0-29 en GCO-S puis 30-59 avec 80 % d'états génériques (ADR-018) : coût mesuré du chemin.
SMOKE_ARGS = ["--name", "smoke", "--iters", "60", "--arenas", "1:2048,2:1024,3:683", "--learner-device", "cuda:1",
              "--overlap", "--eval-snapshot-every", "30", "--generic-from-it", "30", "--p-kick-start", "0.2",
              "--p-kick-end", "0.2", "--extend-from-it", "45", "--extend-to-it", "70", "--extend-lr-start", "1e-4",
              "--extend-ent-start", "0.003"]  # fmt: skip
BUNDLE_TAR = "bundle.tar"
T0 = time.time()
REPORT: dict[str, object] = {"steps": {}}


def log(msg: str) -> None:
    print(f"[gpu_kernel {time.time() - T0:7.0f} s] {msg}", flush=True)


def save_report() -> None:
    REPORT["elapsed_s"] = round(time.time() - T0, 1)
    tmp = WORK / ".relay-out.json.tmp"
    tmp.write_text(json.dumps(REPORT, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, WORK / "relay-out.json")


def step(
    name: str,
    cmd: list[str],
    timeout_s: float,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    grace_s: float = 300.0,
) -> bool:
    """Lance une commande, journal complet dans /kaggle/working/logs/<name>.log ; rend True si code 0.
    La commande a son propre groupe de processus. Au timeout, OU si le chef du groupe sort en laissant des descendants
    (processus parent mort avant ses enfants), tout le groupe est arrêté avant de rendre la main : rien n'écrit
    plus dans /tmp/relay quand `archive_run` s'exécute."""
    logs = WORK / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with (logs / f"{name}.log").open("w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            code = -9
        if group_alive(proc.pid):
            stop_group(proc, grace_s)
            code = code if code != 0 else -15  # descendants encore vivants : session non terminée proprement
    steps = REPORT["steps"]
    assert isinstance(steps, dict)
    steps[name] = {"code": code, "seconds": round(time.time() - t, 1)}
    log(f"{name} : code {code} en {time.time() - t:.0f} s")
    save_report()
    return code == 0


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop_group(proc: subprocess.Popen[bytes], grace_s: float) -> None:
    """SIGINT au groupe (arrêt propre : checkpoint final), `grace_s` de grâce, puis SIGKILL ; attend que le groupe
    soit vide (au plus 60 s après SIGKILL)."""
    for sig, wait_s in ((signal.SIGINT, grace_s), (signal.SIGKILL, 60.0)):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)
        end = time.time() + wait_s
        while time.time() < end:
            if proc.poll() is not None and not group_alive(proc.pid):
                log(f"groupe {proc.pid} arrêté ({sig.name})")
                return
            time.sleep(1.0)
    log(f"groupe {proc.pid} : processus encore présents après SIGKILL")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_bundle() -> tuple[dict[str, object], Path]:
    """Manifest et contenu du dataset monté (chemin exact du montage non vérifié : on parcourt /kaggle/input). Le
    contenu est `bundle.tar`, ou le dossier `bundle/` quand Kaggle a décompressé l'archive à l'import (mesuré)."""
    for manifest_path in sorted(INPUT.rglob(BUNDLE_MANIFEST)):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("run") != CONFIG["run"]:
            continue
        tar = manifest_path.parent / BUNDLE_TAR
        if tar.is_file():
            return manifest, tar
        folder = manifest_path.parent / Path(BUNDLE_TAR).stem
        if folder.is_dir() or manifest.get("fresh"):  # pack neuf : l'archive vide peut ne rien monter
            return manifest, folder
        raise SystemExit(f"ni {BUNDLE_TAR} ni {folder.name}/ à côté de {manifest_path}")
    raise SystemExit(f"aucun {BUNDLE_MANIFEST} du run {CONFIG['run']} sous {INPUT}")


def restore_bundle() -> dict[str, object]:
    manifest, src = find_bundle()
    if manifest.get("sha256") != CONFIG.get("bundle_sha256"):
        raise SystemExit(
            f"manifest inattendu : {manifest.get('sha256')} au lieu de {CONFIG.get('bundle_sha256')} : version du "
            "dataset périmée ?"
        )
    RELAY.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        sha = sha256_file(src)
        if sha != manifest["sha256"]:
            raise SystemExit(f"archive d'entrée {sha} différente du manifest {manifest['sha256']}")
        with tarfile.open(src) as tf:
            tf.extractall(RELAY, filter="data")  # refuse les chemins absolus et les liens sortants
    else:
        files = manifest.get("files")
        if manifest.get("fresh") and files == {}:  # pack neuf : Kaggle a pu ne rien monter d'une archive vide
            files = {}
        elif not isinstance(files, dict) or not files:
            raise SystemExit("archive décompressée par Kaggle et manifest sans empreintes par fichier")
        present = {p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file()}
        if present != set(files):
            raise SystemExit(f"fichiers du dataset différents du manifest : {sorted(present ^ set(files))[:5]}")
        for rel, want in files.items():
            if sha256_file(src / rel) != want:
                raise SystemExit(f"{rel} : empreinte différente du manifest")
            dst = RELAY / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / rel, dst)
    REPORT["start_sha256"] = manifest["sha256"]  # comparé par `kaggle_long.py sync` à l'empreinte du pack
    log(f"run restauré depuis {src} (itération {manifest.get('iteration')})")
    return manifest


def archive_run() -> None:
    """Archive runs/<run> et checkpoints/<run> (dernier checkpoint sain et instantanés) dans /kaggle/working."""
    run = str(CONFIG["run"])
    runs, cks = RELAY / "runs" / run, RELAY / "checkpoints" / run
    if not runs.is_dir() or not cks.is_dir():
        REPORT["bundle"] = None
        return
    tmp = WORK / f".{BUNDLE_TAR}.tmp"

    def no_temp(info: tarfile.TarInfo) -> tarfile.TarInfo | None:  # écritures interrompues : jamais archivées
        base = info.name.rsplit("/", 1)[-1]
        return None if base.endswith((".tmp", ".part", ".sync-tmp")) else info

    with tarfile.open(tmp, "w") as tf:
        tf.add(runs, arcname=f"runs/{run}", filter=no_temp)
        tf.add(cks, arcname=f"checkpoints/{run}", filter=no_temp)
    os.replace(tmp, WORK / BUNDLE_TAR)
    ckpts = sorted(p.name for p in cks.glob("ckpt_*.pt"))
    REPORT["bundle"] = {"file": BUNDLE_TAR, "sha256": sha256_file(WORK / BUNDLE_TAR), "checkpoints": ckpts}
    log(f"run archivé : {BUNDLE_TAR}, checkpoints {ckpts}")


def setup() -> dict[str, str]:
    py = sys.executable
    if not step("clone", ["git", "clone", "--quiet", str(CONFIG["repo"]), str(APP)], 300):
        raise SystemExit("clone du dépôt impossible")
    if not step("checkout", ["git", "-C", str(APP), "checkout", "--quiet", str(CONFIG["commit"])], 60):
        raise SystemExit(f"commit {CONFIG['commit']} introuvable (poussé ?)")
    step("pip", [py, "-m", "pip", "install", "-q", "cmake", "ninja", "pybind11", "pyyaml"], 600)
    meshes = APP / "vendor" / "collision_meshes"
    if not step("meshes", [py, str(APP / "scripts" / "fetch_meshes.py"), "--dest", str(meshes)], 300):
        raise SystemExit("meshes indisponibles")
    build = APP / "vendor" / "build"
    try:
        jobs = len(os.sched_getaffinity(0))
    except AttributeError:
        jobs = os.cpu_count() or 1
    cmd = [py, str(APP / "scripts" / "build_rocketgpu.py"), "--sha", RG141, "--patch", str(APP / RG141_PATCH)]
    cmd += ["--src", str(APP / "vendor" / "src" / "RocketGPU-141"), "--out", str(build), "--meshes", str(meshes)]
    cmd += ["--jobs", str(jobs), "--variant", "cuda", "--cuda-arch", "75", "--suffix", "sm75p"]
    if not step("build_rocketgpu_cuda", cmd, 2700):
        raise SystemExit("build RocketGPU CUDA en échec")
    env = dict(os.environ)
    env["ROCKETGPU_PY_DIR"] = str(build / "rocketgpu-cuda-sm75p" / "python")
    env["ROCKETGPU_COLLISION_MESH_DIR"] = str(meshes)
    env["PYTHONIOENCODING"] = "utf-8"
    versions = subprocess.run(
        [
            py,
            "-c",
            "import torch,numpy,sys;print(sys.version.split()[0],torch.__version__,numpy.__version__,"
            "torch.cuda.is_available(),torch.cuda.device_count())",
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    REPORT["versions"] = versions
    log(f"python, torch, numpy, cuda, n_gpu : {versions}")
    return env


def main() -> int:
    if not CONFIG:
        print("CONFIG vide : ce modèle doit être rendu par scripts/kaggle_long.py --run gco_mm_s0", file=sys.stderr)
        return 2
    WORK.mkdir(parents=True, exist_ok=True)
    REPORT.update({"run": CONFIG["run"], "commit": CONFIG["commit"], "smoke": bool(CONFIG["smoke"]), "status": "setup"})
    save_report()
    py = sys.executable
    try:
        env = setup()
        train = [py, "scripts/train_gpu.py", "--run-root", str(RELAY / "runs")]
        train += ["--ckpt-root", str(RELAY / "checkpoints")]
        smoke = [*train, *SMOKE_ARGS, "--run-root", str(WORK / "smoke_runs"), "--ckpt-root", str(WORK / "smoke_ckpt")]
        if CONFIG["smoke"]:
            ok = step("smoke", smoke, 1800, cwd=APP, env=env)
            REPORT["status"] = "smoke_ok" if ok else "smoke_failed"
            return 0
        # Smoke préalable sur le même commit et le même matériel (règle 5 de CLAUDE.md), décompté de la session.
        if not step("smoke", smoke, 1800, cwd=APP, env=env):
            raise SystemExit("smoke préalable en échec : session d'entraînement non lancée")
        REPORT["preflight_smoke"] = "ok"
        manifest = restore_bundle()
        REPORT["start_iteration"] = manifest.get("iteration")
        margin_s = float(str(CONFIG["margin_s"]))
        hours = (float(str(CONFIG["session_s"])) - (time.time() - T0) - margin_s) / 3600.0
        if hours <= 0.05:
            raise SystemExit(f"plus assez de temps pour une session ({hours:.2f} h)")
        REPORT["max_hours"] = round(hours, 3)
        REPORT["status"] = "training"
        save_report()
        args = CONFIG["train_args"]
        assert isinstance(args, list)
        cmd = [*train, *[str(x) for x in args], "--max-hours", f"{hours:.3f}"]
        if CONFIG.get("max_iterations"):  # mode essai : reprise réelle, quelques itérations seulement
            cmd += ["--stop-at", str(CONFIG["max_iterations"])]
        ok = step("train_gpu", cmd, hours * 3600.0 + margin_s / 2, cwd=APP, env=env, grace_s=min(300.0, margin_s / 4))
        REPORT["status"] = "paused" if ok else "run_failed"
        return 0
    except SystemExit as e:
        REPORT["status"] = "error"
        REPORT["error"] = str(e)
        log(f"erreur : {e}")
        return 0  # statut dans relay-out.json ; code 0 pour que Kaggle garde les sorties (non vérifié sinon)
    finally:
        if not CONFIG.get("smoke"):
            try:
                archive_run()
            except Exception as e:  # le rapport doit être écrit quoi qu'il arrive
                REPORT["archive_error"] = repr(e)
        with contextlib.suppress(OSError):  # disque plein : le journal du kernel garde la trace
            save_report()


if __name__ == "__main__":
    sys.exit(main())
