"""Kernel Kaggle « sonde » (≤ 40 min) : matériel réel de la session, débit RocketSim, build et débit RocketGPU.

Généré par `scripts/kaggle_probe.py`, qui remplace EMBEDDED par le source de nos scripts (benchmark, meshes, build
RocketGPU) et COMMIT par le commit git local. Aucune donnée privée, aucun secret. Sortie : <WORK>/probe.json et
les rapports JSON du benchmark dans <WORK>/bench/, avec WORK = /kaggle/working sur Kaggle, /content sur Colab,
sinon le dossier courant. Le même fichier s'exécute tel quel dans une cellule Colab : `!python rlgco_probe.py`.
Parties (`--parts`, ordre conservé) : `rg_cuda` (build + bench RocketGPU CUDA), `rocketsim` (bench RocketSim),
`rg_cpu` (build + bench RocketGPU CPU). Défaut : `rg_cuda,rocketsim,rg_cpu` si un GPU est visible, sinon
`rocketsim,rg_cpu`. Exemples Colab : T4 → `!python rlgco_probe.py --parts rg_cuda` ;
TPU v5e-1 → `!python rlgco_probe.py --parts rocketsim,rg_cpu`.
Partie `t4` (ADR-015, P0 + P1) : RocketGPU 1.4.1 + correctif maison sm_75, build CUDA, banc 1v1/2v2/3v3, parité CPU ↔
CUDA ; en dernier, si le budget le permet, compilation de la 1.4.1 sans correctif (diagnostic).
Partie `p2` (ADR-015) : même build CUDA, archivé dans <WORK>/rocketgpu-cuda-sm75p.tar.gz, puis banc de bout en bout
`scripts/bench_gpu_e2e.py` (env torch sur RocketGPU CUDA + PPO fp16) sur 1 et 2 T4, en 1v1, 2v2 et 3v3.
Verdict `ok` : installation et meshes, plus le benchmark RocketSim s'il est demandé. RocketGPU : `ok_rocketgpu`.
"""

from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

EMBEDDED: dict[str, str] = {}  # remplacé au build : {"scripts/benchmark_sim.py": "...", ...}
COMMIT = "__COMMIT__"
ACCELERATOR = "__ACCELERATOR__"


def _work_dir() -> Path:
    for cand in (Path("/kaggle/working"), Path("/content")):
        if cand.is_dir():
            return cand
    return Path.cwd()


WORK = _work_dir()
PLATFORM = "kaggle" if str(WORK).startswith("/kaggle") else "colab" if str(WORK) == "/content" else "autre"
APP = Path("/tmp/rlgco")  # hors de WORK : meshes, sources et binaires tiers ne font pas partie des sorties
T0 = time.time()
BUDGET_S = 40 * 60
BENCH_S = 15
REQUIRED = ("pip_install", "meshes", "bench_rocketsim")


def run(cmd: str, timeout: int = 120) -> dict[str, object]:
    """Commande shell dans son propre groupe de processus : au timeout, tout le groupe est tué (cmake, ninja, nvcc
    gardent sinon le pipe ouvert et bloquent bien au-delà du timeout)."""
    t = time.time()
    proc = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )
    try:
        stdout, _ = proc.communicate(timeout=timeout)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, _ = proc.communicate()
        code = -1
    text = (stdout or "").strip()
    out: dict[str, object] = {"code": code, "out": (f"timeout {timeout}s\n" if code == -1 else "") + text[-6000:]}
    out["full"] = text  # journal complet, écrit dans <WORK>/logs/ par step() puis retiré de probe.json
    out["seconds"] = round(time.time() - t, 1)
    out["cmd"] = cmd
    return out


def error_lines(text: str, limit: int = 40) -> list[str]:
    """Premières lignes d'erreur du compilateur ou de CMake (le traceback Python final les masque sinon)."""
    keys = ("error", "Error", "ERROR", "fatal", "undefined reference", "does not match", "FAILED:")
    return [line[:300] for line in text.splitlines() if any(k in line for k in keys)][:limit]


def sh(cmd: str, timeout: int = 120) -> str:
    return str(run(cmd, timeout)["out"])


def remaining() -> int:
    return int(BUDGET_S - (time.time() - T0))


def py_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in ("numpy", "torch", "jax", "jaxlib", "torch_xla", "libtpu", "rocketsim", "cmake", "ninja", "pybind11"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "absent"
    return out


PARTS = ("rg_cuda", "rg_cuda12", "cuda_archs", "rocketsim", "rg_cpu", "t4", "p2", "p3", "p3l")
RG141 = "506bb8ab02909beedaab4cf6e510e1b59254e197"  # RocketGPU 1.4.1
RG141_PATCH = "kaggle/probe/patches/rocketgpu-1.4.1-sm75-assume-aligned.patch"
T4_ARENAS = (1024, 4096, 16384)
T4_TEAMS = (1, 2, 3)
# Configurations du banc P2 : (nom, arguments). Ordre : la plus informative d'abord (le budget peut manquer).
P2_CONFIGS = (
    ("1v1_4096_same", "--team-size 1 --envs 4096"),
    ("1v1_4096_gpu1", "--team-size 1 --envs 4096 --learner-device cuda:1"),
    ("1v1_4096_overlap", "--team-size 1 --envs 4096 --learner-device cuda:1 --overlap"),
    ("3v3_4096_overlap", "--team-size 3 --envs 4096 --learner-device cuda:1 --overlap"),
    ("2v2_4096_overlap", "--team-size 2 --envs 4096 --learner-device cuda:1 --overlap"),
    ("1v1_16384_overlap", "--team-size 1 --envs 16384 --learner-device cuda:1 --overlap"),
    ("3v3_16384_overlap", "--team-size 3 --envs 16384 --learner-device cuda:1 --overlap --steps 16"),
    (
        "1v1_4096_overlap_w1024",
        "--team-size 1 --envs 4096 --learner-device cuda:1 --overlap --pi-width 1024 --v-width 1024",
    ),
    ("1v1_4096_same_fp32", "--team-size 1 --envs 4096 --amp none"),
)
# Sonde P3 (ADR-016) : boucle complète `scripts/train_gpu.py` (obs v2, attention, self-play à voies, 3 modes mêlés).
# Mélange par défaut : nombres d'agents égaux par mode (2 048 × 2, 1 024 × 4, 683 × 6). Ordre : la plus informative
# d'abord ; chaque config a un plafond d'itérations et de temps.
P3_MIX = "--arenas 1:2048,2:1024,3:683"
P3_RESUME = "--name resume_cuda --arenas 1:256,2:128,3:86 --learner-device cuda:1 --overlap --iters 6"
P3_CONFIGS = (  # learner allégé par défaut (ADR-016 D8) ; `--name` en fin d'arguments remplace le nom de l'étape
    ("mix_overlap", f"{P3_MIX} --learner-device cuda:1 --overlap --iters 40"),
    ("1v1_4096_overlap", "--arenas 1:4096,2:0,3:0 --learner-device cuda:1 --overlap --iters 40"),
    ("mix2x_overlap", "--arenas 1:4096,2:2048,3:1366 --learner-device cuda:1 --overlap --iters 25"),
    ("mix_overlap_tok64", f"{P3_MIX} --learner-device cuda:1 --overlap --iters 30 --tok-width 64"),
    # Reprise sur CUDA (générateur device, arènes remises au kickoff) : même run, deuxième lancement.
    ("resume_a", f"{P3_RESUME} --checkpoint-every-s 0"),
    ("resume_b", f"{P3_RESUME} --checkpoint-every-s 0"),
)
# Sonde P3l (ADR-016 D8) : learner seul sur cuda:1, lot synthétique au format P3 (aucun build RocketGPU).
P3L_CONFIGS = (
    ("base", ""),
    ("v128", "--value-width 128"),
    ("tok128", "--tok-width 128"),
    ("tok128_v128", "--tok-width 128 --value-width 128"),
    ("tok64_v128", "--tok-width 64 --value-width 128"),
    ("base_compile", "--compile"),
    ("tok128_v128_compile", "--tok-width 128 --value-width 128 --compile"),
    ("base_epochs1", "--epochs 1"),
    ("base_mb131k", "--minibatch 131072"),
)
DIAG_MIN_S = 15 * 60  # budget restant minimal pour la compilation diagnostique sans correctif
CUDA_ARCHS = ("75", "80", "86", "89", "90", "120")  # T4, A100, RTX 30xx, RTX 40xx/L4, H100, RTX 50xx
CUDA_OBJECT = "CMakeFiles/rocketgpu.dir/src/rocketgpu_cuda.cu.o"
DEFAULT_PARTS = "__PARTS__"  # remplacé au build (kaggle_probe.py --parts) ; un kernel Kaggle ne reçoit pas d'arguments
DEFAULT_BUDGET_MIN = 40  # remplacé au build (kaggle_probe.py --budget-min)
CUDA12 = "12.9"
CUDA12_INSTALL = (
    "wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb"
    " -O /tmp/cuda-keyring.deb && dpkg -i /tmp/cuda-keyring.deb && apt-get update -q"
    " && DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends"
    " cuda-nvcc-12-9 cuda-cudart-dev-12-9 cuda-cccl-12-9"
)


def parse_parts(argv: list[str], has_gpu: bool) -> tuple[list[str], int]:
    """`--parts a,b` (ordre conservé) et `--budget-min N`. Par défaut : la partie GPU d'abord quand un GPU est
    visible (sinon elle passe après les étapes CPU et peut manquer de budget sur une machine à 2 cœurs)."""
    import argparse

    default = DEFAULT_PARTS if DEFAULT_PARTS != "__PARTS__" else "auto"
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=default, help=f"auto ou liste parmi {','.join(PARTS)}")
    ap.add_argument("--budget-min", type=int, default=DEFAULT_BUDGET_MIN)
    a = ap.parse_args(argv)
    if a.parts == "auto":
        parts = ["rg_cuda", "rocketsim", "rg_cpu"] if has_gpu else ["rocketsim", "rg_cpu"]  # rg_cuda12 : sur demande
    else:
        parts = [p.strip() for p in a.parts.split(",") if p.strip()]
        unknown = [p for p in parts if p not in PARTS]
        if unknown:
            raise SystemExit(f"parties inconnues : {unknown} (choix : {PARTS})")
    return parts, a.budget_min * 60


def main() -> int:
    global BUDGET_S
    has_gpu = run("nvidia-smi -L")["code"] == 0
    parts, BUDGET_S = parse_parts(sys.argv[1:], has_gpu)
    start = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    report: dict[str, object] = {"commit": COMMIT, "accelerator": ACCELERATOR, "platform": PLATFORM, "start": start}
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = os.cpu_count() or 1
    gpu = sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv")
    report["system"] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "sched_affinity": affinity,
        "nproc": sh("nproc"),
        "lscpu": sh("lscpu"),
        "free_g": sh("free -g"),
        "df_working": sh(f"df -h {WORK}"),
        "tpu_env": sh("env | grep -i -E '^(TPU|COLAB_TPU|XRT)' | cut -c1-120"),
        "nvidia_smi": gpu,
        "nvcc": sh("nvcc --version || ls /usr/local/cuda*/bin/nvcc"),
        "gcc": sh("g++ --version | head -1"),
        "cgroup_cpu_max": sh("cat /sys/fs/cgroup/cpu.max"),
    }
    report["versions_before"] = py_versions()
    report["jax_devices"] = sh(f"{sys.executable} -c 'import jax; print(jax.devices())'", timeout=180)

    for rel, src in EMBEDDED.items():
        p = APP / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")
    py = sys.executable
    scripts = APP / "scripts"
    meshes = APP / "vendor" / "collision_meshes"
    bench = f"{py} {scripts / 'benchmark_sim.py'} --meshes {meshes} --out {WORK / 'bench'} --seconds {BENCH_S}"
    steps: dict[str, dict[str, object]] = {}
    rg_ok: dict[str, object] = {"cpu": "non tenté", "cuda": "non tenté"}

    def save() -> None:
        """Écrit probe.json après chaque étape : un kernel tué par Kaggle laisse quand même ses résultats partiels."""
        report["steps"] = steps
        required = REQUIRED if "rocketsim" in parts else REQUIRED[:2]
        report["ok"] = all(steps.get(n, {}).get("code") == 0 for n in required)
        report["ok_rocketgpu"] = rg_ok
        report["elapsed_s"] = round(time.time() - T0, 1)
        (WORK / "probe.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    def step(name: str, cmd: str, timeout: int) -> bool:
        if remaining() < 60:
            steps[name] = {"code": -2, "out": "budget épuisé, étape sautée", "cmd": cmd}
        else:
            steps[name] = run(cmd, timeout=min(timeout, remaining()))
            full = str(steps[name].pop("full", ""))
            logs = WORK / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            (logs / f"{name}.log").write_text(full, encoding="utf-8")
            if steps[name]["code"] != 0:
                steps[name]["errors"] = error_lines(full)
        print(f"== {name} (code {steps[name]['code']}, {steps[name].get('seconds')} s)", flush=True)
        for line in steps[name].get("errors", []):  # type: ignore[union-attr]
            print("   ", line, flush=True)
        save()
        return steps[name]["code"] == 0

    report["parts"] = parts
    ok = step("pip_install", f"{py} -m pip install -q rocketsim==2.2.1 cmake ninja pybind11", 600)
    report["versions_after"] = py_versions()
    ok = step("meshes", f"{py} {scripts / 'fetch_meshes.py'} --dest {meshes}", 120) and ok
    build = f"{py} {scripts / 'build_rocketgpu.py'} --src {APP / 'vendor/src/RocketGPU'} --out {APP / 'vendor/build'}"

    def part_rocketsim() -> None:
        procs = ",".join(map(str, sorted({1, 2, 4, max(1, affinity // 2), affinity, affinity * 2})))
        step("bench_rocketsim", f"{bench} --procs {procs}", 600)
        step("bench_rocketsim_multistep", f"{bench} --procs 1 --arenas 256 --engine multi_step", 120)

    def part_rg_cpu() -> None:
        rg_ok["cpu"] = False
        if step("build_rocketgpu_cpu", f"{build} --variant cpu", remaining()):
            env = f"ROCKETGPU_PY_DIR={APP / 'vendor/build/rocketgpu-cpu/python'}"
            rg_ok["cpu"] = all(
                step(f"bench_rocketgpu_cpu_{n}", f"{env} {bench} --procs 1 --arenas {n} --engine rocketgpu", 120)
                for n in (1024, 4096)
            )

    def part_rg_cuda() -> None:
        if not has_gpu:
            rg_ok["cuda"] = "pas de GPU"
            return
        rg_ok["cuda"] = False
        if step("build_rocketgpu_cuda", f"{build} --variant cuda", remaining()):
            env = f"ROCKETGPU_PY_DIR={APP / 'vendor/build/rocketgpu-cuda/python'}"
            rg_ok["cuda"] = all(
                step(f"bench_rocketgpu_cuda_{n}", f"{env} {bench} --procs 1 --arenas {n} --engine rocketgpu", 180)
                for n in (4096, 16384)
            )

    def part_rg_cuda12() -> None:
        """Toolkit CUDA 12.9 installé par apt (dépôt officiel NVIDIA, Ubuntu 24.04) à côté du CUDA de l'image :
        contourne l'échec de cicc (CUDA 13.0, sm_75) constaté le 2026-11-11."""
        if not has_gpu:
            rg_ok["cuda12"] = "pas de GPU"
            return
        rg_ok["cuda12"] = False
        nvcc12 = Path(f"/usr/local/cuda-{CUDA12}/bin/nvcc")
        if not step("install_cuda12", CUDA12_INSTALL, 900) or not nvcc12.exists():
            return
        tag = "cu12"
        if step("build_rocketgpu_cuda12", f"{build} --variant cuda --nvcc {nvcc12} --suffix {tag}", remaining()):
            env = f"ROCKETGPU_PY_DIR={APP / f'vendor/build/rocketgpu-cuda-{tag}/python'}"
            rg_ok["cuda12"] = all(
                step(f"bench_rocketgpu_cuda12_{n}", f"{env} {bench} --procs 1 --arenas {n} --engine rocketgpu", 180)
                for n in (4096, 16384)
            )

    def part_cuda_archs() -> None:
        """Compilation seule de l'objet CUDA pour plusieurs architectures, sans GPU requis (session CPU possible) :
        isole si l'échec NVVM du 2026-11-11 est propre à sm_75."""
        nvcc12 = Path(f"/usr/local/cuda-{CUDA12}/bin/nvcc")
        if not nvcc12.exists() and not step("install_cuda12", CUDA12_INSTALL, 900):
            rg_ok["cuda_archs"] = "toolkit CUDA 12 non installé"
            return
        results: dict[str, bool] = {}
        rg_ok["cuda_archs"] = results
        for arch in CUDA_ARCHS:
            cmd = (
                f"{build} --variant cuda --nvcc {nvcc12} --cuda-arch {arch} --suffix cu12-sm{arch}"
                f" --target {CUDA_OBJECT}"
            )
            results[f"sm_{arch}"] = step(f"compile_cuda12_sm{arch}", cmd, 900)

    def part_t4() -> None:
        """P0 + P1 (ADR-015) : build CUDA sm_75 de RocketGPU 1.4.1 corrigé, banc multi-modes, parité CPU ↔ CUDA."""
        if not has_gpu:
            rg_ok["t4"] = "pas de GPU"
            return
        res: dict[str, object] = {"build_cuda": False}
        rg_ok["t4"] = res
        patch = APP / RG141_PATCH
        b141 = f"{build} --sha {RG141} --patch {patch} --src {APP / 'vendor/src/RocketGPU-141'} --jobs {affinity}"
        if not step("t4_build_cuda", f"{b141} --variant cuda --cuda-arch 75 --suffix sm75p", remaining()):
            return
        res["build_cuda"] = True
        cuda_env = f"ROCKETGPU_PY_DIR={APP / 'vendor/build/rocketgpu-cuda-sm75p/python'}"

        def outcome(name: str) -> object:
            """True / False (échec réel) / "expiré" / "sauté" : un timeout ne se lit pas comme un échec."""
            code = steps[name]["code"]
            return True if code == 0 else {-1: "expiré", -2: "sauté"}.get(code, False)

        # Parité d'abord (petite charge) : un banc 16 384 arènes qui sature la T4 ne doit pas la priver de budget.
        par = f"{py} {scripts / 'rg_backend_parity.py'}"
        out = WORK / "parity"
        out.mkdir(parents=True, exist_ok=True)
        for ts in (1, 3):
            res[f"parity_{ts}v{ts}"] = "non tenté"
        if step("t4_build_cpu", f"{b141} --variant cpu --suffix v141", remaining()):
            cpu_env = f"ROCKETGPU_PY_DIR={APP / 'vendor/build/rocketgpu-cpu-v141/python'}"
            for ts in (1, 3):
                rec = f"record --team-size {ts} --meshes {meshes}"
                ok_c = step(f"t4_parity_cpu_{ts}", f"{cpu_env} {par} {rec} --out {out / f'cpu_{ts}.npz'}", 300)
                ok_g = step(f"t4_parity_cuda_{ts}", f"{cuda_env} {par} {rec} --out {out / f'cuda_{ts}.npz'}", 300)
                res[f"parity_{ts}v{ts}"] = False
                if ok_c and ok_g:
                    cmp_cmd = (
                        f"{par} compare {out / f'cpu_{ts}.npz'} {out / f'cuda_{ts}.npz'} > {out / f'cmp_{ts}.json'}"
                    )
                    step(f"t4_parity_cmp_{ts}", cmp_cmd, 120)
                    res[f"parity_{ts}v{ts}"] = outcome(f"t4_parity_cmp_{ts}")
        else:
            res["parity_1v1"] = res["parity_3v3"] = "build CPU en échec"
        # Bancs par taille croissante ; après un échec, les tailles supérieures du même mode sont sautées.
        for ts in T4_TEAMS:
            for n in T4_ARENAS:
                name = f"t4_bench_{ts}v{ts}_{n}"
                cmd = f"{cuda_env} {bench} --procs 1 --arenas {n} --engine rocketgpu --team-size {ts}"
                step(name, cmd, 300)
                res[name] = outcome(name)
                if res[name] is not True:
                    break
        if remaining() > DIAG_MIN_S:  # diagnostic : la 1.4.1 sans correctif compile-t-elle pour sm_75 ?
            diag = (
                f"{build} --sha {RG141} --src {APP / 'vendor/src/RocketGPU-141-raw'} --jobs {affinity}"
                f" --variant cuda --cuda-arch 75 --suffix sm75raw --target rocketgpu"
            )
            step("t4_diag_unpatched", diag, remaining() - 60)
            res["diag_unpatched_compiles"] = outcome("t4_diag_unpatched")
        else:
            res["diag_unpatched_compiles"] = "sauté (budget)"

    def part_p2() -> None:
        """P2 (ADR-015) : build CUDA sm_75 corrigé, archive réutilisable, banc de bout en bout sur 1 et 2 T4."""
        if not has_gpu:
            rg_ok["p2"] = "pas de GPU"
            return
        res: dict[str, object] = {"build_cuda": False}
        rg_ok["p2"] = res
        patch = APP / RG141_PATCH
        b141 = f"{build} --sha {RG141} --patch {patch} --src {APP / 'vendor/src/RocketGPU-141'} --jobs {affinity}"
        if not step("p2_build_cuda", f"{b141} --variant cuda --cuda-arch 75 --suffix sm75p", remaining()):
            return
        res["build_cuda"] = True
        built = APP / "vendor/build/rocketgpu-cuda-sm75p"
        step("p2_archive", f"tar -czf {WORK / 'rocketgpu-cuda-sm75p.tar.gz'} -C {built} python build_info.json", 120)
        env = f"RLGCO_COMMIT={COMMIT} ROCKETGPU_PY_DIR={built / 'python'} ROCKETGPU_COLLISION_MESH_DIR={meshes}"
        # Parité de l'env torch CPU ↔ CUDA (lecture des tuiles, resets device) avant de croire les débits.
        par = f"{py} {scripts / 'rg_backend_parity.py'}"
        out = WORK / "parity_env"
        out.mkdir(parents=True, exist_ok=True)
        res["env_parity"] = "build CPU en échec"
        if step("p2_build_cpu", f"{b141} --variant cpu --suffix v141", 600):  # 95 s mesurés (t4_probe_p0p1)
            cpu_py = APP / "vendor/build/rocketgpu-cpu-v141/python"
            cpu_env = f"ROCKETGPU_PY_DIR={cpu_py} ROCKETGPU_COLLISION_MESH_DIR={meshes}"
            res["env_parity"] = "voir env_parity_1v1 et env_parity_3v3"
            for ts in (1, 3):
                rec = f"record-env --team-size {ts} --meshes {meshes}"
                ok_c = step(f"p2_env_cpu_{ts}", f"{cpu_env} {par} {rec} --out {out / f'cpu_{ts}.npz'}", 240)
                ok_g = step(f"p2_env_cuda_{ts}", f"{env} {par} {rec} --out {out / f'cuda_{ts}.npz'}", 240)
                if ok_c and ok_g:
                    cmp_cmd = (
                        f"{par} compare-env {out / f'cpu_{ts}.npz'} {out / f'cuda_{ts}.npz'} > {out / f'cmp_{ts}.json'}"
                    )
                    res[f"env_parity_{ts}v{ts}"] = step(f"p2_env_cmp_{ts}", cmp_cmd, 120)
        e2e = f"{py} {scripts / 'bench_gpu_e2e.py'} --iters 8 --warmup 2 --out {WORK / 'bench_e2e'}"
        for name, extra in P2_CONFIGS:
            step(f"p2_{name}", f"{env} {e2e} {extra}", 300)
            code = steps[f"p2_{name}"]["code"]
            res[name] = True if code == 0 else {-1: "expiré", -2: "sauté"}.get(int(code), False)  # type: ignore[call-overload]

    def part_p3() -> None:
        """P3 (ADR-016) : build CUDA sm_75 corrigé puis débit de la boucle d'entraînement complète sur 2 T4."""
        if not has_gpu:
            rg_ok["p3"] = "pas de GPU"
            return
        res: dict[str, object] = {"build_cuda": False}
        rg_ok["p3"] = res
        patch = APP / RG141_PATCH
        b141 = f"{build} --sha {RG141} --patch {patch} --src {APP / 'vendor/src/RocketGPU-141'} --jobs {affinity}"
        if not step("p3_build_cuda", f"{b141} --variant cuda --cuda-arch 75 --suffix sm75p", remaining()):
            return
        res["build_cuda"] = True
        built = APP / "vendor/build/rocketgpu-cuda-sm75p"
        env = f"ROCKETGPU_PY_DIR={built / 'python'} ROCKETGPU_COLLISION_MESH_DIR={meshes}"
        train = (
            f"{py} {scripts / 'train_gpu.py'} --run-root {WORK / 'p3_runs'} --ckpt-root {APP / 'p3_ckpt'}"
            " --checkpoint-every-s 1e9 --snapshot-every 10 --refresh-every 5"
        )
        for name, extra in P3_CONFIGS:
            step(f"p3_{name}", f"{env} {train} --name {name} {extra}", 420)
            code = steps[f"p3_{name}"]["code"]
            res[name] = True if code == 0 else {-1: "expiré", -2: "sauté"}.get(int(code), False)  # type: ignore[call-overload]

    def part_p3l() -> None:
        """P3l (ADR-016 D8) : variantes allégées du learner, temps d'une mise à jour sur T4, sans simulateur."""
        if not has_gpu:
            rg_ok["p3l"] = "pas de GPU"
            return
        res: dict[str, object] = {}
        rg_ok["p3l"] = res
        bench = f"RLGCO_COMMIT={COMMIT} {py} {scripts / 'bench_learner_gpu.py'} --out {WORK / 'bench_learner'}"
        for name, extra in P3L_CONFIGS:
            step(f"p3l_{name}", f"{bench} --name {name} {extra}", 300)
            code = steps[f"p3l_{name}"]["code"]
            res[name] = True if code == 0 else {-1: "expiré", -2: "sauté"}.get(int(code), False)  # type: ignore[call-overload]

    runners = {
        "p3l": part_p3l,
        "p3": part_p3,
        "p2": part_p2,
        "t4": part_t4,
        "cuda_archs": part_cuda_archs,
        "rg_cuda": part_rg_cuda,
        "rg_cuda12": part_rg_cuda12,
        "rocketsim": part_rocketsim,
        "rg_cpu": part_rg_cpu,
    }
    if ok:
        for name in parts:
            runners[name]()

    save()
    summary = {"ok": report["ok"], "ok_rocketgpu": rg_ok, "accelerator": ACCELERATOR, "elapsed_s": report["elapsed_s"]}
    print(json.dumps(summary))
    for name, st in steps.items():
        print(f"== {name} (code {st['code']})")
        print(st["out"])
    return 0 if report["ok"] else 1  # échec visible dans `kaggle kernels status`


if __name__ == "__main__":
    sys.exit(main())
