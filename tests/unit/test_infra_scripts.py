"""Tests des scripts d'infra Phase 2 : meshes, benchmark sim, sonde Kaggle."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(rel: str) -> ModuleType:
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


fetch = load("scripts/fetch_meshes.py")
bench = load("scripts/benchmark_sim.py")
probe = load("scripts/kaggle_probe.py")


def test_git_blob_sha_matches_git() -> None:
    # Valeurs de référence : `git hash-object` d'un fichier vide et de "hello\n".
    assert fetch.git_blob_sha(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert fetch.git_blob_sha(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_aggregate_uses_slowest_worker() -> None:
    res = [
        {"env_steps": 100, "elapsed_s": 1.0, "goals": 1, "resets": 1, "min_car_z": 17.0},
        {"env_steps": 300, "elapsed_s": 2.0, "goals": 0, "resets": 0, "min_car_z": 15.0},
    ]
    row = bench.aggregate(res, tick_skip=8)
    assert row["env_steps"] == 400
    assert row["env_sps"] == 200.0
    assert row["agent_sps"] == 400.0
    assert row["ticks_per_s"] == 1600.0
    assert row["goals"] == 1
    assert row["min_car_z"] == 15.0


def test_aggregate_uses_union_window_when_workers_are_staggered() -> None:
    # Régression (revue 2026-11-10) : deux workers de 1 s décalés de 1 s ne tournent jamais en même temps ;
    # le débit concurrent doit diviser par la fenêtre réelle (2 s), pas par la durée d'un worker (1 s).
    res = [
        {"env_steps": 100, "elapsed_s": 1.0, "t_start": 10.0, "t_end": 11.0, "goals": 0, "min_car_z": 17.0},
        {"env_steps": 100, "elapsed_s": 1.0, "t_start": 11.0, "t_end": 12.0, "goals": 0, "min_car_z": 17.0},
    ]
    row = bench.aggregate(res, tick_skip=8)
    assert row["wall_s"] == 2.0
    assert row["env_sps"] == 100.0


@pytest.mark.skipif(not (ROOT / "vendor/collision_meshes/soccar").is_dir(), reason="meshes absents")
def test_worker_runs_and_cars_stay_above_floor() -> None:
    pytest.importorskip("RocketSim")
    for engine in ("step", "multi_step"):
        r = bench.worker((0, 0.5, 2, 8, 300.0, str(ROOT / "vendor/collision_meshes"), engine))
        assert r["env_steps"] > 0
        assert r["min_car_z"] > 0  # sous le sol ⇒ meshes non chargés


def test_worker_rejects_unknown_engine() -> None:
    with pytest.raises(ValueError):
        bench.worker((0, 0.1, 1, 8, 300.0, "x", "gpu"))


def test_probe_metadata_t4_and_tpu() -> None:
    t4 = probe.metadata("alice-1", "t4")
    tpu = probe.metadata("alice-1", "tpu")
    assert t4["id"] == "alice-1/rlgco-probe-t4"
    assert t4["machine_shape"] == "NvidiaTeslaT4" and t4["enable_gpu"] == "true"
    assert tpu["machine_shape"] == "TpuV5E8" and tpu["enable_gpu"] == "false"
    assert tpu["enable_tpu"] == "true" and t4["enable_tpu"] == "false"
    assert t4["is_private"] == "true" and t4["enable_internet"] == "true"
    for bad in ("Alice", "a/b", "", "x" * 60):
        with pytest.raises(ValueError):
            probe.metadata(bad, "t4")


def test_probe_kernel_renders_and_compiles() -> None:
    src = probe.render_kernel("abc1234", "TpuV5E8")
    compile(src, "probe_kernel.py", "exec")
    assert '"abc1234"' in src and '"TpuV5E8"' in src
    line = next(s for s in src.splitlines() if s.startswith("EMBEDDED: dict[str, str] = "))
    embedded, _ = json.JSONDecoder().raw_decode(line.split(" = ", 1)[1])
    assert set(embedded) == set(probe.EMBED)
    assert "def worker" in embedded["scripts/benchmark_sim.py"]


def test_probe_kernel_has_no_secret_reference() -> None:
    src = probe.render_kernel("abc1234", "NvidiaTeslaT4").lower()
    for needle in ("access_token", "kaggle.json", "kaggle_api_token", "kaggle_key"):
        assert needle not in src


@pytest.mark.skipif(
    not (Path(bench.RG_PY_DIR).is_dir() and (ROOT / "vendor/collision_meshes/soccar").is_dir()),
    reason="build RocketGPU local ou meshes absents",
)
def test_rocketgpu_worker_runs_and_cars_stay_above_floor() -> None:
    r = bench.worker((0, 0.5, 8, 8, 300.0, str(ROOT / "vendor/collision_meshes"), "rocketgpu"))
    assert r["env_steps"] > 0 and r["env_steps"] % 8 == 0
    assert r["min_car_z"] > 0


build_rg = load("scripts/build_rocketgpu.py")


def test_rocketgpu_cmake_args_cpu_pgo_windows() -> None:
    args = build_rg.cmake_args(
        Path("src"), Path("b"), variant="cpu", pgo="USE", profile=Path("p/q"), portable=False, python="py", windows=True
    )
    assert "-DROCKETGPU_USE_CUDA=OFF" in args and "-DROCKETGPU_NATIVE_ARCH=ON" in args
    assert "-DCMAKE_CXX_COMPILER=g++" in args
    assert "-DROCKETGPU_PGO=USE" in args and "-DROCKETGPU_PGO_PROFILE=p/q" in args
    assert "-DROCKETGPU_BUILD_PYTHON=ON" in args and "-DPython_EXECUTABLE=py" in args


def test_rocketgpu_cmake_args_cuda_linux_portable() -> None:
    args = build_rg.cmake_args(
        Path("src"), Path("b"), variant="cuda", pgo="OFF", profile=None, portable=True, python="py", windows=False
    )
    assert "-DROCKETGPU_USE_CUDA=ON" in args and "-DROCKETGPU_NATIVE_ARCH=OFF" in args
    assert not any(a.startswith("-DROCKETGPU_PGO") for a in args)
    assert "-DCMAKE_CXX_COMPILER=g++" not in args


@pytest.mark.parametrize(
    ("variant", "pgo", "profile"),
    [("gpu", "OFF", None), ("cuda", "USE", Path("p")), ("cpu", "GENERATE", None), ("cpu", "ON", Path("p"))],
)
def test_rocketgpu_cmake_args_rejects_bad_combinations(variant: str, pgo: str, profile: Path | None) -> None:
    with pytest.raises(ValueError):
        build_rg.cmake_args(
            Path("s"), Path("b"), variant=variant, pgo=pgo, profile=profile, portable=False, python="py", windows=False
        )


def test_pinned_shas_are_full_length() -> None:
    assert len(build_rg.PINNED_SHA) == 40 and len(fetch.PINNED_SHA) == 40


def test_rocketgpu_cmake_args_cuda_compiler_only_for_cuda() -> None:
    kw = {
        "pgo": "OFF",
        "profile": None,
        "portable": False,
        "python": "py",
        "windows": False,
        "cuda_compiler": "/c/nvcc",
    }
    assert "-DCMAKE_CUDA_COMPILER=/c/nvcc" in build_rg.cmake_args(Path("s"), Path("b"), variant="cuda", **kw)
    assert not any("CUDA_COMPILER" in a for a in build_rg.cmake_args(Path("s"), Path("b"), variant="cpu", **kw))


def test_has_profile_data_requires_non_empty_file(tmp_path: Path) -> None:
    assert not build_rg.has_profile_data(tmp_path)
    (tmp_path / "a.gcda").write_bytes(b"")
    assert not build_rg.has_profile_data(tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.gcda").write_bytes(b"x")
    assert build_rg.has_profile_data(tmp_path)


@pytest.mark.skipif(not Path(bench.RG_PY_DIR).is_dir(), reason="build RocketGPU local absent")
def test_rocketgpu_controls_layout_matches_cuda_path() -> None:
    # Détecte un changement de layout CarControls en amont, dont dépend le chemin CUDA (vue float32/uint8).
    _, views = bench._import_rocketgpu()
    dt = views.state_dtype("controls")
    assert dt.itemsize == 24
    assert {n: dt.fields[n][1] for n in dt.names} == bench.CONTROL_OFFSETS


def test_probe_colab_variant_compiles_and_detects_work_dir() -> None:
    src = probe.render_kernel("abc1234", "colab")
    compile(src, "rlgco_probe.py", "exec")
    assert 'Path("/content")' in src and 'Path("/kaggle/working")' in src
    assert '"colab"' in src


def test_probe_parts_put_gpu_first_and_validate() -> None:
    ns: dict[str, object] = {"__name__": "probe_under_test"}
    exec(compile(probe.render_kernel("abc1234", "colab"), "rlgco_probe.py", "exec"), ns)
    parse = ns["parse_parts"]
    assert parse([], True) == (["rg_cuda", "rocketsim", "rg_cpu"], 40 * 60)  # type: ignore[operator]
    assert parse([], False) == (["rocketsim", "rg_cpu"], 40 * 60)  # type: ignore[operator]
    assert parse(["--parts", "rg_cuda", "--budget-min", "55"], True) == (["rg_cuda"], 55 * 60)  # type: ignore[operator]
    with pytest.raises(SystemExit):
        parse(["--parts", "gpu"], True)  # type: ignore[operator]


def test_probe_parts_baked_into_kernel_become_default() -> None:
    ns: dict[str, object] = {"__name__": "probe_under_test"}
    exec(compile(probe.render_kernel("abc1234", "NvidiaTeslaT4", "rg_cuda12"), "k.py", "exec"), ns)
    assert ns["parse_parts"]([], True) == (["rg_cuda12"], 40 * 60)  # type: ignore[operator]
    plain: dict[str, object] = {"__name__": "probe_under_test"}
    exec(compile(probe.render_kernel("abc1234", "NvidiaTeslaT4"), "k.py", "exec"), plain)
    assert plain["parse_parts"]([], True)[0] == ["rg_cuda", "rocketsim", "rg_cpu"]  # type: ignore[operator]
    with pytest.raises(ValueError):
        probe.render_kernel("abc1234", "NvidiaTeslaT4", "rg_gpu")


def test_rocketgpu_build_name() -> None:
    assert build_rg.build_name("cpu", False, False) == "rocketgpu-cpu"
    assert build_rg.build_name("cpu", True, False) == "rocketgpu-cpu-pgo"
    assert build_rg.build_name("cuda", False, False, "cu12") == "rocketgpu-cuda-cu12"
    with pytest.raises(ValueError):
        build_rg.build_name("cuda", False, False, "../x")


def test_probe_error_lines_keep_compiler_errors_before_traceback() -> None:
    ns: dict[str, object] = {"__name__": "probe_under_test"}
    exec(compile(probe.render_kernel("abc1234", "colab"), "rlgco_probe.py", "exec"), ns)
    log = "[1/9] Building CUDA object x.cu.o\nx.cu(12): error: identifier foo is undefined\nok\nCMake Error at y\n"
    log += "Traceback (most recent call last):\nsubprocess.CalledProcessError: exit status 1\n"
    lines = ns["error_lines"](log)  # type: ignore[operator]
    assert lines[0] == "x.cu(12): error: identifier foo is undefined"
    assert "CMake Error at y" in lines


def test_probe_metadata_cpu_session_has_no_accelerator() -> None:
    cpu = probe.metadata("alice-1", "cpu")
    assert cpu["id"] == "alice-1/rlgco-probe-cpu"
    assert cpu["machine_shape"] == "" and cpu["enable_gpu"] == "false" and cpu["enable_tpu"] == "false"


def test_rocketgpu_cmake_args_cuda_arch() -> None:
    kw = {"pgo": "OFF", "profile": None, "portable": False, "python": "py", "windows": False}
    args = build_rg.cmake_args(Path("s"), Path("b"), variant="cuda", cuda_arch="120", **kw)
    assert "-DCMAKE_CUDA_ARCHITECTURES=120" in args
    for bad_variant, bad_arch in (("cpu", "75"), ("cuda", "sm_75")):
        with pytest.raises(ValueError):
            build_rg.cmake_args(Path("s"), Path("b"), variant=bad_variant, cuda_arch=bad_arch, **kw)


def test_probe_cuda_archs_part_is_known_and_bakeable() -> None:
    src = probe.render_kernel("abc1234", "", "cuda_archs")
    ns: dict[str, object] = {"__name__": "probe_under_test"}
    exec(compile(src, "k.py", "exec"), ns)
    assert ns["parse_parts"]([], False) == (["cuda_archs"], 40 * 60)  # type: ignore[operator]
    assert "75" in ns["CUDA_ARCHS"] and "120" in ns["CUDA_ARCHS"]  # type: ignore[operator]
    assert ns["CUDA_OBJECT"] == build_rg.CUDA_OBJECT


# --- ADR-015 (P0/P1) : sonde T4, banc multi-modes, correctif sm_75, parité CPU ↔ CUDA ---

parity = load("scripts/rg_backend_parity.py")
PATCH = ROOT / "kaggle/probe/patches/rocketgpu-1.4.1-sm75-assume-aligned.patch"


def test_aggregate_counts_all_cars_as_agents() -> None:
    res = [{"env_steps": 100, "elapsed_s": 1.0, "t_start": 0.0, "t_end": 1.0, "goals": 0, "min_car_z": 17.0}]
    assert bench.aggregate(res, tick_skip=8)["agent_sps"] == 200.0
    assert bench.aggregate(res, tick_skip=8, cars_per_env=6)["agent_sps"] == 600.0


def test_worker_rejects_team_size_outside_rocketgpu() -> None:
    with pytest.raises(ValueError):
        bench.worker((0, 0.1, 1, 8, 300.0, "x", "step", 2))
    with pytest.raises(ValueError):
        bench.worker((0, 0.1, 1, 8, 300.0, "x", "rocketgpu", 4))


def test_probe_t4_part_is_known_bakeable_and_embeds_patch() -> None:
    src = probe.render_kernel("abc1234", "NvidiaTeslaT4", "t4", 70)
    ns: dict[str, object] = {"__name__": "probe_under_test"}
    exec(compile(src, "k.py", "exec"), ns)
    assert ns["parse_parts"]([], True) == (["t4"], 70 * 60)  # type: ignore[operator]
    assert ns["RG141"] == build_rg.SHA_1_4_1 and len(build_rg.SHA_1_4_1) == 40
    embedded = ns["EMBEDDED"]
    assert embedded[ns["RG141_PATCH"]] == PATCH.read_text(encoding="utf-8")  # type: ignore[index]
    assert "def record" in embedded["scripts/rg_backend_parity.py"]  # type: ignore[index]
    with pytest.raises(ValueError):
        probe.render_kernel("abc1234", "NvidiaTeslaT4", "t4", 0)


def test_sm75_patch_only_narrows_the_five_assume_aligned_guards() -> None:
    lines = PATCH.read_text(encoding="utf-8").splitlines()
    removed = [s for s in lines if s.startswith("-") and not s.startswith("---")]
    added = [s for s in lines if s.startswith("+") and not s.startswith("+++")]
    assert removed == ["-#if defined(__CUDA_ARCH__)"] * 3  # 3 gardes couvrent les 5 appels
    assert all(s.startswith("+#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000") for s in added) and len(added) == 3


def test_patch_applied_detects_applied_patch(tmp_path: Path) -> None:
    import subprocess

    src = tmp_path / "repo"
    src.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(src), *a], check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    (src / "f.txt").write_text("a\n", encoding="utf-8")
    run("add", "f.txt")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    (src / "f.txt").write_text("b\n", encoding="utf-8")
    patch = tmp_path / "p.patch"
    patch.write_bytes(subprocess.run(["git", "-C", str(src), "diff"], check=True, capture_output=True).stdout)
    assert build_rg.patch_applied(src, patch)
    run("checkout", "-q", "--", "f.txt")
    assert not build_rg.patch_applied(src, patch)


def test_parity_controls_are_deterministic_and_bounded() -> None:
    import numpy as np

    dt = np.dtype([(n, "<f4") for n in parity.AXES] + [(n, "u1") for n in parity.BITS])
    a = parity.make_controls(dt, 6, 10, 3)
    assert a.shape == (10, 6) and np.array_equal(a, parity.make_controls(dt, 6, 10, 3))
    assert not np.array_equal(a, parity.make_controls(dt, 6, 10, 4))
    assert all(np.abs(a[n]).max() <= 1.0 for n in parity.AXES)
    assert all(set(np.unique(a[n])) <= {0, 1} for n in parity.BITS)


def test_parity_compare_reports_horizon_errors_and_first_diff() -> None:
    import numpy as np

    steps = 150  # 10 s à tick_skip 8
    a = {k: np.zeros((steps + 1, 4, 3), np.float32) for k in ("car_pos", "car_vel", "ball_pos", "ball_vel")}
    b = {k: v.copy() for k, v in a.items()}
    b["car_pos"][15:, 0, 0] = 3.0  # écart de 3 uu sur une voiture à partir du step 15 (1 s)
    res = parity.compare_arrays(a, b, tick_skip=8)
    assert res["car_pos"]["first_diff_step"] == 15
    assert res["car_pos"]["0.5s"]["max"] == 0.0 and res["car_pos"]["1s"]["max"] == 3.0
    assert res["car_pos"]["10s"]["median"] == 0.0
    assert res["ball_vel"]["first_diff_step"] is None
    b["ball_pos"] = b["ball_pos"][:, :2]
    with pytest.raises(ValueError):
        parity.compare_arrays(a, b, tick_skip=8)


def test_probe_p2_part_embeds_src_and_e2e_bench() -> None:
    src = probe.render_kernel("abc1234", "NvidiaTeslaT4", "p2", 70)
    ns: dict[str, object] = {"__name__": "probe_under_test"}
    exec(compile(src, "k.py", "exec"), ns)
    assert ns["parse_parts"]([], True) == (["p2"], 70 * 60)  # type: ignore[operator]
    embedded = ns["EMBEDDED"]
    for rel in (
        "scripts/bench_gpu_e2e.py",
        "src/env/gpu_env.py",
        "src/obs/torch_builder.py",
        "src/rewards/__init__.py",
    ):
        assert rel in embedded  # type: ignore[operator]
    names = [n for n, _ in ns["P2_CONFIGS"]]  # type: ignore[attr-defined]
    assert names[0] == "1v1_4096_same" and len(set(names)) == len(names)


def test_probe_p3_part_embeds_training_loop() -> None:
    src = probe.render_kernel("abc1234", "NvidiaTeslaT4", "p3", 60)
    ns: dict[str, object] = {"__name__": "probe_under_test"}
    exec(compile(src, "k.py", "exec"), ns)
    assert ns["parse_parts"]([], True) == (["p3"], 60 * 60)  # type: ignore[operator]
    embedded = ns["EMBEDDED"]
    for rel in ("scripts/train_gpu.py", "src/training/gpu_run.py", "src/models/attention.py", "src/obs/tokens.py"):
        assert rel in embedded  # type: ignore[operator]
    names = [n for n, _ in ns["P3_CONFIGS"]]  # type: ignore[attr-defined]
    assert names[0] == "mix_overlap" and len(set(names)) == len(names)
    assert all("--iters" in extra for _, extra in ns["P3_CONFIGS"])  # type: ignore[attr-defined]


def test_bench_learner_runs_on_cpu_and_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_ppo import _ManualAdam

    bl = load("scripts/bench_learner_gpu.py")
    real_learner = bl.GpuLearner

    def learner_sans_torch_optim(pi: Any, v: Any, cfg: Any, dev: Any, **kw: Any) -> Any:
        # Premier `torch.optim.Adam` du processus = import de `torch._dynamo` et de sympy (≈ 4 s mesuré, 2026-12-03) ;
        # même convention que `test_gpu_ppo.py`. Le vrai Adam reste exercé hors de `tests/unit`.
        return real_learner(
            pi, v, cfg, dev, optimizer=_ManualAdam([*pi.parameters(), *v.parameters()], cfg.lr_start), **kw
        )

    monkeypatch.setattr(bl, "GpuLearner", learner_sans_torch_optim)

    rc = bl.main(
        ["--device", "cpu", "--agents", "30", "--steps", "4", "--iters", "1", "--warmup", "0", "--minibatch", "64",
         "--width", "32", "--tok-width", "16", "--value-width", "16", "--name", "t", "--out", str(tmp_path)]
    )  # fmt: skip
    rep = json.loads((tmp_path / "t.json").read_text(encoding="utf-8"))
    assert rc == 0 and rep["n_samples"] > 0 and rep["median_update_s"] > 0
    assert rep["params"]["value"] < rep["params"]["policy"]


def test_probe_p3l_part_runs_learner_bench_without_build() -> None:
    src = probe.render_kernel("abc1234", "NvidiaTeslaT4", "p3l", 30)
    ns: dict[str, object] = {"__name__": "probe_under_test"}
    exec(compile(src, "k.py", "exec"), ns)
    assert ns["parse_parts"]([], True) == (["p3l"], 30 * 60)  # type: ignore[operator]
    assert "scripts/bench_learner_gpu.py" in ns["EMBEDDED"]  # type: ignore[operator]
    names = [n for n, _ in ns["P3L_CONFIGS"]]  # type: ignore[attr-defined]
    assert names[0] == "base" and len(set(names)) == len(names)
