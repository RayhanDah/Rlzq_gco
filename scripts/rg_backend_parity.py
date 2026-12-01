"""Parité RocketGPU CPU ↔ CUDA : même état de départ, mêmes contrôles, trajectoires comparées (ADR-015, P1).

Les deux builds exposent le même module `rocketgpu_py` : chaque enregistrement tourne donc dans son propre processus,
choisi par `ROCKETGPU_PY_DIR`. Charge : `--envs` arènes en `--team-size` contre `--team-size`, kickoff de graine fixe,
contrôles aléatoires tirés par numpy (graine fixe) et tenus `--tick-skip` ticks, sans reset.
Usage :
  ROCKETGPU_PY_DIR=<build cpu>/python  python scripts/rg_backend_parity.py record --out cpu.npz
  ROCKETGPU_PY_DIR=<build cuda>/python python scripts/rg_backend_parity.py record --out cuda.npz
  python scripts/rg_backend_parity.py compare cpu.npz cuda.npz      # JSON : écarts par horizon
Seul l'état public (`download_state_array`) est comparé : positions et vitesses des voitures et de la balle, sur les
seules voitures actives (`envs × 2 × team_size`). Lecture : le pas 0 doit être identique (même kickoff), puis lire 0,5 s
et 1 s. Sans reset et avec des collisions, la trajectoire est chaotique : les écarts à 5 et 10 s mesurent surtout cette
divergence, pas un biais CPU ↔ CUDA ; un bit-exact n'est pas attendu (FMA, ordre des réductions).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AXES = ("throttle", "steer", "pitch", "yaw", "roll")
BITS = ("jump", "boost", "handbrake")
FIELDS = ("pos", "vel")
HORIZONS_S = (0.5, 1.0, 2.0, 5.0, 10.0)


def make_controls(dtype: Any, n_cars: int, n_steps: int, seed: int) -> np.ndarray:
    """Contrôles de tous les steps, déterministes pour une graine : forme (n_steps, n_cars), dtype `controls`."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_steps, n_cars), dtype=dtype)
    for name in AXES:
        out[name] = rng.uniform(-1.0, 1.0, (n_steps, n_cars))
    for name in BITS:
        out[name] = rng.random((n_steps, n_cars)) < 0.5
    return out


def _import_rg() -> tuple[Any, Any]:
    py_dir = os.environ.get("ROCKETGPU_PY_DIR")
    if not py_dir:
        raise SystemExit("ROCKETGPU_PY_DIR requis (dossier python du build RocketGPU)")
    dll = os.environ.get("ROCKETGPU_DLL_DIR", r"C:\ProgramData\mingw64\mingw64\bin")
    if os.name == "nt" and Path(dll).is_dir():
        os.add_dll_directory(dll)
    sys.path.insert(0, py_dir)
    import rocketgpu_py as rg
    import rocketgpu_py_cuda as views

    return rg, views


def record(args: argparse.Namespace) -> int:
    os.environ.setdefault("ROCKETGPU_COLLISION_MESH_DIR", str(Path(args.meshes).resolve()))
    rg, views = _import_rg()
    per_env = 2 * args.team_size
    cfg = rg.SimConfig()
    cfg.env_count = args.envs
    cfg.max_cars_per_env = per_env
    sim = rg.BatchSim(cfg)
    sim.set_env_car_count([per_env] * args.envs)
    sim.set_teams(([rg.Team.Blue] * args.team_size + [rg.Team.Orange] * args.team_size) * args.envs)
    sim.reset_to_kickoff(args.seed)
    cap = sim.car_capacity()
    active = args.envs * per_env  # emplacements au-delà : inutilisés, exclus de la comparaison
    controls = make_controls(views.state_dtype("controls"), cap, args.steps, args.seed + 1)
    car_buf = np.zeros(cap, dtype=views.state_dtype("car_states"))
    ball_buf = np.zeros(args.envs, dtype=views.state_dtype("ball_states"))
    cars = {f: np.zeros((args.steps + 1, active, 3), np.float32) for f in FIELDS}
    ball = {f: np.zeros((args.steps + 1, args.envs, 3), np.float32) for f in FIELDS}
    dev_ctrl = None
    if rg.is_cuda_build:
        import torch

        dev_ctrl = torch.empty(controls[0].nbytes, dtype=torch.uint8, device="cuda")

    def snap(t: int) -> None:
        sim.download_state_array("car_states", car_buf.ctypes.data, cap)
        sim.download_state_array("ball_states", ball_buf.ctypes.data, args.envs)
        sim.synchronize()
        for f in FIELDS:
            cars[f][t] = car_buf[f].reshape(cap, 3)[:active]
            ball[f][t] = ball_buf[f].reshape(args.envs, 3)

    snap(0)
    for t in range(args.steps):
        row = np.ascontiguousarray(controls[t])
        if dev_ctrl is not None:
            import torch

            dev_ctrl.copy_(torch.from_numpy(row.view(np.uint8)))
            sim.step_with_device_controls(dev_ctrl.data_ptr(), args.tick_skip, 0)
        else:
            sim.step_with_device_controls(row.ctypes.data, args.tick_skip, 0)
        snap(t + 1)
    meta = {"cuda": bool(rg.is_cuda_build), "tick_skip": args.tick_skip, "team_size": args.team_size, "seed": args.seed}
    arrays: dict[str, Any] = {"meta": json.dumps(meta)}
    arrays.update({f"car_{f}": v for f, v in cars.items()})
    arrays.update({f"ball_{f}": v for f, v in ball.items()})
    np.savez_compressed(args.out, **arrays)
    print(json.dumps({"out": str(args.out), **meta, "envs": args.envs, "steps": args.steps}))
    return 0


def record_env(args: argparse.Namespace) -> int:
    """Observations, récompenses et fins de `GpuEnv` (env torch de P2) sur `--steps` steps, actions numpy de graine
    fixe : comparées entre builds CPU et CUDA par `compare-env` (valide la lecture de l'état en tuiles sur CUDA)."""
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    os.environ.setdefault("ROCKETGPU_COLLISION_MESH_DIR", str(Path(args.meshes).resolve()))
    from env.gpu_env import GpuEnv

    env = GpuEnv(args.envs, args.team_size, args.tick_skip, seed=args.seed)
    rng = np.random.default_rng(args.seed + 1)
    obs = [env.obs().cpu().numpy()]
    rew, term = [], []
    for _ in range(args.steps):
        act = torch.from_numpy(rng.integers(0, 90, env.n_agents).astype(np.int64)).to(env.device)
        o, r, t, _, _ = env.step(act)
        obs.append(o.cpu().numpy())
        rew.append(r.cpu().numpy())
        term.append(t.cpu().numpy())
    np.savez_compressed(
        args.out, obs=np.stack(obs), rew=np.stack(rew), term=np.stack(term), meta=json.dumps({"cuda": env.cuda})
    )
    print(json.dumps({"out": str(args.out), "cuda": env.cuda, "goals": int(np.stack(term).sum())}))
    return 0


def compare_env(args: argparse.Namespace) -> int:
    with np.load(args.a) as fa, np.load(args.b) as fb:
        err = np.abs(fa["obs"].astype(np.float64) - fb["obs"].astype(np.float64)).max(axis=(1, 2))
        res = {
            "a_cuda": json.loads(str(fa["meta"]))["cuda"],
            "b_cuda": json.loads(str(fb["meta"]))["cuda"],
            "obs_max_abs_by_step": [round(float(e), 7) for e in err],
            "obs_max_abs": float(err.max()),
            # Lire d'abord les premiers steps : sans reset forcé, le chaos amplifie un écart d'un ulp, et les buts
            # (donc rew et term) peuvent légitimement différer plus loin.
            "first_step_above_1e-4": next((i for i, e in enumerate(err) if e > 1e-4), None),
            "rew_equal": bool(np.array_equal(fa["rew"], fb["rew"])),
            "term_equal": bool(np.array_equal(fa["term"], fb["term"])),
            "goals": [int(fa["term"].sum()), int(fb["term"].sum())],
        }
    print(json.dumps(res, indent=2))
    return 0


def compare_arrays(a: dict[str, np.ndarray], b: dict[str, np.ndarray], tick_skip: int) -> dict[str, Any]:
    """Écart (norme euclidienne, uu ou uu/s) par horizon : médiane, p95 et max sur toutes les voitures ou balles."""
    out: dict[str, Any] = {}
    steps = a["car_pos"].shape[0] - 1
    for key in ("car_pos", "car_vel", "ball_pos", "ball_vel"):
        if a[key].shape != b[key].shape:
            raise ValueError(f"formes différentes pour {key} : {a[key].shape} vs {b[key].shape}")
        err = np.linalg.norm(a[key].astype(np.float64) - b[key].astype(np.float64), axis=-1)
        rows: dict[str, Any] = {}
        for h in HORIZONS_S:
            t = round(h * 120 / tick_skip)
            if t > steps:
                continue
            e = err[t]
            rows[f"{h:g}s"] = {
                "median": round(float(np.median(e)), 4),
                "p95": round(float(np.percentile(e, 95)), 4),
                "max": round(float(e.max()), 4),
            }
        exact = np.flatnonzero(err.max(axis=1) > 0)
        rows["first_diff_step"] = int(exact[0]) if exact.size else None
        out[key] = rows
    return out


def compare(args: argparse.Namespace) -> int:
    with np.load(args.a) as fa, np.load(args.b) as fb:
        meta_a, meta_b = json.loads(str(fa["meta"])), json.loads(str(fb["meta"]))
        if meta_a["tick_skip"] != meta_b["tick_skip"]:
            raise SystemExit("tick_skip différents")
        res = compare_arrays(dict(fa), dict(fb), int(meta_a["tick_skip"]))
    print(json.dumps({"a": meta_a, "b": meta_b, "errors": res}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--envs", type=int, default=64)
    r.add_argument("--team-size", type=int, choices=(1, 2, 3), default=1)
    r.add_argument("--steps", type=int, default=150, help="steps de tick_skip ticks (150 × 8 = 10 s de jeu)")
    r.add_argument("--tick-skip", type=int, default=8)
    r.add_argument("--seed", type=int, default=20261201)
    r.add_argument("--meshes", default=str(ROOT / "vendor" / "collision_meshes"))
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    re_ = sub.add_parser("record-env")
    re_.add_argument("--out", type=Path, required=True)
    re_.add_argument("--envs", type=int, default=64)
    re_.add_argument("--team-size", type=int, choices=(1, 2, 3), default=1)
    re_.add_argument("--steps", type=int, default=600, help="600 × 8 ticks = 40 s de jeu : quelques buts et resets")
    re_.add_argument("--tick-skip", type=int, default=8)
    re_.add_argument("--seed", type=int, default=20261201)
    re_.add_argument("--meshes", default=str(ROOT / "vendor" / "collision_meshes"))
    ce = sub.add_parser("compare-env")
    ce.add_argument("a", type=Path)
    ce.add_argument("b", type=Path)
    args = ap.parse_args()
    cmds = {"record": record, "compare": compare, "record-env": record_env, "compare-env": compare_env}
    return cmds[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
