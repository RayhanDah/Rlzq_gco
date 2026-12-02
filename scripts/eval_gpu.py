"""Suivi de santé d'un run multi-modes (ADR-017 D5) : une politique v2 contre l'aléatoire dans chaque mode.

    python scripts/eval_gpu.py --policy checkpoints/gco_mm_s0/eval_snapshots/pi_it00002826.pt --modes 1,2,3 \
        --arenas 128 --episodes-per-arena 4 --out runs/gco_mm_s0_eval/pi_it00002826.json

Épisodes GCO-S (kickoff, but terminal, no-touch 20 s, 120 s) ; π en bleu dans la moitié des arènes, en orange dans
l'autre. Rapporte victoires, nuls, défaites, taux de touche (IC de Wilson à 95 %). Le fichier de sortie n'est jamais
écrasé. Le tête-à-tête v1 ↔ v2 en 1v1 (critère de succès) passe par `scripts/eval.py --a v2:<instantané>`.
Variables d'environnement RocketGPU : `ROCKETGPU_PY_DIR`, `ROCKETGPU_COLLISION_MESH_DIR`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from env.gpu_env import GpuEnv  # noqa: E402
from eval.gpu_eval import load_v2_policy, play_vs_random  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--modes", default="1,2,3")
    p.add_argument("--arenas", type=int, default=128)
    p.add_argument("--episodes-per-arena", type=int, default=4)
    p.add_argument("--mode", choices=("sample", "argmax"), default="sample")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.exists():
        print(f"refus : {a.out} existe déjà", file=sys.stderr)
        return 2
    torch.manual_seed(a.seed)
    pi, info = load_v2_policy(a.policy)
    results = []
    for m in a.modes.split(","):
        t0 = time.perf_counter()
        res = play_vs_random(pi, GpuEnv, int(m), a.arenas, a.episodes_per_arena, seed=a.seed, mode=a.mode)
        s = res.summary() | {"seconds": round(time.perf_counter() - t0, 1)}
        print(json.dumps(s, ensure_ascii=False), flush=True)
        results.append(s)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    rep = {
        "kind": "eval_gpu_vs_random",
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "command": " ".join(sys.argv),
        "machine": platform.platform(),
        "rocketgpu_py_dir": os.environ.get("ROCKETGPU_PY_DIR"),
        "seed": a.seed,
        "policy": {"path": info.path, "sha256": info.sha256, "iteration": info.iteration, "mode": a.mode},
        "results": results,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
