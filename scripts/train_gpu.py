"""Entraînement PPO GCO-S « tout GPU » multi-modes (ADR-016). Exemple (smoke test local, build CPU de RocketGPU) :

    ROCKETGPU_PY_DIR=vendor/build/rocketgpu-cpu-v141/python ROCKETGPU_COLLISION_MESH_DIR=vendor/collision_meshes \\
    .venv/Scripts/python scripts/train_gpu.py --name smoke_p3 --iters 40 --arenas 1:40,2:20,3:15 --steps 32

Sorties : `runs/<name>/` (config.json, train.jsonl) et `checkpoints/<name>/`. Reprise automatique du dernier checkpoint
sain si la configuration est identique (hash).
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from env.gpu_env import GpuEnv  # noqa: E402
from training.gpu_run import GpuTrainConfig, train  # noqa: E402


def parse_arenas(text: str) -> dict[str, int]:
    out = {}
    for part in text.split(","):
        mode, n = part.split(":")
        if mode not in ("1", "2", "3") or int(n) < 0:
            raise argparse.ArgumentTypeError(f"mode:arènes attendu (1, 2, 3), reçu {part!r}")
        out[mode] = int(n)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--iters", type=int, required=True)
    p.add_argument("--arenas", type=parse_arenas, default="1:1024,2:512,3:342")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--tok-width", type=int, default=128)  # ADR-016 D8
    p.add_argument("--value-width", type=int, default=128)  # ADR-016 D8
    p.add_argument("--compile", action="store_true")
    p.add_argument("--minibatch", type=int, default=65_536)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--learner-device", default="same")
    p.add_argument("--overlap", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--n-lanes", type=int, default=4)
    p.add_argument("--past-fraction", type=float, default=0.2)
    p.add_argument("--snapshot-every", type=int, default=50)
    p.add_argument("--refresh-every", type=int, default=10)
    p.add_argument("--checkpoint-every-s", type=float, default=1200.0)
    p.add_argument("--max-hours", type=float, default=0.0)
    p.add_argument("--stop-at", type=int, default=0, help="arrêt propre (checkpoint) à cette itération (essai)")
    p.add_argument("--eval-snapshot-every", type=int, default=0)  # ADR-017 : instantané de π toutes les N it.
    p.add_argument("--generic-from-it", type=int, default=0, help="ADR-018 ; 0 : GCO-S")
    p.add_argument("--generic-until-it", type=int, default=0, help="ADR-018 : retour au GCO-S ; 0 : pas de fin")
    p.add_argument("--extend-from-it", type=int, default=0, help="ADR-019 : début de la prolongation ; 0 : aucune")
    p.add_argument("--extend-to-it", type=int, default=0, help="ADR-019 : nouvelle fin du run (itérations)")
    p.add_argument("--extend-lr-start", type=float, default=0.0, help="ADR-019 : LR au début de la prolongation")
    p.add_argument("--extend-ent-start", type=float, default=0.0, help="ADR-019 : entropie au début de la prolongation")
    p.add_argument("--p-kick-start", type=float, default=0.2)
    p.add_argument("--p-kick-end", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-root", type=Path, default=ROOT / "runs")
    p.add_argument("--ckpt-root", type=Path, default=ROOT / "checkpoints")
    a = p.parse_args(argv)
    cfg = GpuTrainConfig(
        name=a.name,
        total_iterations=a.iters,
        arenas=a.arenas,
        steps=a.steps,
        width=a.width,
        tok_width=a.tok_width,
        value_width=a.value_width,
        compile=a.compile,
        minibatch_size=a.minibatch,
        epochs=a.epochs,
        learner_device=a.learner_device,
        overlap=a.overlap,
        amp=not a.no_amp,
        n_lanes=a.n_lanes,
        past_fraction=a.past_fraction,
        snapshot_every=a.snapshot_every,
        refresh_every=a.refresh_every,
        checkpoint_every_s=a.checkpoint_every_s,
        max_hours=a.max_hours,
        eval_snapshot_every=a.eval_snapshot_every,
        generic_from_it=a.generic_from_it,
        generic_until_it=a.generic_until_it,
        p_kick_start=a.p_kick_start,
        p_kick_end=a.p_kick_end,
        extend_from_it=a.extend_from_it,
        extend_to_it=a.extend_to_it,
        extend_lr_start=a.extend_lr_start,
        extend_ent_start=a.extend_ent_start,
        seed=a.seed,
    )
    t0 = time.time()
    interrupted = {"flag": False}

    def on_sigint(signum: int, frame: object) -> None:  # le kernel Kaggle arrête par SIGINT : checkpoint propre
        interrupted["flag"] = True

    signal.signal(signal.SIGINT, on_sigint)

    def stop(it: int) -> bool:
        return interrupted["flag"] or (a.stop_at > 0 and it >= a.stop_at)

    rec = train(cfg, GpuEnv, a.run_root / a.name, a.ckpt_root / a.name, log=lambda m: print(m, flush=True), stop=stop)
    print(f"fin : {rec.get('iteration', -1) + 1} itérations, {rec.get('agent_steps', 0)} pas appris, "
          f"{time.time() - t0:.0f} s", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
