"""Banc du learner seul (ADR-016 D8) : temps d'une mise à jour `GpuLearner.update` sur un lot synthétique au format de
la boucle P3 (obs v2, trois modes mêlés, agents gelés exclus), sans simulateur. Sert à comparer des variantes allégées
du learner sur T4 sans recompiler RocketGPU.

Lot : T steps × N agents ; un tiers des agents a 1 autre voiture présente, un tiers 3, un tiers 5 ; récompenses ±1
rares (1e-3), troncatures rares (5e-4). Le contenu n'importe pas pour le temps de calcul ; les formes et le masque
d'apprentissage sont ceux de la boucle.

    python scripts/bench_learner_gpu.py --device cuda:1 --iters 6 --warmup 2 --value-width 128 --out bench_learner
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from models.attention import AttentionPolicy, AttentionValue  # noqa: E402
from obs.tokens import MAX_OTHERS, SELF_DIM, TOK_PRESENT, TOKEN_DIM, TOKEN_OBS_DIM  # noqa: E402
from training.gpu_ppo import GpuBatch, GpuLearner  # noqa: E402
from training.ppo import PPOConfig  # noqa: E402


def synthetic_batch(t_len: int, n: int, learn_frac: float, device: torch.device, seed: int) -> GpuBatch:
    g = torch.Generator(device="cpu").manual_seed(seed)
    obs = torch.randn(t_len, n, TOKEN_OBS_DIM, generator=g)
    tok = obs[..., SELF_DIM:].view(t_len, n, MAX_OTHERS, TOKEN_DIM)
    present = torch.tensor([1, 3, 5]).repeat(n // 3 + 1)[:n]  # (N,)
    mask = torch.arange(MAX_OTHERS)[None, :] < present[:, None]  # (N, 5)
    tok.mul_(mask[None, :, :, None])
    tok[..., TOK_PRESENT] = mask.float()[None]
    u = torch.rand(t_len, n, generator=g)
    rew = torch.where(u < 5e-4, 1.0, torch.where(u < 1e-3, -1.0, 0.0))
    term = rew != 0
    trunc = term | ((u > 1e-3) & (u < 1.5e-3))
    idx = (trunc & ~term).nonzero()
    learn = torch.rand(n, generator=g) < learn_frac
    b = GpuBatch(
        obs=obs,
        act=torch.randint(0, 90, (t_len, n), generator=g),
        logp=torch.full((t_len, n), -4.5),
        rew=rew,
        term=term,
        trunc=trunc,
        final_obs=obs[idx[:, 0], idx[:, 1]],
        final_t=idx[:, 0].contiguous(),
        final_agent=idx[:, 1].contiguous(),
        last_obs=obs[-1].clone(),
        learn_mask=learn,
        policy_version=0,
    )
    return b.to(device)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run(a: argparse.Namespace) -> dict[str, Any]:
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    cfg = PPOConfig(total_iterations=1000, epochs=a.epochs, minibatch_size=a.minibatch)
    pi = AttentionPolicy(width=a.width, tok_width=a.tok_width)
    v = AttentionValue(width=a.value_width, tok_width=min(a.tok_width, a.value_width))
    learner = GpuLearner(pi, v, cfg, dev, amp=a.amp == "fp16", seed=a.seed, compile=a.compile)
    batch = synthetic_batch(a.steps, a.agents, a.learn_frac, dev, a.seed)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    times = []
    for i in range(a.warmup + a.iters):
        b = GpuBatch(**{**vars(batch), "policy_version": learner.version})
        sync(dev)
        t0 = time.perf_counter()
        stats = learner.update(b)
        sync(dev)
        if i >= a.warmup:
            times.append(time.perf_counter() - t0)
    n_samples = int(batch.learn_mask.sum()) * a.steps
    med = statistics.median(times)
    params = {
        "policy": sum(p.numel() for p in pi.parameters()),
        "value": sum(p.numel() for p in v.parameters()),
    }
    return {
        "kind": "bench_learner_gpu",
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": os.environ.get("RLGCO_COMMIT", "unknown"),
        "command": " ".join(sys.argv),
        "args": vars(a) | {"out": str(a.out)},
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "params": params,
        "n_samples": n_samples,
        "update_s": times,
        "median_update_s": med,
        "samples_per_s": n_samples / med,
        "torch_mem_peak_gb": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2) if dev.type == "cuda" else 0.0,
        "last_stats": stats,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--device",
        default="cuda:1" if torch.cuda.device_count() > 1 else "cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--agents", type=int, default=12_290)  # mélange P3 : 2 048 × 2 + 1 024 × 4 + 683 × 6
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--learn-frac", type=float, default=0.9)  # 20 % d'arènes « passé », la moitié de leurs agents gelés
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--tok-width", type=int, default=256)
    p.add_argument("--value-width", type=int, default=256)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=65_536)
    p.add_argument("--amp", choices=("fp16", "none"), default="fp16")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    rep = run(a)
    print(json.dumps({k: rep[k] for k in ("median_update_s", "samples_per_s", "params", "torch_mem_peak_gb")}))
    if a.out is not None:
        a.out.mkdir(parents=True, exist_ok=True)
        name = a.name or f"learner_{datetime.now(UTC):%Y%m%d_%H%M%S}"
        (a.out / f"{name}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
