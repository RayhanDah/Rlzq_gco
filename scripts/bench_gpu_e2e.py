"""Banc de bout en bout « tout GPU » (ADR-015, P2) : `GpuEnv` (RocketGPU CUDA) + politique torch + PPO.

Mesure par itération : collecte (obs, inférence, sim, resets, récompense), apprentissage (GAE + PPO) et durée murale ;
débit = pas agents / durée murale. Modes :
- `--learner-device same` (défaut) : sim, inférence et learner sur le même GPU, synchrone ;
- `--learner-device cuda:1` : learner sur la 2e T4, lot copié GPU -> GPU, poids recopiés après chaque update ;
- `--overlap` (avec cuda:1) : le learner apprend le lot k dans un thread pendant la collecte du lot k+1 (staleness 1).
PPO de mesure, pas celui d'entraînement : π et V MLP séparés, GAE γ 0,99 λ 0,95, clip 0,2, entropie 0,01, Adam 2e-4,
`--amp fp16` (autocast + GradScaler ; T4 = fp16 tensor cores, ni bf16 ni TF32). Récompense GCO minimale de `GpuEnv`.
Usage : ROCKETGPU_PY_DIR=<build>/python python scripts/bench_gpu_e2e.py --envs 4096 --team-size 1 --steps 32 --iters 6
Écrit un JSON (commit, matériel, arguments, itérations) dans `--out` et l'affiche.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_sim import git_commit, machine  # noqa: E402

from actions.table import N_ACTIONS  # noqa: E402

GAMMA, LAMBDA, CLIP, ENT, LR = 0.99, 0.95, 0.2, 0.01, 2e-4


def mlp(n_in: int, width: int, depth: int, n_out: int) -> Any:
    import torch

    layers: list[Any] = []
    d = n_in
    for _ in range(depth):
        layers += [torch.nn.Linear(d, width), torch.nn.ReLU()]
        d = width
    layers.append(torch.nn.Linear(d, n_out))
    return torch.nn.Sequential(*layers)


def gae(rew: Any, val: Any, last_val: Any, term: Any, trunc_boot: Any) -> tuple[Any, Any]:
    """Avantages et retours (T, A). `term` : pas de bootstrap ; `trunc_boot` : γ·V(s'_final) déjà ajouté à `rew` et
    coupure de la trace (troncature). Entrées float32 sur un même device."""
    import torch

    t_len = rew.shape[0]
    adv = torch.zeros_like(rew)
    last = torch.zeros_like(last_val)
    for t in reversed(range(t_len)):
        nxt = last_val if t == t_len - 1 else val[t + 1]
        cont = 1.0 - torch.maximum(term[t], trunc_boot[t])
        delta = rew[t] + GAMMA * nxt * cont - val[t]
        last = delta + GAMMA * LAMBDA * cont * last
        adv[t] = last
    return adv, adv + val


class Learner:
    def __init__(self, obs_dim: int, args: argparse.Namespace, device: Any) -> None:
        import torch

        self.device = device
        self.policy = mlp(obs_dim, args.pi_width, args.depth, N_ACTIONS).to(device)
        self.value = mlp(obs_dim, args.v_width, args.depth, 1).to(device)
        params = [*self.policy.parameters(), *self.value.parameters()]
        self.opt = torch.optim.Adam(params, lr=LR, eps=1e-5, fused=device.type == "cuda")
        self.amp = args.amp == "fp16" and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.epochs, self.minibatch = args.epochs, args.minibatch

    def update(self, data: dict[str, Any]) -> dict[str, float]:
        import torch

        n = data["obs"].shape[0]
        stats = []
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, self.minibatch):
                idx = perm[i : i + self.minibatch]
                mb = {k: v.index_select(0, idx) for k, v in data.items()}
                adv = (mb["adv"] - mb["adv"].mean()) / (mb["adv"].std() + 1e-8)
                ctx = torch.autocast("cuda", dtype=torch.float16) if self.amp else contextlib.nullcontext()
                with ctx:
                    logits, v_pred = self.policy(mb["obs"]), self.value(mb["obs"])
                logp_all = torch.log_softmax(logits.float(), -1)
                logp = logp_all.gather(1, mb["act"][:, None]).squeeze(1)
                ratio = torch.exp(logp - mb["logp"])
                pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv).mean()
                v_loss = 0.5 * (v_pred.float().squeeze(-1) - mb["ret"]).pow(2).mean()
                entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
                loss = pg + v_loss - ENT * entropy
                self.opt.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_([*self.policy.parameters(), *self.value.parameters()], 0.5)
                self.scaler.step(self.opt)
                self.scaler.update()
                stats.append(torch.stack([loss.detach(), (mb["logp"] - logp).mean().detach()]))
        last = torch.stack(stats).mean(0).tolist() if stats else [0.0, 0.0]  # une seule synchronisation
        return {"loss": float(last[0]), "kl": float(last[1])}


class Collector:
    def __init__(self, env: Any, learner: Learner, args: argparse.Namespace) -> None:
        import copy

        self.env, self.args = env, args
        same = learner.device == env.device
        self.policy = learner.policy if same else copy.deepcopy(learner.policy).to(env.device)
        self.value = learner.value if same else copy.deepcopy(learner.value).to(env.device)
        self.obs = env.obs()
        self.global_steps = 0
        self.amp = args.amp == "fp16" and env.device.type == "cuda"

    def sync_weights(self, learner: Learner) -> None:
        if self.policy is learner.policy:
            return
        self.policy.load_state_dict(learner.policy.state_dict())
        self.value.load_state_dict(learner.value.state_dict())

    def collect(self) -> dict[str, Any]:
        import torch

        env, t_len = self.env, self.args.steps
        a = env.n_agents
        dev = env.device
        buf = {
            "obs": torch.empty((t_len, a, env.obs_dim), dtype=torch.float32, device=dev),
            "act": torch.empty((t_len, a), dtype=torch.long, device=dev),
            "logp": torch.empty((t_len, a), dtype=torch.float32, device=dev),
            "val": torch.empty((t_len, a), dtype=torch.float32, device=dev),
            "rew": torch.empty((t_len, a), dtype=torch.float32, device=dev),
            "term": torch.empty((t_len, a), dtype=torch.float32, device=dev),
            "trunc": torch.empty((t_len, a), dtype=torch.float32, device=dev),
        }
        ctx = torch.autocast("cuda", dtype=torch.float16) if self.amp else contextlib.nullcontext()
        with torch.inference_mode():
            for t in range(t_len):
                obs = self.obs
                with ctx:
                    logits, v = self.policy(obs), self.value(obs)
                logp_all = torch.log_softmax(logits.float(), -1)
                act = torch.multinomial(logp_all.exp(), 1).squeeze(1)
                nxt, rew, term, trunc, final_obs = env.step(act)
                self.global_steps += 1
                if self.global_steps * env.tick_skip >= env.max_ticks:  # une troncature devient possible
                    with ctx:
                        v_final = self.value(final_obs).float().squeeze(-1)
                    rew = rew + GAMMA * v_final * trunc.float()
                buf["obs"][t] = obs
                buf["act"][t] = act
                buf["logp"][t] = logp_all.gather(1, act[:, None]).squeeze(1)
                buf["val"][t] = v.float().squeeze(-1)
                buf["rew"][t] = rew
                buf["term"][t] = term.float()
                buf["trunc"][t] = trunc.float()
                self.obs = nxt
            with ctx:
                buf["last_val"] = self.value(self.obs).float().squeeze(-1)
        return buf


def prepare(buf: dict[str, Any], device: Any) -> dict[str, Any]:
    """Copie (si besoin) vers le device du learner, GAE, mise à plat."""
    import torch

    b = {k: v.to(device, non_blocking=True) for k, v in buf.items()}
    with torch.no_grad():
        adv, ret = gae(b["rew"], b["val"], b["last_val"], b["term"], b["trunc"])
    return {
        "obs": b["obs"].flatten(0, 1),
        "act": b["act"].flatten(),
        "logp": b["logp"].flatten(),
        "adv": adv.flatten(),
        "ret": ret.flatten(),
    }


def sync_all() -> None:
    import torch

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def sync(device: Any) -> None:
    """Synchronise ce seul device : en overlap, attendre aussi l'autre GPU sérialiserait collecte et learner."""
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def gpu_mem_used_gb() -> dict[str, float]:
    """Mémoire occupée par GPU d'après le pilote (inclut les cudaMalloc de RocketGPU, que torch ne compte pas)."""
    import torch

    if not torch.cuda.is_available():
        return {}
    out = {}
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        out[str(i)] = round((total - free) / 2**30, 2)
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from env.gpu_env import GpuEnv

    torch.manual_seed(args.seed)
    env = GpuEnv(args.envs, args.team_size, args.tick_skip, episode_s=args.episode_s, seed=args.seed)
    l_dev = env.device if args.learner_device == "same" else torch.device(args.learner_device)
    learner = Learner(env.obs_dim, args, l_dev)
    col = Collector(env, learner, args)
    batch = args.steps * env.n_agents
    rows: list[dict[str, float]] = []
    pending: dict[str, Any] = {}

    def learn(buf: dict[str, Any]) -> None:
        try:
            t0 = time.perf_counter()
            pending["stats"] = learner.update(prepare(buf, l_dev))
            sync(l_dev)
            pending["learn_s"] = time.perf_counter() - t0
            pending["updates"] = pending.get("updates", 0) + 1
        except BaseException as exc:  # relevée au join : un learner en échec ne doit pas laisser un débit valide
            pending["error"] = exc

    def join(th: threading.Thread) -> None:
        th.join()
        if "error" in pending:
            raise RuntimeError("échec du learner (thread overlap)") from pending["error"]

    mem_peak: dict[str, float] = {}

    thread: threading.Thread | None = None
    sync_all()
    for it in range(args.iters):
        t0 = time.perf_counter()
        buf = col.collect()
        sync(env.device)
        t_col = time.perf_counter() - t0
        for k, v in gpu_mem_used_gb().items():
            mem_peak[k] = max(mem_peak.get(k, 0.0), v)
        if args.overlap:
            if thread is not None:
                join(thread)
                col.sync_weights(learner)
            thread = threading.Thread(target=learn, args=(buf,))
            thread.start()
            learn_s = pending.get("learn_s", float("nan"))
        else:
            learn(buf)
            if "error" in pending:
                raise RuntimeError("échec du learner") from pending["error"]
            col.sync_weights(learner)
            learn_s = pending["learn_s"]
        sync_all() if not args.overlap else None
        wall = time.perf_counter() - t0
        row = {
            "iter": it,
            "collect_s": round(t_col, 4),
            "learn_s": round(learn_s, 4),
            "wall_s": round(wall, 4),
            "agent_sps": round(batch / wall, 1),
            "collect_agent_sps": round(batch / t_col, 1),
            **{k: round(v, 5) for k, v in pending.get("stats", {}).items()},
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    if thread is not None:
        join(thread)  # dernier update : non chronométré (hors des lignes)
    if pending.get("updates", 0) != args.iters:
        raise RuntimeError(f"{pending.get('updates', 0)} updates pour {args.iters} itérations")
    meas = rows[args.warmup :]
    summary = {
        "batch": batch,
        "obs_dim": env.obs_dim,
        "median_agent_sps": statistics.median(r["agent_sps"] for r in meas) if meas else None,
        "median_collect_agent_sps": statistics.median(r["collect_agent_sps"] for r in meas) if meas else None,
        "median_learn_s": statistics.median(r["learn_s"] for r in meas) if meas else None,
        "gpu_mem_used_peak_gb": mem_peak,  # pilote, relevé après chaque collecte (borne basse du pic réel)
        "note": "overlap : dernier update non chronométré ; learn_s d'une ligne = update du lot précédent",
        "torch_mem_peak_gb": {
            str(i): round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())
        }
        if torch.cuda.is_available()
        else {},
        "sim_cuda": env.cuda,
        "learner_device": str(l_dev),
    }
    return {"iters": rows, "summary": summary}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--team-size", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--steps", type=int, default=32, help="longueur de rollout T par itération")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2, help="itérations exclues de la médiane")
    ap.add_argument("--tick-skip", type=int, default=8)
    ap.add_argument("--episode-s", type=float, default=300.0)
    ap.add_argument("--amp", choices=("fp16", "none"), default="fp16")
    ap.add_argument("--learner-device", default="same", help="same ou cuda:1")
    ap.add_argument("--overlap", action="store_true", help="learner en thread (avec --learner-device cuda:1)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=65536)
    ap.add_argument("--pi-width", type=int, default=256)
    ap.add_argument("--v-width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "bench")
    args = ap.parse_args()
    if args.overlap and args.learner_device == "same":
        print("--overlap exige --learner-device cuda:1", file=sys.stderr)
        return 2
    if args.warmup >= args.iters:
        print("--warmup doit être < --iters", file=sys.stderr)
        return 2
    report: dict[str, Any] = {
        "kind": "bench_gpu_e2e",
        "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": os.environ.get("RLGCO_COMMIT") or git_commit(),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "machine": machine(),
        "rocketgpu_py_dir": os.environ.get("ROCKETGPU_PY_DIR", ""),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    try:
        import torch

        report["machine"]["torch"] = torch.__version__
        report["machine"]["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    report.update(run(args))
    print(json.dumps(report["summary"]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.team_size}v{args.team_size}_{args.envs}_{args.learner_device.replace(':', '')}"
    path = args.out / f"bench_gpu_e2e_{tag}_{dt.datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"rapport : {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
