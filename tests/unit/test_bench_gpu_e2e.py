"""GAE du banc P2 (scripts/bench_gpu_e2e.py) : bootstrap, coupure au but et à la troncature."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bench_gpu_e2e", ROOT / "scripts" / "bench_gpu_e2e.py")
assert spec and spec.loader
bench = importlib.util.module_from_spec(spec)
sys.modules["bench_gpu_e2e"] = bench
spec.loader.exec_module(bench)
G, L = bench.GAMMA, bench.LAMBDA


def test_gae_bootstraps_last_value_without_done() -> None:
    rew = torch.tensor([[0.0], [1.0]])
    val = torch.tensor([[0.5], [0.2]])
    last = torch.tensor([0.4])
    zeros = torch.zeros(2, 1)
    adv, ret = bench.gae(rew, val, last, zeros, zeros)
    d1 = 1.0 + G * 0.4 - 0.2
    d0 = 0.0 + G * 0.2 - 0.5
    assert adv[1, 0].item() == pytest.approx(d1)
    assert adv[0, 0].item() == pytest.approx(d0 + G * L * d1)
    assert torch.allclose(ret, adv + val)


@pytest.mark.parametrize("which", ["term", "trunc"])
def test_gae_cuts_trace_at_episode_end(which: str) -> None:
    rew = torch.tensor([[1.0], [0.0]])
    val = torch.tensor([[0.3], [0.7]])
    last = torch.tensor([9.0])
    end = torch.tensor([[1.0], [0.0]])
    zeros = torch.zeros(2, 1)
    term, trunc = (end, zeros) if which == "term" else (zeros, end)
    adv, _ = bench.gae(rew, val, last, term, trunc)
    # Fin au step 0 : ni V(s_1) ni l'avantage du step 1 ne remontent (la valeur finale tronquée est dans `rew`).
    assert adv[0, 0].item() == pytest.approx(1.0 - 0.3)
    assert adv[1, 0].item() == pytest.approx(0.0 + G * 9.0 - 0.7)
