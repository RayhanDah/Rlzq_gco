"""Le cache de `torch.nn.init.orthogonal_` installé par `tests/unit/conftest.py` rend exactement le calcul réel."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")


def _state(gen: Any) -> Any:
    return (gen if gen is not None else torch.default_generator).get_state()


def _set(gen: Any, state: Any) -> None:
    (gen if gen is not None else torch.default_generator).set_state(state)


@pytest.mark.parametrize("explicit", [False, True], ids=["generateur_global", "generateur_explicite"])
def test_cache_orthogonal_bit_a_bit_identique_au_calcul_reel(explicit: bool) -> None:
    # Arrange : même état de départ pour le calcul réel, le premier appel (calcul + mise en cache) et le second (cache)
    cached = torch.nn.init.orthogonal_
    real = cached.real
    gen = torch.Generator().manual_seed(3) if explicit else None
    torch.manual_seed(11)
    start = _state(gen).clone()
    expected = torch.empty(48, 20)
    real(expected, gain=1.4, generator=gen)
    expected_after = _state(gen).clone()
    results = []
    # Act
    for _ in range(2):
        _set(gen, start)
        w = torch.empty(48, 20, requires_grad=True)
        cached(w, gain=1.4, generator=gen)
        results.append((w.detach().clone(), _state(gen).clone()))
    # Assert : poids et flux aléatoire après l'appel identiques au calcul réel, au premier comme au second appel
    for w, after in results:
        assert torch.equal(w, expected)
        assert torch.equal(after, expected_after)
