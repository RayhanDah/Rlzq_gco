"""Fixtures communes de `tests/unit` (budget : < 60 s au total, règle `.claude/rules/tests.md`).

- `os.fsync` neutralisé : la durabilité sur disque n'est pas ce que vérifient ces tests (atomicité, noms, rotation,
  reprise), et l'écriture reste réelle (`flush` + `os.replace`). L'intégration garde le vrai fsync.
  Le test d'écriture interrompue remplace lui-même `fsync` par une fonction qui lève : il n'en dépend pas.
- `git_commit` de `training.run` : un sous-processus `git rev-parse` par run (≈ 60 ms) ; la valeur réelle est calculée
  une seule fois par session puis réutilisée (HEAD ne change pas pendant la session).
- `torch.nn.init.orthogonal_` mémoïsé : une QR par couche, et les mêmes réseaux sont initialisés des centaines de fois
  avec la même graine (2 282 appels pour 476 entrées distinctes, ≈ 8 s ; mesuré le 2026-12-03). La fonction est
  déterministe sachant (forme, dtype, gain, état du générateur) : la première fois, le vrai calcul est fait et l'on
  retient le tenseur rendu et l'état du générateur après l'appel ; ensuite on recopie le tenseur et on remet le
  générateur dans cet état. Poids et flux aléatoire sont donc bit à bit ceux du calcul réel. Seuls les tenseurs CPU
  sont concernés ; le reste passe par la vraie fonction.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any

import pytest

_GIT_CACHE: dict[str, str] = {}
_ORTHO_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}  # clé -> (tenseur rendu, état du générateur après l'appel)


def _cached_orthogonal(torch: Any, real: Any) -> Any:
    def orthogonal_(tensor: Any, gain: float = 1, generator: Any = None) -> Any:
        if tensor.device.type != "cpu" or tensor.ndimension() < 2 or tensor.numel() == 0:
            return real(tensor, gain=gain, generator=generator)
        gen = generator if generator is not None else torch.default_generator
        before = gen.get_state()
        key = (tuple(tensor.shape), tensor.dtype, float(gain), bytes(before.numpy()))
        hit = _ORTHO_CACHE.get(key)
        if hit is None:
            real(tensor, gain=gain, generator=generator)
            _ORTHO_CACHE[key] = (tensor.detach().clone(), gen.get_state())
            return tensor
        value, after = hit
        with torch.no_grad():
            tensor.copy_(value)
        gen.set_state(after)
        return tensor

    orthogonal_.real = real  # type: ignore[attr-defined]  # pour le test d'exactitude du cache
    return orthogonal_


@pytest.fixture(autouse=True)
def _fast_io(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    import os

    monkeypatch.setattr(os, "fsync", lambda fd: None)
    run_mod = sys.modules.get("training.run")
    if run_mod is not None and hasattr(run_mod, "git_commit"):
        real = run_mod.git_commit

        def cached(repo_dir: Any) -> str:
            key = str(repo_dir)
            if key not in _GIT_CACHE:
                _GIT_CACHE[key] = real(repo_dir)
            return _GIT_CACHE[key]

        monkeypatch.setattr(run_mod, "git_commit", cached)
    torch = sys.modules.get("torch")
    if torch is not None:
        monkeypatch.setattr(torch.nn.init, "orthogonal_", _cached_orthogonal(torch, torch.nn.init.orthogonal_))
    yield
