"""Configuration pytest commune.

Le paquet d'évaluation `src/eval` porte le même nom que le script `scripts/eval.py`. Plusieurs scripts et tests
insèrent `scripts/` en tête de `sys.path` (`scripts/bench_e2e.py`, `tests/hooks/test_hooks.py`) : un `import eval`
fait ensuite après coup résoudrait vers le script. Le paquet est donc importé ici, avant toute collecte, et reste en
cache dans `sys.modules`.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:  # normalement déjà fait par `pythonpath` de pyproject.toml
    sys.path.insert(0, SRC)

import eval as _eval_package  # noqa: E402

assert Path(_eval_package.__file__ or "").resolve().parent == Path(SRC, "eval").resolve(), (
    f"`import eval` ne résout pas vers src/eval : {_eval_package.__file__}"
)

import pytest  # noqa: E402

UNIT = Path(__file__).resolve().parent / "unit"


def only_unit_tests(args: list[str], invocation_dir: Path) -> bool:
    """Vrai si chaque chemin demandé (sans le suffixe `::test`) est dans `tests/unit`. Sans chemin, pytest prend
    `testpaths` (tout `tests/`) : faux."""
    if not args:
        return False
    for arg in args:
        path = (invocation_dir / arg.split("::", 1)[0]).resolve()
        if path != UNIT and UNIT not in path.parents:
            return False
    return True


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config: pytest.Config) -> None:
    """`addopts` demande pytest-xdist (`-n 4`) pour tenir le budget de `tests/unit` (< 60 s). Tout lancement qui
    sort de `tests/unit` (intégration : GPU XPU/CUDA, ressources lourdes) reste en série, comme avant xdist.
    `--dist loadgroup` n'est pas utilisable : xdist 3.8.0 marque les groupes via `Item._nodeid`, que pytest 9.2 ne
    lit plus (vérifié le 2026-12-03)."""
    if getattr(config.option, "numprocesses", None) and not only_unit_tests(
        list(config.args), config.invocation_params.dir
    ):
        config.option.numprocesses = 0
