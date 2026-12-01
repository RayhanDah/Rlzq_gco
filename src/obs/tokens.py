"""Observation v2 à jetons (ADR-016 D1), torch, commune à 1v1, 2v2 et 3v3.

Ligne plate de `TOKEN_OBS_DIM` = 80 + 5·37 = 265 :
- jeton « soi » (80) = balle (9), action précédente (8), pads (34), voiture de l'agent (29) : les 80 premières colonnes
  de l'obs v1 (ADR-003 §3), même miroir orange ;
- 5 jetons voiture (37) = bloc voiture v1 (29, miroité) + position (3) et vitesse (3) de cette voiture relatives à
  l'agent dans le repère local de l'agent (invariantes par miroir) + drapeau coéquipier + drapeau présent.
  Coéquipiers puis adversaires (ordre de slot) ; jetons absents (1v1, 2v2) entièrement nuls.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from obs import schema as S
from obs.torch_builder import TorchObsBuilder, TorchState

OBS_V2_SCHEMA_VERSION = 2
MAX_OTHERS = 5
SELF_DIM = S.OTHERS_START  # 80
REL_DIM = 6
TOKEN_DIM = S.CAR_DIM + REL_DIM + 2  # 37
TOKEN_OBS_DIM = SELF_DIM + MAX_OTHERS * TOKEN_DIM  # 265

# Offsets dans un jeton voiture.
TOK_CAR = slice(0, S.CAR_DIM)
TOK_REL_POS = slice(S.CAR_DIM, S.CAR_DIM + 3)
TOK_REL_VEL = slice(S.CAR_DIM + 3, S.CAR_DIM + 6)
TOK_TEAMMATE = S.CAR_DIM + 6
TOK_PRESENT = S.CAR_DIM + 7


def split_tokens(obs: Any) -> tuple[Any, Any, Any]:
    """`(B, 265)` -> soi `(B, 80)`, jetons `(B, 5, 37)`, présent `(B, 5)` bool."""
    tok = obs[:, SELF_DIM:].reshape(obs.shape[0], MAX_OTHERS, TOKEN_DIM)
    return obs[:, :SELF_DIM], tok, tok[..., TOK_PRESENT] > 0.5


class TokenObsBuilder:
    """Obs v2 pour `n_cars` voitures (2, 4 ou 6). Réutilise `TorchObsBuilder` pour les 80 colonnes « soi » et les blocs
    voiture : même calcul, donc même parité avec le builder numpy v1."""

    def __init__(self, n_cars: int, car_team: np.ndarray, device: Any) -> None:
        import torch

        if n_cars not in (2, 4, 6):
            raise ValueError(f"n_cars={n_cars} : 2, 4 ou 6 attendu")
        self.n_cars = n_cars
        self.dim = TOKEN_OBS_DIM
        self.v1 = TorchObsBuilder(n_cars, car_team, device)
        self.device = self.v1.device
        team = np.asarray(car_team, dtype=np.int64)
        others = self.v1.others.cpu().numpy()  # (C, C-1) coéquipiers puis adversaires
        mate = (team[others] == team[:, None]).astype(np.float32)  # (C, C-1)
        self.mate = torch.tensor(mate, device=self.device)

    def build(self, st: TorchState, prev_actions: Any) -> Any:
        """`(E·C, 265)` float32 sur le device de l'état."""
        import torch

        e, c = st.n_envs, st.n_cars
        if c != self.n_cars:
            raise ValueError(f"builder pour {self.n_cars} voitures, état à {c}")
        v1 = self.v1.build(st, prev_actions).reshape(e, c, -1)
        k = c - 1
        cars = v1[..., S.OTHERS_START :].reshape(e, c, k, S.CAR_DIM)

        # Relatif à l'agent, dans son repère local : R_self^T (x_autre - x_soi). Invariant par le miroir (rotation de
        # 180° autour de z appliquée aux deux voitures et au repère).
        q = st.car_quat
        w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        fwd = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
        right = torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
        up = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
        rt = torch.stack([fwd, right, up], -2)  # (E, C, 3, 3)
        idx = self.v1.others  # (C, K)
        d_pos = st.car_pos[:, idx, :] - st.car_pos[:, :, None, :]  # (E, C, K, 3)
        d_vel = st.car_vel[:, idx, :] - st.car_vel[:, :, None, :]
        rel_pos = (rt[:, :, None] @ d_pos.unsqueeze(-1)).squeeze(-1) / float(S.LOCAL_POS_SCALE)
        rel_vel = (rt[:, :, None] @ d_vel.unsqueeze(-1)).squeeze(-1) / float(S.VEL_SCALE)

        flags = torch.stack([self.mate.expand(e, c, k), torch.ones((e, c, k), device=v1.device)], -1)
        tok = torch.cat([cars, rel_pos, rel_vel, flags], -1)  # (E, C, K, 37)
        if k < MAX_OTHERS:
            tok = torch.cat([tok, torch.zeros((e, c, MAX_OTHERS - k, TOKEN_DIM), device=v1.device)], 2)
        out = torch.cat([v1[..., : S.OTHERS_START], tok.reshape(e, c, -1)], -1)
        return out.reshape(e * c, TOKEN_OBS_DIM)
