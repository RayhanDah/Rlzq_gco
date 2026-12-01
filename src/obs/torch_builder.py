"""Observation ADR-003 §3 en torch (CPU ou GPU), même disposition et mêmes valeurs que `obs.builder.build_obs`.

Sert l'env « tout GPU » (ADR-015) : l'état reste sur le device du simulateur, aucune copie vers l'hôte. La parité avec
le builder numpy est testée (`tests/unit/test_obs_torch.py`). Entrée : `TorchState`, tenseurs `(E, C, ...)` float32 /
uint8 sur un même device ; `prev_actions` `(E·C,)` int64, négatif = aucune action.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from actions.table import ACTION_TABLE
from obs import schema as S
from obs.builder import _BALL_SIGN, _CAR_SIGN, _others_index
from obs.pads import PAD_MIRROR_PERM
from obs.state import N_PADS

_ORANGE = 1


@dataclass(frozen=True, slots=True, eq=False)
class TorchState:
    """Même champs que `obs.state.BatchState` (sans validation), en tenseurs torch."""

    ball_pos: Any
    ball_vel: Any
    ball_ang_vel: Any
    car_pos: Any
    car_vel: Any
    car_ang_vel: Any
    car_quat: Any
    car_boost: Any
    car_on_ground: Any
    car_has_jumped: Any
    car_has_double_jumped: Any
    car_has_flipped: Any
    car_is_demoed: Any
    car_air_time_since_jump: Any
    pad_active: Any
    pad_cooldown: Any
    car_team: Any  # (C,) int64

    @property
    def n_envs(self) -> int:
        return int(self.ball_pos.shape[0])

    @property
    def n_cars(self) -> int:
        return int(self.car_team.shape[0])


class TorchObsBuilder:
    """Constantes (table d'actions, signes miroir, index des autres voitures) précalculées sur `device`."""

    def __init__(self, n_cars: int, car_team: np.ndarray, device: Any) -> None:
        import torch

        self.n_cars = n_cars
        self.dim = S.obs_dim(n_cars)
        self.device = torch.device(device)
        team = np.asarray(car_team, dtype=np.int64)
        orange = team == _ORANGE

        def f(a: Any) -> Any:
            return torch.tensor(np.array(a, dtype=np.float32), device=self.device)

        self.table = f(ACTION_TABLE)
        self.pos_scale = f(S.POS_SCALE)
        self.ball_sign = f(np.where(orange[:, None], _BALL_SIGN[None, :], np.float32(1.0)))  # (C, 9)
        self.car_sign = f(np.where(orange[:, None], _CAR_SIGN[None, :], np.float32(1.0)))  # (C, 29)
        pad_idx = np.where(orange[:, None], PAD_MIRROR_PERM[None, :], np.arange(N_PADS)[None, :])  # (C, 34)
        self.pad_idx = torch.as_tensor(pad_idx, dtype=torch.long, device=self.device)
        self.others = torch.as_tensor(_others_index(n_cars, team), dtype=torch.long, device=self.device)  # (C, C-1)

    def car_features(self, st: TorchState) -> Any:
        """(E, C, 29), repère monde non miroité, normalisé (cf. `obs.builder._car_features`)."""
        import torch

        q = st.car_quat
        w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        # Colonnes de R : R·x̂ (avant), R·ŷ, R·ẑ (haut) ; mêmes formules que obs.builder._rotation_matrices.
        fwd = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
        right = torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
        up = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
        rt = torch.stack([fwd, right, up], -2)  # (E, C, 3, 3), lignes = colonnes de R : R^T (monde -> local)

        def local(v: Any) -> Any:
            return (rt @ v.unsqueeze(-1)).squeeze(-1)

        ang = st.car_ang_vel
        rel_pos = st.ball_pos[:, None, :] - st.car_pos
        rel_vel = st.ball_vel[:, None, :] - st.car_vel
        on_ground = st.car_on_ground != 0
        has_flip = on_ground | (
            (st.car_has_flipped == 0)
            & (st.car_has_double_jumped == 0)
            & (st.car_air_time_since_jump < float(S.FLIP_WINDOW_S))
        )
        parts = [
            st.car_pos / self.pos_scale,
            fwd,
            up,
            st.car_vel / float(S.VEL_SCALE),
            ang / float(S.CAR_ANG_VEL_SCALE),
            local(ang) / float(S.CAR_ANG_VEL_SCALE),
            local(rel_pos) / float(S.LOCAL_POS_SCALE),
            local(rel_vel) / float(S.VEL_SCALE),
            (st.car_boost / float(S.BOOST_SCALE)).unsqueeze(-1),
            on_ground.float().unsqueeze(-1),
            has_flip.float().unsqueeze(-1),
            (st.car_is_demoed != 0).float().unsqueeze(-1),
            (st.car_has_jumped != 0).float().unsqueeze(-1),
        ]
        return torch.cat(parts, -1)

    def build(self, st: TorchState, prev_actions: Any) -> Any:
        """`(E·C, obs_dim)` float32 sur le device de l'état."""
        import torch

        e, c = st.n_envs, st.n_cars
        if c != self.n_cars:
            raise ValueError(f"builder pour {self.n_cars} voitures, état à {c}")
        ball = torch.cat(
            [
                st.ball_pos / self.pos_scale,
                st.ball_vel / float(S.VEL_SCALE),
                st.ball_ang_vel / float(S.BALL_ANG_VEL_SCALE),
            ],
            -1,
        )  # (E, 9)
        ball_o = ball[:, None, :] * self.ball_sign[None]  # (E, C, 9)
        prev = prev_actions.reshape(e, c)
        rows = self.table[prev.clamp(0, self.table.shape[0] - 1)]
        rows = torch.where((prev >= 0)[..., None], rows, torch.zeros((), device=rows.device))  # (E, C, 8)
        cooldown = st.pad_cooldown.clamp_min(0.0)
        pad_val = torch.where(st.pad_active != 0, torch.ones((), device=cooldown.device), 1.0 / (1.0 + cooldown))
        pads = pad_val[:, self.pad_idx]  # (E, C, 34)
        feats = self.car_features(st)  # (E, C, 29)
        self_f = feats * self.car_sign[None]
        others = feats[:, self.others, :] * self.car_sign[None, :, None, :]  # (E, C, C-1, 29)
        out = torch.cat([ball_o, rows, pads, self_f, others.reshape(e, c, -1)], -1)
        return out.reshape(e * c, self.dim)
