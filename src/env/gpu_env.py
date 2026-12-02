"""Env batché « tout GPU » sur RocketGPU (ADR-015, P2) : état, obs, récompense GCO, resets et contrôles en torch.

Avec un build CUDA, rien ne passe par l'hôte pendant un step : l'état est lu par des vues torch sur la mémoire du
simulateur (`rocketgpu_py_cuda.field_arrays`, `__cuda_array_interface__`), les contrôles sont écrits dans un tenseur
device (`step_with_device_controls`) et les resets au kickoff passent par un tableau d'`EnvCommand` device
(`apply_env_commands_device`). Avec un build CPU, le même code tourne sur des tenseurs CPU (tests de parité locaux).

Agents à plat `a = e·C + k` (slot de voiture), comme `env.batch_env.BatchEnv`. Ordre d'un step : contrôles et sim ->
but (hausse de score) -> récompense GCO -> obs de s' (`final_obs`) -> reset au kickoff des arènes finies -> obs.
Récompense GCO : ±1 par équipe au but, 0 sinon (somme nulle, spec §2.1). Fins, priorité but > no-touch > durée
(spec §2.2, ADR-016 D3) : but (`terminated`) ; aucune touche de balle depuis `no_touch_s` (`truncated`, désactivé si
None) ; durée d'épisode `episode_s` (`truncated`) ; troncature forcée par l'appelant (`force_trunc`, self-play). États
initiaux : kickoffs seuls (GCO-S). Obs v1 (ADR-003, défaut) ou v2 à jetons (ADR-016 D1, `obs_version=2`).

Touche : `ball_hit_info.tick_count_when_hit` d'une voiture change pendant le step avec `is_valid` vrai (même source que
`env.sim_adapter.touch_ticks`). Après chaque step (resets compris), l'horodatage courant est mémorisé.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from actions.table import ACTION_TABLE
from obs.state import N_PADS, default_car_team
from obs.tokens import TokenObsBuilder
from obs.torch_builder import TorchObsBuilder, TorchState

DEFAULT_DLL_DIR = r"C:\ProgramData\mingw64\mingw64\bin"
KICKOFF_SEED_MODE_FIXED = 1
"""`EnvCommand.kickoff_seed_mode` : le mélange des positions dépend de `kickoff_seed` (cf. `env.sim_adapter`)."""

# `struct EnvCommand` (RocketGPU 1.4.1, include/rocketgpu/rocketgpu.h:683-706) : 6 × u8, u16 à l'offset 6, u64 à 8.
ENV_COMMAND_BYTES = 16
CMD_RESET_TO_KICKOFF = 0
CMD_KICKOFF_SEED_MODE = 3
CMD_KICKOFF_SEED_WORD = 1  # indice du mot de 8 octets (offset 8)
# `struct CarControls` : 5 × f32 (throttle, steer, pitch, yaw, roll) puis 3 × u8 (jump, boost, handbrake), 24 octets.
CONTROL_BYTES = 24
CONTROL_BITS_OFFSET = 20


def kickoff_seeds(seed: int, env_idx: Any, resets: Any) -> Any:
    """Graines de kickoff (E,) int64 > 0, fonction pure de (graine du run, arène, nombre de resets de l'arène) :
    mêmes valeurs sur CPU et CUDA (arithmétique entière, pas de générateur), donc trajectoires comparables entre builds.
    Mélange multiplicatif (constantes de splitmix64) tronqué à 62 bits."""
    mask = (1 << 62) - 1
    x = (env_idx * 0x9E3779B1 + resets * 0x85EBCA77 + (seed & 0xFFFFFFFF) * 0xC2B2AE3D) & mask
    x = ((x ^ (x >> 29)) * 0x94D049BB) & mask
    return (x ^ (x >> 31)) + 1


class GpuSimUnavailableError(RuntimeError):
    """Module RocketGPU, DLL ou meshes introuvables."""


def import_rocketgpu(py_dir: str | None = None) -> tuple[Any, Any]:
    py = py_dir or os.environ.get("ROCKETGPU_PY_DIR", "")
    if not py or not Path(py).is_dir():
        raise GpuSimUnavailableError("ROCKETGPU_PY_DIR absent ou invalide")
    dll = os.environ.get("ROCKETGPU_DLL_DIR", DEFAULT_DLL_DIR)
    if os.name == "nt" and Path(dll).is_dir():
        os.add_dll_directory(dll)
    if py not in sys.path:
        sys.path.insert(0, py)
    try:
        return importlib.import_module("rocketgpu_py"), importlib.import_module("rocketgpu_py_cuda")
    except ImportError as exc:
        raise GpuSimUnavailableError(f"import RocketGPU impossible : {exc}") from exc


class _Cai:
    """Porte un `__cuda_array_interface__` (éventuellement retypé) pour `torch.as_tensor`."""

    def __init__(self, cai: dict[str, Any]) -> None:
        self.__cuda_array_interface__ = cai


def _check_layouts(views: Any) -> None:
    dt = views.state_dtype("controls")
    offsets = {n: dt.fields[n][1] for n in dt.names}
    want = {"throttle": 0, "steer": 4, "pitch": 8, "yaw": 12, "roll": 16, "jump": 20, "boost": 21, "handbrake": 22}
    if dt.itemsize != CONTROL_BYTES or offsets != want:
        raise RuntimeError(f"CarControls inattendu : {offsets}, {dt.itemsize} octets")


class GpuEnv:
    """`n_envs` arènes de `team_size` contre `team_size`. `device` = cuda si le build est CUDA, sinon cpu."""

    def __init__(
        self,
        n_envs: int,
        team_size: int = 1,
        tick_skip: int = 8,
        *,
        episode_s: float = 300.0,
        no_touch_s: float | None = None,
        obs_version: int = 1,
        seed: int = 0,
        py_dir: str | None = None,
        mesh_dir: str | None = None,
    ) -> None:
        import torch

        if n_envs < 1 or team_size not in (1, 2, 3) or tick_skip < 1 or obs_version not in (1, 2):
            raise ValueError(
                f"paramètres invalides : n_envs={n_envs}, team_size={team_size}, tick_skip={tick_skip}, "
                f"obs_version={obs_version}"
            )
        mesh = mesh_dir or os.environ.get("ROCKETGPU_COLLISION_MESH_DIR", "")
        if not mesh or not Path(mesh).is_dir():
            raise GpuSimUnavailableError("ROCKETGPU_COLLISION_MESH_DIR absent ou invalide")
        os.environ["ROCKETGPU_COLLISION_MESH_DIR"] = str(Path(mesh).resolve())
        rg, views = import_rocketgpu(py_dir)
        _check_layouts(views)
        self._rg, self._views = rg, views
        self.cuda = bool(rg.is_cuda_build)
        self.device = torch.device("cuda") if self.cuda else torch.device("cpu")
        self.n_envs, self.team_size, self.tick_skip = n_envs, team_size, tick_skip
        self.n_cars = 2 * team_size
        self.n_agents = n_envs * self.n_cars
        self.max_ticks = round(episode_s * 120)
        self.no_touch_ticks = None if no_touch_s is None else round(no_touch_s * 120)
        self.car_team = default_car_team(self.n_cars)

        cfg = rg.SimConfig()
        cfg.env_count = n_envs
        cfg.max_cars_per_env = self.n_cars
        self.sim = rg.BatchSim(cfg)
        self.sim.set_env_car_count([self.n_cars] * n_envs)
        self.sim.set_teams([rg.Team.Blue if t == 0 else rg.Team.Orange for t in self.car_team] * n_envs)
        self.sim.reset_to_kickoff(seed + 1)
        if self.sim.car_capacity() != self.n_agents:
            raise RuntimeError(f"car_capacity {self.sim.car_capacity()} != {self.n_agents}")

        dev = self.device
        self.obs_builder: TorchObsBuilder | TokenObsBuilder = (
            TorchObsBuilder(self.n_cars, self.car_team, dev)
            if obs_version == 1
            else TokenObsBuilder(self.n_cars, self.car_team, dev)
        )
        self.obs_dim = self.obs_builder.dim
        self._axes = torch.tensor(np.array(ACTION_TABLE[:, :5]), device=dev)
        self._bits = torch.tensor(np.array(ACTION_TABLE[:, 5:]), device=dev).to(torch.uint8)
        self._ctrl = torch.zeros((self.n_agents, CONTROL_BYTES // 4), dtype=torch.float32, device=dev)
        self._ctrl_bytes = self._ctrl.view(torch.uint8)
        self._cmd = torch.zeros((n_envs, ENV_COMMAND_BYTES), dtype=torch.uint8, device=dev)
        self._cmd_words = self._cmd.view(torch.int64)  # (E, 2)
        self._cmd[:, CMD_KICKOFF_SEED_MODE] = KICKOFF_SEED_MODE_FIXED
        self._seed = int(seed)
        self._env_idx = torch.arange(n_envs, dtype=torch.long, device=dev)
        self._resets = torch.zeros(n_envs, dtype=torch.long, device=dev)
        team_t = torch.as_tensor(self.car_team, device=dev)
        self._sign_blue = torch.where(team_t == 0, 1.0, -1.0).to(torch.float32)  # (C,) +1 bleu, -1 orange
        self.prev_actions = torch.full((self.n_agents,), -1, dtype=torch.long, device=dev)
        self.ep_ticks = torch.zeros(n_envs, dtype=torch.long, device=dev)
        self.ticks_since_touch = torch.zeros(n_envs, dtype=torch.long, device=dev)
        self.last_goal = torch.zeros(n_envs, dtype=torch.long, device=dev)
        """Dernier step : +1 si le bleu a marqué, -1 si l'orange a marqué, 0 sinon (bilan du self-play)."""
        self.last_no_touch = torch.zeros(n_envs, dtype=torch.bool, device=dev)
        """Dernier step : troncature no-touch (diagnostic)."""
        self.last_touch = torch.zeros((n_envs, self.n_cars), dtype=torch.bool, device=dev)
        """Dernier step : (E, C) vrai si la voiture a touché la balle pendant le step (avant reset ; éval)."""
        self._fields = {
            "car": views.field_arrays(self.sim, "car_states"),
            "ball": views.field_arrays(self.sim, "ball_states"),
            "env": views.field_arrays(self.sim, "env_states"),
            "pad": views.field_arrays(self.sim, "boost_pad_states"),
        }
        self._alias: dict[tuple[str, str], Any] = {}
        self._scores = self._read_scores()
        self._hit_ticks = self._read_hit_ticks()

    # --- lecture de l'état ---------------------------------------------------------------------------------------

    def _tensor(self, group: str, name: str, count: int, shape: tuple[int, ...]) -> Any:
        """Champ `(count, *shape)`. CUDA : vue torch sans copie (mise en cache), réordonnée si la disposition est en
        tuiles ; CPU : copie (la mémoire du build CPU est exposée en lecture seule)."""
        import torch

        fa = self._fields[group][name]
        if not self.cuda:
            arr = np.array(fa)
            if arr.dtype == np.uint64:
                arr = arr.view(np.int64)
            return torch.from_numpy(arr).reshape(count, *shape)
        key = (group, name)
        t = self._alias.get(key)
        if t is None:
            cai = dict(fa.__cuda_array_interface__)
            # torch ne lit pas toujours uint32/uint64 : même largeur signée (u4 < 2**31 ; u8 ne sert qu'à des égalités)
            cai["typestr"] = cai["typestr"].replace("u4", "i4").replace("u8", "i8")
            t = torch.as_tensor(_Cai(cai), device=self.device)
            self._alias[key] = t
        return t.reshape(-1, *shape)[:count]

    def _read_scores(self) -> tuple[Any, Any]:
        e = self.n_envs
        # clone : copie garantie même si `.long()` devenait un alias de la mémoire vivante du simulateur.
        blue = self._tensor("env", "blue_score", e, ()).long().clone()
        return blue, self._tensor("env", "orange_score", e, ()).long().clone()

    def _read_hit_ticks(self) -> Any:
        """(E, C) int64 : horodatage de la dernière touche de chaque voiture, -2 si aucune (copie)."""
        import torch

        a = self.n_agents
        valid = self._tensor("car", "ball_hit_info.is_valid", a, ()) != 0
        tick = self._tensor("car", "ball_hit_info.tick_count_when_hit", a, ()).long()
        return torch.where(valid, tick, torch.full_like(tick, -2)).reshape(self.n_envs, self.n_cars).clone()

    def state(self) -> TorchState:
        e, c, a = self.n_envs, self.n_cars, self.n_agents

        def car(name: str, *shape: int) -> Any:
            return self._tensor("car", name, a, shape).reshape(e, c, *shape)

        import torch

        return TorchState(
            ball_pos=self._tensor("ball", "pos", e, (3,)),
            ball_vel=self._tensor("ball", "vel", e, (3,)),
            ball_ang_vel=self._tensor("ball", "ang_vel", e, (3,)),
            car_pos=car("pos", 3),
            car_vel=car("vel", 3),
            car_ang_vel=car("ang_vel", 3),
            car_quat=car("rot", 4),
            car_boost=car("boost"),
            car_on_ground=(car("air_state") == 0).to(torch.uint8),  # OnGround, comme env.sim_adapter
            car_has_jumped=car("has_jumped"),
            car_has_double_jumped=car("has_double_jumped"),
            car_has_flipped=car("has_flipped"),
            car_is_demoed=car("is_demoed"),
            car_air_time_since_jump=car("air_time_since_jump"),
            pad_active=self._tensor("pad", "is_active", e * N_PADS, ()).reshape(e, N_PADS),
            pad_cooldown=self._tensor("pad", "cooldown", e * N_PADS, ()).reshape(e, N_PADS),
            car_team=torch.as_tensor(self.car_team, device=self.device),
        )

    def obs(self) -> Any:
        return self.obs_builder.build(self.state(), self.prev_actions)

    # --- dynamique -------------------------------------------------------------------------------------------------

    def _write_controls(self, actions: Any) -> None:
        self._ctrl[:, :5] = self._axes[actions]
        self._ctrl_bytes[:, CONTROL_BITS_OFFSET : CONTROL_BITS_OFFSET + 3] = self._bits[actions]

    def reset_arenas(self, done: Any) -> None:
        """Kickoff des arènes où `done` (E,) bool est vrai, sur le device : scores et horloge conservés, **tous les pads
        réactivés** (`keep_boost_pads` = 0, nouvel épisode ; le jeu, lui, les garde au kickoff qui suit un but)."""
        import torch

        seeds = kickoff_seeds(self._seed, self._env_idx, self._resets)
        self._resets += done.long()
        self._cmd[:, CMD_RESET_TO_KICKOFF] = done.to(torch.uint8)
        self._cmd_words[:, CMD_KICKOFF_SEED_WORD] = seeds
        self.sim.apply_env_commands_device(self._cmd.data_ptr(), self.n_envs, 0)
        self._cmd[:, CMD_RESET_TO_KICKOFF] = 0
        self.ep_ticks.masked_fill_(done, 0)
        self.ticks_since_touch.masked_fill_(done, 0)
        self.prev_actions.view(self.n_envs, self.n_cars).masked_fill_(done[:, None], -1)

    def reset_all(self) -> None:
        """Toutes les arènes au kickoff (reprise, restauration), compteurs remis à zéro."""
        import torch

        self.reset_arenas(torch.ones(self.n_envs, dtype=torch.bool, device=self.device))
        self._scores = self._read_scores()
        self._hit_ticks = self._read_hit_ticks()

    def step(self, actions: Any, force_trunc: Any = None) -> tuple[Any, Any, Any, Any, Any]:
        """`actions` (A,) int64 sur le device ; `force_trunc` (E,) bool optionnel (troncature demandée, sans but).
        Renvoie `(obs, reward, terminated, truncated, final_obs)`, tenseurs (A,) sauf obs `(A, obs_dim)`.
        `final_obs` = obs de s' avant reset (bootstrap des troncatures)."""
        import torch

        self._write_controls(actions)
        self.sim.step_with_device_controls(self._ctrl.data_ptr(), self.tick_skip, 0)
        self.prev_actions.copy_(actions)
        self.ep_ticks += self.tick_skip
        blue, orange = self._read_scores()
        blue_goal = blue > self._scores[0]  # bleu marque
        orange_goal = orange > self._scores[1]
        self._scores = (blue, orange)
        goal = blue_goal | orange_goal
        r_env = blue_goal.float() - orange_goal.float()  # (E,) du point de vue bleu
        reward = (r_env[:, None] * self._sign_blue[None, :]).reshape(-1)
        self.last_goal = blue_goal.long() - orange_goal.long()
        hits = self._read_hit_ticks()
        self.last_touch = (hits != self._hit_ticks) & (hits >= 0)
        touched = self.last_touch.any(1)
        self.ticks_since_touch = torch.where(touched, 0, self.ticks_since_touch + self.tick_skip)
        timeout = self.ep_ticks >= self.max_ticks
        if self.no_touch_ticks is not None:
            self.last_no_touch = ~goal & (self.ticks_since_touch >= self.no_touch_ticks)
            timeout = timeout | self.last_no_touch
        if force_trunc is not None:
            timeout = timeout | force_trunc
        truncated_env = ~goal & timeout
        done = goal | truncated_env
        final_obs = self.obs()
        self.reset_arenas(done)
        self._hit_ticks = self._read_hit_ticks()
        obs = self.obs()
        c = self.n_cars
        return obs, reward, goal.repeat_interleave(c), truncated_env.repeat_interleave(c), final_obs
