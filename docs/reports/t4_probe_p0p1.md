# Sonde T4 P0 + P1 (ADR-015) : RocketGPU CUDA sur Kaggle T4 — 2026-12-01

## Conditions
| Élément | Valeur |
|---|---|
| Commande | `python scripts/kaggle_probe.py --user <pseudo> --acc t4 --parts t4 --budget-min 70 --push` |
| Kernel | `rlgco-probe-t4` version 3, poussé à 16 h 19 (heure de Paris), parti à 15:19:47 UTC, fini en 1 319 s (22 min) |
| Commit | 76d4778 |
| Matériel | Kaggle `NvidiaTeslaT4` : 4 vCPU (`nproc`), Tesla T4 15 360 Mio (compute 7.5) ; une seule T4 utilisée |
| Logiciel | nvcc CUDA 13.0 (V13.0.88), Python 3.13.16, torch 2.11.0+cu130 |
| Simulateur | RocketGPU 1.4.1 (506bb8a) + `kaggle/probe/patches/rocketgpu-1.4.1-sm75-assume-aligned.patch`, `-DCMAKE_CUDA_ARCHITECTURES=75` |
| Graines | banc : 0 ; parité : kickoff 20261201, contrôles 20261202 |
| Sorties | `kaggle_out/probe-t4-v3/` (non versionné) : `probe.json`, `bench/*.json`, `parity/*`, `logs/*` |

## P0 — Compilation sm_75 : réussie
- Build CUDA corrigé : **réussi en 954 s** (7 unités de traduction, 4 vCPU).
- Diagnostic sans correctif, même commit, même machine : **échec en 60 s** dans `rocketgpu_cuda_host.cu.o` et
  `rocketgpu_cuda_step.cu.o` : « Stored value type does not match pointer operand type! », « Producer: 'LLVM7.0.1' ».
  C'est l'erreur de novembre (`docs/research/kaggle_probe.md`). Le correctif suffit, et il est nécessaire : la cause
  supposée (les `__builtin_assume_aligned` sous `__CUDA_ARCH__`) est confirmée par cette paire de builds.

## P1 — Débit de la simulation seule sur une T4
`benchmark_sim.py --engine rocketgpu --procs 1 --arenas N --team-size T`, 15 s par point, un passage. Charge : contrôles
aléatoires tirés sur le GPU (torch), tick_skip 8, reset au but ou après 300 s. Synchronisation hôte à chaque step (indices
de reset) : **borne basse** du débit de la sim. Ni observation, ni politique, ni PPO.

| Mode | Arènes | env-steps/s | pas agents/s | ticks/s |
|---|---|---|---|---|
| 1v1 | 1 024 | 205 446 | 410 891 | 1,64M |
| 1v1 | 4 096 | **343 877** | **687 753** | 2,75M |
| 1v1 | 16 384 | 320 244 | 640 489 | 2,56M |
| 2v2 | 1 024 | 149 921 | 599 685 | 1,20M |
| 2v2 | 4 096 | 201 061 | 804 245 | 1,61M |
| 2v2 | 16 384 | 207 494 | 829 977 | 1,66M |
| 3v3 | 1 024 | 113 078 | 678 467 | 0,90M |
| 3v3 | 4 096 | 139 665 | 837 991 | 1,12M |
| 3v3 | 16 384 | **179 729** | **1 078 376** | 1,44M |

Comparaison, même type de session Kaggle T4 : RocketGPU **CPU** 55,3k env-steps/s en 1v1 à 4 096 arènes (M2b, a74ac7f,
2026-11-11). En 1v1, la sim CUDA fait **≈ 6,2 fois** ce débit (343,9k / 55,3k). La 2e T4 n'est pas encore utilisée.

## P1 — Parité CPU ↔ CUDA : identique au bit près
`rg_backend_parity.py record` (64 arènes, 150 steps = 10 s de jeu, contrôles aléatoires, sans reset) sur les builds CPU et
CUDA de la même source corrigée, puis `compare` :
- 1v1 (128 voitures) et 3v3 (384 voitures) : écart **nul** sur la position et la vitesse des voitures et de la balle, à
  chaque step de 0 à 10 s (`first_diff_step` = aucun).
- Contrôles : l'enregistrement CUDA a bien `cuda: true` ; les voitures se déplacent (médiane ≈ 4 000 uu en 10 s) et la balle
  est frappée (jusqu'à ≈ 5 400 uu) : les trajectoires ne sont pas triviales.
- Conséquence : la parité avec RocketSim mesurée sur le build CPU (84/85 scénarios, `docs/research/ecosystem_2026-12.md`)
  vaut aussi pour le build CUDA sur T4.

## Lecture
- P0 et P1 sont atteints : le plafond CPU de Kaggle est levé pour la simulation.
- Débit utile non encore mesuré : obs, politique, retour des données vers le learner et PPO vont le réduire. C'est P2.
- Le maximum de 1v1 est à 4 096 arènes (16 384 arènes : −7 %) ; en 3v3, le débit croît encore à 16 384 arènes.
- À faire en P2 : resets sur le GPU (`step_with_device_commands`) au lieu de la synchronisation par step ; répartition des
  2 T4 (sim et learner) ; mesure de bout en bout.
- Ouvert : l'écart `hit_fast_offset` contre RocketSim, apparu entre f0508a1 et 1.4.1 (CPU, local).
