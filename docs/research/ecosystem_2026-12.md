# Écosystème d'entraînement Rocket League — 2026-12-01 (pivot multi-modes, Kaggle T4)

Lu le 2026-12-01 par l'agent principal (pages GitHub, API GitHub, nitrolearn.net). Rien installé ni exécuté, sauf
`git fetch` de RocketGPU dans `vendor/src/RocketGPU` (lecture du source). **Tous les débits ci-dessous sont des chiffres
d'auteurs, non reproduits**, sur du matériel qui n'est pas le nôtre. Complète `docs/02_ecosystem.md` (2026-11-10).

## Contrainte Kaggle (mesurée, `docs/research/kaggle_probe.md`, a74ac7f)
4 vCPU Xeon 2,0 GHz (2 cœurs physiques), 31 Go, 2 × T4 (sm_75, 16 Go, fp16 tensor cores, ni bf16 ni TF32), CUDA 13.0.
Simulation CPU mesurée : RocketSim 36,5k env-steps/s, RocketGPU CPU 55,3k. **Toute pile dont la simulation tourne sur
CPU plafonne vers 50–60k env-steps/s sur Kaggle**, quel que soit le langage du learner.

## Simulateurs
| Projet | Licence | Dernière activité | Ce qui compte pour nous |
|---|---|---|---|
| RocketGPU (thecosmicskye) | MIT | 1.4.1, 506bb8a, 2026-11-17 | Sim batchée CPU ou CUDA. README : CUDA RTX 5090 4,47M arena-ticks/s à 1 024 arènes, 11,02M à 4 096, 19,04M à 16 384 ; CPU 9800X3D 4,64M. CUDA 12.1+ requis. Arch prise de `nvidia-smi` si non fixée. **sm_75 jamais mentionné.** |
| RocketSim v3 (Rust, ZealanL) | MIT | crate 0.3.x, oct.–nov. 2026 | CPU seulement. Base de rlgym_rs / rlgymppo_rs. |
| RocketSim v2 (C++/pip) | MIT | 2.2.1 | Notre référence de parité. |

**Échec CUDA sm_75 : cause probable trouvée (hypothèse, non vérifiée).** Notre sonde (2026-11-11) a échoué dans `cicc`
avec « Stored value type does not match pointer operand type! » pour sm_75 à sm_90, CUDA 12.9 et 13.0. Le fork
GigaLearnGPU (`PATCHES.md`) rapporte **le même message** sur RocketGPU 1.3.0 (CUDA 12.6 et 12.9) et le contourne en
modifiant les appels `__builtin_assume_aligned`. RocketGPU 1.4.1 en contient 5 (`arena_ball.hpp:1581-1582`,
`arena_geometry.hpp:4112-4113`, `env_step.hpp:3598`), les mêmes 5 qu'à f0508a1. Nous écrirons notre propre correctif
(code MIT de RocketGPU ; le code du fork, PolyForm Noncommercial, n'est pas copié).

## Piles d'entraînement
| Projet | Licence | Langage, sim | Débit annoncé (auteur) | Note |
|---|---|---|---|---|
| GigaLearnCPP | aucune (fuite) | C++ libtorch, RocketSim CPU | relatif seulement | Référence historique. |
| GigaLearnGPU (ConnorJosephDavies) | PolyForm NC 1.0 | GigaLearn + RocketGPU CUDA | 160–200k steps/s bout en bout, RTX 3070 + Ryzen 2700X, 1v1, 4 096 arènes | Créé le 2026-11-23, 0 ★. Windows/MSVC, CUDA 12.6+, arch 86/89/120 ; **pas sm_75**. 1v1 seulement, mono-GPU. |
| NitroLearn (AverageCoderx) | PolyForm NC 1.0 | Python + cœur Rust, RocketSim CPU | 569 957 vs GigaLearn 150 375 steps/s, RTX 2060 S + 18 threads, 1v1, 3×512, fp16, 8 192 jeux | Sim CPU : sur 4 vCPU, plafond Kaggle ci-dessus. |
| rlgymppo_rs (VirxEC) | GPL-2.0 | Rust, Burn 0.22 (libtorch ou CUDA), RocketSim v3 CPU via rlgym_rs | non publié | 1v1/2v2/3v3 aléatoires, self-play avec Elo et Nexto fixe. Dépend de **rlgym_rs, sans licence**. |
| indococo-ppo (fork) | GPL-2.0 | idem | 40,8k → 70,1k steps/s (libtorch TF32 + critique bf16), 1 L4 + EPYC 32 threads, 1v1, réseaux 2048-2048-1024-1024 | Gains = précision réduite et poids gardés sur GPU. TF32/bf16 absents des T4. |

## Lecture
1. Sur Kaggle le goulot est le CPU, pas le langage : Rust, C++ ou Python plafonnent tous si la sim reste sur 4 vCPU.
2. Seule une sim GPU (RocketGPU CUDA) sort de ce plafond ; aucune pile publique ne la fait tourner sur T4.
3. Les gains de learner rapportés viennent de la précision réduite (fp16 sur T4) et d'éviter les copies hôte ↔ GPU.
4. Bots cibles : Nexto/Necto ont un port RLBot v5 (`docs/02_ecosystem.md` §5). **Galactus, Kira, Rain, Chronos :
   disponibilité publique non vérifiée** (recherche web du 2026-12-01 sans résultat) ; Pulsar et Titan : pas de binaire
   public connu.

## Sources
- https://github.com/thecosmicskye/RocketGPU (README, CMakeLists.txt, LICENSE, commits)
- https://github.com/ConnorJosephDavies/GigaLearnGPU (README, PATCHES.md, LICENSE.md)
- https://github.com/AverageCoderx/NitroLearn · https://nitrolearn.net/
- https://github.com/VirxEC/rlgymppo_rs · https://github.com/SentientPlatypus/indococo-ppo · https://github.com/VirxEC/rlgym_rs
