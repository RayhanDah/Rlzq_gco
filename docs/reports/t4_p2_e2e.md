# Sonde T4 P2 (ADR-015) : bout en bout « tout GPU » sur 2 T4 — 2026-12-01

## Conditions
| Élément | Valeur |
|---|---|
| Commande | `python scripts/kaggle_probe.py --user <pseudo> --acc t4 --parts p2 --budget-min 70 --push` |
| Kernel | `rlgco-probe-t4` version 4, parti à 18:49:50 UTC, fini en 1 263 s (21 min), toutes les étapes en code 0 |
| Commit | 8fcf41a |
| Matériel | Kaggle `NvidiaTeslaT4` : 4 vCPU, 2 × Tesla T4 15 360 Mio (compute 7.5) |
| Logiciel | nvcc CUDA 13.0 (V13.0.88), Python 3.13.16, torch 2.11.0+cu130, numpy 2.1.3 |
| Simulateur | RocketGPU 1.4.1 (506bb8a) + correctif sm_75, build CUDA en 949 s, build CPU en 96 s |
| Graines | bancs : 0 ; parité env : 20261201 |
| Sorties | `kaggle_out/probe-t4-p2/` (non versionné) : `probe.json`, `parity_env/*`, `bench_e2e/*.json`, `logs/*`, build CUDA archivé `rocketgpu-cuda-sm75p.tar.gz` (17,6 Mo) |

## Parité env CUDA ↔ env CPU : validée
`rg_backend_parity.py record-env` (64 arènes, `GpuEnv`, actions aléatoires, resets au but) sur les builds CPU et CUDA,
puis `compare-env` :

| Mode | Steps | Écart max des obs | 1er step > 1e-4 | Récompenses | Terminaisons | Buts (CPU, CUDA) |
|---|---|---|---|---|---|---|
| 1v1 | 600 (40 s) | 4,8e-7 | aucun | identiques | identiques | 4, 4 |
| 3v3 | 600 (40 s) | 2,4e-7 | aucun | identiques | identiques | 30, 30 |

Le chemin propre à CUDA (lecture de l'état sur le GPU via `__cuda_array_interface__`, contrôles et resets écrits sur le
GPU) donne les mêmes obs que le chemin CPU, à l'arrondi float32 près. Il donne aussi les mêmes buts, récompenses et
resets. Sur le laptop, ce chemin n'avait jamais tourné : il est maintenant validé.

## Débit de bout en bout
`bench_gpu_e2e.py --iters 8 --warmup 2`, médiane des 6 itérations mesurées.
- Paramètres : tick_skip 8 ; politique MLP 256 × 3 ; valeur MLP 512 × 3 ; 2 époques ; minibatch 65 536 ; fp16
  (autocast + GradScaler) sauf mention contraire.
- Pas agents/s : pas appris par seconde au mur, sur collecte et apprentissage réunis.
- Collecte : sim, obs torch, inférence, échantillonnage et resets, sur cuda:0.
- Overlap : le learner (cuda:1) apprend sur le lot *n* pendant que cuda:0 collecte le lot *n+1*, avec un retard d'une
  version de politique.

| Config | Lot | **Pas agents/s** | Collecte (pas/s) | Collecte (s) | Learn (s) | Mém. pilote GPU0 / GPU1 (Go) |
|---|---|---|---|---|---|---|
| 1v1, 4 096, tout sur cuda:0 | 262 144 | 354 824 | 480 403 | 0,546 | 0,193 | 1,86 / 0,10 |
| 1v1, 4 096, learner cuda:1, séquentiel | 262 144 | 354 450 | 489 065 | 0,536 | 0,202 | 1,18 / 0,97 |
| 1v1, 4 096, learner cuda:1, overlap | 262 144 | **472 142** | 473 346 | 0,554 | 0,204 | 1,18 / 0,97 |
| 2v2, 4 096, overlap | 524 288 | **581 244** | 582 159 | 0,901 | 0,452 | 2,02 / 1,22 |
| 3v3, 4 096, overlap | 786 432 | **606 860** | 607 507 | 1,295 | 0,711 | 3,13 / 1,55 |
| 1v1, 16 384, overlap | 1 048 576 | 505 739 | 506 076 | 2,072 | 0,844 | 3,21 / 1,32 |
| 3v3, 16 384, overlap, 16 steps | 1 572 864 | **753 267** | 753 812 | 2,088 | 1,469 | 8,34 / 2,28 |
| 1v1, 4 096, overlap, politique 1 024 | 262 144 | 337 461 | 409 812 | 0,640 | 0,775 | 1,21 / 1,60 |
| 1v1, 4 096, tout sur cuda:0, **fp32** | 262 144 | 188 557 | 407 832 | 0,643 | 0,747 | 2,27 / 0,10 |

Référence, même type de session Kaggle T4 mais autre pile (sim CPU, `long_s0` jour 1, commit 543ef49, 2026-11-24) :
médiane de **70,5k** pas agents/s et 61,5k pas appris/s au mur. Le réseau de `long_s0` est celui de son run : ce n'est pas
une comparaison à réseau égal.

## Lecture
- **Répartition des GPU retenue : sim et collecte sur cuda:0, learner sur cuda:1, en overlap.** En 1v1 à 4 096 arènes,
  elle fait +33 % sur « tout sur une T4 » (472k contre 355k). Déplacer le learner sans overlap ne change rien (354k).
- **Facteur sur la pile actuelle : ≈ 6,7× en 1v1** (472k / 70,5k). En 2v2 et 3v3, le facteur est de 8 à 11 en pas agents
  (581k à 753k). Le critère de révision d'ADR-015 (moins de 2 fois ≈ 60k/s) n'est pas déclenché.
- **En overlap, le goulot est la collecte**, et le learner attend :
  - 1v1 : 0,20 s de learn contre 0,55 s de collecte, donc cuda:1 est inactif ≈ 63 % du temps ;
  - 3v3 à 16 384 arènes : 1,47 s contre 2,09 s.

  Levier suivant, **non mesuré** : un second collecteur sur cuda:1, qui ferait deux pipelines et un learner.
- **Coût du pipeline autour de la sim : ≈ 30 %.**
  - 1v1 : la collecte fait 240k env-steps/s, contre 344k pour la sim seule en P1.
  - 3v3 : 754k pas agents/s, contre 1,08M.

  Ce coût réunit les obs torch, l'inférence et les resets.
- **fp16 est indispensable sur T4** : le learner est 3,9 fois plus rapide qu'en fp32 (0,19 s contre 0,75 s), et le débit
  total 1,9 fois plus élevé.
- **Un réseau plus large rend le learner goulot** : avec une politique de 1 024, le learn prend 0,78 s pour 0,64 s de
  collecte (337k). La taille du réseau P3 se choisira avec ce budget en tête.
- Mémoire : au plus 8,3 Go sur GPU0, pour la config 3v3 à 16 384 arènes en 16 steps. Il reste de la marge sur 15 Go.

## Limites
- Bancs courts, avec 6 itérations mesurées, un seul passage et une seule graine : ce sont des ordres de grandeur, pas des
  débits soutenus sur 12 h.
- On mesure un débit, pas un apprentissage :
  - l'env P2 n'a pas de troncature no-touch ni de self-play ;
  - l'obs est par mode, pas encore multi-modes ;
  - l'effet sur PPO du retard d'une version en overlap n'est pas mesuré (KL max 0,0133 sur ces bancs).
- Le build CUDA coûte ≈ 16 min par session. Il est archivé dans la sortie du kernel, mais pas encore réutilisé.

## Suite
- Mettre le build CUDA dans le dataset privé, pour ne plus le refaire à chaque session.
- P3 :
  - obs multi-modes invariante par permutation et politique à attention, à dimensionner selon le budget du learner
    mesuré ici ;
  - self-play à vivier ;
  - troncature no-touch ;
  - env d'entraînement réel ;
  - smoke test 1M.
- Ensuite, le gate G4.
- Toujours ouvert : l'écart `hit_fast_offset` RocketSim ↔ RocketGPU 1.4.1.
