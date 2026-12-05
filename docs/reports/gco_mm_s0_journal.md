# Journal du run `gco_mm_s0` (ADR-017)

## Session 1 — 2026-12-02
| Élément | Valeur |
|---|---|
| Kernel | `rlgco-gco-mm-s0-t4` v3, Kaggle `NvidiaTeslaT4` (4 vCPU, 2 × T4), commit b80a865 |
| Lancement | `kaggle_long.py --run gco_mm_s0 start --push`, 2026-12-02 01 h 41 UTC, pack it. 60 |
| Durée | 39 920 s au total, dont build CUDA 978 s et entraînement 38 906 s ; arrêt par `--max-hours`, code 0 |
| Itérations | 60 → 22 127 (7 830 479 776 pas appris, 39 % des 20B) |
| Débit | médiane 200,6k pas appris/s (p10 191,4k, p90 212,7k) ; 212k sur les 2 000 premières it., 196k sur les dernières |
| Gardes | aucun STOP, aucune restauration ; KL > 0,05 sur 5 it. isolées (max 0,196 à l'it. 73) ; entropie min 4,04 (ln 90 = 4,50) ; 91 `grad_norm` infinis (dépassements fp16, pas sautés par le scaler) |
| Relais | `fetch`, `sync --apply` (60 → 22 127, 12 fichiers), `pack --push` (it. 22 127, sha 88b59cba) |

Le débit baisse d'environ 8 % au fil de la session ; cause non établie. En self-play, la part d'épisodes finis par un
but passe de 4,5 % (2 000 premières it.) à 13,4 % (2 000 dernières), le reste étant tronqué par le no-touch.

### Évaluation contre l'aléatoire
Commande, pour chaque instantané : `ROCKETGPU_PY_DIR=vendor/build/rocketgpu-cpu-v141/python
ROCKETGPU_COLLISION_MESH_DIR=vendor/collision_meshes .venv/Scripts/python scripts/eval_gpu.py --policy
checkpoints/gco_mm_s0/eval_snapshots/pi_itNNNNNNNN.pt --modes 1,2,3 --arenas 128 --episodes-per-arena 4 --out
runs/gco_mm_s0_eval/pi_itNNNNNNNN.json`. Graine par défaut, mode `sample`, 512 épisodes par mode, laptop CPU
(RocketGPU 1.4.1 CPU), 2026-12-02. IC de Wilson à 95 % : ± 4 points environ autour de 50 %.

| Instantané | Pas appris | 1v1 V / D / touche | 2v2 V / D / touche | 3v3 V / D / touche |
|---|---|---|---|---|
| it. 2 826 | 1,0B | 9,4 / 1,0 / 37,3 % | 11,7 / 2,0 / 49,2 % | 16,4 / 2,5 / 66,4 % |
| it. 5 652 | 2,0B | 32,4 / 1,0 / 86,1 % | 35,4 / 0,6 / 96,9 % | 38,3 / 1,2 / 98,2 % |
| it. 8 478 | 3,0B | 49,6 / 2,1 / 90,4 % | 46,3 / 0,6 / 95,1 % | 50,0 / 0,8 / 97,9 % |
| it. 11 304 | 4,0B | 64,3 / 2,5 / 97,7 % | 57,4 / 1,2 / 99,2 % | 48,6 / 0,6 / 100 % |
| it. 14 130 | 5,0B | 61,3 / 2,7 / 97,1 % | **70,3** / 0,8 / 99,2 % | **68,9** / 0,4 / 100 % |
| it. 16 956 | 6,0B | 34,6 / 2,3 / 95,5 % | 46,1 / 0,8 / 97,5 % | 47,7 / 0,2 / 99,0 % |
| it. 19 782 | 7,0B | 58,2 / 7,8 / 99,2 % | 65,0 / 3,5 / 99,8 % | 62,1 / 1,4 / 100 % |

Lecture :
- Progrès net jusqu'à 5B dans les trois modes. Le premier contact, bloquant de la 4a (9–14 % de touche à 1B), est
  acquis vers 2B ; il dépasse 97 % à 4B.
- **Creux à 6B** dans les trois modes (− 14 à − 27 points de victoire, au-delà des IC), rattrapé en partie à 7B. Les
  défaites contre l'aléatoire montent à 7,8 % en 1v1 à 7B. Ces deux signaux viennent d'un seul point de mesure chacun :
  à suivre sur les instantanés de la session 2.
- La comparaison avec `long_s0` (34,3 % de victoires en 1v1 à 7,5B) n'est pas faite à protocole égal : éval v1 et
  autre nombre d'épisodes. Le critère de succès d'ADR-017 passe par le tête-à-tête `scripts/eval.py`, pas par ce tableau.

### Tournoi 1v1 entre instantanés (2026-12-02)
Round-robin des 7 instantanés et du dernier instantané d'éval de `long_s0` (it. 174 382, 9,4B, 1v1 seul) :
`scripts/eval.py --a <A> --b <B> --episodes 4000 --n-envs 128 --seed 0` (préfixe `v2:` pour `gco_mm_s0`), mode
`sample`, kickoff → premier but, côtés échangés par paire ; RocketGPU 1.4.1 CPU sur le laptop, commit 518be90.
Sorties : `runs/gco_mm_s0_tournament/`. Elo de Bradley-Terry sur les parties décisives (nuls exclus), ancré sur 1B.

| Instantané | 1B | 2B | 3B | 4B | 5B | 6B | 7B | `long_s0` 9,4B |
|---|---|---|---|---|---|---|---|---|
| Elo BT | 0 | +406 | +503 | +544 | +617 | +616 | **+748** | +670 |

- Chaque instantané bat tous les précédents en tête-à-tête, IC 95 % hors de 0 pour les 21 paires, 6B sur 5B compris
  (+51 [+16, +85]). Le creux à 6B vu contre l'aléatoire n'est pas une régression.
- **7B bat `long_s0` : +99 Elo décisif [+62, +140]** (225 V, 3 648 N, 127 D). 4B, 5B et 6B perdent contre lui
  (− 117, − 70, − 62).
- Ce n'est pas encore le critère de succès d'ADR-017 : l'étalon doit être le *meilleur* instantané de `long_s0` (pas
  encore choisi, ici le dernier) et le test un SPRT +100 Elo pré-enregistré, sur l'instantané final.
- Nuls : 81 à 92 % entre instantanés d'au moins 2B.

## Session 2 — 2026-12-02 / 03
| Élément | Valeur |
|---|---|
| Kernel | `rlgco-gco-mm-s0-t4` v5, Kaggle `NvidiaTeslaT4` (4 vCPU, 2 × T4), commit 048468d ; v4 (13 h 39 UTC) resté en file ≈ 2 h sans T4 libre, annulé |
| Lancement | `kaggle_long.py --run gco_mm_s0 start --push`, 2026-12-02 ≈ 15 h 40 UTC, démarré 17 h 55 UTC, pack it. 22 127 |
| Durée | 39 915 s au total : build CUDA 995 s, smoke préalable 123 s, entraînement 38 774 s ; arrêt par `--max-hours`, code 0 |
| Itérations | 22 127 → 44 414 (15 717 581 632 pas appris au total, 79 % des 20B) |
| Débit | médiane 205,1k pas appris/s (p10 198,1k, p90 208,6k), stable (204,5k–206,1k par tranche de 1 000 it.) |
| Gardes | aucun STOP ni restauration ; KL > 0,05 sur 3 it. (max 0,0515) ; entropie min 2,87 ; 100 `grad_norm` infinis (fp16) |
| Relais | `fetch`, `sync --apply` (22 127 → 44 414, 13 fichiers), `pack --push` (it. 44 414, sha 588e0ee5) |

**Changement de régime** (médianes par tranche de 1 000 it., `runs/gco_mm_s0/train.jsonl`, self-play) :

| Pas appris | Buts / it. | Troncatures no-touch / it. | Nuls self-play | Entropie |
|---|---|---|---|---|
| 7,8B | 54 | 175 | 76 % | 4,09 |
| 8,9B | 77 | 41 | 36 % | 3,83 |
| 10,0B | 116 | 6 | 5 % | 3,56 |
| 11,0B | 157 | 1 | 0 % | 3,36 |
| 15,6B | 203 | 0 | 0 % | 2,93 |

Entre 7,8B et 10,3B, les épisodes cessent de finir par 20 s sans touche : la part d'épisodes finis par un but passe de
25,5 % (2 000 premières it. de la session) à 89,7 % (2 000 dernières). L'entropie baisse de 4,09 à 2,93.

### Smoke préalable : coût des états génériques (ADR-018)
`smoke_runs/smoke/train.jsonl` du même kernel (commit 048468d, 2 × T4, mélange 2 048 / 1 024 / 683, politique neuve) :
it. 5–29 en GCO-S, it. 32–59 avec p_kick = 0,2.

| | Pas appris/s (médiane) | Collecte (s/it.) | Départs génériques / it. |
|---|---|---|---|
| GCO-S | 219,2k | 1,614 | 0 |
| p_kick = 0,2 | 171,9k | 2,058 | 173,5 |

Surcoût **− 21,6 %** : au-delà du critère de révision d'ADR-018 (15 %). Politique neuve : les épisodes y finissent
surtout par le no-touch ; le nombre de départs par it. est proche de celui du run réel (≈ 210 épisodes / it.), mais le
coût réel avec p_kick 0,2 → 0,8 n'est pas mesuré. Aucune valeur non finie.

### Évaluation contre l'aléatoire, session 2 (2026-12-03)
Même commande et même protocole que pour la session 1 (512 épisodes par mode, `sample`, graine par défaut, laptop
CPU, RocketGPU 1.4.1 CPU). Commits 048468d à 70437d6 : `scripts/eval_gpu.py` n'a pas changé entre eux.
Sorties : `runs/gco_mm_s0_eval/`.

| Instantané | Pas appris | 1v1 V / D / touche | 2v2 V / D / touche | 3v3 V / D / touche |
|---|---|---|---|---|
| it. 19 782 (rappel) | 7,0B | 58,2 / 7,8 / 99,2 % | 65,0 / 3,5 / 99,8 % | 62,1 / 1,4 / 100 % |
| it. 22 608 | 8,0B | 18,8 / 2,3 / 78,9 % | 25,8 / 2,0 / 90,2 % | 37,1 / 2,7 / 97,9 % |
| it. 25 434 | 9,0B | 31,8 / 2,3 / 89,8 % | 58,2 / 2,0 / 99,0 % | 68,8 / 2,9 / 99,4 % |
| it. 28 260 | 10,0B | 51,4 / 2,1 / 98,2 % | 76,6 / 2,9 / 99,8 % | 86,3 / 3,1 / 100 % |
| it. 31 086 | 11,0B | 88,5 / 0,6 / 100 % | 96,5 / 0,6 / 100 % | 98,8 / 0,6 / 100 % |
| it. 33 912 | 12,0B | 91,2 / 1,2 / 100 % | 97,3 / 1,2 / 100 % | 99,0 / 0,6 / 100 % |
| it. 36 738 | 13,0B | 99,2 / 0,0 / 100 % | 99,8 / 0,2 / 100 % | 100 / 0,0 / 100 % |
| it. 39 564 | 14,0B | 99,4 / 0,0 / 100 % | 98,8 / 1,0 / 100 % | 100 / 0,0 / 100 % |
| it. 42 390 | 15,0B | **99,2** / 0,4 / 100 % | **99,8** / 0,2 / 100 % | **99,8** / 0,2 / 100 % |

Lecture :
- **Creux à 8B**, plus profond que celui de 6B : 1v1 18,8 %, et la touche retombe à 78,9 %. Il coïncide avec le début
  de la bascule vue en entraînement (fin des épisodes no-touch). Hypothèse : changement de stratégie en self-play ;
  elle n'est pas vérifiée.
- Ensuite, la progression est monotone dans les trois modes. À partir de 13B, l'aléatoire est battu à ≥ 99 % : ce
  test est **saturé** et ne départage plus les instantanés. Seul le tête-à-tête mesure encore le progrès.

### Tête-à-tête 1v1 de 15B (it. 42 390), 2026-12-03
Il suit le même protocole que le tournoi de la session 1 :
- `scripts/eval.py --a v2:<15B> --b <B> --episodes 4000 --n-envs 128 --seed 0 --out runs/gco_mm_s0_tournament/mm15B_vs_<B>.json` ;
- `sample`, du kickoff au premier but ;
- côtés échangés par paire ;
- laptop CPU, commit 70437d6.

L'Elo décisif vaut 400·log10(p / (1 − p)) ; l'IC est celui de Wilson à 95 %.

| Adversaire | V / D / N | Victoires décisives | Elo décisif |
|---|---|---|---|
| `gco_mm_s0` 7B (it. 19 782) | 3 898 / 86 / 16 | 97,8 % [97,4, 98,2] | **+662** [+632, +694] |
| `gco_mm_s0` 11B (it. 31 086) | 3 640 / 330 / 30 | 91,7 % [90,9, 92,4] | **+417** [+401, +433] |
| `long_s0` 9,4B (it. 174 382) | 3 944 / 44 / 12 | 98,9 % [98,6, 99,1] | **+782** [+738, +825] |

- Les nuls tombent sous 1 %, contre 81 à 92 % dans le tournoi de la session 1. Les parties se décident désormais.
- 15B bat encore nettement 11B, alors que le test contre l'aléatoire est saturé depuis 13B : le progrès continue.
- Contre le dernier instantané de `long_s0`, l'écart dépasse de loin le seuil de +100 Elo d'ADR-017. **Ce n'est pas
  encore le critère de succès** : il faut l'étalon *meilleur* instantané de `long_s0`, un SPRT pré-enregistré et
  l'instantané final.

## Session 3 — 2026-12-03 (crash)
| Élément | Valeur |
|---|---|
| Kernel | `rlgco-gco-mm-s0-t4` v7, 2 × T4, commit 71d9323, `--session-hours 5` ; v6 (12 h) annulé en file |
| Lancement | démarré 10 h 51 UTC, pack it. 44 414 (sha 588e0ee5), états génériques dès 44 414 (ADR-018) |
| Durée | 3 739 s : build CUDA 1 025 s, smoke préalable 132 s (vert), entraînement 2 556 s, **code 1** (`run_failed`) |
| Itérations | 44 414 → 45 575 ; checkpoints archivés jusqu'à 45 513 (16,1B) ; `sync --apply` 44 414 → 45 513 |
| Débit | médiane 161,9k pas appris/s avec p_kick 0,20 → 0,26 (≈ 183 départs génériques par it.), contre 205,1k en session 2 |
| Santé jusqu'au crash | aucune valeur non finie dans le journal ; KL ≈ 0,007 ; entropie 2,80 ; ≈ 230 buts par it. ; 5 `grad_norm` infinis (fp16) |
| Crash | it. 45 576, pendant la collecte : `Assertion probability tensor contains either inf, nan or element < 0` (CUDA) |

Diagnostic et suite : ADR-018, section Conséquences. Retour au GCO-S à partir de l'it. 45 513 (`--generic-until-it`).

## Session 4 — 2026-12-03 (retour au GCO-S)
| Élément | Valeur |
|---|---|
| Kernel | `rlgco-gco-mm-s0-t4` v8, 2 × T4, commit d3ec82a, `--session-hours 3.8` (délai du kernel 3 h 58) |
| Lancement | démarré ≈ 18 h 02 UTC, pack it. 45 513 (sha 6977fc58), `--generic-until-it 45513` : GCO-S |
| Durée | 10 996 s : build CUDA 927 s, smoke préalable 120 s (vert), entraînement 9 917 s, statut `paused` (arrêt horaire) |
| Itérations | 45 513 → 51 281 (5 767 it., 2,04B pas appris) ; cumul **18,15B** (90,7 % du budget) |
| Débit | médiane 207,8k pas appris/s (p10 200,4k, p90 211,8k), stable du début à la fin |
| Santé | 0 KL > 0,05 ; 26 `grad_norm` infinis et 1 NaN (it. 50 293), mises à jour fp16 sautées ; aucune garde ni restauration |
| Démarrages | p_kick = 1 sur toute la session, 0 départ générique : la fin de fenêtre ADR-018 a pris effet |

Mesures sur `runs/gco_mm_s0/train.jsonl` (laptop, 2026-12-03). Le journal garde les 63 lignes de la session 3 au-delà
de l'it. 45 513, avant la ligne de reprise : l'analyse de la session 4 part de cette ligne.

| Fenêtre (it.) | Épisodes / it. | Finis par but | Sans touche (cumul) | Entropie | Var. expliquée | Victoires self-play |
|---|---|---|---|---|---|---|
| 43 414–44 414 (S2, GCO-S) | 226,1 | 89,8 % | 337 | 2,97 | 0,880 | 52,8 % |
| 44 414–45 513 (S3, génériques) | 251,6 | 90,8 % | 527 | 2,92 | 0,881 | 52,7 % |
| 45 513–46 513 (S4) | 229,2 | 89,8 % | 407 | 2,84 | 0,877 | 51,7 % |
| 48 000–49 000 (S4) | 228,1 | 89,6 % | 311 | 2,77 | 0,876 | 52,6 % |
| 50 281–51 281 (S4) | 233,7 | 89,9 % | 317 | 2,66 | 0,876 | 52,5 % |

- Retour au régime de la session 2 : même nombre d'épisodes par itération et même part de buts.
- L'entropie baisse régulièrement (2,84 → 2,66), au rythme du calendrier d'`ent_coef` (0,0036 → 0,0027).
- Reste 5 235 it. (1,85B) : ≈ 2,5 h d'entraînement au débit mesuré, plus ≈ 18 min de build et de smoke (estimé).

### Tête-à-tête 1v1 de 18B (it. 50 868), 2026-12-03
Même protocole que pour 15B : `scripts/eval.py --a v2:<18B> --b <B> --episodes 4000 --n-envs 128 --seed 0 --out
runs/gco_mm_s0_tournament/mm18B_vs_<B>.json`, avec `ROCKETGPU_PY_DIR` et `ROCKETGPU_COLLISION_MESH_DIR` comme plus haut ;
laptop CPU, commit 9f6c091 ; 311 s et 204 s.

| Adversaire | V / D / N | Victoires décisives | Elo décisif |
|---|---|---|---|
| `gco_mm_s0` 15B (it. 42 390) | 2 911 / 1 054 / 35 | 73,4 % [72,2, 74,6] | **+176** [+166, +187] |
| `long_s0` 9,4B (it. 174 382) | 3 928 / 55 / 17 | 98,6 % [98,3, 98,9] | **+742** [+703, +780] |

- 18B bat nettement 15B : le progrès continue entre 15B et 18B, malgré la fenêtre générique et le crash de la session 3.
- Contre `long_s0`, l'écart reste du même ordre que celui de 15B (+782 [+738, +825]) : les IC se chevauchent, cet
  adversaire ne départage plus les instantanés récents.

## Session 5 — 2026-12-03/04 (prolongation ADR-019, LR remonté)
| Élément | Valeur |
|---|---|
| Kernel | `rlgco-gco-mm-s0-t4` v9, 2 × T4, commit 20d55a0, `--max-hours 10,768` |
| Lancement | démarré ≈ 21 h 48 UTC, pack it. 51 281 (sha 21435749), GCO-S, calendrier ADR-019 |
| Durée | 39 916 s : build CUDA 957 s, smoke préalable 148 s (vert), entraînement 38 778 s, statut `paused` (arrêt horaire) |
| Itérations | 51 281 → 73 787 (22 506 it., 7,96B pas appris) ; cumul **26,11B** (26 % du budget de 100B) |
| Débit | médiane 208,0k pas appris/s (p10 197,5k, p90 213,7k), stable |
| Santé | 0 KL > 0,05 (max 0,027) ; 111 `grad_norm` non finis dont 9 NaN, mises à jour fp16 sautées ; aucune garde ni restauration |
| Calendrier | LR 8e-5 → 7,71e-5, `ent_coef` 0,00274 → 0,00267 ; p_kick = 1, 0 départ générique |
| Réintégration | `fetch` puis `sync --apply` (2026-12-04), 14 fichiers, checkpoints jusqu'à `ckpt_000112_it00073787.pt` |

Mesures sur `runs/gco_mm_s0/train.jsonl` (laptop, 2026-12-04), à partir de la ligne de reprise.

| Fenêtre (it.) | Épisodes / it. | Finis par but | Sans touche (fenêtre) | Entropie | Var. expliquée | Victoires self-play |
|---|---|---|---|---|---|---|
| 51 281–52 281 | 231,8 | 89,7 % | 281 | 2,42 | 0,874 | 50,0 % |
| 55 000–56 000 | 224,1 | 88,5 % | 287 | 2,27 | 0,873 | 50,9 % |
| 60 000–61 000 | 218,9 | 88,0 % | 313 | 2,22 | 0,867 | 51,1 % |
| 65 000–66 000 | 216,8 | 88,0 % | 300 | 2,09 | 0,864 | 52,2 % |
| 70 000–71 000 | 224,3 | 89,4 % | 271 | 1,98 | 0,866 | 52,7 % |
| 72 787–73 787 | 221,9 | 88,4 % | 273 | 1,98 | 0,865 | 51,0 % |

**Saut d'entropie à la remontée du LR** (moyennes par fenêtre) :

| Fenêtre (it.) | Entropie | KL | Clip | LR |
|---|---|---|---|---|
| 50 781–51 281 (fin S4) | 2,64 | 0,0043 | 0,035 | 6,5e-5 |
| 51 281–51 381 | 2,57 | 0,0088 | 0,071 | 8,0e-5 |
| 51 781–52 281 | 2,36 | 0,0066 | 0,055 | 8,0e-5 |
| 52 281–53 281 | 2,32 | 0,0064 | 0,052 | 8,0e-5 |

- L'entropie perd 0,28 dans les 1 000 premières itérations, contre 0,18 sur toute la session 4. Ensuite elle reprend
  une pente d'environ − 0,035 par 1 000 it. et finit à 1,92 (it. 73 786).
- L'alerte K2 (`entropy_low`, < 2,25) s'allume à l'it. 52 242 et reste allumée sur 16 183 it. C'est une alerte seule :
  le STOP K2 est coupé après 1B (ADR-017 I1) et le plancher de 0,45 est loin.
- KL et clip reviennent vite à un niveau stable (≈ 0,0064 et 0,051), au-dessus de la session 4 comme attendu avec un
  LR plus haut.

### Tête-à-tête 1v1 de 26B (it. 73 476) et 22B (it. 62 172), 2026-12-04
Même protocole que pour 18B : `scripts/eval.py --a v2:<A> --b <B> --episodes 4000 --n-envs 128 --seed 0 --out
runs/gco_mm_s0_tournament/<A>_vs_<B>.json`, avec `ROCKETGPU_PY_DIR` et `ROCKETGPU_COLLISION_MESH_DIR` comme plus haut ;
laptop CPU, commit 528b6cc ; 361 s, 165 s et 526 s.

| Partie | V / D / N | Victoires décisives | Elo décisif |
|---|---|---|---|
| 26B contre `gco_mm_s0` 18B (it. 50 868) | 2 988 / 960 / 52 | 75,7 % [74,5, 76,8] | **+197** [+187, +208] |
| 22B contre `gco_mm_s0` 18B (it. 50 868) | 2 589 / 1 358 / 53 | 65,6 % [64,3, 66,8] | **+112** [+103, +122] |
| 26B contre `long_s0` 9,4B (it. 174 382) | 3 930 / 61 / 9 | 98,5 % [98,1, 98,8] | **+724** [+687, +760] |

- Le progrès continue malgré la baisse d'entropie : 22B bat 18B, et 26B bat 18B plus nettement que 22B.
  L'écart 26B contre 22B n'est pas mesuré (≈ + 85 par différence, estimé, non mesuré).
- Le gain de 18B à 26B (+197 pour 8B) est du même ordre que celui de 15B à 18B (+176 pour 3B) : par milliard de pas, le
  progrès ralentit (estimé à partir de deux paires, non ajusté).
- `long_s0` reste saturé (+724, IC chevauchant +742 de 18B) : il ne départage plus rien.
- Le test contre l'aléatoire n'a pas été refait : il est saturé depuis 13B.

## Session 6 — 2026-12-05 (impasse au kickoff en self-play)
| Élément | Valeur |
|---|---|
| Kernel | `rlgco-gco-mm-s0-t4` v10, 2 × T4, commit 4a64193, démarré ≈ 00 h 07 UTC |
| Lancement | pack it. 73 787 (sha c54fa3e1), GCO-S, calendrier ADR-019 |
| Durée | 39 917 s : build CUDA 975 s, smoke préalable 144 s (vert), entraînement 38 750 s, statut `paused` (arrêt horaire) |
| Itérations | 73 787 → 96 282 (22 494 it., 7,96B pas appris) ; cumul **34,07B** (34 % du budget de 100B) |
| Débit | médiane 207,0k pas appris/s (p10 199,0k, p90 212,6k), stable |
| Santé | 0 KL > 0,05 (max 0,020) ; 109 `grad_norm` non finis dont 11 NaN, mises à jour fp16 sautées ; aucune garde ni restauration |
| Calendrier | LR 7,71e-5 → 7,42e-5, `ent_coef` 0,00267 → 0,00260 ; p_kick = 1, 0 départ générique |
| Réintégration | `fetch` puis `sync --apply` (2026-12-05), 13 fichiers, checkpoints jusqu'à `ckpt_000145_it00096282.pt` |

Mesures sur `runs/gco_mm_s0/train.jsonl` (laptop, 2026-12-05).

| Fenêtre (it.) | Épisodes / it. | Finis par but | Sans touche (fenêtre) | Entropie | Var. expliquée | Victoires self-play |
|---|---|---|---|---|---|---|
| 73 787–74 787 | 218,9 | 88,8 % | 267 | 2,00 | 0,863 | 52,3 % |
| 78 000–79 000 | 214,8 | 87,6 % | 239 | 1,95 | 0,862 | 50,6 % |
| 83 000–84 000 | 205,2 | 86,6 % | 177 | 1,89 | 0,861 | 51,1 % |
| 88 000–89 000 | 243,8 | 55,8 % | 82 050 | 2,06 | 0,857 | 35,0 % |
| 93 000–94 000 | 245,3 | 54,7 % | 86 032 | 2,05 | 0,857 | 34,2 % |
| 95 282–96 282 | 255,8 | 47,4 % | 108 807 | 2,10 | 0,854 | 30,3 % |

**Rupture à l'it. ≈ 86 200** (moyennes par 200 it.) : les épisodes sans touche passent de 0,2 à 14 par itération
(86 200), puis 84 (87 000) et 116 (87 600). La part finie par but tombe de 86 % à 44–55 %. Les nuls contre le pool
montent de 0 à 30–39 %, et la victoire contre le pool baisse de 51 % à 30–35 %. L'entropie remonte (1,93 → 2,10), KL et
clip baissent (0,0060 → 0,0048, 0,051 → 0,040). La variance expliquée reste ≈ 0,86. Aucune garde ne voit cette rupture :
elle n'est ni un NaN, ni une chute d'EV, ni une entropie sous le plancher.

### Diagnostic : impasse au kickoff contre soi-même (2026-12-05)
Mêmes variables `ROCKETGPU_*` que plus haut ; laptop CPU, commit 4a64193.

1. **Contre l'aléatoire, rien ne change** (`scripts/eval_gpu.py`, 512 épisodes par mode, sorties
   `runs/gco_mm_s0_eval/pi_it000{84780,87606,96084}.json`) : 30B, 31B et 34B gagnent 510 à 512 épisodes sur 512 dans
   chaque mode, avec 100 % de touche.
2. **Miroir** : `scripts/eval.py --a v2:<X> --b v2:<X> --episodes 1000 --n-envs 128 --seed 0`.

   | Miroir | Nuls | Épisodes sans touche | Touche de A |
   |---|---|---|---|
   | 30B contre 30B (it. 84 780) | 2,7 % | 0 % | 100 % |
   | 34B contre 34B (it. 96 084) | 58,0 % | **57,2 %** | 42,1 % |

   Sorties gardées hors du dépôt (scratchpad de session, non durables) : à refaire avec `--out runs/...` si elles doivent
   servir de preuve.
3. **Contre les versions antérieures, 34B gagne encore** : aucun épisode sans touche dans les tête-à-tête ci-dessous.

Lecture : la politique a appris à **ne pas engager le kickoff quand l'adversaire ne l'engage pas non plus**. Face à
un adversaire qui va au ballon (aléatoire, versions ≤ 30B), elle joue et gagne. Face à elle-même, les deux voitures
attendent jusqu'au no-touch de 20 s (nul, récompense 0). En GCO, un nul vaut mieux qu'un but encaissé : l'attente est
une réponse rationnelle à un miroir qui contre-attaque bien. Le prix pour l'entraînement : ≈ 40 % des épisodes de la
fin de session n'apportent aucun signal. En match réel (RLBot, sans no-touch), le comportement face à un bot qui attend
n'est pas mesuré.

### Tête-à-tête 1v1 de la session 6 (2026-12-05)
Même protocole : `scripts/eval.py --a v2:<A> --b v2:<B> --episodes 4000 --n-envs 128 --seed 0 --out
runs/gco_mm_s0_tournament/<A>_vs_<B>.json` ; laptop CPU, commit 4a64193 ; 218 à 339 s par paire.

| Partie | V / D / N | Victoires décisives | Elo décisif |
|---|---|---|---|
| 30B (it. 84 780) contre 26B | 2 390 / 1 516 / 94 | 61,2 % [59,9, 62,5] | **+79** [+70, +88] |
| 34B (it. 96 084) contre 30B | 2 231 / 1 685 / 84 | 57,0 % [55,7, 58,3] | **+49** [+40, +58] |
| 34B contre 26B | 2 721 / 1 229 / 50 | 68,9 % [67,7, 70,1] | **+138** [+128, +148] |
| 26B contre 22B (it. 62 172) | 2 538 / 1 388 / 74 | 64,6 % [63,4, 65,9] | **+105** [+95, +114] |

- 34B reste plus fort que 30B malgré l'impasse en miroir, mais le gain par milliard de pas continue de baisser : ≈ +20
  Elo/B de 26B à 30B, ≈ +12 Elo/B de 30B à 34B (deux paires, non ajusté).
- 26B contre 22B, estimé à + 85 par différence dans la section précédente, vaut + 105 mesuré.

### Échelle Elo de toutes les versions (2026-12-05)
Bradley-Terry sur les 40 tête-à-tête 1v1 de `runs/gco_mm_s0_tournament/` (67 406 parties décisives, nuls exclus,
fichier `trial_*` écarté), ajustement MM, ancre 1B = 0, IC à 95 % par 300 bootstraps binomiaux par paire, graine 0.
Script de session (`ladder.py`, hors dépôt), 2026-12-05.

| Version | It. | Elo | IC 95 % | Paires |
|---|---|---|---|---|
| 1B | 2 826 | 0 | ancre | 7 |
| 2B | 5 652 | +406 | [+386, +425] | 7 |
| 3B | 8 478 | +502 | [+483, +522] | 7 |
| 4B | 11 304 | +544 | [+527, +564] | 7 |
| 5B | 14 130 | +617 | [+596, +640] | 7 |
| 6B | 16 956 | +615 | [+590, +637] | 7 |
| `long_s0` 9,4B | 174 382 | +679 | [+656, +700] | 10 |
| 7B | 19 782 | +740 | [+718, +761] | 8 |
| 11B | 31 086 | +930 | [+897, +967] | 1 |
| 15B | 42 390 | +1 347 | [+1 319, +1 378] | 4 |
| 18B | 50 868 | +1 507 | [+1 480, +1 541] | 4 |
| 22B | 62 172 | +1 610 | [+1 581, +1 645] | 2 |
| 26B | 73 476 | +1 705 | [+1 674, +1 742] | 5 |
| 30B | 84 780 | +1 787 | [+1 755, +1 824] | 2 |
| 34B | 96 084 | +1 839 | [+1 808, +1 876] | 2 |

- Les écarts très grands (15B contre 7B : 98 % de victoires) sont mal mesurés par Bradley-Terry : l'échelle est fiable
  entre voisins, approximative pour les distances de plus de ≈ 400 Elo.
- 11B et 22B ne tiennent qu'à une ou deux paires : leurs IC sont les plus larges du haut de l'échelle.
- Entre 1B et 7B, beaucoup de parties sont nulles (no-touch) : l'Elo n'y porte que sur peu de parties décisives.
