# Smoke T4 du relais `gco_mm_s0` (ADR-017, préalable 5) — 2026-12-02

## Conditions
| Élément | Valeur |
|---|---|
| Commit | 1ec1a62 (poussé sur `main`) |
| Matériel | Kaggle `NvidiaTeslaT4` : 4 vCPU, 2 × Tesla T4 ; Python 3.13.16, torch 2.11.0+cu130, numpy 2.1.3 |
| Run | `gco_mm_s0`, config définitive d'ADR-017 (`GCO_MM_TRAIN_ARGS` de `scripts/kaggle_long.py` : 56 516 it., mélange 2 048 / 1 024 / 683, learner cuda:1 en overlap, graine 0) |
| Session 1 | `kaggle_long.py --run gco_mm_s0 pack --user <pseudo> --fresh --create --push`, puis `start --trial 30 --push` : kernel `rlgco-gco-mm-s0-t4` v1, pack neuf, `--stop-at 30` |
| Relais | `fetch`, `sync --apply` (itération 0 → 30), `pack --push` |
| Session 2 | `start --trial 30 --push` : kernel v2, reprise du pack de l'itération 30, `--stop-at 60` ; puis `fetch`, `sync --apply` (30 → 60) |
| Durée | 1 016 s et 1 035 s, dont le build CUDA de RocketGPU (940 s et 953 s) ; toutes les étapes en code 0, statut `paused` |

## Résultats
| Session | Itérations | Pas appris | **Pas appris/s** (médiane, à partir de la 4e it.) | Collecte (s) | Itération (s) | KL max |
|---|---|---|---|---|---|---|
| 1 (pack neuf) | 0 → 30 | 10 616 640 | **221 635** | 1,596 | 1,597 | 0,0071 |
| 2 (reprise) | 30 → 60 | 21 233 280 au total | **217 243** | — | — | 0,0122 (sur les 60) |

- **Reprise** : la session 2 affiche `reprise de ckpt_000001_it00000030.pt : itération 30, 10616640 pas agents`. Le journal
  réintégré `runs/gco_mm_s0/train.jsonl` compte 60 lignes, itérations 0 à 59, sans trou ni doublon.
- **Santé** : aucune garde déclenchée, aucune alerte, aucune valeur non finie ; entropie min 4,31 (session 1).
- **Épisodes** : à l'itération 59, 336 fins d'épisode, dont 10 buts et 326 troncatures no-touch ; 69 épisodes contre le
  passé, pool de 2 instantanés.
- **Checkpoints** : `ckpt_000000_it00000000.pt`, `_it00000030.pt`, `_it00000060.pt`, chacun ≈ 7 Mo (pool de 2), réintégrés
  dans `checkpoints/gco_mm_s0/`.

## Lecture
- Le relais complet fonctionne sur le vrai run : pack neuf, entraînement, arrêt propre avec checkpoint, réintégration,
  repack et reprise dans une nouvelle session.
- Le débit est celui de la sonde P3 (225,8k) à 2 à 4 % près.
- Coût fixe par session : ≈ 16 min de build CUDA. Sur une session de ≈ 11 h, cela fait ≈ 2,4 % (estimé).

## Limites
- Sessions courtes (30 itérations chacune). Le débit soutenu sur 11 h et la sortie par `--max-hours` près du timeout ne
  sont pas exercés ici. L'arrêt par SIGINT au timeout n'est pas non plus exercé : les deux arrêts viennent de `--stop-at`.
- Ces 60 itérations font partie du run `gco_mm_s0` : la 1re vraie session reprend à l'itération 60.
