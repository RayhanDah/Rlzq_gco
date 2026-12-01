# Sonde T4 P3 (ADR-016) : boucle d'entraînement complète sur 2 T4 — 2026-12-01

## Conditions
| Élément | Valeur |
|---|---|
| Commande | `python scripts/kaggle_probe.py --user <pseudo> --acc t4 --parts p3 --budget-min 70 --push` |
| Kernel | `rlgco-probe-t4` version 5, parti à 20:18:03 UTC, fini en 1 508 s (25 min), toutes les étapes en code 0 |
| Commit | f1611d4 (code identique à 11e80e2) |
| Matériel | Kaggle `NvidiaTeslaT4` : 4 vCPU Xeon 2,0 GHz, 2 × Tesla T4 15 360 Mio |
| Logiciel | Python 3.13.16, torch 2.11.0+cu130 ; RocketGPU 1.4.1 + correctif sm_75, build CUDA en 938 s |
| Boucle | `scripts/train_gpu.py` (voir le tableau) |
| Paramètres communs | obs v2, attention largeur 256, self-play à 4 voies sur 20 % des arènes, no-touch 20 s, épisodes de 120 s, 32 steps par itération, 2 époques, minibatch 65 536, fp16, graine 0, `--snapshot-every 10 --refresh-every 5` |
| Sorties | `kaggle_out/probe-t4-p3/` (non versionné) : `probe.json`, `p3_runs/*/train.jsonl`, `logs/*` |

## Résultats
- **Pas appris/s** : pas des agents qui apprennent (les agents gelés du self-play sont exclus), par seconde au mur.
  Médiane des itérations à partir de la 4e.
- **Mélange** : 2 048 arènes de 1v1, 1 024 de 2v2 et 683 de 3v3, soit 12 290 agents ; 353 888 pas appris par itération.
- **Collecte** : sim, obs v2, inférence de la politique et des voies, self-play, tout sur cuda:0. Débit collecte = pas de
  tous les agents par seconde de collecte.

| Config | Itérations | **Pas appris/s** | Collecte (s) | Itération (s) | Débit collecte | KL max | Buts |
|---|---|---|---|---|---|---|---|
| Mélange, learner cuda:1, overlap | 40 | **190 621** | 1,604 | 1,856 | 245k | 0,0057 | 234 |
| Mélange, tout sur cuda:0, séquentiel | 25 | 102 180 | 1,467 | 3,463 | 268k | 0,0033 | 131 |
| 1v1 seul, 4 096 arènes, overlap | 40 | **193 135** | 0,860 | 1,222 | 305k | 0,0055 | 153 |
| Mélange, overlap, **1 voie** | 30 | 181 051 | 1,501 | 1,955 | 262k | 0,0056 | 197 |
| Mélange, overlap, **largeur 512** | 25 | 73 441 | 1,847 | 4,819 | 213k | 0,0098 | 195 |
| Mélange × 2 (8 192 + 4 096 + 2 732 arènes), overlap | 25 | 175 642 | 2,234 | 4,030 | 352k | 0,0099 | 301 |

Santé, toutes configs : 0 valeur non finie, 0 garde déclenchée, échelle du GradScaler stable à 65 536, entropie ≥ 3,82.

Référence, même type de session Kaggle T4, autre pile : `long_s0` jour 1 (sim CPU, MLP, commit 543ef49) faisait
61,5k pas appris/s au mur.

## Lecture
- **≈ 190k pas appris/s sur 2 T4 avec la vraie boucle**, soit ≈ 3,1 fois la pile actuelle (190,6k contre 61,5k), sur
  les trois modes mélangés. Le critère de révision d'ADR-015 (moins de 2 fois ≈ 60k) n'est pas déclenché.
- **Le goulot est maintenant le learner, plus la collecte.**
  - En overlap, l'itération (1,86 s) dure plus que la collecte (1,60 s) : la collecte attend le learner.
  - En séquentiel, la mise à jour prend ≈ 2,0 s (3,46 − 1,47) pour 354k échantillons.
  - Le learner à attention coûte ≈ 4 fois le MLP de P2, en temps par échantillon. Estimation tirée de P2 : 0,45 s pour
    524k en 2v2.
- **La collecte reste lourde**, avec 245k pas/s pour le mélange et 305k pour le 1v1. En P2, la collecte MLP faisait
  473k en 1v1. Ce coût vient de l'obs v2, de la politique à attention et des voies du self-play.
- **Les voies du self-play coûtent peu** : 1 voie au lieu de 4 ne gagne que 5 % (181k contre 191k, dans le bruit d'un
  seul passage). On garde K = 4.
- **La largeur 512 est trop chère** : 73k, contre 191k en largeur 256. On garde 256.
- **Doubler les arènes n'aide pas** (176k) : le learner reste le goulot, et les itérations s'allongent.

## Limites
- Runs courts : 25 à 40 itérations, une graine, un passage. Ce sont des ordres de grandeur, pas des débits soutenus sur
  12 h. Les checkpoints toutes les 20 min et la reprise sur CUDA n'ont pas été exercés ici.
- Le temps du learner est déduit (itération moins collecte), pas chronométré à part.
- Aucune mesure d'apprentissage : on ne voit pas encore si l'agent apprend plus vite par pas.

## Pistes pour accélérer le learner, non mesurées
- Critique plus légère, ou tronc partagé entre π et V : V coûte autant que π aujourd'hui.
- Encodeur de jetons plus étroit (128).
- Une seule époque, ou des minibatchs plus gros.
- `torch.compile` sur T4.

## Confirmation : boucle avec le learner allégé (ADR-016 D8)
Kernel `rlgco-probe-t4` version 7, commit 451716f, parti à 21:14:33 UTC, 1 240 s, toutes les étapes en code 0. Mêmes
conditions que plus haut, avec les nouvelles valeurs par défaut : encodeur des voitures 128 et critique 128 (π reste en 256).

| Config | Itérations | **Pas appris/s** | Avant (largeur 256) | Collecte (s) | Itération (s) | KL max |
|---|---|---|---|---|---|---|
| Mélange, overlap | 40 | **225 770** | 190 621 | 1,566 | 1,567 | 0,0069 |
| 1v1 seul, 4 096 arènes, overlap | 40 | **272 058** | 193 135 | 0,866 | 0,867 | 0,0056 |
| Mélange × 2, overlap | 25 | **269 904** | 175 642 | 2,237 | 2,623 | **0,0458** |
| Mélange, overlap, encodeur des voitures 64 | 30 | 226 445 | — | 1,562 | 1,563 | 0,0088 |

**Santé.** Aucune valeur non finie et aucune garde déclenchée.

**Reprise sur CUDA (premier essai sur GPU).**
- `resume_a` : 6 itérations, un checkpoint par itération.
- `resume_b` : même commande, qui reprend `ckpt_000006_it00000006.pt` à l'itération 6.
- Le générateur du collecteur sur le device est restauré et les arènes repartent au kickoff, sans erreur. C'est la
  correction B1 de la revue, désormais vérifiée sur T4.

**Lecture.**
- Le mélange gagne +18 % (225,8k contre 190,6k), soit ≈ 3,7 fois `long_s0` sur T4. Le 1v1 gagne +41 %.
- Pour le mélange, l'itération dure autant que la collecte : **la collecte est redevenue le goulot**. Un encodeur des
  voitures de 64 ne change donc rien, et on garde 128.
- Le mélange × 2 atteint 270k, mais le learner y reste le goulot (itération 2,62 s contre 2,24 s de collecte).
- Sur ce mélange × 2, la KL monte à 0,0458, près du seuil de garde (0,05). C'est probablement dû aux 11 minibatchs par
  époque au lieu de 6 (hypothèse, non vérifiée). Configuration à éviter sans réglage, ou à surveiller.
- Levier suivant pour la collecte, non mesuré : un second collecteur sur cuda:1, qui est inactif ≈ 20 % du temps dans le
  mélange.
