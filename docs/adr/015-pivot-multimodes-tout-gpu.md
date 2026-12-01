# ADR-015 — Pivot : GCO multi-modes (1v1, 2v2, 3v3), entraînement « tout sur GPU » sur Kaggle T4

- Statut : proposé (orientation utilisateur du 2026-12-01 ; P0–P2 mesurés le 2026-12-01, architecture D confirmée par la mesure ; G4 avant le run long)
- Date : 2026-12-01
- Décideurs : utilisateur (orientation), agent principal

## Contexte
L'utilisateur change l'objectif le 2026-12-01 : un agent PPO GCO strict (comme Pulsar et Titan) qui joue en 1v1, 2v2 et
3v3, et qui vise à battre les bots existants (Nexto, Galactus, Kira, Rain, Chronos). Plateforme principale : Kaggle
(4 vCPU, 2 × T4). **Plus aucune contrainte de langage** : la règle 7 de `CLAUDE.md` (« PPO et récompenses en Python »)
est levée. Le GCO exige un nombre de pas énorme : le débit d'apprentissage par heure Kaggle est la métrique qui décide.

Ce qui est mesuré chez nous : sur Kaggle T4, la sim CPU plafonne à ≈ 55k env-steps/s (RocketGPU CPU, M2b) et un vrai run
fait ≈ 60,6–61,5k appris/s au mur (ADR-014, jours 1 et 2). Le CPU est le goulot. Veille : `docs/research/ecosystem_2026-12.md`.

## Options
| Option | Pour | Contre |
|---|---|---|
| A. Garder notre pile (RocketGPU CPU + torch) | Fonctionne, reprise et relais Kaggle prêts | Plafond ≈ 60k/s sur Kaggle (mesuré) ; 1v1 seulement |
| B. Adopter rlgymppo_rs / indococo (Rust) | Multi-modes et self-play déjà écrits | Sim CPU ⇒ même plafond Kaggle ; GPL-2.0 ; rlgym_rs sans licence ; TF32/bf16 absents des T4 |
| C. Adopter NitroLearn ou GigaLearnGPU | Débits annoncés élevés | PolyForm NC ; NitroLearn = sim CPU ; GigaLearnGPU = Windows, 1v1, sans sm_75 ; code tiers non maîtrisé |
| **D. Pile maison « tout sur GPU » (retenue, sous réserve P0–P2)** : RocketGPU CUDA corrigé pour sm_75, obs, actions, récompense GCO et inférence sur le GPU ; learner PPO torch fp16 | Seule option qui sort du plafond CPU de Kaggle ; MIT ; réutilise notre env batché, nos tests, notre relais | Dépend d'un correctif NVVM non vérifié ; débit T4 inconnu ; plus de code CUDA à maintenir |

## Mesures
- **P0 et P1 faits le 2026-12-01** (`docs/reports/t4_probe_p0p1.md`, commit 76d4778, Kaggle T4, une seule T4) : build
  sm_75 réussi avec notre correctif, échec sans ; simulation seule 343,9k env-steps/s en 1v1 (4 096 arènes, ≈ 6,2 fois la
  sim CPU sur T4) et 1,08M pas agents/s en 3v3 (16 384 arènes) ; CPU ↔ CUDA identiques au bit près sur 10 s en 1v1 et 3v3.
  Le critère de révision (« moins de 2 fois le débit actuel ») n'est pas déclenché pour la sim.
- **P2 fait le 2026-12-01** (`docs/reports/t4_p2_e2e.md`, commit 8fcf41a, Kaggle 2 × T4) : env « tout GPU » CUDA identique
  à l'env CPU (obs ≤ 4,8e-7, mêmes buts, récompenses et resets, 1v1 et 3v3 sur 40 s) ; bout en bout PPO fp16, sim sur
  cuda:0 et learner sur cuda:1 en overlap : **472k pas agents/s en 1v1** (4 096 arènes, ≈ 6,7 fois les 70,5k de la pile
  actuelle sur T4), 581k en 2v2, 607k en 3v3, 753k en 3v3 à 16 384 arènes. Bancs courts (6 itérations, une graine).
  Critère de révision non déclenché. La collecte est le goulot ; fp16 rend le learner 3,9 fois plus rapide que fp32.
- Estimation d'avant la mesure, gardée pour mémoire (**estimé, non mesuré**) :
- RocketGPU CUDA : 4,47M arena-ticks/s à 1 024 arènes sur RTX 5090 (README). Une T4 a environ 10 fois moins de calcul
  fp32 : de l'ordre de 0,3 à 1M arena-ticks/s, soit 40 à 120k arena-steps/s à tick_skip 8, et 2 à 6 fois plus de
  pas agents en 2v2 et 3v3. Fourchette à remplacer par la mesure P1.
- Budget : ≈ 30 h de T4 par semaine et par compte (tiers, R7).

## Décision
1. **Objectif** : un seul réseau pour 1v1, 2v2 et 3v3 (observation invariante par permutation des voitures, attention ou
   ensemble), récompense GCO strict, self-play contre un vivier de versions passées. Pas de récompense ajoutée.
2. **Architecture cible (D)**, par GPU : sim RocketGPU CUDA + obs + masque d'actions + GCO + inférence fp16, sans aller-retour
   hôte si l'API le permet (à vérifier : RocketGPU expose-t-il des pointeurs device ?). Les 2 T4 : soit un GPU sim et un
   GPU learner, soit deux pipelines complets et un learner synchronisé ; le choix se fait par mesure (P2).
3. **Langages** : C++/CUDA pour la sim et les noyaux obs ; Python/torch pour PPO tant qu'une mesure ne montre pas que le
   learner Python est le goulot. Rust ou libtorch seulement après mesure.
4. **Ce qui reste** : simulateur RocketGPU, env batché, table de 90 actions, PPO, checkpoints, relais Kaggle, éval, hooks.
   `long_s0` (ADR-014) se termine selon son plan ; ses instantanés restent des adversaires et des étalons.
5. **Phases**, chacune avec un critère de fin mesuré :
   - **P0** : compiler RocketGPU 1.4.1 pour sm_75 sur une session Kaggle CPU (pas de quota GPU), sans puis avec notre
     correctif des 5 `__builtin_assume_aligned`. Fin : objet sm_75 compilé, ou cause documentée.
   - **P1** : banc sim CUDA sur T4 (arènes 256 → 16 384 ; 1v1, 2v2, 3v3) et test de parité RocketGPU CUDA / RocketSim
     sur des épisodes complets. Fin : débit mesuré et écart de physique borné.
   - **P2** : banc de bout en bout (collecte + learner fp16) sur 1 puis 2 T4 ; comparaison à la pile actuelle sur la même
     session. Fin : choix de la répartition des GPU, chiffré. **Fait** : sim et collecte sur cuda:0, learner sur cuda:1 en
     overlap (+33 % sur une seule T4) ; second collecteur sur cuda:1 à mesurer en P3.
   - **P3** : obs multi-modes, politique à attention, self-play à vivier ; tests unitaires et smoke test 1M.
   - **P4** : gate **G4** (GO utilisateur) avant tout run long multi-modes.
   - **P5** : éval RLBot v5 contre Nexto/Necto puis les autres bots disponibles (SPRT, en tête-à-tête et en 2v2/3v3).

## Conséquences
- Plus facile : sortir du plafond de 4 vCPU ; un seul modèle pour les trois modes.
- Plus difficile : code CUDA à maintenir ; parité sim/jeu à revérifier pour le chemin CUDA (R13) ; RLBot v5 en 2v2/3v3.
- **Révision** : si P0 échoue sans correctif possible, ou si P1 mesure moins de 2 fois le débit actuel de Kaggle (≈ 60k/s),
  on retombe sur l'option A étendue au multi-modes, et le laptop reprend le rôle de plateforme principale pour la sim.
- « Battre tous les bots existants » est un objectif, pas une promesse : Nexto et les bots GCO de référence ont été
  entraînés avec beaucoup plus de calcul que notre quota ; seule l'éval P5 le dira.
