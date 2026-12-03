# ADR-019 — Prolongation de `gco_mm_s0` à 100B, LR remonté puis ré-étalé

- Statut : accepté (choix de l'utilisateur le 2026-12-03)
- Date : 2026-12-03
- Décideurs : utilisateur, agent principal

## Contexte
ADR-017 fixe le budget de `gco_mm_s0` à 20B pas appris (56 516 it.). LR et coefficient d'entropie décroissent
linéairement jusqu'à cette itération : de 2e-4 à 5e-5 pour le LR, de 0,01 à 0,002 pour l'entropie. Il fixe aussi un
arrêt horaire au 2026-12-09 à 20 h.

Après la session 4, le run est à l'it. 51 281 (18,15B). Le tête-à-tête montre que le progrès continue : 18B bat 15B de
+176 Elo [+166, +187] (`docs/reports/gco_mm_s0_journal.md`). L'utilisateur veut « encore beaucoup progresser » et dit ne
plus avoir d'échéance pour le moment. Il demande des sessions d'au moins 11 h 30, ce que le budget restant (≈ 2,5 h)
ne permet pas. Il choisit de « remonter très légèrement le LR et l'étaler jusqu'à 100B ».

## Options
| Option | Pour | Contre |
|---|---|---|
| A. Plateau : calendrier inchangé, puis LR 5e-5 et entropie 0,002 constants | Aucun saut ; aucune fin à fixer | LR au plus bas pour toute la suite |
| B. Nouveau `total_iterations` | Une seule valeur à changer | Saut brutal (LR ≈ 1e-4, entropie ≈ 0,0046) ; hash changé, reprise refusée |
| C. Ré-étaler depuis le checkpoint, LR légèrement remonté (retenue) | Passé inchangé ; saut de LR modéré et choisi ; décroissance jusqu'à 100B | Fin à refixer si l'on prolonge encore |

## Mesures
- Débit de la session 4 : médiane 207,8k pas appris/s (kernel v8, commit d3ec82a, 2 × T4, 2026-12-03, journal).
  82B restants ≈ 110 h de T4, soit environ 10 sessions de 12 h (estimé, non mesuré au-delà de la session 4).
- Valeurs au checkpoint 51 281, calculées par `GpuTrainConfig.ppo()` (laptop, 2026-12-03) : LR 6,39e-5, entropie
  0,002741.
- Vérification de la reprise sur le vrai checkpoint `ckpt_000079_it00051281.pt` (laptop, 2026-12-03) :
  - `_resume_allowed` = True et `_starts_extension` = True ;
  - LR à 51 281 = 8e-5, à 282 575 = 5e-5 ; entropie à 51 281 = 0,002741, à 282 575 = 0,002 ;
  - une prolongation qui commencerait à 51 280 est refusée.
- Le LR de 8e-5 n'est pas mesuré comme meilleur. C'est la valeur que le calendrier d'origine donnait vers l'it. 45 000
  (≈ 16B), où le run était stable (KL ≈ 0,007, aucune garde, sessions 2 à 4). La hausse est de 25 % par rapport à la
  valeur courante.

## Décision
1. **Mécanisme** :
   - `PPOConfig` reçoit `extend_from`, `extend_to`, `extend_lr_start` et `extend_ent_start`. Avant `extend_from`, le
     calendrier d'origine est inchangé.
   - À partir de `extend_from`, LR et entropie partent de `extend_lr_start` et `extend_ent_start`. Ils décroissent
     ensuite linéairement vers `lr_end` et `ent_coef_end`, atteints à l'itération `extend_to − 1`.
   - `GpuTrainConfig` porte les champs `extend_*_it` et `last_iteration`. La boucle s'arrête à `last_iteration`.
   - Un instantané d'éval est écrit à 20B (`total_iterations`) et à la nouvelle fin.
2. **Hash** :
   - Les champs de prolongation restent hors du hash tant que `extend_from_it` vaut 0. Cela vaut pour `GpuTrainConfig`
     et pour `RunConfig.to_dict`, donc les checkpoints CPU d'avant gardent leur hash.
   - Une reprise est acceptée si la prolongation commence au plus tôt à l'itération du checkpoint, qui est alors celui
     du run non prolongé. Elle est journalisée (« ADR-019 : prolongation … »).
3. **`gco_mm_s0`** : `--extend-from-it 51281 --extend-to-it 282576 --extend-lr-start 8e-05 --extend-ent-start 0.002741`.
   282 576 it. × 353 888 = 100,0B.
4. **Échéance** : l'arrêt horaire du 2026-12-09 d'ADR-017 est levé (choix de l'utilisateur). Les gardes K2, K3 et K5
   et le compteur de restaurations restent ceux d'ADR-017.

## Conséquences
- Le run devient : 0 → 18,15B sur le calendrier d'ADR-017, puis 18,15B → 100B sur le calendrier prolongé. Les rapports
  doivent le dire.
- Le critère de succès d'ADR-017 (SPRT +100 Elo en 1v1 contre le meilleur instantané de `long_s0`) se mesure sur
  l'instantané de 20B, toujours écrit. Le dernier instantané du run est un résultat distinct.
- Le saut de LR de 6,39e-5 à 8e-5 à l'it. 51 281 peut produire une hausse transitoire de la KL. La garde KL (0,05 sur
  5 it.) reste active.
- Critères de révision :
  - garde KL ou restauration dans les 1 000 premières itérations prolongées : revenir à un LR plus bas ;
  - tête-à-tête sans progrès net sur deux instantanés successifs (IC à 95 % contenant 0) : réexaminer le LR ou
    l'arrêt ;
  - quota Kaggle insuffisant : le calendrier ne dépend pas de la date, une pause ne change rien.
