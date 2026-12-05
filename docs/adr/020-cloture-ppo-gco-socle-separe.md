# ADR-020 — Clôture de la ligne PPO GCO, infra extraite dans un dépôt « socle » séparé

- Statut : accepté (choix de l'utilisateur le 2026-12-05)
- Date : 2026-12-05
- Décideurs : utilisateur, agent principal

## Contexte
`gco_mm_s0` (ADR-017, ADR-019) est à 34,07B pas appris après 6 sessions Kaggle. Le tête-à-tête montre un progrès
relatif (34B bat 30B de +49 Elo, 26B de +138), mais l'utilisateur juge le bot « extrêmement nul » en absolu. Les
mesures de la session 6 (`docs/reports/gco_mm_s0_journal.md`) donnent une impasse au kickoff en miroir : 34B contre
34B, 57,2 % d'épisodes sans touche, rupture à l'it. ≈ 86 200, ≈ 40 % des épisodes de fin de session sans signal.

L'utilisateur rapporte aussi que l'auteur de Titan aurait parlé de gestion de la récompense, donc que Titan ne serait
pas en GCO pur. **Non vérifié** : aucune source consignée dans le dépôt. Ce point n'est pas une mesure et ne fonde pas
la décision ; il est noté parce qu'il a pesé dans le choix de l'utilisateur.

L'utilisateur décide :
- d'arrêter la ligne PPO GCO ;
- de garder l'infra (simulateur, collecte batchée, états initiaux, éval, RLBot, relais Kaggle) dans un dépôt GitHub
  privé à part ;
- de partir sur un nouveau modèle, **toujours entraîné par PPO** (obligatoire), mais dont la conception s'appuie sur les
  mathématiques et les probabilités, sans la contrainte GCO strict.

## Options
| Option | Pour | Contre |
|---|---|---|
| A. Session 7 de `gco_mm_s0` avec un correctif de l'impasse au kickoff | Infra rodée ; progrès relatif encore mesuré | Niveau absolu jugé insuffisant par l'utilisateur ; correctif hors GCO strict ou à concevoir |
| B. Socle dans ce dépôt, nouveau bot à côté | Aucun dépôt à créer | Mélange archive PPO et nouveau projet ; règles GCO (CLAUDE.md règle 9) caduques |
| C. Arrêt du run, socle extrait dans un dépôt privé, ce dépôt archivé (retenue) | Séparation nette ; socle réutilisable et testé seul | Code d'infra copié : deux copies à ne pas faire diverger |

## Mesures
- Session 6 et diagnostic de l'impasse : `docs/reports/gco_mm_s0_journal.md` (laptop CPU et 2 × T4, commit 4a64193,
  2026-12-05).
- Aucune mesure ne compare le futur modèle au bot GCO : la décision est un choix de direction de
  l'utilisateur, réversible tant que ce dépôt et ses checkpoints sont gardés.

## Décision
1. **`gco_mm_s0` clos à l'it. 96 282 (34,07B).** Pas de session 7. Le dernier checkpoint
   (`runs/gco_mm_s0/.../ckpt_000145_it00096282.pt`) reste sur le laptop comme adversaire d'éval possible.
2. **Ce dépôt devient l'archive de la ligne PPO GCO.** Plus de nouveau run d'entraînement ici.
3. **Nouveau dépôt GitHub privé « socle »** : copie, avec leurs tests, du simulateur, de la collecte batchée, des
   états initiaux, de la table d'actions, des observations, du learner PPO et du self-play GPU, de l'éval (Elo, SPRT),
   de l'adaptateur RLBot et du relais Kaggle. Restent ici : la récompense GCO et les interventions abandonnées (SIL,
   tâche auxiliaire, etc.). La détection de but et les équipes, aujourd'hui dans `rewards`, passent dans un module
   d'événements physiques.
4. **Le nouveau modèle reste un agent PPO.** Ce qui le distingue (forme de la récompense, modèle probabiliste
   utilisé) n'est pas encore choisi : ADR à écrire dans le nouveau dépôt.

## Conséquences
- Le nouveau modèle repart d'une infra testée (sim, collecte batchée, éval) sans hériter de la contrainte GCO strict.
- Les correctifs d'infra faits dans le socle ne reviennent pas ici (archive figée).
- Révision : si le nouveau modèle n'atteint pas le niveau du checkpoint 34B en tête-à-tête mesuré, la reprise de la
  ligne PPO (avec ce dépôt intact) redevient une option.
