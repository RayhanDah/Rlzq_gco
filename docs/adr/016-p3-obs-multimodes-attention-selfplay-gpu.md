# ADR-016 — P3 : observation multi-modes, politique à attention, self-play et PPO « tout GPU »

- Statut : proposé (P3 d'ADR-015 ; à confirmer par le smoke test et une mesure de débit T4 avant G4)
- Date : 2026-12-01
- Décideurs : tech-director (orchestrateur), utilisateur (GO P3 le 2026-12-01)

## Contexte
ADR-015 vise un seul réseau pour 1v1, 2v2 et 3v3, entraîné en GCO strict sur 2 T4. P2
(`docs/reports/t4_p2_e2e.md`, 8fcf41a) a mesuré la pile « tout GPU » de bout en bout.
- Débits, en pas agents/s : 472k en 1v1 ; 581k en 2v2 ; 607k en 3v3.
- Organisation : sim et collecte sur cuda:0, learner sur cuda:1 en overlap.
- Le learner a de la marge : 0,20 s de learn pour 0,55 s de collecte en 1v1. Avec une politique de 1 024, il devient le
  goulot.

Ce qui manque :
- l'obs ADR-003 (51 + 29·C) change de dimension avec le mode : elle ne se partage pas entre modes ;
- `GpuEnv` n'a ni troncature no-touch ni durée d'épisode de la spec (§2.2) ;
- le self-play (`training.selfplay`) et le learner (`training.ppo`) sont écrits pour l'env numpy, avec des lectures hôte
  à chaque step.

## Options
| Option | Pour | Contre |
|---|---|---|
| A. Obs v1 complétée par des zéros jusqu'à 5 autres voitures, MLP | Code existant ; parité RLBot déjà testée | Dépend de l'ordre des voitures ; poids différents par emplacement ; mode lisible seulement par les zéros |
| **B. Obs à jetons (soi + 5 jetons voiture masqués), attention croisée (retenue)** | Invariante par permutation des voitures ; même réseau pour les 3 modes ; lots mélangés | Code neuf ; coût du learner à mesurer |
| C. Transformer complet (auto-attention sur tous les jetons, balle et pads compris) | Le plus expressif | Coût inconnu sur T4 ; learner déjà sur le fil en largeur 1 024 |

Self-play :

| Option | Pour | Contre |
|---|---|---|
| a. Port direct de `training.selfplay` (adversaire par arène, réseaux groupés par identifiant) | Comportement connu | Un `nonzero` ou une copie hôte par step, donc une synchro par step |
| **b. K « voies » d'adversaires sur le GPU (retenue)** : K instantanés résidents ; chaque arène « passé » tire une voie par épisode, sur le device | Aucune synchro par step ; coût borné | Chaque instantané résident est évalué sur toutes les lignes gelées : surcoût d'inférence ≈ K × 10 % des agents |

## Mesures
- **Sonde T4 P3, 2026-12-01** (`docs/reports/t4_p3_loop.md`, f1611d4, 2 × T4) : boucle complète, trois modes mêlés,
  learner sur cuda:1 en overlap : **190,6k pas appris/s** (≈ 3,1 fois `long_s0` sur T4) ; 0 NaN, 0 garde. Le learner
  à attention est devenu le goulot (≈ 4 fois le coût du MLP par échantillon). K = 1 voie : +5 % seulement (K = 4
  gardé) ; largeur 512 : 73k (256 gardé) ; arènes × 2 : 176k.
- **Smoke test local, 2026-12-01**, commit 11e80e2, laptop Core Ultra 5 125H, build CPU RocketGPU 1.4.1, learner CPU fp32 :
  `scripts/train_gpu.py --name smoke_p3_cpu_11e80e2 --iters 100 --arenas 1:64,2:32,3:22 --steps 32 --minibatch 16384
  --snapshot-every 10 --refresh-every 5 --checkpoint-every-s 120 --seed 0`. **PASS** : 1 123 200 pas appris en 508 s ;
  0 valeur non finie, 0 garde ; entropie 4,45–4,50 ; 32 buts, 1 043 troncatures no-touch, 1 211 fins d'épisode ;
  167 épisodes contre le passé, pool de 11 instantanés ; checkpoints écrits (dont la fin). Débit CPU sans intérêt pour
  Kaggle (médiane 2,3k pas appris/s) : la mesure T4 est la sonde P3.

## Décision
### D1. Observation v2 (`OBS_SCHEMA_VERSION = 2`), plate, 265 valeurs
- **Jeton « soi » (80)** : balle (9), action précédente (8), pads (34) et voiture de l'agent (29). Contenu et miroir
  orange identiques à la v1 (ADR-003 §3) ; ce sont exactement les 80 premières colonnes de la v1.
- **5 jetons voiture de 37** :
  - le bloc voiture v1 (29), miroité comme en v1 ;
  - la position (3) et la vitesse (3) de cette voiture relatives à l'agent, dans le repère local de l'agent : ces
    valeurs sont invariantes par le miroir ;
  - un drapeau coéquipier (1) et un drapeau présent (1).
- Ordre des jetons : coéquipiers puis adversaires. En 1v1 et en 2v2, les jetons absents sont nuls et marqués absents.
- Invariant testé : les colonnes présentes d'une obs v2 se déduisent de la v1 du même état, et les jetons absents sont
  nuls.

### D2. Politique et critique à attention croisée (`models.attention`)
- Encodeur « soi » : MLP 80 → 256 → 256.
- Encodeur de jeton : MLP 37 → 256 → 256, partagé par les 5 jetons.
- Une couche d'attention croisée à 4 têtes : la requête vient de « soi », les clés et valeurs des jetons. Les jetons
  absents sont masqués, et une obs a toujours au moins un adversaire.
- Tête : concat(soi, attention) (512) → 256 → 256 → sortie, avec 90 logits pour la politique et un scalaire pour la
  valeur.
- Réseaux séparés pour π et V, comme en v0.
- Initialisation orthogonale, gain √2 sur les couches cachées, 0,01 sur la tête de π et 1 sur celle de V.
- Invariance par permutation des jetons et indifférence aux jetons masqués : testées.
- Largeur 256 : P2 montre que 1 024 rend le learner goulot. À revoir après la sonde T4.

### D3. Env d'entraînement multi-modes (`env.gpu_env`, `training.gpu_ppo.GpuCollector`)
- Un `GpuEnv` par mode sur le même GPU, avec des nombres d'arènes réglables. Les agents sont concaténés (obs v2 de même
  dimension).
- Épisodes GCO-S (spec §2.2–2.3, ligne principale ADR-015) :
  - kickoffs seuls ;
  - but : terminal, ±1 par équipe ;
  - aucune touche depuis 20 s : troncature ;
  - 120 s d'épisode : troncature.
- Une troncature est toujours bootstrapée sur V(s′). Priorité : but > no-touch > durée.
- Touche : `ball_hit_info.tick_count_when_hit` d'une voiture change pendant le step, avec `is_valid` vrai (même source
  que `env.sim_adapter.touch_ticks`).
- Aucune récompense ajoutée.

### D4. Self-play à voies (`training.gpu_selfplay`)
- **Arènes « passé »** :
  - une fraction fixe `past_fraction` = 0,2 des arènes de chaque mode est « passé » ;
  - dans chacune, un camp est gelé (camp alterné, ADR-005 D5) et joue un instantané passé ;
  - ses agents sont exclus de la perte (`learn_mask`).
- **Instantanés résidents** :
  - K voies (K = 4) gardent chacune un instantané résident ;
  - à chaque fin d'épisode, l'arène tire une voie sur le device, avec p ∝ exp(q) restreinte aux voies ;
  - en inférence, les K réseaux sont évalués sur les lignes gelées, puis chaque ligne prend la sortie de sa voie
    (boucle sur les K réseaux, K petit).
- **Pool et rafraîchissement** :
  - un pool de qualité (`training.selfplay.QualityPool`, réutilisé tel quel : règle de Five, taille max 100 comme ADR-005 D5) reçoit un
    instantané toutes les `snapshot_every` itérations ;
  - toutes les `refresh_every` itérations, une voie est remplacée par un tirage dans le pool ;
  - les arènes qui jouaient cette voie sont **tronquées** (bootstrap) : aucun adversaire ne change en cours d'épisode.
- **Bilan** : victoires, nuls et défaites par voie sont accumulés sur le device et lus une fois par itération.
  `record_win` est ensuite appliqué sur le CPU.

### D5. Learner PPO sur GPU (`training.gpu_ppo`)
- **Même algorithme que `training.ppo.Learner` (GCO-S, sans SIL ni tâche auxiliaire)** :
  - `PPOConfig` réutilisé tel quel ;
  - GAE avec bootstrap des troncatures sur `final_obs` ;
  - avantages recalculés à chaque époque et normalisés par minibatch ;
  - clip 0,2, gradient clippé à 0,5, Adam avec eps 1e-5 ;
  - LR et entropie suivent un calendrier.
- **Spécifique au GPU** :
  - autocast fp16 et GradScaler, nécessaires sur T4 (P2 : ×3,9 sur le learner) ;
  - lot en tenseurs sur le device, staleness ≤ 1 ;
  - learner sur cuda:1 en overlap quand 2 GPU sont disponibles, sinon sur le même device.
- La parité avec `training.ppo.Learner` en fp32 sur CPU, sur un même lot, est testée.

### D6. Checkpoint et reprise
- Contenu : poids π et V, Adam, GradScaler, générateurs (learner, collecte, tirage des voies, torch global, Python),
  pool, voies et leurs instantanés (en attente compris), bilans en cours, suite des graines de kickoff par mode,
  compteurs, commit, hash de config. Écriture atomique (temporaire + rename), toutes les ≤ 20 min, à l'arrêt demandé
  (limite horaire, fichier `STOP`) et une première fois à l'itération 0 (point de restauration avant tout apprentissage).
- Un checkpoint n'est « sain » que si la dernière mise à jour a des statistiques finies et des poids finis.
- **Écart à la règle « reprise exacte »** : l'état physique des arènes n'est pas sauvegardé ; à la reprise (et après une
  restauration par garde), toutes les arènes repartent au kickoff, les voies sont retirées et un rafraîchissement en
  attente est appliqué. Les épisodes en cours sont perdus (≤ 1 800 steps par arène). L'état d'apprentissage est repris
  exactement (testé). La suite des graines de kickoff reprend décalée d'un cran (le redémarrage compte un reset).
  Écart soumis au GO de G4.
- Hash de reprise : toute la config sauf les champs de session (`max_hours`, `checkpoint_every_s`). Changer le nombre de
  GPU (`learner_device`, `overlap`) ou `amp` entre deux sessions refuse donc la reprise (voulu : expérience différente).
- Gardes : NaN/Inf ou KL > 0,05 pendant 5 itérations ⇒ restauration du dernier checkpoint sain ; au plus 3 restaurations
  par session, puis arrêt (`TrainingAborted`).

### D7. États initiaux : GCO-S, pas H-GCO-std
La spec retient H-GCO-std (§2.3 : p_kick = 0,2 annealé vers ≥ 0,8, états génériques non ciblés). La ligne principale
d'ADR-015 et ce code sont **GCO-S** (kickoffs seuls), comme `long_s0` (ADR-014). Choix à confirmer explicitement à G4 ;
les états génériques demanderaient un setter device (`set_states`) non écrit à ce jour.

### D8. Learner allégé (mesuré, sonde P3l)
Le learner à attention était le goulot de la boucle sur T4. Les nouvelles valeurs par défaut sont `tok_width` = 128
(encodeur de jetons de π et V) et `value_width` = 128 (largeur de V, dont l'encodeur de jetons prend
min(tok_width, value_width)). La politique garde la largeur 256. `torch.compile` reste désactivé, faute de gain sur le
réseau de base.

**Mesure, 2026-12-01.** Commande `kaggle_probe.py --parts p3l`, commit 05d2171, une T4 (cuda:1). Lot synthétique au
format du mélange P3 : 12 290 agents × 32 steps, 90 % appris. Mêmes réglages qu'à P3 : 2 époques, minibatch 65 536,
fp16. Valeurs : médiane de 6 mises à jour, après 2 de chauffe.

| Variante | Mise à jour (s) | Gain |
|---|---|---|
| base (256 / 256 / 256) | 1,851 | — |
| V 128 | 1,334 | −28 % |
| jetons 128 | 1,604 | −13 % |
| **jetons 128 + V 128 (retenue)** | **1,243** | **−33 %** |
| jetons 64 + V 128 | 1,138 | −39 % |
| base + compile | 1,853 | 0 |
| jetons 128 + V 128 + compile | 1,109 | −11 % de plus, non retenu (gain absent sur la base, risque) |
| base, 1 époque | 1,035 | change l'algorithme (§2 : 2 époques) |
| base, minibatch 131 072 | 2,028 | plus lent |

Avec la variante retenue, le learner (1,24 s) passe sous le temps de collecte du mélange (1,60 s à P3).

**Débit attendu de la boucle (estimé, non mesuré)** :
- borne basse ≈ 221k pas appris/s (353 888 par itération, en 1,60 s de collecte) ;
- la collecte elle-même allège aussi son inférence.

**Confirmé** le 2026-12-01 (commit 451716f, `docs/reports/t4_p3_loop.md`) :
- mélange : **225,8k pas appris/s** (+18 %), la collecte redevient le goulot ;
- 1v1 seul : 272,1k (+41 %) ;
- mélange × 2 : 269,9k, mais KL max 0,046 ;
- reprise sur CUDA vérifiée.

### Valeurs sans mesure
K = 4 voies, `past_fraction` = 0,2, `refresh_every` = 10, largeur 256 : **estimé, non mesuré** sur T4 ; la sonde P3
(`kaggle_probe.py --parts p3`) mesure le débit de la boucle complète, avec et sans K = 1 et en largeur 512.

## Conséquences
- **Plus facile** : un seul réseau pour 3 modes, et des lots mélangés sans changer de dimension. Le self-play et le
  learner ne synchronisent l'hôte qu'une fois par itération.
- **Plus difficile** : une deuxième obs à maintenir côté RLBot (v2) ; du code GPU propre au self-play.
- **Révision** :
  - si la sonde T4 montre que le learner à attention dépasse le temps de collecte en overlap, on réduit la largeur ou le
    nombre d'époques, sur mesure ;
  - si le surcoût des K voies dépasse 15 % de la collecte, on réduit K ou la fraction « passé ».
