# ADR-017 — Run long multi-modes (G4) : config, budget, critères d'arrêt et de succès

- Statut : accepté (GO G4 de l'utilisateur le 2026-12-02 : échéance repoussée d'une semaine, recommandations C2–C9 suivies) ;
  lancement après `gate_check.py G4` sans FAIL
- Date : 2026-12-02
- Décideurs : utilisateur (GO G4), agent principal

## Contexte
P0–P3 d'ADR-015 sont faits et mesurés sur 2 T4 :
- boucle complète `scripts/train_gpu.py` (ADR-016) ;
- obs v2 à jetons, attention, self-play à 4 voies, trois modes mêlés ;
- reprise CUDA vérifiée ;
- learner allégé (D8).

ADR-015 P4 impose un GO humain (G4) avant tout run long multi-modes. Ce document liste ce qui est prêt, ce qui manque et
les choix à trancher.

**Ce qui est prêt et mesuré.**

| Élément | Mesure | Source |
|---|---|---|
| Boucle, mélange 2 048 / 1 024 / 683 arènes, overlap 2 × T4 | **225 770 pas appris/s** ; collecte 1,566 s, itération 1,567 s | `docs/reports/t4_p3_loop.md`, 451716f, 2026-12-01 |
| 1v1 seul, 4 096 arènes | 272 058 pas appris/s | idem |
| Mélange × 2 | 269 904 pas appris/s, KL max 0,0458 (garde à 0,05) | idem |
| Reprise sur CUDA | `resume_b` reprend `ckpt_000006_it00000006.pt` à l'itération 6 | idem |
| Santé | 0 valeur non finie, 0 garde déclenchée, sur toutes les configs | idem |
| Référence `long_s0` | 61,5k pas appris/s au mur sur T4 (sim CPU, MLP, 1v1) | ADR-014, jour 1 |

**Ce qui manque avant un run long.** Aucun de ces éléments n'est écrit aujourd'hui.
- Pas de kernel de relais pour `train_gpu.py`. `kaggle/train/long_kernel.py` lance `run_4a.py` avec une sim CPU.
- Le build CUDA de RocketGPU coûte ≈ 16 min par session : 938 s mesurées à la sonde P3, non mis en cache.
- `scripts/eval.py` et `src/eval/match.py` exigent du 1v1 avec une obs v1 (`match.py:332`). Il n'existe aucune éval d'une
  politique v2 ni en 2v2 / 3v3.
- `gpu_run` n'a que les gardes NaN, KL > 0,05 sur 5 itérations, et 3 restaurations par session. Il n'a ni plancher
  d'entropie (K2) ni garde EV (K3), contrairement à `configs/long_run.yaml`.
- Aucun smoke T4 du relais, c'est-à-dire de la reprise d'une session Kaggle à la suivante sur le même run.

## Options : les choix à faire (C1–C9)
**C1. Échéance et budget.**
- La fin du projet ≈ 2026-12-04 date d'avant le pivot (ADR-014). Est-elle toujours valable ?
- Le budget fixe `total_iterations`, donc les calendriers de LR et d'entropie. Il entre dans le hash : on ne le change
  plus après le lancement.
- Une itération apprend 353 888 pas.

| Option | Pour | Contre |
|---|---|---|
| a. Échéance maintenue (≈ 2 jours) : arrêt horaire, budget ≈ 15B | Respecte la date | 1 ou 2 sessions ; calendriers à peine entamés si le budget est plus grand |
| b. Échéance repoussée d'environ 1 semaine : budget 20–25B, arrêt horaire à la date choisie | Ordre de grandeur de `long_s0` (8B atteints) mais en 3 modes ; calendriers finis | Dépend du quota Kaggle (R7) |
| c. Budget long (≥ 50B) sur plusieurs semaines | Seule voie réaliste vers le niveau des bots visés | Hors du calendrier actuel ; quota de plusieurs comptes (R11) |

Les débits par session et par semaine sont des **estimations, non mesurées en soutenu** :
- à 225,8k pas appris/s, une heure fait ≈ 0,81B ;
- une session de ≈ 11 h fait ≈ 8,9B ;
- une semaine à ≈ 30 h de quota fait ≈ 24B (quota rapporté par des tiers, non vérifié).

Dans le mélange, chaque mode reçoit ≈ un tiers des pas, soit ≈ 75k pas appris/s en 1v1 : à peine plus que tout
`long_s0`.

**C2. États initiaux (ADR-016 D7).**

| Option | Pour | Contre |
|---|---|---|
| **a. GCO-S, kickoffs seuls (recommandé)** | Écrit, testé, mesuré sur T4 ; comme `long_s0` | Écart à la spec (H-GCO-std, §2.3) ; exploration limitée aux kickoffs |
| b. H-GCO-std (p_kick 0,2 → ≥ 0,8, états génériques) | Conforme à la spec ; plus de situations variées | Setter d'états sur le device à écrire et à tester ; débit à remesurer |

**C3. Écart de reprise (ADR-016 D6).** À chaque reprise, les épisodes en cours sont perdus et toutes les arènes repartent
au kickoff.

| Option | Pour | Contre |
|---|---|---|
| **a. Accepter (recommandé)** | Coût borné : au plus 1 800 steps × 12 290 agents ≈ 22M pas par reprise, ≈ 100 s de collecte, < 0,3 % d'une session de 11 h (borne haute, estimée) | Pas de reprise bit à bit |
| b. Sauvegarder l'état physique des arènes | Reprise exacte | API de RocketGPU CUDA à vérifier ; travail sans gain d'apprentissage attendu |

**C4. Mélange des modes.**

| Option | Pour | Contre |
|---|---|---|
| **a. Mélange mesuré, 2 048 / 1 024 / 683 arènes, ≈ un tiers des agents par mode (recommandé)** | Mesuré : 225,8k, KL ≤ 0,007 | — |
| b. Mélange × 2 | 270k mesuré | KL 0,046, près de la garde : à éviter sans réglage |
| c. Poids accru sur le 2v2 (format RLBC, R5) | Cible le format compétitif | Non mesuré ; moins de 1v1 |

**C5. Matériel verrouillé.** `learner_device` et `overlap` entrent dans le hash de reprise.

| Option | Pour | Contre |
|---|---|---|
| **a. Kaggle 2 × T4 seulement (recommandé)** | Config mesurée ; le laptop reste libre pour l'éval et RLBot | Le laptop ne relaie plus la nuit |
| b. Autoriser une reprise sur une seule T4 ou sur le laptop | Plus de sessions possibles | Débit ≈ 102k en séquentiel sur 1 T4 ; laptop sans CUDA (sim RocketGPU CUDA impossible) ; hash à modifier |

**C6. Critères d'arrêt.**

| Option | Pour | Contre |
|---|---|---|
| **a. Ajouter K2 (entropie < 10 % du max, alerte à 50 %) et K3 (EV ≤ 0 sur 50 itérations) aux gardes actuelles, et un STOP après 2 restaurations de suite (comme `long_run.yaml`) (recommandé)** | Mêmes critères que le run long validé à G3 | Petit code et tests à écrire |
| b. Garder les gardes actuelles (NaN, KL, 3 restaurations) | Rien à écrire | Un effondrement de l'entropie passe inaperçu |

**C7. Critère de succès et éval.**

| Option | Pour | Contre |
|---|---|---|
| **a. Santé en cours de run : contre l'aléatoire dans chaque mode, tous les ≈ 2B (victoires, taux de touche). Succès : SPRT +100 Elo en 1v1, tête-à-tête, contre le meilleur instantané de `long_s0` (recommandé)** | Comparable à ADR-014 ; atteignable hors ligne | Éval v2 multi-modes et match v1 ↔ v2 à écrire |
| b. Succès contre Nexto et les bots visés | C'est l'objectif final | Phase 5 : bot RLBot v2 non écrit, parité non vérifiée (R3, R13) ; pas un critère de G4 |

**C8. `long_s0` et le quota.**
- `long_s0` a dépassé son arrêt horaire du 2026-12-01 à 20 h.
- Son checkpoint local s'arrête à l'it. 155 955 (8,05B, nuit 3). La sortie du jour 3 sur Kaggle n'est pas resynchronisée
  ici.
- Recommandé : récupérer la sortie (`fetch` puis `sync`) pour le vivier d'instantanés et l'étalon de C7, ne pas
  prolonger `long_s0`, donner tout le quota T4 au nouveau run.
- Lire le quota restant du compte (seul l'utilisateur le peut).

**C9. Graines.** Une graine (0) recommandée, vu le quota. H1 reste non concluante : c'est un livrable, pas une preuve.

## Mesures
Voir le tableau du contexte. Toutes les mesures viennent de runs courts : 25 à 40 itérations, une graine, un passage.
Aucun débit soutenu sur 11 h et aucune mesure d'apprentissage n'existent pour la pile P3.

## Décision
GO utilisateur du 2026-12-02 : « Oui, échéance +1 semaine ». C1 b, et les recommandations C2 à C9.

1. **Échéance et budget (C1 b).**
   - Fin du projet repoussée au **2026-12-11**.
   - **Budget : 20B pas appris**, soit `--iters 56516` à 353 888 pas appris par itération (mélange mesuré). Ce chiffre
     fixe les calendriers de LR et d'entropie.
   - 20B demandent ≈ 24,6 h de boucle à 225,8k/s (estimé, non mesuré en soutenu) : environ 3 sessions T4, dans
     l'ordre de grandeur d'une semaine de quota (≈ 30 h, R7).
   - **Arrêt horaire : 2026-12-09 à 20 h** au plus tard, que le budget soit atteint ou non. Il reste ainsi 2 jours pour
     l'éval, l'export et RLBot.
2. **Config (C2 a, C4 a, C5 a, C9).**
   - GCO-S, kickoffs seuls ; no-touch 20 s, épisodes de 120 s.
   - Mélange 2 048 / 1 024 / 683 arènes.
   - Valeurs par défaut d'ADR-016 : π 256, jetons 128, V 128, 4 voies, `past_fraction` 0,2, 32 steps, 2 époques,
     minibatch 65 536, fp16.
   - `--snapshot-every 50 --refresh-every 10`.
   - Learner sur cuda:1 en overlap, Kaggle 2 × T4 seulement ; graine 0 ; run `gco_mm_s0`.
3. **Reprise (C3 a).** L'écart d'ADR-016 D6 est accepté : à chaque reprise, les arènes repartent au kickoff.
4. **Critères d'arrêt (C6 a)**, alignés sur `configs/long_run.yaml` (ADR-005 D6) :
   - K2 : entropie < 10 % de ln 90 ⇒ STOP avant 1B pas appris ; après 1B, alerte seulement. Alerte journalisée sous
     50 % de ln 90 pendant tout le run. C'est la sémantique de `training.guards` et de `long_s0` (« avant S1 »),
     celle que le GO a retenue (« les mêmes que `long_s0` ») ;
   - K3 : EV ≤ 0 pendant 50 itérations ⇒ STOP, armé après 1B ;
   - K4 : NaN/Inf, ou KL > 0,05 pendant 5 itérations ⇒ restauration du dernier checkpoint sain ;
   - K5 : plus de 3 restaurations **sur tout le run** (compteur gardé dans le checkpoint, d'une session à l'autre), ou
     2 de suite sans itération saine entre elles ⇒ STOP.
   - Un STOP écrit `runs/<run>/KILLED`, qui refuse toute reprise.
   - Un STOP n'est pas repris sans décision humaine.
5. **Critère de succès et éval (C7 a).**
   - Un instantané de π est gardé tous les ≈ 1B (2 826 itérations), plus un à la dernière itération.
   - Ils sont évalués hors ligne sur le laptop entre deux sessions, contre l'aléatoire dans chaque mode (victoires,
     taux de touche) : c'est le suivi de santé.
   - **Critère de succès** : l'instantané retenu bat en 1v1, en tête-à-tête, le meilleur instantané de `long_s0`
     (choisi par tête-à-tête), avec un SPRT +100 Elo accepté (α = β = 0,05, 20 000 épisodes au plus).
   - Nexto et les autres bots : en P5, hors de ce critère.
6. **`long_s0` (C8).** Clos : la sortie du jour 3 est réintégrée (`fetch`, `sync`) pour le vivier d'instantanés, et
   `long_s0` n'est pas prolongé. Tout le quota T4 va à `gco_mm_s0`.

**Préalables, chacun testé, dans l'ordre :**
1. Kernel de relais `kaggle/train/gpu_kernel.py`, avec `kaggle_long.py` adapté à `train_gpu.py` : build CUDA, pack,
   start, fetch, sync, et `--max-hours` calé avant le timeout.
2. Option, non retenue pour l'instant : build CUDA de RocketGPU mis en cache dans le dataset privé (gain ≈ 16 min par session, ≈ 2,4 %, estimé).
3. Gardes K2, K3 et K5 dans `gpu_run`.
4. Instantanés tous les ≈ 1B ; éval v2 multi-modes (contre l'aléatoire par mode, et tête-à-tête v1 ↔ v2 en 1v1).
5. Smoke T4 ≤ 30 min sur le commit de lancement, avec deux sessions relayées (start → fetch → start), rapport
   `docs/reports/t4_g4_smoke.md`.
6. `python scripts/gate_check.py G4` sans FAIL, puis lancement.

**Revue `code-reviewer` (d482f74, 2026-12-02) : REQUEST CHANGES, traitée.**
- B1, corrigé : le checkpoint d'arrêt (limite horaire, SIGINT, STOP) était marqué sain sans regarder la mise à jour encore
  en vol (overlap). Il pouvait transmettre des poids NaN à la session suivante. Il est maintenant sain seulement si
  les statistiques de cette mise à jour sont finies, si sa KL est sous le seuil, si aucune série KL n'est en cours et si
  les poids sont finis. Test de régression vu échouer avant le correctif.
- I1 : le STOP K2 coupé après 1B est voulu (même sémantique que `long_s0`). L'ADR le dit maintenant.
- I2, risque accepté : comme pour `long_s0`, le run vit dans `/tmp/relay` pendant la session et n'est archivé dans
  `/kaggle/working` qu'à la fin. Si Kaggle tue le kernel sans passer par `finally`, on perd la session, au plus ≈ 11 h,
  mais pas le run : la session suivante repart du pack précédent. Ce n'est jamais arrivé en 3 sessions `long_s0`.
- Mineurs :
  - M1 corrigé : la KL de la mise à jour en vol entre dans le critère « sain » ;
  - M3 corrigé : l'instantané final est écrit ;
  - `KILLED` est écrit avant le checkpoint ;
  - M2 : K5 cumulatif, noté plus haut ;
  - M4 accepté : un instantané réécrit après une restauration fait refuser `sync`, à trancher à la main ;
  - M5 accepté : un arrêt par timeout s'affiche `run_failed` même si le checkpoint est propre ; `sync` ne lit pas le
    statut.

## Conséquences
- Risques ouverts, sans blocage pour G4 :
  - écart `hit_fast_offset` entre RocketSim et RocketGPU 1.4.1 ;
  - suite unitaire à ≈ 68–70 s, au-dessus de la règle des 60 s ;
  - bot RLBot pour l'obs v2 non écrit (P5) ;
  - collecte = goulot ; un second collecteur sur cuda:1 n'est pas mesuré.
- **Révision si :**
  - débit soutenu < 150k pas appris/s sur une session ;
  - KL proche de la garde de façon répétée ;
  - STOP K5 ;
  - quota insuffisant pour le budget choisi : le budget devient alors l'arrêt horaire, et les calendriers ne finissent
    pas.
