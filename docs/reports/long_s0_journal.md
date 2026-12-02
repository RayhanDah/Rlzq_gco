# Journal du run `long_s0` (ADR-014) — sessions et évals en cours de run

Extrait de `production/state.md` le 2026-12-02, à la clôture du run (ADR-017 C8). Les chiffres viennent des journaux du run (`runs/long_s0/`, non versionné) et des évals en cours de run (`configs/long_eval.yaml`).

- **`long_s0` (ADR-014), clos le 2026-12-02 à l'it. 182 367 (9,41B)**. Jour 3 sur Kaggle T4 (kernel v4, commit 6fd28d8, reprise it. 155 955).
  Quota restant 7 h 45 (lu par l'utilisateur) → `start --session-hours 7.5` : fin du run ≈ 14 h 50, timeout Kaggle 15 h 47.
  Nuit 3 (laptop XPU, 02 h 07 → 07 h 15) : it. 137 400 → 155 955 en 5,13 h, 51,9k appris/s au mur ; 2 pertes du GPU
  (it. 140 725 et 141 122) reprises ; 0 NaN, 0 restauration, KL max 0,015, entropie médiane 4,24, EV médiane 0,98.
  Éval contre l'aléatoire : 7,5B **34,3 %**, touche **86,2 %** ; 8B 25,8 %, 80,5 % (meilleurs points du run).
  Run à l'arrêt du 25 à 23 h 48 au 27 à 02 h 07 (≈ 26 h perdues). Nexto en adversaire d'entraînement : refusé
  le 2026-11-27 (GCO-ext, casse la reprise) ; Necto/Nexto gardés comme étalons d'éval RLBot.
  Jour 2 (Kaggle T4, kernel v3, ≈ 07 h 48 → 18 h 51) : 46 738 it. en 11,05 h, 60,6k appris/s au mur, médiane 69,6k pas
  agents/s ; 0 NaN, aucun kill, KL max 0,014. Sortie de 703 Mo : téléchargement coupé plusieurs fois, repris (sha vérifié).
  Éval contre l'aléatoire : 5B 19,0 %, touche 69,4 % ; 5,5B 10,8 %, 44,3 % ; 6B 10,0 %, 59,9 % ; 6,5B 19,6 %, 67,5 % ;
  7B 7,4 %, 32,5 %. Forte oscillation entre points : choisir l'agent de démo en tête-à-tête, pas sur ce seul indicateur.
  Nuit 2 (laptop XPU, 01 h 44 → 07 h 15) : it. 70 936 → 90 662 (4,68B), 51,3k appris/s au mur ; 1 perte du GPU
  (it. 81 375) reprise ; 0 NaN, aucun kill (pic KL 0,169 isolé). Éval contre l'aléatoire : 4B 11,8 %, touche 51,1 % ;
  4,5B 15,0 %, touche 66,8 %.
  Jour 1 (Kaggle T4, kernel v2, commit 543ef49, 2026-11-24 10 h 18 → 21 h 21) : 47 392 it. en 11,05 h, 61,5k appris/s au
  mur, médiane 70,5k pas agents/s ; 0 NaN, 0 restauration, aucun kill ; entropie min 3,12, EV médiane 0,97.
  Éval contre l'aléatoire (3 072 ép.) : 1,5B 6,8 % de victoires, touche 40,7 % ; 2B 9,7 %, 47,4 % ; 2,5B 11,0 %, 51,3 % ;
  3B 11,8 %, 51,2 % ; 3,5B 16,5 %, 56,2 %.
  Nuit 1 (00 h 53 → 07 h 15, commit 5512357, laptop XPU) :
  - it. 23 544, soit 1,215B appris en 6,36 h : 53,1k appris/s au mur, pertes comprises ;
  - 2 pertes du GPU (it. 4 665 et 5 222), reprises automatiquement, 0 restauration, aucun kill ;
  - `s1_reached` à l'it. 19 501 (1B) ;
  - éval en cours de run contre l'aléatoire (3 072 épisodes) : 0,5B à 2,64 % de victoires, touche 15,0 % ; 1B à 2,38 %,
    touche 13,2 %, SPRT H1 aux deux points ;
  - LR 2e-4 et entropie 4,35 à 1B : calendriers étalés sur 25B ;
  - reprise : même commande avec un nouveau `--max-hours` (`runs/long_s0/`, `checkpoints/long_s0/`).
