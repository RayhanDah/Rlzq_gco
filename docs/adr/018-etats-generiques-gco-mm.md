# ADR-018 — États de départ génériques (GCO-std) dans `gco_mm_s0` à partir de la session 3

- Statut : accepté (choix de l'utilisateur le 2026-12-02 : « Génériques », « gco_mm_s0 dès la session 3 »)
- Date : 2026-12-02
- Décideurs : utilisateur, agent principal

## Contexte
`gco_mm_s0` (ADR-017) tourne en GCO-S : tous les épisodes partent d'un kickoff. La spec retient GCO-std (§2.3) :
une proportion p_kick de kickoffs, le reste en états génériques non ciblés. Il s'agit de positions, vitesses et
orientations aléatoires, d'un boost aléatoire et, pour une partie des arènes, d'une balle près d'une voiture. La spec
interdit tout état ciblant une mécanique (setups offensifs ou défensifs dirigés compris), les replays et les setters
appris.

L'utilisateur demande plus de variété dans les situations de départ pour sortir l'agent du seul kickoff. Sur les choix
proposés, il retient les états génériques (et non des scénarios offensifs ou défensifs, qui seraient du GCO-ext), et
leur application au run en cours dès la session 3.

Le sampler existe depuis T2 (`src/env/initial_states.py`, b4a5e71) et a servi aux runs 4a. Il manquait son
branchement dans l'env tout GPU (`src/env/gpu_env.py`), où RocketGPU 1.4.1 n'offre pas de pose d'état par arène.

## Options
| Option | Pour | Contre |
|---|---|---|
| A. Rester en GCO-S jusqu'à la fin | Run homogène, comparaison propre | Ignore la demande ; GCO-S n'est pas la définition retenue |
| B. Génériques dès la session 3 (retenue) | Conforme à §2.3 ; ne coûte pas de nouveau run | Run hétérogène : GCO-S puis GCO-std ; surcoût de débit non mesuré |
| C. Scénarios offensifs et défensifs ciblés | Situations voulues par l'utilisateur | GCO-ext (§2.3, `.claude/rules/env-obs.md`) : hors ligne principale |
| D. Nouveau run GCO-std depuis zéro | Run homogène | Pas le budget avant l'échéance du 2026-12-09 |

## Mesures
- Comportement sur build CPU RocketGPU 1.4.1 (laptop, 2026-12-02) :
  `ROCKETGPU_PY_DIR=vendor/build/rocketgpu-cpu-v141/python ROCKETGPU_COLLISION_MESH_DIR=vendor/collision_meshes
  .venv/Scripts/python -m pytest -q tests/integration/test_gpu_run.py tests/integration/test_gpu_env_generic.py
  tests/integration/test_gpu_env.py` → 35 passed. Les tests vérifient trois choses :
  - les arènes non réinitialisées restent identiques octet pour octet ;
  - l'état posé est celui qui a été tiré ;
  - les épisodes génériques n'ont pas de NaN et se terminent.
- Surcoût de débit sur T4 et chemin CUDA : **non mesurés**. Ils seront mesurés par le smoke T4 (`gpu_kernel.py` mode
  smoke) : it. 0–29 en GCO-S, puis 30–59 avec p_kick = 0,2, sur le mélange réel 2 048 / 1 024 / 683.
- Le calendrier de p_kick (0,2 → 0,8) est la proposition de la spec. Il n'est pas mesuré.

## Décision
1. **Pose d'état par arène** (`GpuEnv._set_states`), le chemin retenu puisque RocketGPU 1.4.1 n'offre pas de pose par
   arène :
   - les arènes finies passent d'abord par le kickoff habituel ;
   - les lignes tirées en générique reçoivent ensuite leurs champs publics, comme dans `env/sim_adapter.set_states` ;
   - ces lignes sont canonicalisées dans une BatchSim auxiliaire (upload PublicState en préfixe, `rocketgpu.cpp:355-371,
     2952-2987`) puis relues ;
   - elles sont enfin recollées dans les tableaux complets, renvoyés avec PreserveInternal.

   Les autres arènes restent intactes. Écart connu : l'amorçage des plans du monde de la balle
   (PrimeImportedBallWorldPlanes) reste dans la sim auxiliaire. Son effet sur la physique n'est pas mesuré.
2. **Calendrier** : `GpuTrainConfig.p_kick(it)` vaut 1 avant `generic_from_it`. Ensuite, p_kick suit une droite de
   `p_kick_start` = 0,2 à `p_kick_end` = 0,8 jusqu'à la dernière itération (56 516). Le journal enregistre `p_kick` et
   `generic_starts` à chaque itération. L'état du sampler est sauvé dans le checkpoint.
3. **Amendement d'un run en cours** : les champs `generic_from_it`, `p_kick_start` et `p_kick_end` sortent du hash de
   config tant que `generic_from_it` = 0. Les checkpoints GCO-S existants gardent ainsi leur hash. Une reprise avec
   `generic_from_it` ≥ l'itération du checkpoint est acceptée, ce qui laisse le passé inchangé. Elle est journalisée
   (« amendement ADR-018 »). Toute autre différence de config reste refusée.
4. **`gco_mm_s0`** : `--generic-from-it` est fixé à l'itération du pack de fin de session 2 (≈ 15,6B appris, estimé),
   seulement après un smoke T4 vert sur le même commit.

## Conséquences
- Le run devient « GCO-S jusqu'à l'itération N, puis GCO-std ». Les rapports doivent le dire, et les comparaisons avec
  `long_s0` (GCO-S) le mentionner.
- Les éval contre l'aléatoire et le tournoi partent toujours de kickoffs : elles restent comparables d'un instantané à
  l'autre.
- Revue (APPROVE, 2026-12-02) :
  - M2 corrigé : la sim auxiliaire est allouée dès `build` quand `generic_from_it` > 0, donc un manque de mémoire tombe
    au démarrage ;
  - M1 (copies complètes à chaque reset) est l'objet du smoke T4 ;
  - M3 reste accepté : une restauration de garde vers un checkpoint antérieur à l'amendement garde l'état avancé du
    sampler. Le résultat reste correct, mais pas reproductible bit à bit dans ce cas.
- **Smoke T4 mesuré** (kernel v5 de la session 2, commit 048468d, 2 × T4, 2026-12-02,
  `docs/reports/gco_mm_s0_journal.md`) : 219,2k → 171,9k pas appris/s à p_kick = 0,2, soit **− 21,6 %**. Le critère
  des 15 % ci-dessous est donc franchi. **Décision de l'utilisateur (2026-12-03) : appliquer quand même.** Motif : il
  reste 4,3B pas (12 102 it.). Cela fait environ 5,8 h en GCO-S et environ 7,5 h avec ce surcoût (estimé). Les deux
  tiennent dans une session de 12 h : le surcoût ne compromet pas le budget. `--generic-from-it 44414` est ajouté aux
  arguments du relais. La reprise du vrai checkpoint it. 44 414 est vérifiée acceptée en local
  (`_resume_allowed` = True, p_kick 0,2 → 0,8).
- **Session 3 (2026-12-03, kernel v7, 71d9323)** : crash après 43 min, à l'it. 45 576, sur une assertion CUDA :
  probabilités d'action non finies dans `torch.multinomial`. Cela arrive après environ 200 000 départs génériques, alors
  qu'aucun crash n'a eu lieu en 44 000 it. de GCO-S. Ce qui est écarté :
  - les tirages du sampler : 1,2 M tirages, tous finis et normés ;
  - une course de flux CUDA : les flux internes de RocketGPU rejoignent le flux appelant
    (`rocketgpu_cuda.cu:3569-3752`) ;
  - le chemin CPU : 156 000 départs génériques en 1v1 sans valeur non finie, |obs| ≤ 8,2 (laptop, 2026-12-03).

  Cause non établie. Hypothèse non vérifiée : un état interne du solveur GPU (manifolds, caches de paires, roues) n'est
  pas réinitialisé par le recollage `PreserveInternal`.
- **Décision de l'utilisateur (2026-12-03) : retour au GCO-S.** Le champ `generic_until_it` est ajouté : p_kick = 1 à
  partir de cette itération. Il est hors du hash tant qu'il vaut 0, donc les checkpoints de l'amendement gardent le
  leur. Une reprise qui clôt la fenêtre est acceptée si `generic_until_it` ≥ l'itération du checkpoint (journal :
  « fin des états génériques »). `gco_mm_s0` est donc **GCO-S, sauf les it. 44 414 à 45 512 (≈ 0,39B) en GCO-std
  (p_kick 0,20 → 0,26)**.
- Critères de révision :
  - le smoke T4 montre un surcoût de débit > 15 % : on réduit les transferts complets avant la session 3, ou on
    reporte ;
  - des NaN ou une garde se déclenchent dans les itérations génériques : on revient en GCO-S (`--generic-from-it 0`
    n'est pas une reprise possible ; il faut relancer avec le même hash qu'avant l'amendement, depuis un checkpoint
    antérieur) ;
  - l'écart d'amorçage de la balle se révèle mesurable.
