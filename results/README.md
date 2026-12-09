# Bake-off results

## Imitation (validation: every elite/strong game of the 61 held-out players, 14x14 Might)

| Arm | move match (top-1) | policy loss | value loss | steps | evaluations |
|---|---|---|---|---|---|
| A | 0.441 | 2.111 | 1.244 | 46737 | 23 |
| B | 0.428 | 2.186 | 1.505 | 28435 | 14 |
| C | 0.432 | 2.167 | 1.567 | 23949 | 11 |
| D | 0.432 | 2.174 | 1.214 | 24000 | 12 |

Arm C's AI stage alone (before the human fine-tune): move match 0.731 on held-out built-in AI games, 0.187 on the human validation set (policy loss 18.333).

## PPO round

| Arm | updates | learner positions | minutes | vs pool (W-L of games) |
|---|---|---|---|---|
| A | 4 | 241,988 | 43 | 136-117 of 256 |
| B | 4 | 245,210 | 45 | 127-117 of 256 |
| C | 4 | 265,495 | 43 | 128-116 of 256 |
| D | 4 | 239,435 | 34 | 123-131 of 256 |

### Raw clones

| | A | B | C | D | vs Crazy |
|---|---|---|---|---|---|
| **A** | – | 0.544 | 0.495 | 0.517 | 0.664 (263-132-5) |
| **B** | 0.456 | – | 0.414 | 0.489 | 0.642 (250-136-14) |
| **C** | 0.505 | 0.586 | – | 0.564 | 0.723 (286-108-6) |
| **D** | 0.483 | 0.511 | 0.436 | – | 0.669 (266-131-3) |

Scores are from the row's side (win 1, draw 0.5); 400 games per pairing unless noted.

Openings in the games against the built-in AI (means per game that reached the turn):

| Side | income, turn 8 | tiles explored, turn 6 | cities, turn 10 | city levels, turn 10 | units, turn 10 | most common units, turn 10 |
|---|---|---|---|---|---|---|
| A (vs crazy) | 9.35 | 67.39 | 3.74 | 9.0 | 7.08 | warrior 3.5, rider 1.0, transportship 0.8 |
| B (vs crazy) | 8.79 | 65.2 | 3.7 | 8.1 | 6.69 | warrior 2.9, rider 1.3, transportship 0.4 |
| C (vs crazy) | 9.28 | 70.01 | 3.71 | 8.89 | 6.64 | warrior 2.6, rider 1.1, transportship 0.7 |
| D (vs crazy) | 8.85 | 68.35 | 3.52 | 8.48 | 5.9 | warrior 2.7, rider 0.8, transportship 0.6 |
| built-in crazy (mean over its games) | 11.0 | 71.56 | 3.37 | 7.43 | 7.71 |  |

### After the PPO round

| | A+ppo | B+ppo | C+ppo | D+ppo | vs Crazy |
|---|---|---|---|---|---|
| **A+ppo** | – | 0.448 | 0.400 | 0.525 | 0.634 (253-146-1) |
| **B+ppo** | 0.552 | – | 0.440 | 0.542 | 0.671 (266-129-5) |
| **C+ppo** | 0.600 | 0.560 | – | 0.585 | 0.752 (299-97-4) |
| **D+ppo** | 0.475 | 0.458 | 0.415 | – | 0.667 (265-131-4) |

Scores are from the row's side (win 1, draw 0.5); 400 games per pairing unless noted.

Openings in the games against the built-in AI (means per game that reached the turn):

| Side | income, turn 8 | tiles explored, turn 6 | cities, turn 10 | city levels, turn 10 | units, turn 10 | most common units, turn 10 |
|---|---|---|---|---|---|---|
| A+ppo (vs crazy) | 9.5 | 68.64 | 3.68 | 9.35 | 6.52 | warrior 3.3, rider 0.8, transportship 0.7 |
| B+ppo (vs crazy) | 9.49 | 68.98 | 3.64 | 8.84 | 6.66 | warrior 3.1, rider 1.1, transportship 0.4 |
| C+ppo (vs crazy) | 9.45 | 63.75 | 3.72 | 9.05 | 7.28 | warrior 3.1, rider 1.3, transportship 0.8 |
| D+ppo (vs crazy) | 8.88 | 74.31 | 3.47 | 8.77 | 5.55 | warrior 2.8, transportship 0.6, rider 0.5 |
| built-in crazy (mean over its games) | 11.01 | 71.71 | 3.37 | 7.46 | 7.72 |  |

### Each arm after its PPO round against its own clone

| Arm | score of the PPO model | W-L-D |
|---|---|---|
| A | 0.446 | 164-207-29 |
| B | 0.494 | 191-196-13 |
| C | 0.506 | 194-189-17 |
| D | 0.424 | 164-225-11 |

## Longer PPO run from arm C

20 updates, 1,464,124 learner positions, 5.5 hours; against the pool 689-547 of 1280 (wins-losses of games).

| Pairing | score of the first | W-L-D |
|---|---|---|
| C+ppo20 vs C | 0.522 | 200-182-18 |
| C+ppo20 vs C+ppo | 0.501 | 196-195-9 |
| C vs C+ppo | 0.494 | 189-194-17 |
| C+ppo20 vs crazy | 0.784 | 312-85-3 |
| C vs crazy | 0.723 | 286-108-6 |
| C+ppo vs crazy | 0.752 | 299-97-4 |

Openings in the games against the built-in AI (means per game that reached the turn):

| Side | income, turn 8 | tiles explored, turn 6 | cities, turn 10 | city levels, turn 10 | units, turn 10 | most common units, turn 10 |
|---|---|---|---|---|---|---|
| C (vs crazy) | 9.28 | 70.01 | 3.71 | 8.89 | 6.64 | warrior 2.6, rider 1.1, transportship 0.7 |
| C+ppo (vs crazy) | 9.45 | 63.75 | 3.72 | 9.05 | 7.28 | warrior 3.1, rider 1.3, transportship 0.8 |
| C+ppo20 (vs crazy) | 8.3 | 70.54 | 3.9 | 8.37 | 8.3 | warrior 4.0, rider 1.1, transportship 0.9 |
| built-in crazy (mean over its games) | 10.93 | 72.14 | 3.37 | 7.34 | 7.62 |  |

