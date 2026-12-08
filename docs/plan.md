# Plan: the four-arm bake-off

Goal: find the best starting model for PPO by training four imitation models on different data, then comparing them
before and after one PPO round.

## Arms (configs/arms.yaml)

| Arm | Imitation data | What it tests |
|---|---|---|
| A | All human games, with the mover's rating as an input (set to 2000 at play time) | Does weaker human data help when the model knows who played? |
| B | Elite + strong human games, plus 15% built-in AI games | Does AI data fill gaps (finished endgames, other maps)? |
| C | Built-in AI first, then fine-tune on elite + strong | polytopia-ai's own path |
| D | Elite + strong human games only | The baseline the others are compared with |

A vs D isolates the extra tiers; B vs D isolates the AI share; C vs D isolates AI-first ordering.

## Fairness rules

- Same network (6 blocks x 96 channels), same hyperparameters, same seed.
- One validation set for all: every game of 61 held-out players (data/labels/splits.csv; 915 elite/strong games).
  Early stopping on its policy loss. No arm ever trains on it.
- No per-arm tuning.

## Judging

1. Raw clones: 400-game round-robin (200 held-out seeds x 2 seats, top-move play), 400 games each against built-in
   Crazy, move-prediction accuracy on the validation set, and the autopsy numbers (income gap at turn 8, unit mix at
   turn 10, tiles seen at turn 6).
2. One PPO round each (300 updates, identical pool and settings), then the same matches again.
3. The arm that wins step 2 is the starting model. A 400-game result moves about 3 points from seed alone; treat
   gaps under ~5 points as a tie.

## Pipeline status

| Step | State |
|---|---|
| Tier labels and held-out split | done (data/labels/) |
| Network, shard format, imitation trainer | done; smoke test passes (tests/test_bc_smoke.py) |
| Decision exporter: replay each recorded game in polytopia-sim, write the mover's view, legal list and played move | next |
| Built-in AI game generator (Hard/Crazy self-play) through the same exporter | next |
| Encoding: engine view planes -> model features | next |
| Arena: round-robin and vs built-in AI | after the exporter |
| PPO round (pool, KL anchor to the clone, value on both seats) | after the arena |

## Compute

- Colab (297 compute units at the start): full imitation runs and PPO rounds; T4 for imitation, L4 for PPO.
- Local RTX 4060 laptop GPU: development and short tests (install a CUDA build of PyTorch first).
- Rough budget: imitation 2-4 units per arm, a PPO round 5-7 units per arm, matches small. About 30-45 units in all.

## Data notes

- 12,809 games in Kenzim/polytopia-matches; 930 are old versions the reader cannot parse; 1,608 involve one
  high-volume account (possibly a bot) and are excluded; 149 forfeits and 21 non-1v1 games excluded.
- Readable games are versions 121-124; the engine plays 124.
- Ratings: Bradley-Terry fitted on 11,709 decisive 1v1 games; on the latest 20% of games, fitted on the earlier 80%,
  the favourite won 71% (87% at a gap of 250+).
