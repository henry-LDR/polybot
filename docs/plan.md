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
| Decision exporter (`polybot/export_human.py`, `replay_decisions` in the bindings patch) | done: es_train 1.53M positions (3,603 games), rest_train 1.46M (4,105), es_val 325K (750); 6 of 3.3M human commands were not in the offered list |
| Built-in AI games (`polybot/gen_ai.py`, hard/crazy both seats) | done: 3M positions |
| Encoding (`polybot/encoding.py`): 243 tile planes, 107 globals, computed on the GPU from raw views | done |
| Imitation runs A-D | see results/ |
| Arena (`polybot/arena.py`): round-robin and vs built-in AI | see results/ |
| PPO round (`polybot/ppo.py`: self-play + pool, KL anchor to the clone, both seats) | see results/ |

### Changes from the original settings, and why

- **Epoch cap 4 for every arm** (was 10 with early stopping): one 35 W laptop GPU trains about 1,100-2,500
  positions a second, so 10 epochs of arm A alone would take most of a day. Early stopping (patience 3 evaluations)
  still applies; arm D was started with the old cap and stopped after its step-24,000 evaluation (4 epochs).
- **Arm C's AI stage: 2 epochs** over 2.9M AI positions, early-stopped on 4 held-out AI shards (about 80K
  positions), then 4 epochs on elite + strong with the usual human validation set. Early-stopping the AI stage on
  human games kept its least-trained checkpoint: after 2,000 steps the AI-trained model's loss on human moves was
  10.5 (it is very sure of moves humans do not make), so the AI stage would have been cut to nothing. Arm B's AI share: 14 AI
  shards (about 280K positions, 15% of its data).
- **The PPO round is much shorter** than 300 updates x 65,536 decisions (that is about 20M decisions an arm); every
  arm gets the same smaller budget, recorded in results/.
- **All training ran locally.** The Colab browser link stopped answering during the first Colab job (a simulator
  build), and reconnecting needs a click in the browser.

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
