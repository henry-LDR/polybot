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

## Result (8 December 2026)

Full tables: [results/README.md](../results/README.md). One standard error on a 400-game score is about 2.5 points.

- **Arm C wins; it is the starting model.** As raw clones C beat B 0.586 and D 0.564 and tied A 0.505, and scored
  0.723 against Crazy (the others 0.642-0.669). After the PPO round C+ppo beat every other arm (0.560-0.600) and
  scored 0.752 against Crazy (the others 0.634-0.671). It is the only arm on top at both stages.
- **Better move prediction did not make a better player.** Arm A (every human game, rating input set to 2000 at
  play) predicts held-out elite moves best (0.441 top-1, against 0.428-0.432) but ties C head to head and is
  behind C against Crazy at both stages.
- **The order of A, B and D changes between the two stages**, so their gaps are mostly noise: B is the weakest raw
  clone (0.414-0.489 against the others, 0.642 against Crazy) and second after PPO.
- **The 4-update PPO round did not make any clone stronger.** Against its own clone the PPO model scored 0.446 (A),
  0.494 (B), 0.506 (C) and 0.424 (D). So the after-PPO matches are a second sample of the raw ranking, not a
  measure of what PPO makes of each arm.
- **Openings against Crazy:** every clone earns less at turn 8 (8.8-9.5 stars against Crazy's 11.0) and has fewer
  units at turn 10 (5.5-7.3 against 7.7), but more city levels (8.1-9.4 against 7.4); the clones still win 63-75%.
- Arm C's AI stage alone predicts the built-in AI's moves well (0.731) and human moves badly (0.187, policy loss
  18.3: confident in moves humans do not make); the human fine-tune recovers within a few thousand steps.
- **A 20-update PPO run from C (5.5 hours) beats the built-in AI more often, but not its own clone.** Against
  Crazy it scored 0.784 (312-85-3) on the same 200 seeds where the clone scored 0.723 and the 4-update model
  0.752: about two standard errors above the clone. Head to head it scored 0.522 against C and 0.501 against C+ppo,
  within one standard error. Its openings are more military: 8.3 units at turn 10 (4.0 warriors) against the
  clone's 6.6 (2.6), with less income at turn 8 (8.3 stars against 9.3) and fewer city levels (8.4 against 8.9).
  KL to the clone rose steadily to 0.17; against the pool it went 689-547 over 1,280 games. It is the strongest
  model so far (runs/C_ppo_long/ckpt_final.pt; `polybot-C-ppo20.pt` in the
  [models-2026-12-08 release](https://github.com/henry-LDR/polybot/releases/tag/models-2026-12-08), with the other
  eight models).

## Pipeline status

| Step | State |
|---|---|
| Tier labels and held-out split | done (data/labels/) |
| Network, shard format, imitation trainer | done; smoke test passes (tests/test_bc_smoke.py) |
| Decision exporter (`polybot/export_human.py`, `replay_decisions` in the bindings patch) | done: es_train 1.53M positions (3,603 games), rest_train 1.46M (4,105), es_val 325K (750); 6 of 3.3M human commands were not in the offered list |
| Built-in AI games (`polybot/gen_ai.py`, hard/crazy both seats) | done: 3M positions |
| Encoding (`polybot/encoding.py`): 243 tile planes, 107 globals, computed on the GPU from raw views | done |
| Imitation runs A-D | done (results/README.md) |
| Arena (`polybot/arena.py`): round-robin and vs built-in AI, plus opening numbers per side (income at turn 8, tiles explored at turn 6, cities, city levels and units by type at turn 10) read from the same games | done: raw clones, after PPO, and each PPO model against its clone |
| PPO round (`polybot/ppo.py`: self-play + pool, KL anchor to the clone, both seats). Batch norm stays in eval mode during the update: in train mode the policy being updated was not the one that played (39% of samples clipped before the first step) | done: 4 updates per arm, and 20 updates from arm C (runs/C_ppo_long, results/long_ppo.json) |

### Changes from the original settings, and why

- **Epoch cap 4 for every arm** (was 10 with early stopping): one 35 W laptop GPU trains about 1,100-2,500
  positions a second, so 10 epochs of arm A alone would take most of a day. Early stopping (patience 3 evaluations)
  still applies; arm D was started with the old cap and stopped after its step-24,000 evaluation (4 epochs).
- **Arm C's AI stage: 2 epochs** over 2.9M AI positions, early-stopped on 4 held-out AI shards (about 80K
  positions), then 4 epochs on elite + strong with the usual human validation set. Early-stopping the AI stage on
  human games kept its least-trained checkpoint: after 2,000 steps the AI-trained model's loss on human moves was
  10.5 (it is very sure of moves humans do not make), so the AI stage would have been cut to nothing. Arm B's AI share: 14 AI
  shards (about 280K positions, 15% of its data).
- **The PPO round is much shorter** than 300 updates x 65,536 decisions (that is about 20M decisions an arm): 4 updates
  of 128 games each (half self-play, half against the clone and snapshots taken every 2 updates), the same for every
  arm. That is enough to check that PPO runs and moves each clone a little, not to rank the arms on what PPO makes of
  them; treat the after-PPO matches as a second sample of the raw ranking unless the gains differ clearly.
- **Matches run after all imitation runs.** A match played alongside arm A's training ran the 16 GB machine out of
  memory and stalled both, so the queue plays them one after another.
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
