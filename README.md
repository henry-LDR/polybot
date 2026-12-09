# polybot

A reinforcement-learning bot for The Battle of Polytopia: imitation of strong human play, then PPO self-play.
The first experiment is a bake-off of four starting models; see [docs/plan.md](docs/plan.md). Arm C (built-in AI games first, then elite and strong human games) won it; the tables are in [results/README.md](results/README.md). A 20-update PPO run from C is the strongest model so far: it wins 78% of games against the built-in Crazy AI, against 72% for the clone it started from. All nine trained models are in the [models-2026-12-08 release](https://github.com/henry-LDR/polybot/releases/tag/models-2026-12-08); the strongest is `polybot-C-ppo20.pt`.

Unofficial fan project, not affiliated with Midjiwan AB.

## Layout

| Path | What |
|---|---|
| `polybot/model.py` | policy/value network: residual CNN, one logit per legal move, win-probability head |
| `polybot/encoding.py` | the engine's raw view of the mover -> 243 tile planes and 107 global features, on the GPU |
| `polybot/shards.py` | training shard format (raw views + legal moves) and a prefetching loader |
| `polybot/export_human.py` | replays recorded games in polytopia-sim and writes every human decision as a position |
| `polybot/gen_ai.py` | built-in AI (hard/crazy) self-play games as shards |
| `polybot/train_bc.py` | imitation training with early stopping on held-out players |
| `polybot/agent.py`, `polybot/arena.py` | a checkpoint as a player; seat-swapped matches and games vs the built-in AI |
| `polybot/ppo.py` | one PPO round: self-play plus a frozen pool, KL anchor to the clone |
| `polybot/report.py` | collects the numbers into `results/` |
| `configs/arms.yaml` | the four arms and shared settings |
| `data/labels/` | skill tier of every game, the train/validation split, per-game player ratings |
| `analysis/` | how the labels were made; `sim_patch/bindings.patch` adds replay and AI-seat calls to the simulator's Python bindings |
| `scripts/colab_setup.sh` | builds the patched bindings and exports the shards on a Linux/Colab runtime |
| `notebooks/colab_runner.ipynb` | sets up a Colab runtime and runs a training job in the background |
| `results/` | the bake-off's results |
| `tests/` | `test_bc_smoke.py`: shards -> model -> training on a task with a known answer |

## Dependencies

- [polytopia-sim](https://github.com/Kenzim/polytopia-sim) (MIT/Apache-2.0): rules engine, built-in AI, reader for
  the recorded games. Pinned at `a272e23`.
- [polytopia-matches](https://github.com/Kenzim/polytopia-matches): 12,809 recorded online games.
- Python 3.11+, PyTorch, NumPy, PyYAML.

## Run

```
pip install -r requirements.txt
# the simulator's Python bindings, patched (see analysis/sim_patch/):
git clone https://github.com/Kenzim/polytopia-sim && cd polytopia-sim && git checkout a272e23   && git apply ../polybot/analysis/sim_patch/bindings.patch && cd python && maturin develop --release
python tests/test_bc_smoke.py
python -m polybot.export_human --games ../polytopia-matches/games --out shards/human
python -m polybot.gen_ai --out shards/ai --positions 3000000
python -m polybot.train_bc --train "shards/human/es_train/*.npz" --val "shards/human/es_val/*.npz" --out runs/D
python -m polybot.arena --models D=runs/D/ckpt_best.pt --vs crazy --seeds 200 --out results/d_vs_crazy.json
python -m polybot.ppo --init runs/D/ckpt_best.pt --out runs/D_ppo
```
