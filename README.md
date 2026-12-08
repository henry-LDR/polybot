# polybot

A reinforcement-learning bot for The Battle of Polytopia: imitation of strong human play, then PPO self-play.
The first experiment is a bake-off of four starting models; see [docs/plan.md](docs/plan.md).

Unofficial fan project, not affiliated with Midjiwan AB.

## Layout

| Path | What |
|---|---|
| `polybot/model.py` | policy/value network: residual CNN, one logit per legal move, win-probability head |
| `polybot/shards.py` | training shard format and streaming loader |
| `polybot/train_bc.py` | imitation training with early stopping on held-out players |
| `configs/arms.yaml` | the four arms and shared settings |
| `data/labels/` | skill tier of every game (`game_skill_tiers.csv`) and the train/validation split (`splits.csv`) |
| `analysis/` | how the labels were made: game extractor (a patch to polytopia-sim), player ratings, tiers, split |
| `notebooks/colab_runner.ipynb` | sets up a Colab runtime and runs a training job in the background |
| `tests/` | `test_bc_smoke.py`: shards -> model -> training on a task with a known answer |

## Dependencies

- [polytopia-sim](https://github.com/Kenzim/polytopia-sim) (MIT/Apache-2.0): rules engine, built-in AI, reader for
  the recorded games. Pinned at `a272e23`.
- [polytopia-matches](https://github.com/Kenzim/polytopia-matches): 12,809 recorded online games.
- Python 3.11+, PyTorch, NumPy, PyYAML.

## Run

```
pip install -r requirements.txt
python tests/test_bc_smoke.py
python -m polybot.train_bc --train "shards/D/train/*.npz" --val "shards/val/*.npz" --out runs/D
```
