# polybot

A reinforcement-learning bot for The Battle of Polytopia: imitation of strong human play, then PPO self-play.
The first experiment is a bake-off of four starting models; see [docs/plan.md](docs/plan.md). Arm C (built-in AI games first, then elite and strong human games) won it; the tables are in [results/README.md](results/README.md). A 20-update PPO run from C is the strongest model so far: it wins 78% of games against the built-in Crazy AI, against 72% for the clone it started from. All nine trained models are in the [models-2026-12-08 release](https://github.com/henry-LDR/polybot/releases/tag/models-2026-12-08); the strongest is `polybot-C-ppo20.pt`.

The second experiment compares three networks trained the same way: the original (6 residual blocks), a deeper one (9 blocks) and the deeper one with attention layers. All game-side work for it runs in Rust (`rust/`, the `polybot_core` module): many games at once on one pool, and training batches replayed straight from the recorded games, so no positions are stored. See section 7 of [docs/mechanics_and_ideas.md](docs/mechanics_and_ideas.md).

Unofficial fan project, not affiliated with Midjiwan AB.

## Layout

| Path | What |
|---|---|
| `rust/` | `polybot_core`: `Pool` plays many games at once (built-in AI inside Rust, per-game measures); `Stream` makes training batches from recorded human games and built-in-AI games |
| `polybot/data.py`, `polybot/play.py`, `polybot/bench.py` | batches from `Stream`; games on `Pool`; benchmarks against the built-in AI and round robins |
| `polybot/imitate.py`, `polybot/ppo_pool.py` | imitation and PPO for several networks at once, benchmarked against Crazy at every evaluation, resumable |
| `polybot/pipeline.py` | the three-network comparison, start to finish (`--status` reports where it stands) |
| `polybot/model.py` | policy/value network: residual CNN (optional attention layers over the tiles), one logit per legal move, win-probability head |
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

## Run (Rust pipeline)

```
pip install -r requirements.txt
cd rust && maturin build --release -o ../wheels && pip install ../wheels/polybot_core-*.whl && cd ..
git clone --depth 1 https://github.com/Kenzim/polytopia-matches ../polytopia-matches
python -m polybot.pipeline --games-dir ../polytopia-matches/games --out runs/cmp
python -m polybot.pipeline --out runs/cmp --status
```

On Colab, `notebooks/colab_cmp.ipynb` does the same with results on Google Drive.

## Run (bake-off, shards)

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
