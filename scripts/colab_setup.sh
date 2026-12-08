#!/usr/bin/env bash
# Set up a Colab (or any Linux) runtime: the patched simulator bindings, the recorded games, and the human shards.
#   WORK=/content/work bash scripts/colab_setup.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-/content/work}"
SIM_COMMIT=a272e23913fd904fd3615911ba95578361295e78
mkdir -p "$WORK"
cd "$WORK"
if ! command -v cargo >/dev/null; then
  [ -f "$HOME/.cargo/env" ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
  source "$HOME/.cargo/env"
fi
[ -d polytopia-sim ] || git clone -q https://github.com/Kenzim/polytopia-sim.git
cd polytopia-sim
git checkout -q "$SIM_COMMIT"
git diff --quiet || git checkout -q -- .
git apply "$REPO/analysis/sim_patch/bindings.patch"
pip install -q maturin
cd python
echo "building the simulator bindings ($(date +%T))"
CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 maturin build --release -q -o "$WORK/wheels"
pip install -q --force-reinstall "$WORK"/wheels/polytopia_sim-*.whl
cd "$WORK"
[ -d polytopia-matches ] || git clone -q --depth 1 https://github.com/Kenzim/polytopia-matches.git
cd "$REPO"
echo "exporting human games ($(date +%T))"
python -m polybot.export_human --games "$WORK/polytopia-matches/games" --out "$WORK/shards/human" --threads 4 \
  --groups "${GROUPS:-es_train,rest_train,es_val}"
echo "setup done ($(date +%T))"
