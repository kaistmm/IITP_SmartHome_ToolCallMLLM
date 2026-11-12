#!/usr/bin/env bash
# Clone the official SimuHome benchmark at the commit our results were produced with and install
# it with uv (SimuHome needs Python >= 3.13; uv fetches it if necessary). SimuHome is used as is:
# its simulator, benchmark episodes (data/benchmark), ReAct agent prompt (prompts/agents/react.py)
# and judge prompts (prompts/qt*/) are not modified.
#
#   bash eval/setup_simuhome.sh
#
# Env: SIMUHOME_DIR [third_party/SimuHome]  SIMUHOME_REPO [github.com/holi-lab/SimuHome]
#      SIMUHOME_COMMIT [83d28837b69f0cbf1bc02ed5334cb8b561a9d54d]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SIMUHOME_DIR=${SIMUHOME_DIR:-$ROOT/third_party/SimuHome}
SIMUHOME_REPO=${SIMUHOME_REPO:-https://github.com/holi-lab/SimuHome.git}
SIMUHOME_COMMIT=${SIMUHOME_COMMIT:-83d28837b69f0cbf1bc02ed5334cb8b561a9d54d}

command -v uv > /dev/null || { echo "uv is required: pip install uv  (https://docs.astral.sh/uv/)"; exit 1; }

if [ ! -d "$SIMUHOME_DIR/.git" ]; then
  git clone "$SIMUHOME_REPO" "$SIMUHOME_DIR"
fi
if ! git -C "$SIMUHOME_DIR" cat-file -e "$SIMUHOME_COMMIT^{commit}" 2> /dev/null; then
  git -C "$SIMUHOME_DIR" fetch origin
fi
git -C "$SIMUHOME_DIR" checkout --quiet "$SIMUHOME_COMMIT"
if [ -n "$(git -C "$SIMUHOME_DIR" status --porcelain --untracked-files=no)" ]; then
  echo "WARNING: $SIMUHOME_DIR has local modifications:"
  git -C "$SIMUHOME_DIR" status --short --untracked-files=no
fi

(cd "$SIMUHOME_DIR" && uv sync --frozen)
"$SIMUHOME_DIR/.venv/bin/simuhome" --help > /dev/null
echo "SimuHome $(git -C "$SIMUHOME_DIR" rev-parse --short HEAD) is ready at $SIMUHOME_DIR"
