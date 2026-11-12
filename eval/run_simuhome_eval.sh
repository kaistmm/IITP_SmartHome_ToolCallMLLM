#!/usr/bin/env bash
# Run the SimuHome benchmark (600 episodes) with SimuHome's official ReAct agent and judge prompts
# against a model behind an OpenAI-compatible API (e.g. the vLLM server of eval/serve_vllm.sh),
# wait for all episodes and print a summary.
#
#   bash eval/run_simuhome_eval.sh <tag> <served_model_name> [api_base]
#   e.g. bash eval/run_simuhome_eval.sh sft Qwen2.5-Omni-3B-SimuHome-SFT http://127.0.0.1:18100/v1
#
# Every (query type, case) cell is split into $CHUNKS seed groups. Each group is one
# `simuhome eval-start` run with its own simulator; all runs execute concurrently and the server
# batches their requests. Results: $RESULTS_DIR/<tag>/runs/<qt>_<case>__<run>/<model>/*_seed_<n>.json
# Seeds that already have a result file are skipped, so re-running the same command after an
# interruption launches only the missing episodes.
#
# API keys (export them, or put KEY=value lines in <repo>/.env):
#   judge       JUDGE_PROVIDER=openai (default) -> OPENAI_API_KEY, model gpt-5-mini
#               JUDGE_PROVIDER=openrouter       -> OPENROUTER_API_KEY, model openai/gpt-5-mini
#   embeddings  get_cluster_doc embeds its queries with text-embedding-ada-002: OPENAI_API_KEY if
#               set, otherwise OPENROUTER_API_KEY via eval/openrouter_embeddings/
#               (EMBEDDINGS_PROVIDER=openai|openrouter forces one)
#
# Other env (defaults in brackets):
#   SIMUHOME_DIR [third_party/SimuHome]  RESULTS_DIR [results/simuhome]
#   QTS ["qt1 qt2 qt3 qt4-1 qt4-2 qt4-3"]  CASES ["feasible infeasible"]  SEEDS [all; e.g. "1 2 3"]
#   CHUNKS [3]  MAX_STEPS [20]  TEMPERATURE [0.0]  LLM_TIMEOUT [120]
#   JUDGE_MODEL  JUDGE_API_BASE  JUDGE_API_KEY_VAR  override the judge preset
#   MODEL_API_KEY_VAR  name of the env var holding a key for a non-local api_base [none]
#   PROGRESS_INTERVAL [300] seconds between progress lines
#   DRY_RUN=1  only print the runs that would be launched
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
die() { echo "ERROR: $*" >&2; exit 1; }
abspath() { case $1 in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }

if [ $# -lt 2 ]; then sed -n '2,7p' "$0"; exit 1; fi
TAG=$1
MODEL=$2
API_BASE=${3:-http://127.0.0.1:${PORT:-18100}/v1}
API_BASE=${API_BASE%/}

if [ -f "$ROOT/.env" ]; then set -a; . "$ROOT/.env"; set +a; fi

SIMU=$(abspath "${SIMUHOME_DIR:-$ROOT/third_party/SimuHome}")
RESULTS_DIR=$(abspath "${RESULTS_DIR:-$ROOT/results/simuhome}")
QTS=${QTS:-"qt1 qt2 qt3 qt4-1 qt4-2 qt4-3"}
CASES=${CASES:-"feasible infeasible"}
SEEDS=${SEEDS:-}
CHUNKS=${CHUNKS:-3}
MAX_STEPS=${MAX_STEPS:-20}
TEMPERATURE=${TEMPERATURE:-0.0}
LLM_TIMEOUT=${LLM_TIMEOUT:-120}
DRY_RUN=${DRY_RUN:-0}
OUT=$RESULTS_DIR/$TAG
STAMP=$(date +%m%d%H%M%S)

[ -x "$SIMU/.venv/bin/simuhome" ] || die "SimuHome not found at $SIMU; run eval/setup_simuhome.sh (or set SIMUHOME_DIR)"
[ -d "$SIMU/data/benchmark" ] || die "$SIMU/data/benchmark not found"
[ "$CHUNKS" -ge 1 ] 2> /dev/null || die "CHUNKS must be a positive integer"

# ---- judge ---------------------------------------------------------------------------------
case "${JUDGE_PROVIDER:-openai}" in
  openai)     judge_base=https://api.openai.com/v1;    judge_key=OPENAI_API_KEY;     judge_model=gpt-5-mini ;;
  openrouter) judge_base=https://openrouter.ai/api/v1; judge_key=OPENROUTER_API_KEY; judge_model=openai/gpt-5-mini ;;
  *) die "JUDGE_PROVIDER must be openai or openrouter" ;;
esac
JUDGE_API_BASE=${JUDGE_API_BASE:-$judge_base}
JUDGE_API_KEY_VAR=${JUDGE_API_KEY_VAR:-$judge_key}
JUDGE_MODEL=${JUDGE_MODEL:-$judge_model}

# ---- embeddings for get_cluster_doc ------------------------------------------------------------
EMBEDDINGS_PROVIDER=${EMBEDDINGS_PROVIDER:-auto}
if [ "$EMBEDDINGS_PROVIDER" = auto ]; then
  if [ -n "${OPENAI_API_KEY:-}" ]; then EMBEDDINGS_PROVIDER=openai; else EMBEDDINGS_PROVIDER=openrouter; fi
fi
case $EMBEDDINGS_PROVIDER in
  openai) ;;  # SimuHome's default OpenAIEmbeddings() reads OPENAI_API_KEY
  openrouter)
    export PYTHONPATH="$ROOT/eval/openrouter_embeddings${PYTHONPATH:+:$PYTHONPATH}"
    export SIMUHOME_EMBEDDING_API_BASE=${SIMUHOME_EMBEDDING_API_BASE:-https://openrouter.ai/api/v1}
    export SIMUHOME_EMBEDDING_API_KEY=${SIMUHOME_EMBEDDING_API_KEY:-${OPENROUTER_API_KEY:-}}
    ;;
  *) die "EMBEDDINGS_PROVIDER must be auto, openai or openrouter" ;;
esac

# ---- model endpoint ----------------------------------------------------------------------------
model_key=null
auth=()
if [ -n "${MODEL_API_KEY_VAR:-}" ]; then
  model_key="env:$MODEL_API_KEY_VAR"
  auth=(-H "Authorization: Bearer ${!MODEL_API_KEY_VAR:-}")
fi

if [ "$DRY_RUN" != 1 ]; then
  [ -n "${!JUDGE_API_KEY_VAR:-}" ] || die "the judge needs \$$JUDGE_API_KEY_VAR (JUDGE_PROVIDER=${JUDGE_PROVIDER:-openai})"
  if [ "$EMBEDDINGS_PROVIDER" = openai ]; then
    [ -n "${OPENAI_API_KEY:-}" ] || die "get_cluster_doc needs OPENAI_API_KEY (or EMBEDDINGS_PROVIDER=openrouter with OPENROUTER_API_KEY)"
  else
    [ -n "$SIMUHOME_EMBEDDING_API_KEY" ] || die "get_cluster_doc needs OPENAI_API_KEY or OPENROUTER_API_KEY"
  fi
  models_json=$(curl -sf -m 10 ${auth[@]+"${auth[@]}"} "$API_BASE/models") \
    || die "no OpenAI-compatible server at $API_BASE (start one with eval/serve_vllm.sh)"
  grep -qF "\"$MODEL\"" <<< "$models_json" || die "$API_BASE does not serve a model named '$MODEL': $models_json"
fi

echo "[eval] tag=$TAG model=$MODEL api_base=$API_BASE"
echo "[eval] judge=$JUDGE_MODEL ($JUDGE_API_BASE)  embeddings=$EMBEDDINGS_PROVIDER  results=$OUT"

# ---- plan and launch ---------------------------------------------------------------------------
benchmark_seeds() {  # all seeds of a cell, one per line
  find "$SIMU/data/benchmark" -maxdepth 1 -name "$1_$2_seed_*.json" \
    | sed -n "s/.*_seed_\([0-9]*\)\.json$/\1/p" | sort
}
finished_seeds() {  # seeds of a cell that already have a result file in any run of this tag
  find "$OUT/runs" -path "*/$1_$2__*" -name "$1_$2_seed_*.json" 2> /dev/null \
    | sed -n "s/.*_seed_\([0-9]*\)\.json$/\1/p" | sort -u
}

pids=()
ids=()
progress_pid=
cleanup() {
  [ -n "$progress_pid" ] && kill "$progress_pid" 2> /dev/null || true
  if [ ${#pids[@]} -gt 0 ]; then
    echo "[eval] stopping ${#pids[@]} runs (re-run the same command to resume)"
    for p in "${pids[@]}"; do kill -TERM -- "-$p" 2> /dev/null || kill -TERM "$p" 2> /dev/null || true; done
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

setsid_cmd=()
command -v setsid > /dev/null && setsid_cmd=(setsid)  # own process group -> clean shutdown
[ "$DRY_RUN" = 1 ] || mkdir -p "$OUT/specs" "$OUT/logs" "$OUT/runs"
cd "$SIMU"  # episode.dir is relative to the SimuHome checkout

total_todo=0
for qt in $QTS; do
  for case in $CASES; do
    available=$(benchmark_seeds "$qt" "$case")
    [ -n "$available" ] || die "no episodes for ${qt}_${case} in $SIMU/data/benchmark"
    if [ -n "$SEEDS" ]; then
      available=$(comm -12 <(echo "$available") <(printf '%s\n' $SEEDS | sort -u))
    fi
    todo=($(comm -23 <(echo "$available" | sed '/^$/d') <(finished_seeds "$qt" "$case") | sort -n))
    if [ ${#todo[@]} -eq 0 ]; then echo "${qt}_${case}: nothing to run"; continue; fi
    total_todo=$((total_todo + ${#todo[@]}))
    if compgen -G "$OUT/runs/${qt}_${case}__*" > /dev/null; then prefix=r${STAMP}p; else prefix=p; fi

    per=$(( (${#todo[@]} + CHUNKS - 1) / CHUNKS ))
    for ((k = 0; k < CHUNKS; k++)); do
      chunk=("${todo[@]:k*per:per}")
      [ ${#chunk[@]} -eq 0 ] && continue
      seeds_csv=$(IFS=,; echo "${chunk[*]}")
      id=${qt}_${case}__${prefix}$((k + 1))
      if [ "$DRY_RUN" = 1 ]; then echo "[dry-run] $id seeds=$seeds_csv"; continue; fi

      spec=$OUT/specs/$id.yaml
      cat > "$spec" << EOF
schema: simuhome-eval-spec-v1

run:
  id: "$id"
  output_root: "$OUT/runs"

episode:
  dir: data/benchmark
  qt: "$qt"
  case: "$case"
  seed: "$seeds_csv"

strategy:
  name: react
  timeout: $LLM_TIMEOUT
  temperature: $TEMPERATURE
  max_steps: $MAX_STEPS

orchestration:
  max_workers: 1
  simulator_start_timeout: 60
  simulator_start_retries: 2
  evaluation_retries: 1
  allow_partial_start: false

api:
  base: "$API_BASE"
  key: $( [ "$model_key" = null ] && echo null || echo "\"$model_key\"" )

judge:
  model: "$JUDGE_MODEL"
  api_base: "$JUDGE_API_BASE"
  api_key: "env:$JUDGE_API_KEY_VAR"

models:
  - model: "$MODEL"
    api_base: "$API_BASE"
    api_key: $( [ "$model_key" = null ] && echo null || echo "\"$model_key\"" )
EOF
      ${setsid_cmd[@]+"${setsid_cmd[@]}"} "$SIMU/.venv/bin/simuhome" eval-start --spec "$spec" > "$OUT/logs/$id.log" 2>&1 < /dev/null &
      pids+=("$!")
      ids+=("$id")
      echo "$id pid=$! seeds=$seeds_csv"
      sleep 3  # stagger simulator start-up / port allocation
    done
  done
done

if [ "$DRY_RUN" = 1 ]; then echo "[dry-run] $total_todo episodes would be run"; exit 0; fi

n_fail=0
if [ ${#pids[@]} -gt 0 ]; then
  echo "[eval] $total_todo episodes in ${#pids[@]} runs; logs in $OUT/logs"
  (
    while sleep "${PROGRESS_INTERVAL:-300}"; do
      echo "[eval $(date +%T)] result files: $(find "$OUT/runs" -name '*_seed_*.json' | wc -l)"
    done
  ) &
  progress_pid=$!
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      n_fail=$((n_fail + 1))
      echo "[eval] run ${ids[$i]} exited with an error; see $OUT/logs/${ids[$i]}.log"
    fi
  done
  pids=()
  kill "$progress_pid" 2> /dev/null || true
  progress_pid=
fi

PYTHONPATH= "$SIMU/.venv/bin/python" "$ROOT/eval/summarize_results.py" \
  --results_dir "$RESULTS_DIR" --benchmark_dir "$SIMU/data/benchmark" --output_json "$OUT/summary.json" "$TAG"
[ "$n_fail" -eq 0 ] || { echo "[eval] $n_fail runs failed"; exit 1; }
