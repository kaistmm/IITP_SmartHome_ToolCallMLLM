#!/usr/bin/env bash
# Evaluate one model on SimuHome end to end: start a vLLM server for it, run all 600 episodes
# (eval/run_simuhome_eval.sh), print the summary and stop the server again.
#
#   bash scripts/eval_model.sh <model_path_or_hf_id> <tag> [served_model_name]
#   e.g. CUDA_VISIBLE_DEVICES=0 bash scripts/eval_model.sh Qwen/Qwen2.5-Omni-3B base
#        CUDA_VISIBLE_DEVICES=0 bash scripts/eval_model.sh outputs/qwen25omni_3b_simuhome_merged sft
#
# If a server for <served_model_name> is already listening on $PORT it is reused and left running.
# Re-running the same command resumes an interrupted evaluation (only missing episodes are run).
# Env: PORT [18100]  VLLM_START_TIMEOUT [1800 s, includes the first model download]  plus the
#      variables of eval/serve_vllm.sh and eval/run_simuhome_eval.sh (API keys, JUDGE_PROVIDER, ...)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
if [ $# -lt 2 ]; then sed -n '2,7p' "$0"; exit 1; fi
MODEL=$1
TAG=$2
NAME=${3:-$(basename "${MODEL%/}")}
PORT=${PORT:-18100}
BASE=http://127.0.0.1:$PORT/v1
RESULTS_DIR=${RESULTS_DIR:-$ROOT/results/simuhome}
export RESULTS_DIR

vllm_pid=
stop_server() {
  [ -n "$vllm_pid" ] || return 0
  echo "[eval_model] stopping vLLM (pid $vllm_pid)"
  kill -TERM -- "-$vllm_pid" 2> /dev/null || kill -TERM "$vllm_pid" 2> /dev/null || true
  for _ in $(seq 1 30); do kill -0 "$vllm_pid" 2> /dev/null || break; sleep 2; done
  kill -KILL -- "-$vllm_pid" 2> /dev/null || true
  vllm_pid=
}
trap stop_server EXIT
trap 'exit 130' INT TERM

if models=$(curl -sf -m 5 "$BASE/models"); then
  grep -qF "\"$NAME\"" <<< "$models" || { echo "port $PORT is serving another model: $models"; exit 1; }
  echo "[eval_model] reusing the server on port $PORT"
else
  mkdir -p "$RESULTS_DIR/$TAG"
  log=$RESULTS_DIR/$TAG/vllm.log
  echo "[eval_model] starting vLLM for $MODEL as '$NAME' on port $PORT (log: $log)"
  setsid_cmd=()
  command -v setsid > /dev/null && setsid_cmd=(setsid)  # own process group -> clean shutdown
  ${setsid_cmd[@]+"${setsid_cmd[@]}"} bash "$ROOT/eval/serve_vllm.sh" "$MODEL" "$NAME" "$PORT" > "$log" 2>&1 < /dev/null &
  vllm_pid=$!
  deadline=$((SECONDS + ${VLLM_START_TIMEOUT:-1800}))
  until curl -sf -m 5 "$BASE/models" > /dev/null; do
    kill -0 "$vllm_pid" 2> /dev/null || { echo "vLLM exited during start-up; last lines of $log:"; tail -n 30 "$log"; vllm_pid=; exit 1; }
    [ "$SECONDS" -lt "$deadline" ] || { echo "vLLM did not come up within ${VLLM_START_TIMEOUT:-1800} s; see $log"; exit 1; }
    sleep 5
  done
  echo "[eval_model] vLLM is up"
fi

bash "$ROOT/eval/run_simuhome_eval.sh" "$TAG" "$NAME" "$BASE"
