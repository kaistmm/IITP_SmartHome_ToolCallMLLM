#!/usr/bin/env bash
# Serve a (base or merged) Qwen2.5-Omni checkpoint with vLLM's OpenAI-compatible API, text only.
#
#   bash eval/serve_vllm.sh <model_path_or_hf_id> <served_model_name> [port]
#   e.g. CUDA_VISIBLE_DEVICES=0 bash eval/serve_vllm.sh Qwen/Qwen2.5-Omni-3B Qwen2.5-Omni-3B 18100
#
# Extra arguments after the port are passed to `vllm serve`.
# Env: VLLM [vllm]  GPU_MEMORY_UTILIZATION [0.80]  MAX_MODEL_LEN [32768]  MAX_NEW_TOKENS [2048]
#
# MAX_NEW_TOKENS: SimuHome's OpenAI client sends no max_tokens. Without a server-side default a
# degenerate generation runs until the context limit, the request hits the agent's LLM timeout
# and is retried (up to 10 times), stalling the episode. Normal ReAct steps are far below 2048
# tokens, so the cap only cuts runaway generations.
# GPU_MEMORY_UTILIZATION: with vLLM 0.19.1 on a 24 GB RTX A5000, 0.90 ran out of memory during
# CUDA-graph capture at start-up; 0.80 works for the 3B model.
set -euo pipefail

if [ $# -lt 2 ]; then
  sed -n '2,5p' "$0"
  exit 1
fi
MODEL=$1
NAME=$2
PORT=${3:-18100}
shift $(($# < 3 ? $# : 3))

exec "${VLLM:-vllm}" serve "$MODEL" \
  --served-model-name "$NAME" \
  --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN:-32768}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.80}" \
  --limit-mm-per-prompt '{"image": 0, "video": 0, "audio": 0}' \
  --enable-prefix-caching \
  --seed 42 \
  --override-generation-config "{\"max_new_tokens\": ${MAX_NEW_TOKENS:-2048}}" \
  "$@"
