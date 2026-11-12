#!/usr/bin/env bash
# LoRA SFT of Qwen2.5-Omni-3B on data/simuhome_toolcall_trainset_sampled.json with the reference
# hyper-parameters. Uses every visible GPU; effective batch size 8 = 1 per GPU x (8 / #GPUs)
# gradient-accumulation steps x #GPUs.
#
#   bash scripts/train_lora.sh
#   CUDA_VISIBLE_DEVICES=0 bash scripts/train_lora.sh --val_ratio 0     # 1 GPU, train on all 204
#   MODEL=/path/to/Qwen2.5-Omni-3B OUT=outputs/my_lora bash scripts/train_lora.sh
#
# Extra arguments are passed to sft/train.py.
# Env: MODEL [Qwen/Qwen2.5-Omni-3B]  OUT [outputs/qwen25omni_3b_simuhome_lora]  PYTHON [python]
#      DDP_BACKEND [nccl; set gloo if NCCL fails on your machine]  MASTER_PORT [29531]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYTHON=${PYTHON:-python}
MODEL=${MODEL:-Qwen/Qwen2.5-Omni-3B}
OUT=${OUT:-$ROOT/outputs/qwen25omni_3b_simuhome_lora}
NGPU=$("$PYTHON" -c "import torch; print(torch.cuda.device_count())")
[ "$NGPU" -ge 1 ] || { echo "no CUDA device visible"; exit 1; }
ACCUM=$((8 / NGPU))
[ "$ACCUM" -ge 1 ] || ACCUM=1
[ $((ACCUM * NGPU)) -eq 8 ] || echo "WARNING: effective batch size is $((ACCUM * NGPU)), not 8, with $NGPU GPUs"

mkdir -p "$OUT"
args=(
  --model_name_or_path "$MODEL"
  --output_dir "$OUT"
  --cutoff_len 12288 --overflow drop --val_ratio 0.1 --seed 42
  --per_device_train_batch_size 1 --gradient_accumulation_steps "$ACCUM"
  --learning_rate 5e-5 --num_train_epochs 3 --lr_scheduler_type cosine --warmup_steps 0
  --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 --lora_target all
  --logging_steps 5 --save_steps 100
)
if [ -n "${DDP_BACKEND:-}" ]; then args+=(--ddp_backend "$DDP_BACKEND"); fi

if [ "$NGPU" -eq 1 ]; then
  "$PYTHON" "$ROOT/sft/train.py" "${args[@]}" "$@" 2>&1 | tee -a "$OUT/train.log"
else
  "$PYTHON" -m torch.distributed.run --nproc_per_node "$NGPU" --master_port "${MASTER_PORT:-29531}" \
    "$ROOT/sft/train.py" "${args[@]}" "$@" 2>&1 | tee -a "$OUT/train.log"
fi
