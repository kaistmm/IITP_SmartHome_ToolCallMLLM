#!/usr/bin/env python
"""Merge a Thinker LoRA adapter (from sft/train.py) into Qwen2.5-Omni for serving.

Default: writes a complete Qwen2.5-Omni checkpoint (merged Thinker + the unchanged Talker/Token2Wav)
with the same layout as the base model, so it loads with Qwen2_5OmniForConditionalGeneration and
is served by vLLM exactly like Qwen/Qwen2.5-Omni-3B.
--thinker_only: writes only the merged Thinker (text/vision/audio understanding, no speech output).

Runs on CPU (CUDA is not needed):
    python sft/merge_lora.py --adapter_dir outputs/qwen25omni_3b_simuhome_lora \
        --output_dir outputs/qwen25omni_3b_simuhome_merged
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toolcall_format import load_qwen_tokenizer  # noqa: E402

# files of the base checkpoint that save_pretrained() of the model/tokenizer does not write
PROCESSOR_FILES = ["preprocessor_config.json", "chat_template.json", "spk_dict.pt", "generation_config.json"]


def resolve_local_dir(model: str) -> str:
    """Local directory of a checkpoint given as a path or as a HF Hub id (downloaded if needed)."""
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download
    return snapshot_download(model)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_model", default="Qwen/Qwen2.5-Omni-3B", help="HF Hub id or local path")
    p.add_argument("--adapter_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--thinker_only", action="store_true")
    p.add_argument("--max_shard_size", default="5GB")
    args = p.parse_args()

    from peft import PeftModel
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniThinkerForConditionalGeneration

    base_dir = resolve_local_dir(args.base_model)
    if args.thinker_only:
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(base_dir, dtype=torch.bfloat16)
        thinker = model
    else:
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(base_dir, dtype=torch.bfloat16)
        thinker = model.thinker

    print("applying adapter", args.adapter_dir)
    merged = PeftModel.from_pretrained(thinker, args.adapter_dir).merge_and_unload()
    if args.thinker_only:
        model = merged
    else:
        model.thinker = merged

    os.makedirs(args.output_dir, exist_ok=True)
    print("saving to", args.output_dir)
    model.save_pretrained(args.output_dir, safe_serialization=True, max_shard_size=args.max_shard_size)
    load_qwen_tokenizer(base_dir).save_pretrained(args.output_dir)
    for fn in PROCESSOR_FILES:
        src = os.path.join(base_dir, fn)
        if os.path.exists(src) and not os.path.exists(os.path.join(args.output_dir, fn)):
            shutil.copy2(src, args.output_dir)
    print("done")


if __name__ == "__main__":
    main()
