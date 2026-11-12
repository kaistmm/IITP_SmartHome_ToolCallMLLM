#!/usr/bin/env python
"""Smoke test: one assistant turn in the *training* format (expected output: a <tool_call> block).

Renders the same system prompt + tool schema as the SFT data, followed by a user query, and prints
the first generated assistant turn and the parsed tool calls. This does NOT run the simulator; use
eval/ for the benchmark.

    python sft/generate.py --model Qwen/Qwen2.5-Omni-3B --adapter_dir outputs/qwen25omni_3b_simuhome_lora
    python sft/generate.py --model outputs/qwen25omni_3b_simuhome_merged \
        --episode third_party/SimuHome/data/benchmark/qt1_feasible_seed_1.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toolcall_format import build_generation_prompt, load_qwen_tokenizer, parse_tool_calls  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B",
                   help="base checkpoint (HF id or path) or a merged checkpoint from sft/merge_lora.py")
    p.add_argument("--adapter_dir", default=None, help="LoRA adapter from sft/train.py (optional)")
    p.add_argument("--query", default=None, help="user query (default: first query of the training set)")
    p.add_argument("--episode", default=None, help="SimuHome benchmark episode JSON; its 'query' is used")
    p.add_argument("--train_file", default=os.path.join(REPO_ROOT, "data", "simuhome_toolcall_trainset_sampled.json"),
                   help="source of the system prompt and tool schema")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    from transformers import Qwen2_5OmniThinkerForConditionalGeneration

    with open(args.train_file, encoding="utf-8") as f:
        train = json.load(f)
    system, tools = train[0]["system"], train[0]["tools"]

    if args.episode:
        with open(args.episode, encoding="utf-8") as f:
            query = json.load(f)["query"]
    elif args.query:
        query = args.query
    else:
        query = train[0]["conversations"][0]["value"]

    tokenizer = load_qwen_tokenizer(args.model)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": args.device}, attn_implementation="sdpa")
    if args.adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    prompt = build_generation_prompt(query, system, tools)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                             eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
                             pad_token_id=tokenizer.pad_token_id)
    gen = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    print("=" * 80, "\nQUERY:", query, "\n" + "=" * 80)
    print(gen)
    print("=" * 80, "\nparsed tool calls:", json.dumps(parse_tool_calls(gen), ensure_ascii=False))


if __name__ == "__main__":
    main()
