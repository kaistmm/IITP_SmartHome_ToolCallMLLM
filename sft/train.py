#!/usr/bin/env python
"""LoRA SFT of the Qwen2.5-Omni-3B *Thinker* on SimuHome tool-calling trajectories.

Text-only training: LoRA adapters are added to the Thinker's language model (q/k/v/o/gate/up/down
of every decoder layer). The audio/vision encoders, the Talker and Token2Wav stay frozen.

Memory: the stock Thinker forward materialises logits for every position (seq_len x 151,936 vocab),
about 5 GB at 8k tokens. ThinkerForTextSFT below applies lm_head only to the supervised (assistant)
positions, so the longest trajectory (11.6k tokens) trains on a 24 GB GPU in bf16 with gradient
checkpointing.

Examples
--------
Render one sample and print token statistics (loads only the tokenizer):
    python sft/train.py --dry_run

Single GPU, effective batch 1 x 8 = 8:
    CUDA_VISIBLE_DEVICES=0 python sft/train.py

Two GPUs, effective batch 1 x 4 x 2 = 8 (setting of the reference run):
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 sft/train.py --gradient_accumulation_steps 4
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import statistics
import sys
from dataclasses import dataclass
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toolcall_format import (  # noqa: E402
    encode_segments,
    load_qwen_tokenizer,
    render_text,
    sharegpt_to_segments,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
logger = logging.getLogger("simuhome_sft")


# --------------------------------------------------------------------------------------
# args
# --------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # paths
    p.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-Omni-3B",
                   help="HF Hub id or local path of a Qwen2.5-Omni checkpoint")
    p.add_argument("--dataset_dir", default=os.path.join(REPO_ROOT, "data"))
    p.add_argument("--dataset", default="simuhome_toolcall_trainset_sampled",
                   help="key in <dataset_dir>/dataset_info.json, or a path to a ShareGPT json file")
    p.add_argument("--output_dir", default=os.path.join(REPO_ROOT, "outputs", "qwen25omni_3b_simuhome_lora"))
    # data
    p.add_argument("--cutoff_len", type=int, default=12288,
                   help="max tokens per trajectory (the longest of the 204 trajectories has 11,615)")
    p.add_argument("--overflow", choices=["drop", "truncate"], default="drop",
                   help="what to do with trajectories longer than cutoff_len")
    p.add_argument("--max_samples", type=int, default=100000)
    p.add_argument("--val_ratio", type=float, default=0.1,
                   help="held-out fraction for the eval loss (evaluated every epoch); 0 trains on everything")
    p.add_argument("--seed", type=int, default=42)
    # LoRA
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_target", default="all",
                   help="'all' = every linear layer of the Thinker LLM (q/k/v/o/gate/up/down), "
                        "'attn' = q/k/v/o only, or a PEFT regex for target_modules")
    # optimisation
    p.add_argument("--learning_rate", type=float, default=5e-5)
    p.add_argument("--num_train_epochs", type=float, default=3.0)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--lr_scheduler_type", default="cosine")
    p.add_argument("--warmup_steps", type=int, default=0)
    p.add_argument("--warmup_ratio", type=float, default=0.0)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--optim", default="adamw_torch")
    p.add_argument("--logging_steps", type=int, default=5)
    p.add_argument("--save_steps", type=int, default=100)
    p.add_argument("--save_total_limit", type=int, default=3)
    p.add_argument("--report_to", default="none")
    # model loading
    p.add_argument("--quant_bits", type=int, choices=[0, 4, 8], default=0,
                   help="0 = bf16 base model (default); 8 = bitsandbytes int8; 4 = nf4 (QLoRA)")
    p.add_argument("--attn_implementation", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    p.add_argument("--no_gradient_checkpointing", action="store_true")
    p.add_argument("--ddp_backend", default=None, choices=[None, "nccl", "gloo"],
                   help="torch.distributed backend for multi-GPU runs (default: nccl). Use gloo if NCCL "
                        "does not work on your machine; only the small LoRA gradients are synchronised.")
    p.add_argument("--dry_run", action="store_true", help="format the data, print one sample + stats, exit")
    p.add_argument("--print_sample", type=int, default=0, help="index of the sample rendered by --dry_run")
    return p.parse_args()


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def resolve_dataset_file(dataset_dir: str, dataset: str) -> str:
    if os.path.isfile(dataset):
        return dataset
    info_path = os.path.join(dataset_dir, "dataset_info.json")
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    if dataset not in info:
        raise KeyError(f"{dataset!r} not found in {info_path}; keys={list(info)}")
    entry = info[dataset]
    if entry.get("formatting") != "sharegpt":
        raise ValueError("only sharegpt formatting is supported")
    cols = entry.get("columns", {})
    for k, default in (("messages", "conversations"), ("system", "system"), ("tools", "tools")):
        if cols.get(k, default) != default:
            raise ValueError(f"column mapping {k}->{cols[k]} not supported; expected {default}")
    return os.path.join(dataset_dir, entry["file_name"])


def load_records(path: str, max_samples: int, seed: int) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    if len(records) > max_samples:
        rng = random.Random(seed)
        records = rng.sample(records, max_samples)
    return records


def tokenize_records(records, tokenizer, cutoff_len: int, overflow: str):
    features, n_over, n_drop, n_nolabel = [], 0, 0, 0
    for idx, rec in enumerate(records):
        segs = sharegpt_to_segments(rec)
        ids, labels, over = encode_segments(segs, tokenizer, cutoff_len)
        if over:
            n_over += 1
            if overflow == "drop":
                n_drop += 1
                continue
        if all(lab == -100 for lab in labels):
            n_nolabel += 1
            continue
        features.append({"input_ids": ids, "labels": labels, "idx": idx})
    return features, {"n_input": len(records), "n_over_cutoff": n_over, "n_dropped": n_drop,
                      "n_no_label": n_nolabel, "n_kept": len(features)}


class ListDataset:
    def __init__(self, feats):
        self.feats = feats

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, i):
        return {"input_ids": self.feats[i]["input_ids"], "labels": self.feats[i]["labels"]}


@dataclass
class PadCollator:
    pad_token_id: int

    def __call__(self, batch):
        import torch
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), self.pad_token_id, dtype=torch.long)
        labels = torch.full((len(batch), L), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), L), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            labels[i, :n] = torch.tensor(b["labels"])
            attn[i, :n] = 1
        return {"input_ids": ids, "attention_mask": attn, "labels": labels}


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------
def build_model_class():
    """Thinker subclass whose training forward computes logits only on supervised tokens."""
    import torch
    import torch.nn.functional as F
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration

    class ThinkerForTextSFT(Qwen2_5OmniThinkerForConditionalGeneration):
        def forward(self, input_ids=None, attention_mask=None, labels=None, position_ids=None,
                    num_items_in_batch: Optional[int] = None, **kwargs):
            if labels is None:  # inference / generation path -> stock implementation
                return super().forward(input_ids=input_ids, attention_mask=attention_mask,
                                       position_ids=position_ids, **kwargs)
            bsz, seqlen = input_ids.shape
            if position_ids is None:  # text-only: plain positions broadcast to the 3 M-RoPE axes
                pos = torch.arange(seqlen, device=input_ids.device)
                position_ids = pos.view(1, 1, -1).expand(3, bsz, -1)
            out = self.model(input_ids=input_ids, attention_mask=attention_mask,
                             position_ids=position_ids, use_cache=False, return_dict=True)
            hidden = out.last_hidden_state[:, :-1]
            shift_labels = labels[:, 1:]
            mask = shift_labels != -100
            logits = self.lm_head(hidden[mask]).float()  # (n_supervised, vocab)
            loss_sum = F.cross_entropy(logits, shift_labels[mask], reduction="sum")
            denom = num_items_in_batch if num_items_in_batch is not None else mask.sum().clamp(min=1)
            loss = loss_sum / denom
            return {"loss": loss}

    return ThinkerForTextSFT


def lora_target_regex(spec: str) -> str:
    if spec == "all":
        return r"^model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
    if spec == "attn":
        return r"^model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
    return spec


def load_model(args, local_rank: int):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig

    ModelCls = build_model_class()
    kwargs: dict[str, Any] = dict(dtype=torch.bfloat16, attn_implementation=args.attn_implementation,
                                  device_map={"": local_rank}, low_cpu_mem_usage=True)
    skip = ["audio_tower", "visual", "lm_head"]  # keep non-LLM parts un-quantised
    if args.quant_bits == 8:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
    elif args.quant_bits == 4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=skip)
    model = ModelCls.from_pretrained(args.model_name_or_path, **kwargs)
    model.config.use_cache = False

    gc_kwargs = {"use_reentrant": False}
    if args.quant_bits:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=not args.no_gradient_checkpointing,
            gradient_checkpointing_kwargs=gc_kwargs)
    elif not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)

    for p in model.parameters():  # everything frozen; LoRA params are added (trainable) below
        p.requires_grad_(False)

    lcfg = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules=lora_target_regex(args.lora_target), bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    return model


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_main = local_rank == 0 and int(os.environ.get("RANK", 0)) == 0
    logging.basicConfig(level=logging.INFO if is_main else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")

    tokenizer = load_qwen_tokenizer(args.model_name_or_path)
    data_file = resolve_dataset_file(args.dataset_dir, args.dataset)
    records = load_records(data_file, args.max_samples, args.seed)
    feats, stats = tokenize_records(records, tokenizer, args.cutoff_len, args.overflow)
    if not feats:
        raise SystemExit(f"no usable training samples in {data_file}: {stats}")
    lens = [len(f["input_ids"]) for f in feats]
    sup = [sum(lab != -100 for lab in f["labels"]) for f in feats]
    stats.update(len_min=min(lens), len_median=statistics.median(lens), len_max=max(lens),
                 supervised_median=statistics.median(sup), supervised_max=max(sup))
    logger.info("data: %s", json.dumps(stats))

    if args.dry_run:
        rec = records[args.print_sample]
        print("=" * 100)
        print(render_text(sharegpt_to_segments(rec)))
        print("=" * 100)
        ids, labels, _ = encode_segments(sharegpt_to_segments(rec), tokenizer, None)
        sup_txt = tokenizer.decode([t for t, lab in zip(ids, labels) if lab != -100])
        print("[supervised tokens decoded]\n" + sup_txt)
        print("=" * 100)
        print(json.dumps(stats, indent=2))
        return

    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    random.Random(args.seed).shuffle(feats)
    n_val = int(len(feats) * args.val_ratio)
    val_feats, train_feats = feats[:n_val], feats[n_val:]
    train_ds, val_ds = ListDataset(train_feats), (ListDataset(val_feats) if n_val else None)
    logger.info("split: train=%d val=%d", len(train_feats), n_val)

    model = load_model(args, local_rank)
    if is_main:
        model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.output_dir,
        do_train=True,
        do_eval=val_ds is not None,
        eval_strategy="epoch" if val_ds is not None else "no",
        prediction_loss_only=True,  # the SFT forward returns only the loss
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        optim=args.optim,
        bf16=True,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to=args.report_to,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        gradient_checkpointing=False,  # already enabled on the model with use_reentrant=False
        ddp_find_unused_parameters=False,
        ddp_backend=args.ddp_backend,
        ddp_timeout=180000000,
        include_num_input_tokens_seen=True,
        seed=args.seed,
        save_safetensors=True,
    )

    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=PadCollator(tokenizer.pad_token_id), processing_class=tokenizer)
    train_result = trainer.train()
    trainer.save_model()  # adapter weights + adapter_config.json
    if val_ds is not None:
        eval_metrics = trainer.evaluate()
        if is_main:
            trainer.log_metrics("eval", eval_metrics)
            trainer.save_metrics("eval", eval_metrics)
    if torch.cuda.is_available():
        # key must contain "_mem_" and be an int (bytes): Trainer.log_metrics prints it as MB
        train_result.metrics["peak_gpu_mem_bytes"] = int(torch.cuda.max_memory_allocated())
    if is_main:
        tokenizer.save_pretrained(args.output_dir)
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        with open(os.path.join(args.output_dir, "sft_args.json"), "w") as f:
            json.dump({**vars(args), "data_stats": stats}, f, indent=2)
        logger.info("done. adapter saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
