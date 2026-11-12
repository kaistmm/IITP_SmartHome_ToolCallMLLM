# IITP_SmartHome_ToolCallMLLM

This repository fine-tunes [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) for smart-home
tool calling and evaluates it on the [SimuHome](https://github.com/holi-lab/SimuHome) benchmark.

- **Training**: LoRA SFT of the Qwen2.5-Omni *Thinker* on 204 SimuHome tool-calling trajectories
  (`data/`), with plain `transformers` + `peft` (`sft/`).
- **Evaluation**: all 600 SimuHome benchmark episodes, run with SimuHome's official ReAct agent and
  LLM-judge prompts (`SimuHome/prompts/`), unmodified, against a vLLM server (`eval/`).

## Results

Success rate (%) on the SimuHome benchmark (commit `83d2883`, 50 episodes per cell, F = feasible,
IF = infeasible). Both models are evaluated with the same official ReAct protocol.

| Model | QT1 F | QT1 IF | QT2 F | QT2 IF | QT3 F | QT3 IF | QT4-1 F | QT4-1 IF | QT4-2 F | QT4-2 IF | QT4-3 F | QT4-3 IF | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-Omni-3B | 38.0 | 8.0 | 0.0 | 0.0 | 6.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4.3 |
| + SimuHome SFT (LoRA) | 54.0 | 26.0 | 4.0 | 14.0 | 10.0 | 12.0 | 3.0† | 0.0 | 2.0† | 0.0 | 0.0† | 0.0 | 10.4† |

† Preliminary: the SFT evaluation covers 579 of the 600 episodes. QT4-1 F, QT4-2 F and QT4-3 F have
33, 49 and 47 of 50 episodes, and their success rates are computed over the finished episodes.

The success rate counts every episode of a cell. SimuHome's own `simuhome aggregate` instead drops
episodes labelled "infra" from the denominator, and that label also covers model failures such as
reaching the step limit without calling `finish`. With that metric the averages are 7.8 (base)
and 13.5† (SFT). See [Metrics](#metrics).

Settings: vLLM 0.19.1, bf16, greedy decoding (temperature 0), at most 20 ReAct steps, 120 s LLM
timeout, 2048 new tokens per step. The judge is `gpt-5-mini` and the `get_cluster_doc` embeddings
use `text-embedding-ada-002`; for these numbers both were accessed through OpenRouter.

> The SimuHome README notes that its current benchmark snapshot differs from the one used for the
> paper's Table 1, so these numbers are not directly comparable with the paper.

## Repository layout

```
data/
  simuhome_toolcall_trainset_sampled.json  204 training trajectories (ShareGPT tool-calling format)
  dataset_info.json                        dataset registry (LLaMA-Factory format)
sft/
  toolcall_format.py       Qwen2.5 tool-calling chat format, assistant-only loss mask, tokenizer loader
  train.py                 LoRA SFT of the Qwen2.5-Omni Thinker
  merge_lora.py            merge the adapter into a full Qwen2.5-Omni checkpoint for vLLM
  generate.py              one-turn smoke test in the training format
  convert_trajectories.py  turn SimuHome ReAct episode results into training data
eval/
  setup_simuhome.sh        clone SimuHome at the pinned commit and install it with uv
  serve_vllm.sh            text-only vLLM server for a base or merged checkpoint
  run_simuhome_eval.sh     run all 600 episodes against a served model and summarise
  summarize_results.py     success-rate tables and failure breakdown
  openrouter_embeddings/   optional: route get_cluster_doc embeddings through OpenRouter
scripts/
  train_lora.sh            training with the reference hyper-parameters
  eval_model.sh            start vLLM, evaluate one model, stop vLLM
```

## Setup

The three parts use separate Python environments.

1. **Training** (Python >= 3.10, CUDA GPU):
   ```bash
   pip install -r requirements.txt
   ```
   Tested with Python 3.12, torch 2.10.0+cu128, transformers 4.57.3, peft 0.18.1 and accelerate 1.13.0.
2. **Serving**: vLLM, tested with `vllm==0.19.1`. If vLLM is not on your `PATH`, point the scripts at
   it with `VLLM=/path/to/env/bin/vllm`.
3. **SimuHome** (needs [uv](https://docs.astral.sh/uv/); uv installs Python 3.13 if necessary):
   ```bash
   bash eval/setup_simuhome.sh   # -> third_party/SimuHome with its own .venv
   ```
4. **API keys** for the evaluation. Export them, or put `KEY=value` lines in a `.env` file at the
   repository root:
   ```bash
   export OPENAI_API_KEY=...        # judge (gpt-5-mini) and get_cluster_doc embeddings
   # or, for OpenRouter only:
   export OPENROUTER_API_KEY=...    # together with JUDGE_PROVIDER=openrouter
   ```

## Quick start

```bash
# 1) Train the LoRA adapter (uses every visible GPU; effective batch size 8)
bash scripts/train_lora.sh                     # -> outputs/qwen25omni_3b_simuhome_lora

# 2) Merge it into a full Qwen2.5-Omni checkpoint (CPU)
python sft/merge_lora.py --adapter_dir outputs/qwen25omni_3b_simuhome_lora \
    --output_dir outputs/qwen25omni_3b_simuhome_merged

# 3) Evaluate the base and the fine-tuned model on SimuHome (one 24 GB GPU each run)
export OPENAI_API_KEY=...
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_model.sh Qwen/Qwen2.5-Omni-3B base
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_model.sh outputs/qwen25omni_3b_simuhome_merged sft

# 4) Compare
python eval/summarize_results.py base sft
```

## Training data

`data/simuhome_toolcall_trainset_sampled.json` contains 204 trajectories collected in the SimuHome
environment, one per user request (the size of the SFT set described in Appendix P of the SimuHome
paper). None of the 204 user requests appears in the 600 benchmark episodes (exact match, also after
lower-casing and whitespace normalisation).

Each record uses the LLaMA-Factory ShareGPT tool-calling format:

```json
{
  "system": "You are a smart-home automation assistant. Reason about current state, use tools when needed, and provide concise actionable responses.",
  "tools": "[{\"name\": \"get_current_time\", ...}, ...]",
  "conversations": [
    {"from": "human", "value": "The bathroom felt a bit stuffy, what's the bathroom air quality like, ..."},
    {"from": "function_call", "value": "{\"name\": \"get_rooms\", \"arguments\": {}}"},
    {"from": "observation", "value": "{\"status\": {\"code\": 200, ...}, \"data\": {\"rooms\": [...]}, \"error\": null}"},
    ...
    {"from": "gpt", "value": "Here's what I'm seeing right now: ..."}
  ]
}
```

- 12 tools (the SimuHome tool set): `get_current_time`, `get_rooms`, `get_room_devices`,
  `get_device_structure`, `get_room_states`, `get_environment_control_rules`, `get_cluster_doc`,
  `execute_command`, `write_attribute`, `get_attribute`, `get_all_attributes`, `schedule_workflow`.
- 1,379 tool calls in total (0 to 19 per trajectory, median 6) with the simulator's responses as
  observations, followed by one final answer.
- With the Qwen tokenizer a rendered trajectory has 1,348 to 11,615 tokens (median about 3,340), of
  which a median of about 540 are supervised.

`sft/convert_trajectories.py` produces this format (same system prompt and tool schema) from episode
results written by SimuHome's ReAct agent. To build more training data, generate new episodes with
SimuHome's episode generator (`simuhome episode --spec ...`), run a strong model on them with
`simuhome eval-start`, and convert the results. Do not convert results on the benchmark episodes:
that would train on the test set.

```bash
python sft/convert_trajectories.py --input /path/to/simuhome/run_dir --only_successful \
    --output_file data/my_trajectories.json --dataset_name my_trajectories
python sft/train.py --dataset my_trajectories
```

## Training

`sft/train.py` adds LoRA adapters to every linear layer (q/k/v/o/gate/up/down) of the Thinker's
language model. The audio and vision encoders, the Talker and Token2Wav stay frozen, so the model is
trained on text only. Each trajectory is rendered in Qwen2.5's native tool-calling format, and the
loss covers only the assistant turns (tool calls, the final answer and `<|im_end|>`):

```
<|im_start|>system
{system}

# Tools
... <tools>{one JSON schema per line}</tools> ...<|im_end|>
<|im_start|>user
{query}<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "get_rooms", "arguments": {}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
{observation}
</tool_response><|im_end|>
<|im_start|>assistant
{final answer}<|im_end|>
```

The stock Thinker forward computes logits for every position (about 5 GB at 8k tokens with the
151,936-token vocabulary). The training forward applies `lm_head` only to the supervised positions,
which keeps the longest trajectory within a 24 GB GPU in bf16 with gradient checkpointing.

| Hyper-parameter | Value |
|---|---|
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| LoRA targets | q, k, v, o, gate, up, down proj. of the Thinker LLM (29.9M trainable parameters) |
| Learning rate, schedule | 5e-5, cosine, no warm-up |
| Epochs | 3 |
| Batch size | 1 per GPU, effective 8 (gradient accumulation) |
| Max length | 12,288 tokens (no trajectory is truncated or dropped) |
| Precision | bf16 weights, no quantisation |
| Held-out split | 10% (20 trajectories) for the eval loss, `--val_ratio 0` trains on all 204 |
| Optimizer | AdamW (`adamw_torch`), max grad norm 1.0, seed 42 |

```bash
python sft/train.py --dry_run                                # render one sample + token statistics
bash scripts/train_lora.sh                                   # all visible GPUs, the settings above
CUDA_VISIBLE_DEVICES=0 bash scripts/train_lora.sh --val_ratio 0
MODEL=/path/to/Qwen2.5-Omni-3B bash scripts/train_lora.sh    # local checkpoint instead of the Hub
```

`sft/train.py --help` lists all options (`--quant_bits 8|4` for 8-bit / QLoRA training, `--lora_target`, ...).

**Reference run.** The adapter evaluated above was trained with these settings on two 24 GB GPUs
(1 x 4 accumulation x 2 GPUs): 69 optimizer steps in 10.4 minutes, peak memory 15.2 GB per GPU,
training loss 0.80, held-out loss 0.805 / 0.743 / 0.735 after epochs 1 / 2 / 3. It was trained with
the default 10% held-out split, i.e. on 184 trajectories.

**Merging.** `sft/merge_lora.py` merges the adapter into the Thinker and saves a complete
Qwen2.5-Omni checkpoint (the Talker and Token2Wav are copied unchanged), which vLLM serves like the
base model. It runs on CPU (about 16 GB of RAM) and writes about 12 GB. `--thinker_only` saves only
the merged Thinker instead.

**Smoke test.** `sft/generate.py` generates one assistant turn in the training format and prints the
parsed tool calls:

```bash
python sft/generate.py --model outputs/qwen25omni_3b_simuhome_merged \
    --episode third_party/SimuHome/data/benchmark/qt1_feasible_seed_1.json
python sft/generate.py --adapter_dir outputs/qwen25omni_3b_simuhome_lora   # base + adapter, no merge
```

## Evaluation

### Protocol

The benchmark is SimuHome at commit `83d2883`: 600 episodes in 12 cells, namely query types QT1,
QT2, QT3 and the three QT4 variants (QT4-1, QT4-2, QT4-3), each with 50 feasible and 50 infeasible
episodes. See the SimuHome paper for what each query type tests. `eval/setup_simuhome.sh` clones that commit, and nothing in SimuHome is modified:

- **Agent**: SimuHome's ReAct strategy with its prompt `prompts/agents/react.py` (a one-shot example
  and a JSON `{"thought", "action", "action_input"}` reply per step), at most 20 steps.
- **Judge**: SimuHome's evaluation code, with the official judge prompts `prompts/qt*/*/evaluation.py`
  where a judge is needed (a panel of three `gpt-5-mini` calls, majority vote) and checks of required
  tool calls and final device/room states otherwise.
- **Tools**: the agent acts on a SimuHome simulator; each run starts its own instance.

Base and SFT models are evaluated with this same ReAct prompt. The SFT data uses Qwen's native
`<tool_call>` format, so the evaluation format differs from the training format.

| Setting | Value |
|---|---|
| Decoding | temperature 0, seed 42 |
| Max ReAct steps | 20 |
| LLM request timeout | 120 s (SimuHome default: 60 s) |
| Max new tokens per step | 2048, server-side default via vLLM |
| Max model length | 32,768 tokens |
| Judge | `gpt-5-mini` (OpenAI) or `openai/gpt-5-mini` (OpenRouter) |
| `get_cluster_doc` embeddings | `text-embedding-ada-002`, the model SimuHome's FAISS index was built with |

SimuHome's LLM client does not send `max_tokens`. Without the server-side limit, a degenerate
generation runs until the context limit, exceeds the request timeout and is retried up to 10 times,
which stalls the episode. Normal ReAct steps are far below 2048 tokens.

### Running

`scripts/eval_model.sh <model> <tag> [served_name]` starts vLLM on `$CUDA_VISIBLE_DEVICES`, waits
until it is ready, runs every episode and stops the server. You can also run the steps yourself:

```bash
CUDA_VISIBLE_DEVICES=0 bash eval/serve_vllm.sh outputs/qwen25omni_3b_simuhome_merged qwen-sft 18100
bash eval/run_simuhome_eval.sh sft qwen-sft http://127.0.0.1:18100/v1        # in another shell
```

`eval/run_simuhome_eval.sh` splits each of the 12 (query type, case) cells into `CHUNKS` seed groups
(default 3) and runs every group as a separate `simuhome eval-start` process with its own simulator,
so 36 episodes run concurrently against one server. Reduce `CHUNKS` if your machine has fewer CPU
cores or a smaller GPU. Useful variables (see the header of the script for all of them):

| Variable | Default | |
|---|---|---|
| `JUDGE_PROVIDER` | `openai` | `openrouter` uses `OPENROUTER_API_KEY` and `openai/gpt-5-mini` |
| `EMBEDDINGS_PROVIDER` | `auto` | OpenAI if `OPENAI_API_KEY` is set, otherwise OpenRouter |
| `QTS`, `CASES`, `SEEDS` | all | e.g. `QTS=qt1 CASES=feasible SEEDS="1 2 3"` for a quick check |
| `CHUNKS` | 3 | parallel runs per cell |
| `RESULTS_DIR` | `results/simuhome` | results go to `$RESULTS_DIR/<tag>/` |
| `DRY_RUN` | 0 | `1` prints the planned runs |

**OpenRouter only.** SimuHome creates the embedding client with OpenAI defaults. With
`EMBEDDINGS_PROVIDER=openrouter` (chosen automatically when `OPENAI_API_KEY` is unset) the script
puts `eval/openrouter_embeddings/` on `PYTHONPATH`. Its `sitecustomize.py` points SimuHome's
`OpenAIEmbeddings` at OpenRouter's `openai/text-embedding-ada-002` in every SimuHome process,
without changing SimuHome's code:

```bash
export OPENROUTER_API_KEY=...
JUDGE_PROVIDER=openrouter CUDA_VISIBLE_DEVICES=0 bash scripts/eval_model.sh Qwen/Qwen2.5-Omni-3B base
```

**Resuming.** Every finished episode is saved as
`$RESULTS_DIR/<tag>/runs/<qt>_<case>__<run>/<served_name>/<qt>_<case>_seed_<n>.json`. Running the
same command again launches only the seeds without a result file, so an interrupted evaluation
(Ctrl-C, crash, preemption) continues where it stopped. Episodes that failed for infrastructure
reasons (network errors, LLM retries exhausted, simulator unavailable) do have a result file. The
summary lists them as `infra failure, re-run: <file>`; delete those files and run the command again.

### Metrics

`eval/summarize_results.py` (run automatically at the end of an evaluation) prints two tables:

- **SR**: successes / all episodes of the cell. Any non-successful episode counts as a failure,
  including running out of steps without `finish` and context overflow. The results table above
  uses this metric.
- **acc**: the accuracy of SimuHome's `simuhome aggregate`, which excludes episodes labelled "infra"
  from the denominator. That label also covers model failures (step limit without `finish`, context
  overflow, workflow polling budget exceeded), so acc >= SR.

It also prints the outcome counts per cell (`success`, `max_steps`, `fail:Required Actions Failure`,
`fail:Context Faithfulness Failure`, `fail:state_mismatch`, ...), marks cells with missing episodes,
and writes a JSON summary: `$RESULTS_DIR/<tag>/summary.json` at the end of an evaluation run, or
`$RESULTS_DIR/summary.json` when you run it yourself on several tags.

## Troubleshooting

- **`tokenizer.json` is a git-LFS pointer** in some copies of the Qwen2.5-Omni checkpoint (cloned
  without `git lfs pull`). `load_qwen_tokenizer` detects this and rebuilds the fast tokenizer from
  `vocab.json` and `merges.txt`; the adapter and merged checkpoints get a proper `tokenizer.json`.
  The reference adapter was trained this way. On all 204 training trajectories the rebuilt tokenizer
  gives exactly the same token ids and labels as the official `tokenizer.json`.
- **"The tokenizer you are loading ... with an incorrect regex pattern ... `fix_mistral_regex=True`"**
  when loading a checkpoint saved by transformers 4.57.3 (e.g. the merged model): transformers 4.57.3
  prints this for any local checkpoint whose `config.json` was written by that version. The warning
  does not change the tokenizer and can be ignored for Qwen models; do not set `fix_mistral_regex`.
- **Multi-GPU training crashes inside NCCL** (we saw segfaults with an old 525 driver and
  torch 2.10 / NCCL 2.27): `DDP_BACKEND=gloo bash scripts/train_lora.sh`. Only the LoRA gradients
  (30M parameters) are synchronised, so gloo is not a bottleneck.
- **vLLM runs out of memory at start-up**: the default `GPU_MEMORY_UTILIZATION=0.80` works on a 24 GB
  GPU; 0.90 failed during CUDA-graph capture.
- `Unrecognized keys in rope_scaling for 'rope_type'='default': {'mrope_section'}` is a harmless
  warning when loading Qwen2.5-Omni with transformers.

## License and citation

SimuHome (simulator, benchmark episodes and prompts) is licensed by its authors under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). It is not redistributed or
modified here: `eval/setup_simuhome.sh` clones the original repository. The training trajectories in
`data/` were generated with the SimuHome simulator.

If you use this code or data, please cite SimuHome:

```bibtex
@inproceedings{
  seo2026simuhome,
  title={SimuHome: A Temporal- and Environment-Aware Benchmark for Smart Home {LLM} Agents},
  author={Gyuhyeon Seo and Jungwoo Yang and Junseong Pyo and Nalim Kim and Jonggeun Lee and Yohan Jo},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=LCS1WsGvha}
}
```
