# IITP_SmartHome_ToolCallMLLM

This repository fine-tunes **Qwen2.5-Omni-3B** for **smart-home tool calling** (LoRA SFT) and evaluates it on the **SimuHome** benchmark.

---

## 🚀 Environment Setup

- Recommended version: **Python 3.12**
- Install dependencies using:
```
pip install -r requirements.txt
```
- Install **vLLM 0.19.1** for serving (a separate environment is recommended; if `vllm` is not on your `PATH`, set `VLLM=/path/to/bin/vllm`).
- Install the SimuHome benchmark (requires [uv](https://docs.astral.sh/uv/)). The official repository is cloned at a fixed commit into `third_party/SimuHome` and used without modification:
```
bash eval/setup_simuhome.sh
```

---

## 🔧 Training (LoRA SFT)

### 1. Base Model
Download `Qwen2.5-Omni-3B` https://huggingface.co/Qwen/Qwen2.5-Omni-3B

It is downloaded automatically. To use a local copy, set `MODEL=/path/to/Qwen2.5-Omni-3B`.

### 2. Training Data
`data/simuhome_toolcall_trainset_sampled.json`: 204 SimuHome tool-calling trajectories (12 tools, ShareGPT format).

### 3. Run Training
```
bash scripts/train_lora.sh
```
LoRA (r=16, alpha=32) on the Thinker LLM, lr 5e-5, 3 epochs, effective batch size 8. The adapter is saved to `outputs/qwen25omni_3b_simuhome_lora` (about 10 minutes on two 24 GB GPUs). If multi-GPU training fails in NCCL, add `DDP_BACKEND=gloo`.

To skip training, download our adapter `qwen25omni_3b_toolcall_lora.tar.gz` https://drive.google.com/file/d/1CCkIGBz4njJh8RJDxITXwpMmq8QON10x/view and use the extracted folder as `--adapter_dir` below.

### 4. Merge LoRA
Merge the adapter into a full Qwen2.5-Omni checkpoint for vLLM (runs on CPU, about 16 GB RAM):
```
python sft/merge_lora.py --adapter_dir outputs/qwen25omni_3b_simuhome_lora --output_dir outputs/qwen25omni_3b_simuhome_merged
```

---

## 🎯 Evaluation on the SimuHome Benchmark

All 600 episodes are run with SimuHome's official ReAct agent and LLM-judge prompts.

### 1. Set API Keys
```
export OPENAI_API_KEY=...    # judge (gpt-5-mini) + embeddings for the get_cluster_doc tool
```
With OpenRouter only: `export OPENROUTER_API_KEY=...` and add `JUDGE_PROVIDER=openrouter` to the commands below.

### 2. Run Evaluation
```
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_model.sh Qwen/Qwen2.5-Omni-3B base
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_model.sh outputs/qwen25omni_3b_simuhome_merged sft
```
Each command starts a vLLM server, runs all episodes in parallel and stops the server. Running the same command again resumes an interrupted evaluation.

### 3. Summarize Results
```
python eval/summarize_results.py base sft
```

---

## 📊 Results

Success rate (%) on SimuHome (50 episodes per cell; F = feasible, IF = infeasible).

| Model | QT1 F | QT1 IF | QT2 F | QT2 IF | QT3 F | QT3 IF | QT4-1 F | QT4-1 IF | QT4-2 F | QT4-2 IF | QT4-3 F | QT4-3 IF | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-Omni-3B | 38.0 | 8.0 | 0.0 | 0.0 | 6.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4.3 |
| + SimuHome SFT (LoRA) | 54.0 | 26.0 | 4.0 | 14.0 | 10.0 | 12.0 | 3.0 | 0.0 | 2.0 | 0.0 | 0.0 | 0.0 | 10.4 |


---

## 💬 Simple Inference

Generate one assistant turn in the training format (expects a `<tool_call>` block):
```
python sft/generate.py --model outputs/qwen25omni_3b_simuhome_merged --query "Turn on the light in the living room."
```

---
### Acknowledgments
This work was supported by Institute of Information & communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (RS-2025-02215122, Development and Demonstration of Lightweight AI Model for Smart Homes).

---
### 📚 Reference

SimuHome Benchmark (CC BY-NC-ND 4.0):
https://github.com/holi-lab/SimuHome

Qwen2.5-Omni:
https://huggingface.co/Qwen/Qwen2.5-Omni-3B
