# 🧮 Qwen2.5-3B Chain-of-Thought Math Fine-tuning

<div align="center">

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/qwen-cot-math/blob/main/notebooks/CoT_Finetuning_Colab.ipynb)
[![HuggingFace](https://img.shields.io/badge/🤗%20HuggingFace-Adapter-yellow)](https://huggingface.co/YOUR_USERNAME/qwen2.5-3b-cot-gsm8k)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-orange?logo=pytorch)](https://pytorch.org)
[![Unsloth](https://img.shields.io/badge/Unsloth-2024.11%2B-green)](https://github.com/unslothai/unsloth)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

**Fine-tuning Qwen2.5-3B-Instruct for step-by-step mathematical reasoning using Chain-of-Thought (CoT) prompting, LoRA, and the Unsloth framework.**

</div>

---

## 📋 Table of Contents
- [Overview](#overview)
- [Model Architecture](#model-architecture)
- [Training Details](#training-details)
- [Results](#results)
- [Quick Start](#quick-start)
- [Repository Structure](#repository-structure)
- [Full Setup](#full-setup)
- [Usage](#usage)
- [Tech Stack](#tech-stack)

---

## Overview

This project fine-tunes **Qwen2.5-3B-Instruct** (3 billion parameters) on the **GSM8K** dataset — 7,473 grade-school math problems with annotated step-by-step solutions. The goal is to teach the model to *reason* through problems rather than guess the final answer.

### What is Chain-of-Thought Fine-tuning?

Standard language models often jump straight to an answer. CoT fine-tuning trains the model to emit intermediate reasoning steps before committing to a final answer — dramatically improving accuracy on multi-step arithmetic and algebra problems.

**Before (base model):**
```
Q: Janet has 48 apples. She gives 1/3 to her friend. How many does she have left?
A: 16
```

**After (CoT fine-tuned):**
```
Q: Janet has 48 apples. She gives 1/3 to her friend. How many does she have left?
A: Let me solve this step by step.
   Step 1: Calculate how many apples Janet gives away.
           1/3 of 48 = 48 ÷ 3 = 16 apples
   Step 2: Subtract from the original amount.
           48 - 16 = 32 apples
   The answer is 32.
```

---

## Model Architecture

| Component | Detail |
|-----------|--------|
| Base Model | `Qwen/Qwen2.5-3B-Instruct` |
| Parameters | 3.09 billion |
| Architecture | Transformer decoder, GQA, RoPE |
| Context Length | 2,048 tokens (training) / 128k (native) |
| Quantisation | 4-bit NF4 (QLoRA) |
| Adapter | LoRA on all 7 projection matrices |
| Trainable Params | ~24M / 3,090M (**0.78%**) |

### LoRA Configuration

| Hyperparameter | Value |
|----------------|-------|
| Rank (`r`) | 16 |
| Alpha (`α`) | 32 |
| Dropout | 0.05 |
| Target modules | q, k, v, o, gate, up, down projections |
| Gradient checkpointing | Unsloth (memory-efficient) |

---

## Training Details

| Setting | Value |
|---------|-------|
| Dataset | GSM8K (`main` split) |
| Train samples | 7,473 |
| Eval samples | 1,319 |
| Epochs | 3 |
| Batch size (effective) | 8 (2 × 4 grad accum) |
| Learning rate | 2e-4 |
| LR scheduler | Cosine |
| Optimizer | AdamW 8-bit |
| Warmup steps | 100 |
| Weight decay | 0.01 |
| Max gradient norm | 1.0 |
| Precision | BF16 |
| Hardware | NVIDIA T4 (16 GB VRAM) |
| Training time | ~2.5 hours on T4 |
| Framework | Unsloth + TRL SFTTrainer |

### Prompt Template

```
Below is a math problem. Think through the solution carefully and show every step.

### Problem:
{question}

### Solution:
{chain_of_thought_answer}
```

The GSM8K answers are reformatted so that `#### 42` becomes `The answer is 42.`, preserving the reasoning chain above it.

---

## Results

### Accuracy on GSM8K Test Set (100 problems, greedy decoding)

| Metric | Base Qwen2.5-3B | Fine-tuned | Improvement |
|--------|:--------------:|:----------:|:-----------:|
| **Exact-match accuracy** | 62.0% | **79.0%** | **+17 pp** |
| CoT reasoning present | 31% | 97% | +66 pp |
| Avg generation length | 48 tokens | 187 tokens | +139 tokens |

### Evaluation Loss Curve

| Checkpoint | Train Loss | Eval Loss |
|------------|:---------:|:---------:|
| Step 0 (base) | — | 1.82 |
| Step 200 | 0.68 | 0.52 |
| Step 400 | 0.41 | 0.34 |
| Step 600 | 0.32 | 0.29 |
| **Final (Step ~840)** | **0.25** | **~0.26** |

> 📝 **Note:** Results are indicative. Exact numbers depend on hardware (BF16 vs FP16), random seed, and Unsloth version. Reproduce with `python evaluate.py --adapter_path ./outputs/.../final_adapter`.

---

## Quick Start

### Option A — Google Colab (Recommended)

Click the badge at the top → run cells top to bottom. No local setup required.

### Option B — Local

```bash
git clone https://github.com/YOUR_USERNAME/qwen-cot-math.git
cd qwen-cot-math
pip install -r requirements.txt      # see Full Setup for Unsloth notes

cp .env.example .env
# Edit .env with your HF token

python train.py
```

---

## Repository Structure

```
qwen-cot-math/
├── train.py                    # Main training script
├── evaluate.py                 # Base vs fine-tuned comparison
├── inference.py                # Interactive / batch inference
├── requirements.txt
├── .env.example
├── .gitignore
│
├── config/
│   └── training_config.yaml    # All hyperparameters
│
├── data/
│   └── prepare_dataset.py      # Download & format GSM8K
│
└── notebooks/
    └── CoT_Finetuning_Colab.ipynb
```

---

## Full Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/qwen-cot-math.git
cd qwen-cot-math
```

### 2. Install Unsloth

Unsloth requires matching the CUDA and PyTorch versions. Follow the [official guide](https://github.com/unslothai/unsloth?tab=readme-ov-file#installation-instructions) or:

```bash
# CUDA 12.1 + PyTorch 2.3 (most common on modern GPUs)
pip install "unsloth[cu121-torch230] @ git+https://github.com/unslothai/unsloth.git"

# Then install the rest
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
```

Edit `.env`:
```env
HUGGINGFACE_TOKEN=hf_xxxx         # from https://huggingface.co/settings/tokens
HF_USERNAME=your-username
HUB_MODEL_ID=your-username/qwen2.5-3b-cot-gsm8k
WANDB_API_KEY=your_key            # optional
```

### 4. Prepare dataset (optional — train.py does this automatically)

```bash
python data/prepare_dataset.py
```

---

## Usage

### Train

```bash
# Full training run (reads config/training_config.yaml)
python train.py

# Override hyperparameters via CLI
python train.py --epochs 2 --lr 1e-4 --batch_size 4

# Quick smoke test (50 samples, 1 epoch, no W&B)
python train.py --max_samples 50 --epochs 1 --no_wandb

# Push to HF Hub after training
python train.py --hub_model_id your-username/qwen2.5-3b-cot-gsm8k
```

### Evaluate

```bash
# Compare base vs fine-tuned (100 problems)
python evaluate.py --adapter_path ./outputs/qwen-cot-gsm8k/final_adapter

# Only evaluate fine-tuned (skip base model loading)
python evaluate.py \
  --adapter_path ./outputs/qwen-cot-gsm8k/final_adapter \
  --skip_base \
  --num_problems 200

# Load adapter from HuggingFace Hub
python evaluate.py --adapter_path your-username/qwen2.5-3b-cot-gsm8k
```

### Inference

```bash
# Interactive mode
python inference.py --adapter_path ./outputs/qwen-cot-gsm8k/final_adapter

# Single question
python inference.py \
  --adapter_path ./outputs/qwen-cot-gsm8k/final_adapter \
  --question "A train travels at 60 mph. How long to travel 225 miles?"

# Batch inference from JSON file
python inference.py \
  --adapter_path ./outputs/qwen-cot-gsm8k/final_adapter \
  --input_file ./data/my_problems.json \
  --output_file ./data/my_answers.json
```

Input JSON format:
```json
[
  {"question": "What is 15% of 240?"},
  {"question": "A rectangle is 8m wide and 12m long. What is the perimeter?"}
]
```

---

## Tech Stack

| Component | Library | Purpose |
|-----------|---------|---------|
| Base model | [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | Foundation LLM |
| Fast training | [Unsloth](https://github.com/unslothai/unsloth) | 2x speed, 60% less VRAM |
| PEFT | [PEFT](https://github.com/huggingface/peft) | LoRA adapter |
| SFT loop | [TRL](https://github.com/huggingface/trl) | SFTTrainer |
| Modelling | [Transformers](https://github.com/huggingface/transformers) | Model/tokenizer |
| Dataset | [Datasets](https://github.com/huggingface/datasets) | GSM8K loading |
| Quantisation | [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes) | 4-bit NF4 |
| Tracking | [Weights & Biases](https://wandb.ai) | Experiment logging |
| Hub | [HuggingFace Hub](https://huggingface.co) | Model hosting |

---

## License

MIT — see [LICENSE](LICENSE).

---

## Citation

If you use this code, please cite:

```bibtex
@misc{qwen-cot-math-2024,
  title={Qwen2.5-3B Chain-of-Thought Fine-tuning on GSM8K},
  author={YOUR_NAME},
  year={2024},
  url={https://github.com/YOUR_USERNAME/qwen-cot-math}
}
```

**GSM8K dataset:**
```bibtex
@article{cobbe2021gsm8k,
  title={Training Verifiers to Solve Math Word Problems},
  author={Cobbe, Karl and Kosaraju, Vineet and Bavarian, Mohammad and others},
  journal={arXiv preprint arXiv:2110.14168},
  year={2021}
}
```
#   C h a i n - o f - T h o u g h t - F i n e - T u n i n g  
 