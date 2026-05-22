"""
train.py
========
Full Unsloth + LoRA fine-tuning pipeline for Qwen2.5-3B on GSM8K.

Reads every hyper-parameter from config/training_config.yaml.
All CLI flags override the YAML values.

Usage
-----
    # Basic run (reads config/training_config.yaml)
    python train.py

    # Override config values
    python train.py --epochs 1 --lr 1e-4 --batch_size 4

    # Disable W&B logging
    python train.py --no_wandb

    # Quick smoke-test (50 samples, 1 epoch)
    python train.py --max_samples 50 --epochs 1 --no_wandb
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Optional

import yaml

# ── env / logging setup ───────────────────────────────────────────────────────
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", message=".*is_flash_attn.*")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


# ── helpers ───────────────────────────────────────────────────────────────────

def load_config(path: str = "config/training_config.yaml") -> dict:
    cfg_path = ROOT / path
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def merge_cli(cfg: dict, args: argparse.Namespace) -> dict:
    """Overwrite YAML values with any explicitly-set CLI flags."""
    overrides = {
        "training.num_train_epochs":              args.epochs,
        "training.learning_rate":                 args.lr,
        "training.per_device_train_batch_size":   args.batch_size,
        "training.gradient_accumulation_steps":   args.grad_accum,
        "training.output_dir":                    args.output_dir,
        "dataset.max_samples":                    args.max_samples,
        "hub.hub_model_id":                       args.hub_model_id,
    }
    for dotkey, val in overrides.items():
        if val is None:
            continue
        keys = dotkey.split(".")
        d = cfg
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = val

    if args.no_wandb:
        cfg["training"]["report_to"] = "none"
    return cfg


def _set_seed(seed: int) -> None:
    import random, numpy as np, torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── prompt formatting (mirrors data/prepare_dataset.py) ───────────────────────

ALPACA_TEMPLATE = """\
Below is a math problem. Think through the solution carefully and show every step.

### Problem:
{question}

### Solution:
{answer}"""


def _clean_gsm8k_answer(raw: str) -> str:
    if "####" in raw:
        steps, final = raw.split("####", 1)
        return f"{steps.strip()}\nThe answer is {final.strip()}."
    return raw.strip()


def format_sample(example: dict, eos_token: str) -> dict:
    q = example["question"].strip()
    a = _clean_gsm8k_answer(example["answer"])
    text = ALPACA_TEMPLATE.format(question=q, answer=a) + eos_token
    return {"text": text}


# ── main training function ────────────────────────────────────────────────────

def train(cfg: dict) -> None:
    # ── imports here so Unsloth monkey-patches happen after env is configured ─
    import torch
    from datasets import load_dataset
    from transformers import TrainingArguments
    from trl import SFTTrainer
    from unsloth import FastLanguageModel

    _set_seed(cfg["training"]["seed"])

    # ── W&B init (optional) ───────────────────────────────────────────────────
    if cfg["training"]["report_to"] not in ("none", None):
        try:
            import wandb
            wandb.init(
                project=cfg["wandb"]["project"] or "qwen-cot-math",
                entity=cfg["wandb"]["entity"] or None,
                name=cfg["training"]["run_name"],
                config={
                    "model":    cfg["model"]["base_model"],
                    "dataset":  cfg["dataset"]["name"],
                    "lora_r":   cfg["lora"]["r"],
                    "lora_alpha": cfg["lora"]["lora_alpha"],
                    "lr":       cfg["training"]["learning_rate"],
                    "epochs":   cfg["training"]["num_train_epochs"],
                },
            )
        except Exception as e:
            print(f"⚠️  W&B init failed ({e}). Continuing without logging.")
            cfg["training"]["report_to"] = "none"

    # ── 1. load model + tokenizer via Unsloth ─────────────────────────────────
    print(f"\n🔧  Loading base model: {cfg['model']['base_model']}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name        = cfg["model"]["base_model"],
        max_seq_length    = cfg["model"]["max_seq_length"],
        dtype             = cfg["model"]["dtype"],
        load_in_4bit      = cfg["model"]["load_in_4bit"],
        trust_remote_code = cfg["model"]["trust_remote_code"],
    )

    # ── 2. apply LoRA ─────────────────────────────────────────────────────────
    print(f"🔩  Applying LoRA (r={cfg['lora']['r']}, α={cfg['lora']['lora_alpha']}) …")
    model = FastLanguageModel.get_peft_model(
        model,
        r                        = cfg["lora"]["r"],
        lora_alpha               = cfg["lora"]["lora_alpha"],
        lora_dropout             = cfg["lora"]["lora_dropout"],
        bias                     = cfg["lora"]["bias"],
        use_gradient_checkpointing= cfg["lora"]["use_gradient_checkpointing"],
        random_state             = cfg["lora"]["random_state"],
        use_rslora               = cfg["lora"]["use_rslora"],
        target_modules           = cfg["lora"]["target_modules"],
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"    Trainable params: {trainable:,} / {total:,} "
          f"({100 * trainable / total:.2f} %)")

    # ── 3. load & format dataset ──────────────────────────────────────────────
    print(f"\n📥  Loading dataset: {cfg['dataset']['name']} …")
    raw = load_dataset(cfg["dataset"]["name"], cfg["dataset"]["split_name"])

    eos = tokenizer.eos_token or "<|endoftext|>"

    def _fmt(batch):
        return {"text": [
            format_sample({"question": q, "answer": a}, eos)["text"]
            for q, a in zip(batch["question"], batch["answer"])
        ]}

    max_s = cfg["dataset"]["max_samples"]

    train_data = raw[cfg["dataset"]["train_split"]]
    eval_data  = raw[cfg["dataset"]["test_split"]]

    if max_s:
        train_data = train_data.select(range(min(max_s, len(train_data))))
        eval_data  = eval_data.select(range(min(max_s // 5 or 50, len(eval_data))))

    train_data = train_data.map(_fmt, batched=True, remove_columns=train_data.column_names)
    eval_data  = eval_data.map( _fmt, batched=True, remove_columns=eval_data.column_names)

    print(f"    Train samples: {len(train_data)} | Eval samples: {len(eval_data)}")

    # ── 4. training arguments ─────────────────────────────────────────────────
    t = cfg["training"]
    output_dir = t["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir                  = output_dir,
        num_train_epochs            = t["num_train_epochs"],
        per_device_train_batch_size = t["per_device_train_batch_size"],
        per_device_eval_batch_size  = t["per_device_eval_batch_size"],
        gradient_accumulation_steps = t["gradient_accumulation_steps"],
        warmup_steps                = t["warmup_steps"],
        learning_rate               = t["learning_rate"],
        weight_decay                = t["weight_decay"],
        lr_scheduler_type           = t["lr_scheduler_type"],
        optim                       = t["optim"],
        fp16                        = t["fp16"],
        bf16                        = t["bf16"],
        logging_steps               = t["logging_steps"],
        eval_steps                  = t["eval_steps"],
        save_steps                  = t["save_steps"],
        save_total_limit            = t["save_total_limit"],
        load_best_model_at_end      = t["load_best_model_at_end"],
        metric_for_best_model       = t["metric_for_best_model"],
        greater_is_better           = t["greater_is_better"],
        report_to                   = t["report_to"],
        run_name                    = t["run_name"],
        dataloader_num_workers      = t["dataloader_num_workers"],
        remove_unused_columns       = t["remove_unused_columns"],
        max_grad_norm               = t["max_grad_norm"],
        seed                        = t["seed"],
        evaluation_strategy         = "steps",
        push_to_hub                 = cfg["hub"]["push_to_hub"],
        hub_model_id                = cfg["hub"]["hub_model_id"] or None,
        hub_strategy                = cfg["hub"]["hub_strategy"],
    )

    # ── 5. SFTTrainer ─────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model            = model,
        tokenizer        = tokenizer,
        train_dataset    = train_data,
        eval_dataset     = eval_data,
        dataset_text_field = "text",
        max_seq_length   = cfg["model"]["max_seq_length"],
        dataset_num_proc = 2,
        packing          = cfg["training"]["packing"],
        args             = training_args,
    )

    # ── 6. log GPU memory before training ─────────────────────────────────────
    if torch.cuda.is_available():
        before = torch.cuda.memory_allocated() / 1024**3
        print(f"\n💻  GPU memory before training: {before:.2f} GB")

    # ── 7. train ──────────────────────────────────────────────────────────────
    print("\n🚀  Starting training …")
    train_result = trainer.train()

    # ── 8. save final adapter ─────────────────────────────────────────────────
    adapter_dir = Path(output_dir) / "final_adapter"
    print(f"\n💾  Saving LoRA adapter → {adapter_dir}")
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # ── 9. push to HF Hub ─────────────────────────────────────────────────────
    hub_id = cfg["hub"]["hub_model_id"]
    if cfg["hub"]["push_to_hub"] and hub_id:
        print(f"\n☁️   Pushing adapter to HuggingFace Hub: {hub_id}")
        model.push_to_hub(hub_id, private=cfg["hub"]["private"])
        tokenizer.push_to_hub(hub_id, private=cfg["hub"]["private"])

    # ── 10. save training metrics ─────────────────────────────────────────────
    import json
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Final eval loss : {eval_metrics.get('eval_loss', 'N/A'):.4f}")
    print(f"  Adapter saved   : {adapter_dir}")
    if hub_id:
        print(f"  HF Hub          : https://huggingface.co/{hub_id}")
    print("=" * 60)

    if cfg["training"]["report_to"] not in ("none", None):
        try:
            import wandb
            wandb.finish()
        except Exception:
            pass


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune Qwen2.5-3B on GSM8K with CoT.")
    p.add_argument("--config",       default="config/training_config.yaml")
    p.add_argument("--epochs",       type=int,   default=None)
    p.add_argument("--lr",           type=float, default=None)
    p.add_argument("--batch_size",   type=int,   default=None)
    p.add_argument("--grad_accum",   type=int,   default=None)
    p.add_argument("--output_dir",   type=str,   default=None)
    p.add_argument("--max_samples",  type=int,   default=None,
                   help="Cap dataset size (useful for smoke tests).")
    p.add_argument("--hub_model_id", type=str,   default=None,
                   help="HuggingFace repo id, e.g. 'username/qwen2.5-3b-cot-gsm8k'.")
    p.add_argument("--no_wandb",     action="store_true",
                   help="Disable Weights & Biases logging.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg  = load_config(args.config)
    cfg  = merge_cli(cfg, args)

    # Pull HF token from environment if not already set
    hf_token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
    if hf_token:
        from huggingface_hub import login
        login(token=hf_token)

    train(cfg)
