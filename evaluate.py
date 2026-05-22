"""
evaluate.py
===========
Compares the BASE Qwen2.5-3B against the FINE-TUNED (LoRA) adapter on a
held-out subset of GSM8K test problems.

Metrics reported:
  - Exact-match accuracy (final numeric answer)
  - Perplexity / eval loss on the full test split
  - Per-sample reasoning quality (CoT present or not)

Results are printed to stdout and saved as JSON + Markdown table.

Usage
-----
    # Compare base vs adapter (most common)
    python evaluate.py --adapter_path ./outputs/qwen-cot-gsm8k/final_adapter

    # Skip base-model eval (faster)
    python evaluate.py --adapter_path ./outputs/qwen-cot-gsm8k/final_adapter --skip_base

    # Run on a specific number of problems
    python evaluate.py --adapter_path ./path/to/adapter --num_problems 100

    # Load adapter from HuggingFace Hub
    python evaluate.py --adapter_path your-username/qwen2.5-3b-cot-gsm8k
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ── constants ─────────────────────────────────────────────────────────────────
BASE_MODEL = "unsloth/Qwen2.5-3B-Instruct"
MAX_SEQ_LEN = 2048

INFERENCE_PROMPT = """\
Below is a math problem. Think through the solution carefully and show every step.

### Problem:
{question}

### Solution:
"""


# ── answer extraction ─────────────────────────────────────────────────────────

def extract_answer(text: str) -> Optional[str]:
    """
    Extract the final numeric answer from generated text.
    Looks for patterns like:
        'The answer is 42.'
        '#### 42'
        'answer: 42'
        '= 42'
    Returns the cleaned number string or None.
    """
    patterns = [
        r"[Tt]he answer is[:\s]*(-?[\d,]+(?:\.\d+)?)",
        r"####\s*(-?[\d,]+(?:\.\d+)?)",
        r"[Aa]nswer[:\s]+(-?[\d,]+(?:\.\d+)?)",
        r"=\s*(-?[\d,]+(?:\.\d+)?)\s*\.?\s*$",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return m.group(1).replace(",", "").strip()
    # Last-resort: grab last number in text
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "")
    return None


def get_gsm8k_answer(raw: str) -> str:
    """Extract the gold numeric answer from GSM8K 'answer' field."""
    if "####" in raw:
        return raw.split("####")[-1].strip().replace(",", "")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", raw)
    return nums[-1].replace(",", "") if nums else ""


# ── generation ────────────────────────────────────────────────────────────────

def generate_answer(
    model,
    tokenizer,
    question: str,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
) -> str:
    import torch

    prompt = INFERENCE_PROMPT.format(question=question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else None,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output_ids[0][input_len:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


# ── model loaders ─────────────────────────────────────────────────────────────

def load_base_model(max_seq_len: int = MAX_SEQ_LEN):
    from unsloth import FastLanguageModel

    print(f"\n🔧  Loading BASE model: {BASE_MODEL}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name    = BASE_MODEL,
        max_seq_length= max_seq_len,
        dtype         = None,
        load_in_4bit  = True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def load_finetuned_model(adapter_path: str, max_seq_len: int = MAX_SEQ_LEN):
    from unsloth import FastLanguageModel

    print(f"\n🔩  Loading FINE-TUNED model from: {adapter_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name    = adapter_path,
        max_seq_length= max_seq_len,
        dtype         = None,
        load_in_4bit  = True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


# ── evaluation loop ───────────────────────────────────────────────────────────

def evaluate_model(
    model,
    tokenizer,
    problems: list[dict],
    model_label: str,
    max_new_tokens: int = 512,
) -> dict:
    correct = 0
    results = []

    for i, prob in enumerate(problems, 1):
        question    = prob["question"].strip()
        gold_answer = get_gsm8k_answer(prob["answer"])

        t0 = time.time()
        generated   = generate_answer(model, tokenizer, question, max_new_tokens)
        elapsed     = time.time() - t0

        pred_answer = extract_answer(generated)
        is_correct  = (pred_answer is not None) and (pred_answer == gold_answer)

        if is_correct:
            correct += 1

        has_cot = any(kw in generated.lower() for kw in
                      ["step", "first", "then", "therefore", "so ", "because"])

        results.append({
            "id":           i,
            "question":     question,
            "gold_answer":  gold_answer,
            "pred_answer":  pred_answer,
            "correct":      is_correct,
            "has_cot":      has_cot,
            "generation":   generated[:600],
            "time_sec":     round(elapsed, 2),
        })

        status = "✅" if is_correct else "❌"
        print(f"  [{i:3d}/{len(problems)}] {status} "
              f"gold={gold_answer:>8} | pred={str(pred_answer):>8} | "
              f"{elapsed:.1f}s")

    accuracy  = correct / len(problems) if problems else 0.0
    cot_ratio = sum(r["has_cot"] for r in results) / len(results) if results else 0.0

    return {
        "model":      model_label,
        "n_problems": len(problems),
        "correct":    correct,
        "accuracy":   round(accuracy, 4),
        "cot_ratio":  round(cot_ratio, 4),
        "results":    results,
    }


# ── results display ───────────────────────────────────────────────────────────

def print_comparison_table(base_res: Optional[dict], ft_res: dict) -> None:
    print("\n" + "=" * 65)
    print("EVALUATION RESULTS")
    print("=" * 65)

    header = f"{'Metric':<25} {'Fine-tuned':>15}"
    if base_res:
        header = f"{'Metric':<25} {'Base model':>15} {'Fine-tuned':>15} {'Δ':>10}"
    print(header)
    print("-" * 65)

    rows = [
        ("Accuracy",   "accuracy",  ".2%"),
        ("CoT usage",  "cot_ratio", ".2%"),
        ("# correct",  "correct",   "d"),
        ("# problems", "n_problems","d"),
    ]
    for label, key, fmt in rows:
        ft_val = ft_res[key]
        if base_res:
            base_val = base_res[key]
            if isinstance(ft_val, float):
                delta = f"{ft_val - base_val:+.2%}"
            else:
                delta = f"{ft_val - base_val:+d}"
            print(f"{label:<25} {format(base_val, fmt):>15} "
                  f"{format(ft_val, fmt):>15} {delta:>10}")
        else:
            print(f"{label:<25} {format(ft_val, fmt):>15}")

    print("=" * 65)


def save_results(base_res: Optional[dict], ft_res: dict, output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    payload = {"fine_tuned": ft_res}
    if base_res:
        payload["base"] = base_res

    json_path = out / "eval_results.json"
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n📄  Full results saved → {json_path}")

    # Markdown table
    md_lines = [
        "# Evaluation Results\n",
        "| Metric | Base Model | Fine-tuned | Δ |",
        "|--------|-----------|------------|---|",
    ]
    if base_res:
        for label, key, fmt in [("Accuracy", "accuracy", ".2%"),
                                  ("CoT usage", "cot_ratio", ".2%")]:
            b, f = base_res[key], ft_res[key]
            md_lines.append(
                f"| {label} | {format(b,fmt)} | {format(f,fmt)} | {f-b:+.2%} |"
            )
    else:
        for label, key, fmt in [("Accuracy","accuracy",".2%"),
                                  ("CoT usage","cot_ratio",".2%")]:
            md_lines.append(f"| {label} | N/A | {format(ft_res[key],fmt)} | N/A |")

    md_path = out / "eval_results.md"
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"📊  Markdown table saved → {md_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    from datasets import load_dataset

    # Load test problems
    print("📥  Loading GSM8K test split …")
    raw = load_dataset("gsm8k", "main", split="test")
    problems = list(raw.select(range(min(args.num_problems, len(raw)))))
    print(f"    Using {len(problems)} problems.")

    base_res = None

    # ── Evaluate base model ────────────────────────────────────────────────────
    if not args.skip_base:
        base_model, base_tok = load_base_model()
        print(f"\n📐  Evaluating BASE model on {len(problems)} problems …")
        base_res = evaluate_model(
            base_model, base_tok, problems, "Base Qwen2.5-3B",
            max_new_tokens=args.max_new_tokens,
        )
        del base_model  # free VRAM
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Evaluate fine-tuned model ──────────────────────────────────────────────
    ft_model, ft_tok = load_finetuned_model(args.adapter_path)
    print(f"\n📐  Evaluating FINE-TUNED model on {len(problems)} problems …")
    ft_res = evaluate_model(
        ft_model, ft_tok, problems, "Fine-tuned Qwen2.5-3B",
        max_new_tokens=args.max_new_tokens,
    )

    # ── Show & save results ────────────────────────────────────────────────────
    print_comparison_table(base_res, ft_res)
    save_results(base_res, ft_res, args.output_dir)

    # ── Show 3 sample comparisons ──────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("SAMPLE COMPARISONS (first 3 problems)")
    print("=" * 65)
    for i in range(min(3, len(ft_res["results"]))):
        ft_r = ft_res["results"][i]
        print(f"\n--- Problem {i+1} ---")
        print(f"Q: {ft_r['question'][:200]}")
        print(f"Gold answer   : {ft_r['gold_answer']}")
        if base_res:
            b_r = base_res["results"][i]
            print(f"Base predicted: {b_r['pred_answer']}  {'✅' if b_r['correct'] else '❌'}")
        print(f"FT predicted  : {ft_r['pred_answer']}  {'✅' if ft_r['correct'] else '❌'}")
        print(f"FT generation :\n{ft_r['generation'][:400]}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate base vs fine-tuned Qwen2.5-3B on GSM8K.")
    p.add_argument("--adapter_path",  required=True,
                   help="Path to LoRA adapter dir or HuggingFace Hub repo id.")
    p.add_argument("--num_problems",  type=int, default=100,
                   help="Number of GSM8K test problems to evaluate on.")
    p.add_argument("--max_new_tokens",type=int, default=512)
    p.add_argument("--output_dir",    default="./outputs/eval",
                   help="Where to save eval_results.json and .md")
    p.add_argument("--skip_base",     action="store_true",
                   help="Skip base-model evaluation (faster).")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
