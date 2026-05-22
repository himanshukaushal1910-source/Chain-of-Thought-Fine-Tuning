"""
inference.py
============
Standalone inference script — load the LoRA adapter and solve custom
math problems using the fine-tuned Chain-of-Thought model.

Supports three modes:
  1. Interactive CLI  (default — just run: python inference.py --adapter_path ...)
  2. Single problem   (--question "...")
  3. Batch JSON file  (--input_file problems.json)

Usage
-----
    # Interactive loop
    python inference.py --adapter_path ./outputs/qwen-cot-gsm8k/final_adapter

    # Single question
    python inference.py \
        --adapter_path ./outputs/qwen-cot-gsm8k/final_adapter \
        --question "Sarah has 48 apples. She gives 1/3 to her friend. How many does she have left?"

    # Batch from JSON  (list of {"question": "..."} objects)
    python inference.py \
        --adapter_path ./outputs/qwen-cot-gsm8k/final_adapter \
        --input_file  ./data/my_problems.json \
        --output_file ./data/my_answers.json

    # Load directly from HuggingFace Hub
    python inference.py \
        --adapter_path your-username/qwen2.5-3b-cot-gsm8k \
        --question "..."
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

# ── prompt template ───────────────────────────────────────────────────────────
INFERENCE_PROMPT = """\
Below is a math problem. Think through the solution carefully and show every step.

### Problem:
{question}

### Solution:
"""

DEMO_PROBLEMS = [
    "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning "
    "and bakes muffins for her friends every day with four. She sells the remainder "
    "at the farmers' market daily for $2 per fresh duck egg. How much in dollars "
    "does she make every day at the farmers' market?",

    "A rope is 30 meters long. Alice cuts it into three pieces. The second piece is "
    "twice as long as the first piece, and the third piece is three times as long "
    "as the second. How long is the first piece?",

    "Tom has $50. He spends 40% on groceries and 25% of the remainder on a book. "
    "How much money does he have left?",
]


# ── helpers ───────────────────────────────────────────────────────────────────

def extract_answer(text: str) -> Optional[str]:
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
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def format_output(question: str, generated: str, elapsed: float) -> str:
    answer = extract_answer(generated)
    lines = [
        "\n" + "═" * 65,
        f"📝  PROBLEM",
        "─" * 65,
        question,
        "─" * 65,
        f"🤔  CHAIN-OF-THOUGHT REASONING",
        "─" * 65,
        generated,
        "─" * 65,
        f"✅  EXTRACTED ANSWER: {answer if answer else '(could not extract)'}",
        f"⏱️   Generated in {elapsed:.2f}s",
        "═" * 65,
    ]
    return "\n".join(lines)


# ── model ─────────────────────────────────────────────────────────────────────

class CoTSolver:
    """Wraps the fine-tuned Qwen2.5-3B LoRA model for math problem solving."""

    def __init__(
        self,
        adapter_path: str,
        max_seq_length: int = 2048,
        load_in_4bit: bool = True,
    ):
        from unsloth import FastLanguageModel

        print(f"🔩  Loading model from: {adapter_path}")
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name     = adapter_path,
            max_seq_length = max_seq_length,
            dtype          = None,
            load_in_4bit   = load_in_4bit,
        )
        FastLanguageModel.for_inference(self.model)
        print("✅  Model loaded and ready.\n")

    def solve(
        self,
        question: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        do_sample: bool = False,
    ) -> dict:
        import torch

        prompt = INFERENCE_PROMPT.format(question=question.strip())
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[1]

        t0 = time.time()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens  = max_new_tokens,
                do_sample       = do_sample or temperature > 0,
                temperature     = temperature if temperature > 0 else None,
                pad_token_id    = self.tokenizer.eos_token_id,
            )
        elapsed = time.time() - t0

        generated = self.tokenizer.decode(
            output_ids[0][input_len:], skip_special_tokens=True
        ).strip()
        answer = extract_answer(generated)

        return {
            "question":    question,
            "reasoning":   generated,
            "answer":      answer,
            "time_sec":    round(elapsed, 2),
        }


# ── modes ─────────────────────────────────────────────────────────────────────

def run_interactive(solver: CoTSolver, args: argparse.Namespace) -> None:
    print("=" * 65)
    print("  Chain-of-Thought Math Solver — Interactive Mode")
    print("  Type 'demo' to run built-in examples | 'quit' to exit")
    print("=" * 65)

    while True:
        try:
            question = input("\n📝  Enter a math problem: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋  Goodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("👋  Goodbye!")
            break
        if question.lower() == "demo":
            for q in DEMO_PROBLEMS:
                res = solver.solve(q, args.max_new_tokens, args.temperature)
                print(format_output(res["question"], res["reasoning"], res["time_sec"]))
            continue

        res = solver.solve(question, args.max_new_tokens, args.temperature)
        print(format_output(res["question"], res["reasoning"], res["time_sec"]))


def run_single(solver: CoTSolver, args: argparse.Namespace) -> None:
    res = solver.solve(args.question, args.max_new_tokens, args.temperature)
    print(format_output(res["question"], res["reasoning"], res["time_sec"]))


def run_batch(solver: CoTSolver, args: argparse.Namespace) -> None:
    input_path = Path(args.input_file)
    with open(input_path) as f:
        problems = json.load(f)

    if isinstance(problems, dict):
        problems = [problems]

    print(f"📦  Solving {len(problems)} problems …")
    results = []
    for i, item in enumerate(problems, 1):
        q = item.get("question", item.get("problem", str(item)))
        print(f"  [{i}/{len(problems)}] {q[:80]} …")
        res = solver.solve(q, args.max_new_tokens, args.temperature)
        results.append(res)

    output_path = Path(args.output_file) if args.output_file else \
        input_path.with_suffix(".answers.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n💾  Results saved → {output_path}")

    # Summary
    answered = sum(1 for r in results if r["answer"] is not None)
    print(f"    Extracted answers: {answered}/{len(results)}")


# ── main ──────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    hf_token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
    if hf_token:
        from huggingface_hub import login
        login(token=hf_token)

    solver = CoTSolver(
        adapter_path   = args.adapter_path,
        max_seq_length = args.max_seq_length,
        load_in_4bit   = not args.no_4bit,
    )

    if args.input_file:
        run_batch(solver, args)
    elif args.question:
        run_single(solver, args)
    else:
        run_interactive(solver, args)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run inference with the CoT fine-tuned Qwen2.5-3B model."
    )
    p.add_argument("--adapter_path",   required=True,
                   help="Local adapter directory or HuggingFace Hub repo id.")
    p.add_argument("--question",       type=str, default=None,
                   help="A single math problem to solve.")
    p.add_argument("--input_file",     type=str, default=None,
                   help="JSON file with list of {question: ...} objects.")
    p.add_argument("--output_file",    type=str, default=None,
                   help="Where to save batch answers (defaults to input.answers.json).")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature",    type=float, default=0.0,
                   help="Sampling temperature. 0 = greedy decoding.")
    p.add_argument("--max_seq_length", type=int, default=2048)
    p.add_argument("--no_4bit",        action="store_true",
                   help="Disable 4-bit quantisation (use full precision).")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
