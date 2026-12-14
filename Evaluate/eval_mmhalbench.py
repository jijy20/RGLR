#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MMHalBench evaluator.

Reads the MMHalBench response file:

    /group/40059/junyangji/emnlplvr/Hylar_my0702/eval_results/MMHalBench/response.json

Each record is a flat dict (NOT wrapped in a "results" list) and carries:

    {
      "question_type": "attribute" | "adversarial" | "comparison" | ...,
      "question_topic": "outdoor" | ...,
      "question":        "What color is the fire hydrant cap in the picture?",
      "gt_answer":       "The color of the fire hydrant cap ... is yellow.",
      "model_answer":    "<think>...</think>\n...<answer>yellow</answer>"
    }

We:
  1. use the FULL `model_answer` (the response, including any <think:6124c78e> /
     <|canvas|> markup) directly as the prediction -- we do NOT extract only
     the <answer> ... </answer> content;
  2. use `gt_answer` as the ground-truth text;
  3. judge each (question, prediction, ground_truth) triple with
     `rule_then_api_batch_judge` (rule pre-check + Venus LLM judge), but with
     an MMHalBench-specific, more lenient judge prompt (monkeypatched only for
     this script) that ignores <think> reasoning and, for open-ended
     description question types, accepts a concise-but-correct answer;
  4. report accuracy per `question_type` and the overall total accuracy.

Usage
-----
    # dry-run (only prints prompts, no API call)
    python eval_mmhalbench.py --dry-run

    # real Venus API judging
    python eval_mmhalbench.py \
        --api-key <VENUS_TOKEN> --api-url <VENUS_URL> \
        --api-name gpt-4o-2024-11-20
"""

import os
import re
import sys
import json
import argparse
from collections import defaultdict

# Make the sibling demo importable regardless of CWD.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import eval_api_demo as _demo
from eval_api_demo import rule_then_api_batch_judge  # noqa: E402

DEFAULT_INPUT = (
    "/group/40059/junyangji/emnlplvr/Hylar_my0702/"
    "eval_results/MMHalBench/response.json"
)

# Question types whose ground truth is an *open-ended description* rather than
# a single factual value. For these the judge should accept a concise but
# correct description instead of demanding a near-verbatim match.
_DESCRIPTIVE_TYPES = {"holistic", "environment"}

_TYPE_PREFIX_RE = re.compile(r"^\[([A-Za-z0-9_]+)\]\s*(.*)$", re.DOTALL)


# ---------------------------------------------------------------------------
# MMHalBench-specific judge prompt (more lenient than the shared default).
# Monkeypatched onto eval_api_demo only for this script, so the RL pipeline
# and the other evaluators keep using the original strict prompt.
# ---------------------------------------------------------------------------

def judge_wrap_fn_mmhal(pred, gt, question, repetition_penalty=False):
    # The question carries a hidden "[type]" prefix we added in process().
    q_type = "unknown"
    q_text = question or ""
    m = _TYPE_PREFIX_RE.match(q_text)
    if m:
        q_type = m.group(1)
        q_text = m.group(2)

    gt_s = gt or ""
    pred_s = pred or ""

    sys_prompt = (
        "You are a FAIR and OBJECTIVE answer judge for a multimodal VQA benchmark. "
        "Decide whether the model's predicted answer is correct given the question "
        "and the ground-truth answer.\n"
        "Important Rules:\n"
        "1. The model's response may contain <think>...</think> reasoning blocks, "
        "<|canvas|> style placeholder tokens, or other special markup. IGNORE all of "
        "that and judge ONLY the model's actual final answer (usually the text inside "
        "the last <answer>...</answer> tag, or its clearly stated conclusion).\n"
        "2. The Ground Truth Answer is the reference standard, but allow synonyms, "
        "different phrasing, and minor case/punctuation/formatting differences.\n"
        "3. For NUMERIC or positional answers (counts, quantities, left/right, colors), "
        "the key value MUST match the ground truth; a wrong number makes it incorrect.\n"
    )

    if q_type in _DESCRIPTIVE_TYPES:
        # Open-ended description: accept a correct-yet-concise description.
        sys_prompt += (
        "4. This is an OPEN-ENDED DESCRIPTION question. The prediction is CORRECT if it "
        "accurately identifies the main subjects/objects and the key facts visible in the "
        "image, even if it is shorter or uses different wording than the ground truth, or "
        "omits minor details. It is INCORRECT only if it misidentifies the main subject, "
        "states a clearly wrong key fact, or misses the central content of the image.\n"
        )
    else:
        sys_prompt += (
        "4. If the ground truth is a long sentence or phrase, the prediction is correct if "
        "it captures the essential key information required by the question and ground truth, "
        "not necessarily every word.\n"
        )

    sys_prompt += "Output only 'yes' or 'no'."

    user_prompt = (
        f"Question: {q_text}\n"
        f"Ground Truth Answer: {gt_s}\n"
        f"Model's Response: {pred_s}\n"
        "Judge: Based ONLY on the model's actual final answer (ignore any <think> "
        "reasoning / special tokens), does it match the ground truth? Reply 'yes' or 'no'."
    )
    return sys_prompt, user_prompt


# ---------------------------------------------------------------------------
# main driver
# ---------------------------------------------------------------------------

def process(input_path, args):
    print("\n" + "#" * 90)
    print("# input: %s" % input_path)
    print("#" * 90)

    # Use our more lenient MMHalBench judge prompt instead of the shared one.
    _demo.judge_wrap_fn = judge_wrap_fn_mmhal

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # The MMHalBench file is a flat list of records.
    if isinstance(data, dict):
        records = data.get("results", [])
    else:
        records = data

    if not records:
        print("[ERROR] No records found in %s" % input_path)
        return

    questions, preds, gts = [], [], []
    types = []          # parallel list of question_type per record
    for r in records:
        question = r.get("question", "") or ""
        gt_answer = r.get("gt_answer", "") or ""
        model_answer = r.get("model_answer", "") or ""

        # Use the FULL model_answer (the response) as the prediction,
        # i.e. do NOT extract only the <answer>...</answer> content.
        pred = str(model_answer).strip()
        q_type = r.get("question_type", "unknown") or "unknown"

        # Prefix the question with its type so the (patched) judge prompt can
        # apply the right strictness policy. The prefix is stripped again
        # inside judge_wrap_fn_mmhal before being shown to the LLM.
        questions.append("[%s] %s" % (q_type, question))
        preds.append(pred)
        gts.append(gt_answer)
        types.append(q_type)

    print("=== samples=%d dry_run=%s ===" % (len(records), args.dry_run))

    correctness = rule_then_api_batch_judge(
        questions, preds, gts,
        api_name=args.api_name, api_max_workers=args.workers,
        repetition_penalty=args.repetition_penalty,
        api_url=args.api_url, api_key=args.api_key,
        debug=args.debug, dry_run=args.dry_run,
    )

    if args.dry_run:
        print("\n[dry-run] Skipping accuracy/breakdown (no API call made).")
        return

    # ---- overall accuracy --------------------------------------------------
    total = len(correctness)
    n_correct = sum(1 for c in correctness if c)
    overall_acc = n_correct / total if total else 0.0

    # ---- per question_type accuracy ---------------------------------------
    by_type = defaultdict(lambda: [0, 0])   # type -> [correct, total]
    for c, t in zip(correctness, types):
        by_type[t][1] += 1
        if c:
            by_type[t][0] += 1

    print("\n=== MMHalBench Accuracy by question_type ===")
    # sort by type name for stable output
    for t in sorted(by_type.keys()):
        corr, tot = by_type[t]
        acc = corr / tot if tot else 0.0
        print("  %-14s : %6.2f%% (%d/%d)" % (t, acc * 100, corr, tot))

    print("\n=== MMHalBench Overall Accuracy ===")
    print("  total : %6.2f%% (%d/%d)" % (overall_acc * 100, n_correct, total))

    # ---- write detailed output (mirrors eval_json_api_generic.py) ---------
    out_results = []
    for r, pred, c, t in zip(records, preds, correctness, types):
        item = dict(r)
        item["api_pred"] = pred
        item["api_correct"] = bool(c)
        item["question_type"] = t
        out_results.append(item)

    type_summary = {
        t: {"accuracy": (corr / tot if tot else 0.0),
            "correct": corr, "total": tot}
        for t, (corr, tot) in by_type.items()
    }

    out = {
        "input": os.path.abspath(input_path),
        "overall_accuracy": overall_acc,
        "num_correct": n_correct,
        "num_samples": total,
        "per_question_type": type_summary,
        "repetition_penalty": args.repetition_penalty,
        "api_name": args.api_name,
        "results": out_results,
    }

    out_path = args.output or (os.path.splitext(input_path)[0] + "_api_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n[written] %s" % out_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="MMHalBench evaluator using the Venus API judge "
                    "(rule_then_api_batch_judge).")
    parser.add_argument("--input", default=DEFAULT_INPUT,
                        help="Path to MMHalBench response.json.")
    parser.add_argument("--api-url", default=os.environ.get(
        "VENUS_URL", "http://v2.open.venus.oa.com/llmproxy/chat/completions"))
    parser.add_argument("--api-key", default=os.environ.get(
        "VENUS_TOKEN", "PVdH7Sfx1SWtdRAKXUlPIcVG@876"))
    parser.add_argument("--api-name", default=os.environ.get(
        "VENUS_MODEL", "gpt-4o-2024-08-06"))
    parser.add_argument("--repetition-penalty", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only print the judge prompts; do not call the API.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", default=None,
                        help="Explicit output path "
                             "(default: <input_stem>_api_eval.json).")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print("[ERROR] input not found: %s" % args.input)
        sys.exit(1)

    process(args.input, args)


if __name__ == "__main__":
    main()
