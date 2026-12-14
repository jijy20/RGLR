#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
New dedicated API-judge evaluator for CV-Bench 2D (CVBench_2d/eval_results.json).

Motivation / what this script does
-----------------------------------
The existing `eval_results.json` was scored with the pre-extracted `pred_answer`
field, which is sometimes WRONG relative to the model's own final commitment
inside the `<answer>...</answer>` block of `response`. Example (idx 1):

    gt_answer   = "E"
    pred_answer = "A"          # <- pre-extracted, wrong
    response    = "... <answer>E</answer>"   # <- final answer, CORRECT

So we re-judge every sample using the API-judge pipeline (rule pre-check +
Venus LLM judge) that mirrors `eval_json_api_generic.py` / `eval_api_demo.py`:

  1. Ground truth (letter, e.g. "C") is taken from `test_2d.jsonl`
     (`answer` field, e.g. "(C)") -- matched to `eval_results.json` by index.
  2. Prediction is extracted from the LAST `<answer>...</answer>` block of
     `response` (falls back to `pred_answer`).
  3. Rule pre-check: exact single-letter match (parens / trailing dots allowed).
  4. For every sample the rule could NOT confirm, the Venus LLM judge decides
     yes/no given (question prompt, options, gt letter, prediction).
  5. Report overall accuracy AND Per-task Accuracy (grouped by `task`).

Usage
-----
    # real Venus API judging
    python eval_cvbench_2d_api.py --input /group/40059/junyangji/emnlplvr/Hylar_my0702/eval_results/CVBench_3d/eval_results.json
    python eval_cvbench_2d_api.py --input /group/40059/junyangji/emnlplvr/code/laser/eva/eval_results/laser_CVBench_2d/eval_results_steps008.json
    python eval_cvbench_2d_api.py --input /group/40059/junyangji/emnlplvr/code/qwen25vl/eval_results/Qwen25VL_CVBench_2d/eval_results.json
    # only print a few judge prompts, no API call
    python eval_cvbench_2d_api.py --dry-run

    # skip the API and keep pure rule-based letter matching
    python eval_cvbench_2d_api.py --no-api

Outputs <eval_results_dir>/eval_results_api_judged.json and prints a per-task
accuracy table to stdout.
"""

import os
import re
import sys
import json
import argparse
from collections import defaultdict

# Make the sibling demo importable (reuse the battle-tested Venus API judge).
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from eval_api_demo import api_batch_judge  # noqa: E402

LETTERS = "ABCDEFGHIJ"
_LETTER_RE = re.compile(r"^[A-Ja-j]$")


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------
def extract_answer_text(response):
    """Return the inner text of the LAST <answer>...</answer> block."""
    if not response:
        return ""
    matches = re.findall(r"<answer>(.*?)</answer>", response, re.DOTALL)
    return matches[-1].strip() if matches else ""


def extract_pred_letter(response, pred_answer=""):
    """Extract a single option letter (A-J) from the prediction.

    Returns the upper-case letter if found, otherwise the raw answer text
    (so the API judge can still assess it).
    """
    cand = extract_answer_text(response)
    if not cand and pred_answer:
        cand = str(pred_answer).strip()
    if not cand:
        return ""

    # (X) or （X）
    m = re.search(r"[\(（]\s*([A-Ja-j])\s*[\)）]", cand)
    if m:
        return m.group(1).upper()
    # "X." or standalone letter X
    m = re.search(r"\b([A-Ja-j])\b\.?", cand)
    if m:
        return m.group(1).upper()
    # whole string is just a letter
    c = cand.strip().upper()
    if len(c) == 1 and c in LETTERS:
        return c
    return cand.strip()


def gt_letter_from_jsonl(item):
    """'(C)' -> 'C'."""
    a = str(item.get("answer", "")).strip()
    a = a.strip("()（）").strip()
    return a.upper()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="New API-judge evaluator for CV-Bench 2D eval_results.json.")
    parser.add_argument(
        "--input",
        default="/group/40059/junyangji/emnlplvr/Hylar_my0702/eval_results/CVBench_2d/eval_results.json")
    parser.add_argument(
        "--jsonl",
        default="/group/40061/junyangji/latent/benchmark/CV-Bench/test_2d.jsonl")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("VENUS_URL",
                               "http://v2.open.venus.oa.com/llmproxy/chat/completions"))
    parser.add_argument(
        "--api-key",
        default=os.environ.get("VENUS_TOKEN", "PVdH7Sfx1SWtdRAKXUlPIcVG@876"))
    parser.add_argument(
        "--api-name", default=os.environ.get("VENUS_MODEL", "gpt-4o-2024-11-20"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Only print a few judge prompts; do not call the API.")
    parser.add_argument(
        "--no-api", action="store_true",
        help="Skip the Venus API; keep pure rule-based letter matching only.")
    args = parser.parse_args()

    # ---- load results -----------------------------------------------------
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("results", [])
    if not results:
        print("[ERROR] No 'results' in %s" % args.input)
        return

    # ---- load jsonl (ground truth + prompts) ------------------------------
    gt_items = []
    with open(args.jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                gt_items.append(json.loads(line))
    print("# eval_results samples : %d" % len(results))
    print("# jsonl ground-truth   : %d" % len(gt_items))
    if len(gt_items) != len(results):
        print("[WARN] length mismatch; will match by index and skip overflow.")

    # ---- build per-sample judge inputs ------------------------------------
    rule_correct = [None] * len(results)
    api_questions, api_preds, api_gts = [], [], []
    api_idx = []          # positions needing the API judge
    pred_letters = []

    n_match = 0
    for i, r in enumerate(results):
        gt = gt_items[i] if i < len(gt_items) else None
        gt_letter = gt_letter_from_jsonl(gt) if gt else str(r.get("gt_answer", "")).strip().upper()
        # cross-check against the pre-recorded gt_answer
        rec = str(r.get("gt_answer", "")).strip().upper()
        if rec and gt_letter and rec != gt_letter:
            print("[WARN] idx %d gt mismatch: jsonl=%s recorded=%s" % (i, gt_letter, rec))

        prompt = gt.get("prompt", r.get("question", "")) if gt else r.get("question", "")
        pred_letter = extract_pred_letter(r.get("response", ""), r.get("pred_answer", ""))
        pred_letters.append(pred_letter)

        is_letter = isinstance(pred_letter, str) and _LETTER_RE.match(pred_letter) is not None
        verdict = None
        if is_letter and pred_letter == gt_letter:
            verdict = True           # rule pre-check: confirmed correct
        elif is_letter and pred_letter != gt_letter:
            verdict = False          # rule pre-check: confirmed wrong
        # else: ambiguous -> send to API

        if verdict is not None:
            rule_correct[i] = verdict
        else:
            rule_correct[i] = None
            api_idx.append(i)
            # prediction text handed to the API: the raw answer content
            pred_text = extract_answer_text(r.get("response", "")) or str(r.get("pred_answer", ""))
            api_questions.append(prompt)
            api_preds.append(pred_text)
            api_gts.append(gt_letter)   # bare letter, judge rule #2 handles it

    n_rule_correct = sum(1 for v in rule_correct if v is True)
    n_rule_wrong = sum(1 for v in rule_correct if v is False)
    print("# rule: correct=%d wrong=%d  -> API needed=%d"
          % (n_rule_correct, n_rule_wrong, len(api_idx)))

    # ---- API judge for the rest ------------------------------------------
    api_correct = [None] * len(api_idx)
    if args.no_api:
        # treat ambiguous as incorrect (conservative) but keep them flagged
        for k in range(len(api_idx)):
            api_correct[k] = False
        print("# --no-api: ambiguous samples counted as incorrect.")
    else:
        if args.dry_run:
            print("\n[dry-run] Sample judge prompts (first 3 of %d):" % len(api_idx))
            from eval_api_demo import judge_wrap_fn
            for k in range(min(3, len(api_idx))):
                sp, up = judge_wrap_fn(api_preds[k], api_gts[k], api_questions[k])
                print("\n----- idx=%d -----" % api_idx[k])
                print("[system]\n%s\n[user]\n%s\n" % (sp, up))
            print("\n[dry-run] Skipping API call + accuracy.")
            return
        if api_idx:
            scores = api_batch_judge(
                api_questions, api_preds, api_gts,
                api_name=args.api_name, api_max_workers=args.workers,
                api_url=args.api_url, api_key=args.api_key,
                debug=args.debug, dry_run=False,
            )
            for k, s in enumerate(scores):
                api_correct[k] = (s == 1.0)

    # ---- merge ------------------------------------------------------------
    correctness = []
    for i in range(len(results)):
        if rule_correct[i] is not None:
            correctness.append(bool(rule_correct[i]))
        else:
            # find position in api_idx
            pos = api_idx.index(i)
            correctness.append(bool(api_correct[pos]))

    # ---- accuracy ---------------------------------------------------------
    total = len(correctness)
    overall_acc = sum(correctness) / total if total else 0.0

    task_correct = defaultdict(int)
    task_total = defaultdict(int)
    for r, c in zip(results, correctness):
        t = r.get("task", "UNKNOWN")
        task_total[t] += 1
        if c:
            task_correct[t] += 1

    # original is_correct for comparison
    orig_correct = [bool(r.get("is_correct", False)) for r in results]
    orig_acc = sum(orig_correct) / total if total else 0.0
    recovered = sum(1 for a, b in zip(correctness, orig_correct) if a and not b)
    lost = sum(1 for a, b in zip(correctness, orig_correct) if (not a) and b)

    # ---- report -----------------------------------------------------------
    print("\n" + "=" * 70)
    print("CV-Bench 2D  (input: %s)" % os.path.basename(args.input))
    print("=" * 70)
    print("Original (pred_answer) accuracy : %.2f%% (%d/%d)"
          % (orig_acc * 100, sum(orig_correct), total))
    print("API-judge  accuracy             : %.2f%% (%d/%d)"
          % (overall_acc * 100, sum(correctness), total))
    print("  recovered (orig wrong->now right): %d" % recovered)
    print("  lost      (orig right->now wrong): %d" % lost)
    print("-" * 70)
    print("Per-task Accuracy:")
    for t in sorted(task_total):
        c = task_correct[t]
        n = task_total[t]
        print("  %-12s : %.2f%% (%d/%d)" % (t, c / n * 100, c, n))
    print("=" * 70)

    # ---- write output -----------------------------------------------------
    out_results = []
    for r, pl, c in zip(results, pred_letters, correctness):
        item = dict(r)
        item["api_pred_letter"] = pl
        item["api_correct"] = bool(c)
        out_results.append(item)

    out = {
        "input": os.path.abspath(args.input),
        "jsonl": os.path.abspath(args.jsonl),
        "api_name": None if args.no_api else args.api_name,
        "no_api": args.no_api,
        "total": total,
        "api_accuracy": overall_acc,
        "original_accuracy": orig_acc,
        "num_recovered": recovered,
        "num_lost": lost,
        "task_accuracy": {
            t: {"correct": task_correct[t], "total": task_total[t],
                "accuracy": (task_correct[t] / task_total[t] if task_total[t] else 0.0)}
            for t in sorted(task_total)
        },
        "results": out_results,
    }
    out_path = os.path.join(
        os.path.dirname(os.path.abspath(args.input)),
        "eval_results_api_judged.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[written] %s" % out_path)


if __name__ == "__main__":
    main()
