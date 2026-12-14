#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
API-judge the `response` accuracy of an MME-RealWorld-style `eval_results.json`.

Modeled on `eval_json_api.py`, but specialized for the MME_RealWorld_lite
result layout, where every item is a clean multiple-choice question with:

    * "question": the question stem (no options)
    * "options" : "(A) ...\n(B) ...\n(C) ...\n(D) ...\n(E) ..."
    * "prompt"  : question + options concatenated (the exact model input)
    * "gt_answer": the correct option letter, e.g. "D"
    * "response": the full model output, containing <answer>...</answer>
    * "pred_answer": a pre-extracted letter (may be garbage like "I")
    * "is_correct": the file's own rule-based verdict

To judge ACCURATELY for multiple choice we:
  1. Extract the model's free-form answer from <answer>...</answer>
     (fallback to `pred_answer` only when no usable answer tag exists).
  2. Parse the option list into {letter: text}, so we can build a rich
     ground truth: "<gt_letter>. <gt_option_text>".
  3. Feed the judge:
        question = the full `prompt` (question + ALL options) so the API can
                   map free text like "The answer is D." to the right option;
        gt       = "Options: <all options>. Correct answer: D. <D text>."
        pred     = the extracted <answer> text.
  4. Run rule_then_api_batch_judge() (rule pre-check + Venus API judge).
  5. Report API accuracy, and compare with the file's original `is_correct`.
  6. Write <input_stem>_api_eval.json with per-sample api_correct + summary.

Usage:
    # dry-run: only print the judge prompts, no network
    python eval_mme_api.py --dry-run

    # real Venus API judging (default input is MME_RealWorld_lite)
    python eval_mme_api.py \
        --input /group/40059/junyangji/emnlplvr/code/lvr/evaluation/eval_results/LVR_MME_RealWorld_lite/eval_results_steps008.json \
        --api-key <VENUS_TOKEN> --api-url <VENUS_URL> --api-name gpt-4o-2024-11-20
"""

import os
import re
import sys
import json
import argparse

# Make the sibling demo importable regardless of CWD.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from eval_api_demo import rule_then_api_batch_judge  # noqa: E402

LETTERS = "ABCDEFGH"


def extract_answer(response):
    """Pull the content of the LAST <answer>...</answer> block.

    Using the last block is safer than the first, because some responses emit
    intermediate answer-like tags; the final one is the model's decision.
    """
    if not response:
        return ""
    matches = re.findall(r"<answer>(.*?)</answer>", response, re.DOTALL)
    if matches:
        return matches[-1].strip()
    return ""


def parse_options(options_text):
    """Parse "(A) foo\n(B) bar\n..." into an ordered dict {letter: text}.

    Handles the "(A) ", "A. ", "A: " and "A) " prefixes on their own lines.
    Falls back to an empty dict when nothing option-shaped is found.
    """
    out = {}
    if not options_text:
        return out
    opt_re = re.compile(r"^\s*\(?([A-H])\)?[.:\)]?\s+(.*)$")
    for line in options_text.split("\n"):
        line = line.strip()
        if not line:
            continue
        m = opt_re.match(line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def build_gt(options_map, options_text, gt_answer):
    """Build a ground-truth string the API judge can map free text against.

    Includes the full option list plus the correct letter and its text, e.g.:
        "Options: (A) ... (B) .... Correct answer: D. There is one car ..."
    """
    gt_letter = str(gt_answer).strip().strip(".").strip()
    # normalise "(D)" -> "D"
    lm = re.match(r"\(?([A-H])\)?", gt_letter)
    if lm:
        gt_letter = lm.group(1)

    gt_text = options_map.get(gt_letter, "")
    correct = "%s. %s" % (gt_letter, gt_text) if gt_text else gt_letter

    opt_flat = " ".join(options_text.split("\n")).strip() if options_text else ""
    if opt_flat:
        return "Options: %s. Correct answer: %s." % (opt_flat, correct)
    return "Correct answer: %s." % correct


def build_inputs(results, pred_source="answer"):
    """Return (questions, preds, gts) built from the MME result items.

    questions -> the full `prompt` (question + options) for judge context
    preds     -> extracted <answer> text (fallback pred_answer)
    gts       -> "Options: ... Correct answer: <letter>. <text>."
    """
    questions, preds, gts = [], [], []
    n_no_opts = 0
    for r in results:
        question = r.get("question", "") or ""
        options_text = r.get("options", "") or ""
        prompt = r.get("prompt", "") or ""
        gt_answer = r.get("gt_answer", r.get("gt_raw", ""))
        response = r.get("response", "")
        pred_answer = r.get("pred_answer", "")

        options_map = parse_options(options_text)
        if not options_map:
            n_no_opts += 1

        # Prefer the full prompt (question + all options) as judge context;
        # fall back to reconstructing it when `prompt` is missing.
        if prompt.strip():
            q_ctx = prompt
        elif options_text.strip():
            q_ctx = "%s\n%s" % (question, options_text)
        else:
            q_ctx = question

        if pred_source == "pred_answer":
            pred = str(pred_answer).strip()
        else:
            pred = extract_answer(response) or str(pred_answer).strip()

        gt = build_gt(options_map, options_text, gt_answer)

        questions.append(q_ctx)
        preds.append(pred)
        gts.append(gt)
    return questions, preds, gts, n_no_opts


def main():
    parser = argparse.ArgumentParser(
        description="API-judge the response accuracy of an MME_RealWorld eval_results.json.")
    parser.add_argument(
        "--input",
        default=os.path.join(_HERE, "..", "eval_results",
                             "MME_RealWorld_lite", "eval_results.json"),
        help="Path to the eval_results.json to evaluate.",
    )
    parser.add_argument("--api-url", default=os.environ.get(
        "VENUS_URL", "http://v2.open.venus.oa.com/llmproxy/chat/completions"))
    parser.add_argument("--api-key", default=os.environ.get(
        "VENUS_TOKEN", "PVdH7Sfx1SWtdRAKXUlPIcVG@876"))
    parser.add_argument("--api-name", default=os.environ.get(
        "VENUS_MODEL", "gpt-4o-2024-08-06"))
    parser.add_argument("--repetition-penalty", action="store_true")
    parser.add_argument("--pred-source", choices=["answer", "pred_answer"],
                        default="answer",
                        help="Derive the prediction from <answer> in response, "
                             "or from the pre-extracted pred_answer letter.")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only print the judge prompts, do not call the API.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0,
                        help="Only judge the first N samples (0 = all).")
    parser.add_argument("--output", default=None,
                        help="Where to write the per-sample + summary JSON "
                             "(default: <input_stem>_api_eval.json).")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", [])
    if not results:
        print("[ERROR] No 'results' list found in %s" % args.input)
        return

    if args.limit and args.limit > 0:
        results = results[:args.limit]

    questions, preds, gts, n_no_opts = build_inputs(
        results, pred_source=args.pred_source)

    print("=== API-eval of %s ===" % args.input)
    print("=== samples=%d dry_run=%s pred_source=%s ==="
          % (len(results), args.dry_run, args.pred_source))
    if n_no_opts:
        print("[warn] %d items had no parseable options." % n_no_opts)

    correctness = rule_then_api_batch_judge(
        questions, preds, gts,
        api_name=args.api_name, api_max_workers=args.workers,
        repetition_penalty=args.repetition_penalty,
        api_url=args.api_url, api_key=args.api_key,
        debug=args.debug, dry_run=args.dry_run,
    )

    if args.dry_run:
        print("\n[dry-run] Skipping accuracy/comparison (no API call made).")
        return

    api_correct = [bool(c) for c in correctness]
    api_acc = sum(api_correct) / len(api_correct)

    orig_correct = [bool(r.get("is_correct", False)) for r in results]
    orig_acc = sum(orig_correct) / len(orig_correct)

    agree = sum(1 for a, b in zip(api_correct, orig_correct) if a == b)
    api_only_correct = sum(1 for a, b in zip(api_correct, orig_correct) if a and not b)
    api_only_wrong = sum(1 for a, b in zip(api_correct, orig_correct) if (not a) and b)

    print("\n=== Comparison: API judge vs original is_correct ===")
    print("original accuracy : %.2f%% (%d/%d)"
          % (orig_acc * 100, sum(orig_correct), len(results)))
    print("api-judge accuracy: %.2f%% (%d/%d)"
          % (api_acc * 100, sum(api_correct), len(results)))
    print("agree             : %d/%d (%.2f%%)"
          % (agree, len(results), agree / len(results) * 100))
    print("api-correct but orig-wrong (API recovers): %d" % api_only_correct)
    print("api-wrong but orig-correct (API disagrees): %d" % api_only_wrong)

    # Per-category API accuracy (MME reports category / l2_category).
    cat_stats = {}
    for r, c in zip(results, api_correct):
        cat = r.get("category", "unknown")
        d = cat_stats.setdefault(cat, {"correct": 0, "total": 0})
        d["total"] += 1
        if c:
            d["correct"] += 1
    print("\n=== API accuracy by category ===")
    for cat in sorted(cat_stats):
        d = cat_stats[cat]
        print("  %-40s %d/%d = %.2f%%"
              % (cat, d["correct"], d["total"], d["correct"] / d["total"] * 100))
        d["accuracy"] = d["correct"] / d["total"]

    out_results = []
    for r, pred, c in zip(results, preds, api_correct):
        item = dict(r)
        item["api_pred"] = pred
        item["api_correct"] = bool(c)
        out_results.append(item)

    out = {
        "input": os.path.abspath(args.input),
        "api_accuracy": api_acc,
        "original_accuracy": orig_acc,
        "num_samples": len(results),
        "num_agree": agree,
        "num_api_only_correct": api_only_correct,
        "num_api_only_wrong": api_only_wrong,
        "api_category_accuracy": cat_stats,
        "pred_source": args.pred_source,
        "repetition_penalty": args.repetition_penalty,
        "api_name": args.api_name,
        "results": out_results,
    }

    out_path = args.output or (os.path.splitext(args.input)[0] + "_api_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n[written] %s" % out_path)


if __name__ == "__main__":
    main()
