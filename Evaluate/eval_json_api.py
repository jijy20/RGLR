#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate an `eval_results.json` file (MMVP / MMStar / HRBench / ...) with the
standalone Venus API judge.

This reuses the self-contained API-evaluation logic from `eval_api_demo.py`
(NO imports from other project folders). It mirrors the rule-then-API judge
used by `RL/examples/depo_train_h_causal.sh`, but applies it to a finished
benchmark result file instead of to RL rollouts.

Each result file has a top-level `results` list. The option layout differs
across benchmarks, so `build_inputs()` auto-detects it:
  * 30MMVP    : `options` = "(a) Open (b) Closed", `gt_raw`="(a)", `gt_answer`="A"
  * 30MMStar  : options embedded in `question` ("Options: A: ..., B: ..."),
                `gt_answer` = "A"
  * HRBench   : options as separate top-level keys `A`/`B`/`C`/`D`,
                `gt_answer` = "A"

For every sample we:
  1. Extract the free-form prediction from `response`'s <answer>...</answer>
     (falls back to `pred_answer` when there is no answer tag / it is garbage).
  2. Build the ground truth as:  OPTIONS + " Correct answer: <gt_answer>."
     (For MCQ the API must see the options to map free text to the option.)
  3. Run rule_then_api_batch_judge() (rule pre-check, then Venus API judge).
  4. Report API accuracy and compare it with the file's original `is_correct`.
  5. Write <input_stem>_api_eval.json with per-sample api_correct + summary.

Usage:
    # dry-run: only print the judge prompts, no network
    python eval_json_api.py --input /group/40059/junyangji/emnlplvr/code/laser/eva/eval_results/laser_HRBench8k/eval_results_steps008.json
    python eval_json_api.py --input /group/40059/junyangji/emnlplvr/code/qwen25vl/eval_results/Qwen25VL_vstar_bench/eval_results.json
    python eval_json_api.py --input ../eval_results/8k_95_rl_HRBench/eval_results.json --dry-run

    # real Venus API judging
    python eval_json_api.py --input ../eval_results/30MMVP/eval_results.json \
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

LETTERS = "ABCDEFG"


def extract_answer(response):
    """Pull the content of the first <answer>...</answer> block."""
    if not response:
        return ""
    m = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
    if m:
        return m.group(1).strip()
    # No answer tag -> let the caller fall back to `pred_answer`.
    return ""


def get_options_and_clean_question(item, remove_options_from_question=True):
    """Auto-detect where the MCQ options live and return (options_text, question, source).

    Supports three layouts (priority order):
      (1) explicit `options` field (str or list)            -> source "options_field"
      (2) separate top-level keys A/B/C/D/...               -> source "letter_keys"
      (3) options embedded in the question as
          "Options: A: ..., B: ..."  or  "Choices: ..."     -> source "in_question"
    When the options are embedded in (3) we strip them from the question to
    avoid duplication (move them into the ground truth instead).
    If nothing is found, returns ("", question, "none").
    """
    question = item.get("question", "") or ""
    opts = item.get("options")

    # (1) explicit options field
    if isinstance(opts, str) and opts.strip():
        return opts.strip(), question, "options_field"
    if isinstance(opts, (list, tuple)):
        return " ".join(str(o) for o in opts).strip(), question, "options_field"

    # (2) separate letter keys at the top level of the item
    found = [(ch, item[ch]) for ch in LETTERS
             if ch in item and isinstance(item.get(ch), str) and item[ch].strip()]
    if found:
        opt_text = " ".join("%s. %s" % (ch, txt) for ch, txt in found)
        return opt_text, question, "letter_keys"

    # (3) options embedded in the question text ("Options: ..." or "Choices: ...")
    m = re.search(r"((?:Options?|Choices?)\s*:\s*)(.*)", question, re.DOTALL | re.IGNORECASE)
    if m:
        opt_text = m.group(2).strip()
        if remove_options_from_question:
            question = question[:m.start()].strip()
        return opt_text, question, "in_question"

    return "", question, "none"


def parse_options(text):
    """Extract MCQ options from a raw question text.

    Handles the multi-line ``(A) rubber\\n(B) cotton\\n...`` layout used by
    VStarBench (options are NOT prefixed with "Options:" there). Returns
    (options_text, question_text). Returns ("", text) when no option lines
    are found.
    """
    if not text:
        return "", ""
    lines = text.split("\n")
    opt_re = re.compile(r"^\s*\(?([A-G])\)?[.:\s]\s*(.+)$")
    opt_lines = []
    q_end = len(lines)
    for i, ln in enumerate(lines):
        m = opt_re.match(ln.strip())
        if m:
            opt_lines.append((m.group(1), m.group(2).strip()))
            q_end = i
        elif opt_lines:
            # first non-option line after the block ends the options
            break
    if opt_lines:
        opt_text = " ".join("%s. %s" % (ch, txt) for ch, txt in opt_lines)
        q_text = "\n".join(lines[:q_end]).strip()
        return opt_text, q_text
    return "", text


def load_dataset(path):
    """Load a source dataset (jsonl or json) and return {str(id): question_text}.

    Used to recover the MCQ options for benchmarks (e.g. VStarBench) whose
    result file omits the question/options. Joins later by the result's `idx`.
    Only plain file IO — no cross-folder imports.
    """
    if not path or not os.path.exists(path):
        return {}
    out = {}
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    it = json.loads(line)
                except ValueError:
                    continue
                qid = it.get("question_id", it.get("idx", it.get("id")))
                text = it.get("text", it.get("question", ""))
                if qid is not None and text:
                    out[str(qid)] = text
    else:
        try:
            d = json.load(open(path, "r", encoding="utf-8"))
        except ValueError:
            return {}
        lst = d if isinstance(d, list) else d.get("results", d.get("data", []))
        for it in lst:
            qid = it.get("question_id", it.get("idx", it.get("id")))
            text = it.get("text", it.get("question", ""))
            if qid is not None and text:
                out[str(qid)] = text
    return out


def build_gt(options_text, gt_answer):
    """Build the ground-truth string the API judge will see."""
    gt_answer = str(gt_answer).strip()
    if options_text:
        return "Options: %s. Correct answer: %s." % (options_text, gt_answer)
    return gt_answer


def build_inputs(results, include_options=True, pred_source="answer", dataset_map=None):
    """Return (questions, preds, gts, src_counts) built from the benchmark results.

    `pred_source`:
        "answer"     -> extract <answer> from `response` (fallback pred_answer)
        "pred_answer"-> use the pre-extracted `pred_answer` letter directly
    `dataset_map`:
        optional {str(id): question_text} recovered from the source dataset
        (see load_dataset). Used as a fallback when a result item carries no
        options of its own (e.g. VStarBench), joined by the result's `idx`.
    """
    questions, preds, gts = [], [], []
    src_counts = {"options_field": 0, "letter_keys": 0, "in_question": 0,
                  "dataset": 0, "none": 0}
    for r in results:
        opt_text, question, src = get_options_and_clean_question(
            r, remove_options_from_question=True)

        # (4) fall back to the source dataset joined by `idx` (VStarBench-style)
        if not opt_text and dataset_map is not None:
            idx = r.get("idx")
            if idx is not None:
                txt = dataset_map.get(str(idx))
                if txt:
                    opt_text, question = parse_options(txt)
                    if opt_text:
                        src = "dataset"

        src_counts[src] += 1

        gt_answer = r.get("gt_answer", r.get("gt_raw", ""))
        response = r.get("response", "")
        pred_answer = r.get("pred_answer", "")

        if pred_source == "pred_answer":
            pred = str(pred_answer).strip()
        else:
            pred = extract_answer(response) or str(pred_answer).strip()

        if include_options:
            gt = build_gt(opt_text, gt_answer)
        else:
            gt = str(gt_answer)

        questions.append(question)
        preds.append(pred)
        gts.append(gt)
    return questions, preds, gts, src_counts


def main():
    parser = argparse.ArgumentParser(description="API-judge an eval_results.json file.")
    parser.add_argument(
        "--input",
        default=os.path.join(_HERE, "..", "eval_results", "30MMVP", "eval_results.json"),
        help="Path to the eval_results.json to evaluate.",
    )
    parser.add_argument("--api-url", default=os.environ.get("VENUS_URL",
                        "http://v2.open.venus.oa.com/llmproxy/chat/completions"))
    parser.add_argument("--api-key", default=os.environ.get("VENUS_TOKEN",
                        "PVdH7Sfx1SWtdRAKXUlPIcVG@876"))
    parser.add_argument("--api-name", default=os.environ.get("VENUS_MODEL", "gpt-4o-2024-08-06"))
    parser.add_argument("--repetition-penalty", action="store_true")
    parser.add_argument("--pred-source", choices=["answer", "pred_answer"], default="answer",
                        help="How to derive the prediction: from <answer> in response, or pred_answer.")
    parser.add_argument("--include-options", action="store_true", default=True,
                        help="Append the MCQ options to the ground truth (default on).")
    parser.add_argument("--no-include-options", dest="include_options", action="store_false")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only print the judge prompts, do not call the API.")
    parser.add_argument("--dataset", default="auto",
                        help="Source dataset to join options by idx. "
                             "'auto'=use data_path inside the json, "
                             "'none'=disable, or an explicit .jsonl/.json path.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", default=None,
                        help="Where to write the per-sample + summary JSON (default: <input_stem>_api_eval.json).")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", [])
    if not results:
        print("[ERROR] No 'results' list found in %s" % args.input)
        return

    # Recover MCQ options from the source dataset when the result file omits them
    # (e.g. VStarBench). Joined later by the result's `idx`.
    dataset_map = None
    if args.dataset != "none":
        dp = args.dataset if args.dataset not in ("auto", None) else data.get("data_path")
        if dp:
            dataset_map = load_dataset(dp)
            if dataset_map:
                print("=== loaded source dataset options: %s (%d entries) ==="
                      % (dp, len(dataset_map)))
            else:
                print("[warn] dataset '%s' not found / empty; options fall back to gt letter only"
                      % dp)

    questions, preds, gts, src_counts = build_inputs(
        results, include_options=args.include_options, pred_source=args.pred_source,
        dataset_map=dataset_map)

    print("=== API-eval of %s ===" % args.input)
    print("=== samples=%d dry_run=%s include_options=%s pred_source=%s ==="
          % (len(results), args.dry_run, args.include_options, args.pred_source))
    print("=== option-source detection: %s ===" % src_counts)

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
    print("original accuracy : %.2f%% (%d/%d)" % (orig_acc * 100, sum(orig_correct), len(results)))
    print("api-judge accuracy: %.2f%% (%d/%d)" % (api_acc * 100, sum(api_correct), len(results)))
    print("agree             : %d/%d (%.2f%%)" % (agree, len(results), agree / len(results) * 100))
    print("api-correct but orig-wrong (API recovers): %d" % api_only_correct)
    print("api-wrong but orig-correct (API disagrees): %d" % api_only_wrong)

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
        "option_source_detection": src_counts,
        "include_options": args.include_options,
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
