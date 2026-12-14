#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generic API-judge for eval_results.json files whose options layout differs
from the classic MMVP/MMStar/HRBench cases (which `eval_json_api.py` handles).

This script targets, in particular:
  * HallusionBench/eval_results.json
      options: ["Yes", "No"]                      (list[str], non-letter MCQ)
      gt_answer / pred_answer: "Yes" / "No"       (free text, not a letter)
  * SEEDBench2Plus/eval_results.json
      options: {"A": "...", "B": "...", ...}      (dict, letter -> text)
      gt_answer: "A"                              (letter)
  * BLINK/eval_results.json
      options: {"A": "...", "B": "..."}           (dict, letter -> text)
      gt_answer: "A"                              (letter)

Each result carries `question`, `options`, `gt_answer`, `pred_answer`, `response`.
We build (question, prediction, ground_truth) triples and feed them to the
existing `rule_then_api_batch_judge` (rule pre-check + Venus API judge), the
same judge used by the RL training pipeline and by `eval_json_api.py`.

Usage
-----
    # dry-run (only prints prompts, no API call)
    python eval_json_api_generic.py \
        --input /group/40059/junyangji/emnlplvr/code/qwen25vl/eval_results/Qwen25VL_MMStar/eval_results.json 

    # real Venus API judging
    python eval_json_api_generic.py \
        --input ../eval_results/BLINK_latent_step_16/eval_results.json \
        --api-key <VENUS_TOKEN> --api-url <VENUS_URL> \
        --api-name gpt-4o-2024-11-20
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
_LETTER_RE = re.compile(r"^[A-Ha-h]$")


# ---------------------------------------------------------------------------
# prediction / answer extraction
# ---------------------------------------------------------------------------

def extract_answer(response):
    """Pull the content of the LAST <answer>...</answer> block.

    The model sometimes emits several <answer> tags; the last one is the
    final commitment, so we prefer it over the first.
    """
    if not response:
        return ""
    matches = re.findall(r"<answer>(.*?)</answer>", response, re.DOTALL)
    if matches:
        return matches[-1].strip()
    return ""


# ---------------------------------------------------------------------------
# option-layout normalisation
# ---------------------------------------------------------------------------

def _is_letter(s):
    return isinstance(s, str) and _LETTER_RE.match(s.strip()) is not None


def normalise_options(item):
    """Return (options_text, options_kind, letter_map) for the item.

    - options_text : human-readable "A. foo B. bar ..." style string used in
                     the ground-truth prompt.
    - options_kind : "letter"       -> options are indexed by letters
                                       (dict{A:..}, list with letter gt, or
                                       top-level letter keys, or "Options:"
                                       block embedded in the question)
                     "text"         -> options are free-text choices whose
                                       gt is one of the option strings
                                       (HallusionBench-style Yes/No)
                     "none"         -> we found no options
    - letter_map   : dict letter -> option text  (populated when kind=letter)
    """
    opts = item.get("options")

    # ---- dict: {"A": "...", "B": "..."} ---------------------------------
    if isinstance(opts, dict) and opts:
        pairs = []
        for ch in LETTERS:
            if ch in opts and isinstance(opts[ch], (str, int, float)) \
                    and str(opts[ch]).strip():
                pairs.append((ch, str(opts[ch]).strip()))
        # fall back: also accept lowercase keys
        if not pairs:
            for k in sorted(opts.keys()):
                v = opts[k]
                if isinstance(v, (str, int, float)) and str(v).strip():
                    pairs.append((str(k).upper(), str(v).strip()))
        if pairs:
            text = " ".join("%s. %s" % (ch, txt) for ch, txt in pairs)
            return text, "letter", dict(pairs)

    # ---- list / tuple ---------------------------------------------------
    if isinstance(opts, (list, tuple)) and len(opts) > 0:
        gt = str(item.get("gt_answer", "")).strip()
        # if the gt is a single letter, treat as letter-indexed options
        if _is_letter(gt):
            pairs = []
            for i, o in enumerate(opts):
                if i >= len(LETTERS):
                    break
                pairs.append((LETTERS[i], str(o).strip()))
            text = " ".join("%s. %s" % (ch, txt) for ch, txt in pairs)
            return text, "letter", dict(pairs)
        # otherwise: free-text options (HallusionBench Yes/No)
        text = " / ".join(str(o).strip() for o in opts)
        return text, "text", {}

    # ---- string ---------------------------------------------------------
    if isinstance(opts, str) and opts.strip():
        return opts.strip(), "letter", {}

    # ---- top-level letter keys on the item ------------------------------
    found = [(ch, item[ch]) for ch in LETTERS
             if ch in item and isinstance(item.get(ch), str) and item[ch].strip()]
    if found:
        text = " ".join("%s. %s" % (ch, txt) for ch, txt in found)
        return text, "letter", dict(found)

    # ---- "Options: A: ..., B: ..." embedded in the question -------------
    q = item.get("question", "") or ""
    m = re.search(r"(?:Options?|Choices?)\s*:\s*(.*)", q, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip(), "letter", {}

    return "", "none", {}


# ---------------------------------------------------------------------------
# ground-truth prompt construction
# ---------------------------------------------------------------------------

def build_gt(options_text, options_kind, letter_map, gt_answer):
    """Compose the ground-truth string shown to the API judge.

    We want the judge to see (a) the option list and (b) the correct answer
    expressed in a way that is unambiguous. For letter-indexed options we
    also spell out the mapped option text so the judge can accept either
    the letter or the free-text form.
    """
    gt_answer = str(gt_answer).strip()

    if options_kind == "letter":
        gt_letter = gt_answer.upper() if _is_letter(gt_answer) else gt_answer
        gt_text = letter_map.get(gt_letter, "")
        if gt_text:
            return "Options: %s. Correct answer: %s. %s" % (
                options_text, gt_letter, gt_text)
        return "Options: %s. Correct answer: %s." % (options_text, gt_answer)

    if options_kind == "text":
        return "Options: %s. Correct answer: %s." % (options_text, gt_answer)

    # no options detected -> just hand the plain gt to the judge
    return gt_answer


# ---------------------------------------------------------------------------
# main builder
# ---------------------------------------------------------------------------

def build_inputs(results, pred_source="answer"):
    """Return (questions, preds, gts, kind_counts) for the API judge."""
    questions, preds, gts = [], [], []
    kind_counts = {"letter": 0, "text": 0, "none": 0}

    for r in results:
        question = r.get("question", "") or ""
        gt_answer = r.get("gt_answer", r.get("gt_raw", ""))
        pred_answer = r.get("pred_answer", "")
        response = r.get("response", "")

        opt_text, kind, letter_map = normalise_options(r)
        kind_counts[kind] += 1

        if pred_source == "pred_answer":
            pred = str(pred_answer).strip()
        else:  # "answer"
            pred = extract_answer(response) or str(pred_answer).strip()

        gt = build_gt(opt_text, kind, letter_map, gt_answer)

        questions.append(question)
        preds.append(pred)
        gts.append(gt)

    return questions, preds, gts, kind_counts


# ---------------------------------------------------------------------------
# per-file driver
# ---------------------------------------------------------------------------

def process_one_file(input_path, args):
    print("\n" + "#" * 90)
    print("# input: %s" % input_path)
    print("#" * 90)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", [])
    if not results:
        print("[ERROR] No 'results' list in %s" % input_path)
        return

    questions, preds, gts, kind_counts = build_inputs(
        results, pred_source=args.pred_source)

    print("=== samples=%d dry_run=%s pred_source=%s ===" %
          (len(results), args.dry_run, args.pred_source))
    print("=== option-kind detection: %s ===" % kind_counts)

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
    print("api-correct but orig-wrong (API recovers) : %d" % api_only_correct)
    print("api-wrong but orig-correct (API disagrees): %d" % api_only_wrong)

    out_results = []
    for r, pred, c in zip(results, preds, api_correct):
        item = dict(r)
        item["api_pred"] = pred
        item["api_correct"] = bool(c)
        out_results.append(item)

    out = {
        "input": os.path.abspath(input_path),
        "api_accuracy": api_acc,
        "original_accuracy": orig_acc,
        "num_samples": len(results),
        "num_agree": agree,
        "num_api_only_correct": api_only_correct,
        "num_api_only_wrong": api_only_wrong,
        "option_kind_detection": kind_counts,
        "pred_source": args.pred_source,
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
        description="Generic API-judge for HallusionBench / SEEDBench2Plus / BLINK "
                    "eval_results.json files.")
    parser.add_argument("--input", action="append", default=None,
                        help="Path(s) to eval_results.json. Repeat --input to "
                             "evaluate several files in one run.")
    parser.add_argument("--api-url", default=os.environ.get(
        "VENUS_URL", "http://v2.open.venus.oa.com/llmproxy/chat/completions"))
    parser.add_argument("--api-key", default=os.environ.get(
        "VENUS_TOKEN", "PVdH7Sfx1SWtdRAKXUlPIcVG@876"))
    parser.add_argument("--api-name", default=os.environ.get(
        "VENUS_MODEL", "gpt-4o-2024-08-06"))
    parser.add_argument("--repetition-penalty", action="store_true")
    parser.add_argument("--pred-source", choices=["answer", "pred_answer"],
                        default="answer",
                        help="Derive prediction from <answer> in response "
                             "(default) or from the pre-extracted pred_answer.")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only print the judge prompts; do not call the API.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", default=None,
                        help="Explicit output path. Only meaningful when a "
                             "single --input is given; otherwise each input "
                             "writes to <stem>_api_eval.json next to it.")
    args = parser.parse_args()

    if not args.input:
        # default: the three files the user asked about
        base = os.path.join(_HERE, "..", "eval_results")
        args.input = [
            os.path.join(base, "HallusionBench_latent_step_16", "eval_results.json"),
            os.path.join(base, "SEEDBench2Plus_latent_step_16", "eval_results.json"),
            os.path.join(base, "BLINK_latent_step_16", "eval_results.json"),
        ]

    if args.output and len(args.input) > 1:
        print("[warn] --output is ignored when multiple --input files are given.")
        args.output = None

    for path in args.input:
        if not os.path.exists(path):
            print("[skip] not found: %s" % path)
            continue
        process_one_file(path, args)


if __name__ == "__main__":
    main()
