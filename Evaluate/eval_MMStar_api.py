#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MMStar-specific, API-based re-evaluator for a HyLaR ``eval_results*.json`` file
(e.g. ``eval_results/30MMStar/eval_results_updated.json``).

Response format of THIS file
----------------------------
Unlike the corrupted Monet outputs, the HyLaR responses are CLEAN chain-of-thought
traces that end with an explicit answer tag, e.g.::

    "<think>...reasoning...</think>\n<|canvas_start|>...<|canvas_end|>\n
     <think>...</think><answer>D</answer>"

So most samples already carry a clean ``<answer>X</answer>`` letter (and a
pre-extracted ``pred_answer`` field). The options themselves are embedded inside
the ``question`` string as MMStar does::

    "<question text>\nOptions: A: <textA>, B: <textB>, C: <textC>, D: <textD>"

Strategy
--------
  1. Parse the A/B/C/D options out of the ``question``.
  2. Extract the model's chosen letter deterministically:
       * prefer the letter inside the LAST ``<answer>...</answer>`` block;
       * else fall back to the ``pred_answer`` field;
       * if the tag/field holds free-form text (not a bare letter) or is missing,
         send it to the Venus API judge which maps the recovered answer content
         to exactly one option letter (or "none").
     Use ``--force-api`` to judge EVERY sample via the API regardless.
  3. Compare the chosen letter to ``gt_answer`` *deterministically in Python*.
  4. Report overall accuracy plus per-``category`` AND per-``l2_category``
     accuracy, and compare against the file's original ``is_correct``.

Only depends on stdlib + ``requests``.

Usage
-----
    python eval_MMStar_api.py \
        --input ../eval_results/30MMStar/eval_results_updated.json

    # dry-run: print the judge prompts for the ambiguous samples, no network
    python eval_MMStar_api.py --input .../eval_results_updated.json --dry-run

    # force every sample through the API judge
    python eval_MMStar_api.py --input /group/40059/junyangji/emnlplvr/Hylar_my0702/eval_results/30MMStar/eval_results_updated.json --force-api
 python eval_MMStar_api.py --input /group/40059/junyangji/emnlplvr/code/lvr/evaluation/eval_results/LVR_MMStar/eval_results_steps008.json --force-api
python eval_MMStar_api.py --input /group/40059/junyangji/emnlplvr/code/SkiLa/eva/eval_results/SkiLa_MMStar/eval_results.json --force-api
python eval_MMStar_api.py --input /group/40059/junyangji/emnlplvr/code/laser/eva/eval_results/laser_MMStar/eval_results_steps008.json --force-api

Output: ``<input_stem>_api_eval.json`` (override with ``--output``).
"""

import os
import re
import json
import time
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

try:
    import requests  # pip package, not a project import
except Exception:  # noqa: BLE001
    requests = None

LETTERS = ["A", "B", "C", "D"]

# ===========================================================================
# Venus internal LLM proxy config (raw HTTP, OpenAI-shaped payload)
# ===========================================================================
VENUS_URL = os.environ.get("VENUS_URL",
                           "http://v2.open.venus.oa.com/llmproxy/chat/completions")
VENUS_DEFAULT_TOKEN = os.environ.get("VENUS_TOKEN", "PVdH7Sfx1SWtdRAKXUlPIcVG@876")
VENUS_DEFAULT_MODEL = os.environ.get("VENUS_MODEL", "gpt-4o-2024-08-06")
VENUS_MAX_RETRIES = 6
VENUS_RETRY_DELAY = 3


# ===========================================================================
# 1. Parse options out of the MMStar question string
# ===========================================================================
_OPTIONS_SPLIT_RE = re.compile(r"\bOptions?\s*:", re.IGNORECASE)
# Match "X: <text>" where X is A-D, up to (but not including) the next ", Y:" marker.
_OPTION_ITEM_RE = re.compile(
    r"([A-D])\s*[:\.]\s*(.*?)(?=\s*,\s*[A-D]\s*[:\.]|\s*$)",
    re.DOTALL,
)


def split_question_and_options(raw_question):
    """Split a MMStar question into (clean_question, raw_options_substring)."""
    if not raw_question:
        return "", ""
    m = _OPTIONS_SPLIT_RE.search(raw_question)
    if not m:
        return raw_question.strip(), ""
    q = raw_question[:m.start()].strip()
    opts = raw_question[m.end():].strip()
    return q, opts


def get_options_map(item):
    """Return {'A': text, 'B': text, ...} parsed from the question string."""
    raw_question = item.get("question", "") or ""
    _, opts_raw = split_question_and_options(raw_question)
    out = {}
    if not opts_raw:
        return out
    for L, text in _OPTION_ITEM_RE.findall(opts_raw):
        text = text.strip().strip(",").strip()
        if text:
            out[L] = text
    return out


def format_options_block(options_map):
    return "\n".join("%s. %s" % (L, options_map[L]) for L in LETTERS if L in options_map)


def norm_letter(x):
    """Normalize a raw gt/pred answer to a bare option letter A/B/C/D (or '')."""
    if x is None:
        return ""
    s = str(x).strip().upper().strip("()[].: ")
    return s if s in LETTERS else ""


# ===========================================================================
# 2. Deterministic extraction of the chosen letter from the response
# ===========================================================================
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def extract_answer_text(response):
    """Return the content of the LAST <answer>...</answer> block ('' if none)."""
    if not response:
        return ""
    matches = _ANSWER_TAG_RE.findall(response)
    return matches[-1].strip() if matches else ""


def deterministic_letter(response, pred_answer):
    """Try to get a clean A/B/C/D from the <answer> tag, else from pred_answer.

    Returns (letter, needs_api). ``needs_api`` is True when neither source
    yields a bare letter and the sample should be sent to the API judge.
    """
    ans = extract_answer_text(response)
    letter = norm_letter(ans)
    if letter:
        return letter, False
    letter = norm_letter(pred_answer)
    if letter:
        return letter, False
    # Nothing clean; keep the free-form answer text (if any) for the API judge.
    return "", True


# ===========================================================================
# 3. Venus API judge (inlined, self-contained) -- extracts the chosen LETTER
# ===========================================================================
def _venus_chat(sys_prompt, user_prompt, model, api_url, api_key,
                temperature=0.0, max_tokens=8, timeout=120,
                max_retries=VENUS_MAX_RETRIES, debug=False):
    if requests is None:
        raise RuntimeError("`requests` is not installed; cannot call the API.")
    url = api_url or VENUS_URL
    token = api_key or VENUS_DEFAULT_TOKEN
    messages = []
    if sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})
    messages.append({"role": "user", "content": user_prompt})
    payload = {"model": model or VENUS_DEFAULT_MODEL, "messages": messages,
               "max_tokens": max_tokens, "temperature": temperature}
    headers = {"Content-Type": "application/json", "Authorization": "Bearer %s" % token}

    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 429:
                time.sleep(min(15, 3 + attempt * 2))
                last_err = "HTTP 429"
                continue
            if resp.status_code != 200:
                raise RuntimeError("HTTP %s: %s" % (resp.status_code, resp.text[:200]))
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            last_err = "%s: %s" % (type(e).__name__, e)
            if debug:
                print("[venus] attempt %d failed: %s" % (attempt, last_err), flush=True)
            if attempt < max_retries:
                time.sleep(VENUS_RETRY_DELAY * attempt)
    raise RuntimeError("[Venus] failed after %d retries: %s" % (max_retries, last_err))


JUDGE_SYS_PROMPT = (
    "You extract the final answer choice from a multiple-choice visual-question response.\n"
    "\n"
    "The Response is a chain-of-thought trace. It may contain <think>...</think> reasoning,\n"
    "special placeholder tokens (e.g. <|canvas|>, <|canvas_start|>, <|canvas_end|>), and\n"
    "usually ends with an <answer>...</answer> tag. IGNORE the placeholder tokens.\n"
    "\n"
    "Your task:\n"
    "1. Determine the model's FINAL chosen answer. If an <answer>...</answer> tag is present,\n"
    "   its content is authoritative; otherwise use the final concluding statement of the reasoning.\n"
    "2. Map that answer to exactly ONE of the given options A/B/C/D by matching the option's TEXT\n"
    "   meaning. Be tolerant of minor wording/punctuation/casing differences. If the answer already\n"
    "   states a letter that is consistent with its option text, trust that letter.\n"
    "3. Output ONLY the single chosen option letter: A, B, C, or D.\n"
    "   If there is no recoverable answer, or it matches none / more than one option, output: none\n"
    "\n"
    "Output rule: reply with EXACTLY one token, one of: A B C D none. No punctuation, no explanation."
)


def build_judge_user_prompt(question, options_block, response):
    return (
        "Question:\n%s\n\n"
        "Options:\n%s\n\n"
        "Model Response (chain-of-thought; may contain <think> and placeholder tokens):\n%s\n\n"
        "Which single option did the model actually choose? "
        "Reply with exactly one of: A B C D none."
        % (question or "", options_block or "(no options provided)", response or "")
    )


def _parse_letter_reply(reply):
    """Parse the judge reply into a bare letter A/B/C/D or '' (none)."""
    t = (reply or "").strip().upper()
    if not t:
        return ""
    if t.startswith("NONE"):
        return ""
    m = re.search(r"[ABCD]", t)
    return m.group(0) if m else ""


def judge_one(question, options_block, response, api_name, api_url, api_key,
              sample_idx=-1, debug=False, dry_run=False):
    """Return the chosen option letter ('A'/'B'/'C'/'D') or '' (none)."""
    user_prompt = build_judge_user_prompt(question, options_block, response)
    if dry_run:
        print("\n----- [DRY-RUN] Judge Sample %s -----" % sample_idx)
        print("[system]\n%s\n" % JUDGE_SYS_PROMPT)
        print("[user]\n%s\n" % user_prompt)
        return None
    try:
        reply = _venus_chat(JUDGE_SYS_PROMPT, user_prompt, api_name, api_url, api_key,
                            debug=debug)
    except Exception as e:  # noqa: BLE001
        print("[Judge %s] EXCEPTION -> none: %s" % (sample_idx, e))
        return ""
    letter = _parse_letter_reply(reply)
    if debug:
        print("[Judge %s] reply=%r -> %r" % (sample_idx, reply, letter or "none"))
    return letter


# ===========================================================================
# 4. Per-field accuracy helper
# ===========================================================================
def compute_group_accuracy(results, verdicts, field):
    correct = defaultdict(int)
    total = defaultdict(int)
    for r, v in zip(results, verdicts):
        key = str(r.get(field, "unknown"))
        total[key] += 1
        if v:
            correct[key] += 1
    return {
        k: {"correct": correct[k], "total": total[k],
            "accuracy": correct[k] / total[k] if total[k] else 0.0}
        for k in sorted(total)
    }


# ===========================================================================
# 5. Main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description="MMStar (HyLaR) API-based eval_results judge.")
    ap.add_argument("--input", required=True, help="Path to eval_results*.json.")
    ap.add_argument("--api-url", default=VENUS_URL)
    ap.add_argument("--api-key", default=VENUS_DEFAULT_TOKEN)
    ap.add_argument("--api-name", default=VENUS_DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force-api", action="store_true",
                    help="Send EVERY sample through the API judge (ignore clean <answer> letters).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the judge prompts for the samples that need the API; no network.")
    ap.add_argument("--dry-run-n", type=int, default=5)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--output", default=None,
                    help="Output path (default: <input_stem>_api_eval.json).")
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("results", [])
    if not results:
        print("[ERROR] No 'results' list found in %s" % args.input)
        return

    # Assemble per-sample judge inputs (parse options, pre-extract clean letters).
    jobs = []
    for r in results:
        raw_question = r.get("question", "") or ""
        clean_q, _ = split_question_and_options(raw_question)
        opts_map = get_options_map(r)
        letter, needs_api = deterministic_letter(
            r.get("response", "") or "", r.get("pred_answer", ""))
        if args.force_api:
            letter, needs_api = "", True
        jobs.append({
            "question": clean_q or raw_question,
            "options_block": format_options_block(opts_map),
            "response": r.get("response", "") or "",
            "gt_letter": norm_letter(r.get("gt_answer", r.get("answer", ""))),
            "det_letter": letter,
            "needs_api": needs_api,
        })

    n = len(jobs)
    api_idxs = [i for i, j in enumerate(jobs) if j["needs_api"]]
    print("=== MMStar (HyLaR) API-eval of %s ===" % args.input)
    print("=== samples=%d | need_api=%d | api=%s | workers=%d | force_api=%s | dry_run=%s ===" %
          (n, len(api_idxs), args.api_name, args.workers, args.force_api, args.dry_run))

    if args.dry_run:
        shown = api_idxs[:args.dry_run_n] if api_idxs else list(range(min(args.dry_run_n, n)))
        for i in shown:
            j = jobs[i]
            judge_one(j["question"], j["options_block"], j["response"],
                      args.api_name, args.api_url, args.api_key, sample_idx=i, dry_run=True)
        print("\n[dry-run] Printed %d prompt(s); no API call made." % len(shown))
        return

    # Start from deterministic letters; only API-judge the ambiguous ones.
    chosen = [j["det_letter"] for j in jobs]

    def _work(i):
        j = jobs[i]
        return i, judge_one(j["question"], j["options_block"], j["response"],
                            args.api_name, args.api_url, args.api_key,
                            sample_idx=i, debug=args.debug)

    if api_idxs:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            done = 0
            for i, letter in ex.map(_work, api_idxs):
                chosen[i] = letter
                done += 1
                if done % 50 == 0:
                    print("  ... judged %d/%d" % (done, len(api_idxs)), flush=True)
        print("=== API judging done in %.1fs (%d samples) ===" %
              (time.time() - t0, len(api_idxs)))
    else:
        print("=== No sample needed the API judge (all had clean <answer> letters). ===")

    # Deterministic comparison: chosen letter vs ground-truth letter.
    verdicts = [bool(c) and c == j["gt_letter"] for j, c in zip(jobs, chosen)]

    acc = sum(verdicts) / n
    orig = [bool(r.get("is_correct", False)) for r in results]
    orig_acc = sum(orig) / n
    agree = sum(1 for a, b in zip(verdicts, orig) if a == b)
    new_only = sum(1 for a, b in zip(verdicts, orig) if a and not b)
    lost = sum(1 for a, b in zip(verdicts, orig) if (not a) and b)
    none_cnt = sum(1 for c in chosen if not c)

    category_accuracy = compute_group_accuracy(results, verdicts, "category")
    l2_category_accuracy = compute_group_accuracy(results, verdicts, "l2_category")

    print("\n=== Comparison: API judge vs original is_correct ===")
    print("original accuracy : %.2f%% (%d/%d)" % (orig_acc * 100, sum(orig), n))
    print("api-judge accuracy: %.2f%% (%d/%d)" % (acc * 100, sum(verdicts), n))
    print("agree             : %d/%d (%.2f%%)" % (agree, n, agree / n * 100))
    print("api-correct but orig-wrong (recovered): %d" % new_only)
    print("api-wrong but orig-correct (disagree) : %d" % lost)
    print("no-answer-extracted (none)            : %d" % none_cnt)
    print("--- per category ---")
    for cat, s in category_accuracy.items():
        print("  %-24s: %.2f%% (%d/%d)" % (cat, s["accuracy"] * 100, s["correct"], s["total"]))
    print("--- per l2_category ---")
    for cat, s in l2_category_accuracy.items():
        print("  %-40s: %.2f%% (%d/%d)" % (cat, s["accuracy"] * 100, s["correct"], s["total"]))

    out_results = []
    for r, j, c, v in zip(results, jobs, chosen, verdicts):
        item = dict(r)
        item["api_pred_answer"] = c or None
        item["api_used"] = bool(j["needs_api"])
        item["api_correct"] = bool(v)
        out_results.append(item)

    out = {
        "input": os.path.abspath(args.input),
        "api_accuracy": acc,
        "original_accuracy": orig_acc,
        "num_samples": n,
        "num_api_judged": len(api_idxs),
        "num_agree": agree,
        "num_recovered": new_only,
        "num_lost": lost,
        "num_none": none_cnt,
        "category_accuracy": category_accuracy,
        "l2_category_accuracy": l2_category_accuracy,
        "api_name": args.api_name,
        "force_api": args.force_api,
        "results": out_results,
    }
    out_path = args.output or (os.path.splitext(args.input)[0] + "_api_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n[written] %s" % out_path)


if __name__ == "__main__":
    main()
