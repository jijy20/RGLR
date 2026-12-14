#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Standalone API-evaluation demo (NO cross-folder imports).

This file mirrors the API-judge evaluation path used by the RL training
script `RL/examples/depo_train_h_causal.sh`, which configures verl with:

    worker.rule_based_judge.judge_function = .../hylar_reward_function.py:rule_then_api_batch_judge
    worker.rule_based_judge.api_name  = gpt-4o-2024-11-20
    worker.rule_based_judge.api_url   = http://v2.open.venus.oa.com/llmproxy/chat/completions
    worker.rule_based_judge.api_key   = <VENUS_TOKEN>

Pipeline (identical to the original, but everything is inlined here so we
do NOT import from `tools/` or `examples/reward_function/`):

    1. rule_then_api_batch_judge()
         a. Rule-based pre-check: a fast regex/exact match between the model
            prediction and the ground truth (`extract_and_check`).
         b. For every sample the rule could NOT confirm correct, call the
            Venus LLM judge through a raw HTTP request (`_venus_chat`) that
            returns 'yes'/'no' (or '1'/'0'/'-1' when repetition_penalty is on).
         c. Merge rule + API results into a single correctness list.
    2. compute_score_w_prev_correctness()
         Combine the pre-computed correctness with a format reward and an
         optional repetition penalty to produce a final reward score.

Run:
    python eval_api_demo.py                # calls real Venus API (needs a token)
    python eval_api_demo.py --dry-run      # only prints the judge prompts, no network
    python eval_api_demo.py --api-key XXX  # override the Venus token
"""

import os
import re
import sys
import time
import json
import argparse
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests  # third-party, but a pip package -- not a project-folder import

# ===========================================================================
# 0. Venus internal LLM proxy config (raw HTTP, NOT the OpenAI SDK)
#    Mirrors tools/custom_api.py::_venus_chat. The gateway path does not
#    follow the OpenAI "/v1" convention, so we talk to it directly.
# ===========================================================================
VENUS_URL = "http://v2.open.venus.oa.com/llmproxy/chat/completions"
VENUS_DEFAULT_TOKEN = os.environ.get("VENUS_TOKEN", "PVdH7Sfx1SWtdRAKXUlPIcVG@876")
VENUS_DEFAULT_MODEL = os.environ.get("VENUS_MODEL", "kimi-k2.6-external")
VENUS_MAX_RETRIES = 6
VENUS_RETRY_DELAY = 3


def _is_venus_url(api_url):
    return bool(api_url) and "venus" in api_url.lower()


def _mask_token(token):
    if not token:
        return "<empty>"
    return token[:4] + "..." + token[-4:] if len(token) > 8 else "***"


def _venus_chat(sys_prompt, user_prompt, model=None, api_url=None, api_key=None,
                temperature=0.1, max_tokens=2048, timeout=120,
                max_retries=VENUS_MAX_RETRIES, debug=False):
    """Raw HTTP call to the Venus llmproxy, OpenAI-shaped payload/response.
    Returns the reply content string, or raises on total failure."""
    url = api_url or VENUS_URL
    token = api_key or VENUS_DEFAULT_TOKEN
    messages = []
    if sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})
    messages.append({"role": "user", "content": user_prompt})
    payload = {
        "model": model or VENUS_DEFAULT_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}

    if debug:
        print(f"[DEMO][venus/req] url={url} model={payload['model']} "
              f"token={_mask_token(token)} sys_len={len(sys_prompt or '')} "
              f"user_len={len(user_prompt)} temperature={temperature}", flush=True)

    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.time()
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            dt = time.time() - t0
            if resp.status_code == 429:
                wait = min(15, 3 + attempt * 2)
                last_err = f"HTTP 429: {resp.text[:200]}"
                if debug:
                    print(f"[DEMO][venus/resp] attempt={attempt} status=429 "
                          f"latency={dt:.2f}s -> retrying in {wait}s", flush=True)
                time.sleep(wait)
                continue
            if resp.status_code != 200:
                if debug:
                    print(f"[DEMO][venus/resp] attempt={attempt} status={resp.status_code} "
                          f"latency={dt:.2f}s body={resp.text[:300]}", flush=True)
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            content = resp.json()["choices"][0]["message"]["content"]
            if debug:
                print(f"[DEMO][venus/resp] attempt={attempt} status=200 latency={dt:.2f}s "
                      f"reply_len={len(content)} reply='{content[:200]}'", flush=True)
            return content
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            if debug:
                print(f"[DEMO][venus/resp] attempt={attempt} EXCEPTION: {last_err}", flush=True)
            if attempt < max_retries:
                time.sleep(VENUS_RETRY_DELAY * attempt)
    raise RuntimeError(f"[Venus] LLM call failed after {max_retries} retries: {last_err}")


# ===========================================================================
# 1. Rule-based helpers (self-contained, only stdlib `re` / `collections`)
#    Mirrors the format/repetition checkers in hylar_reward_function.py.
# ===========================================================================

# Strict format regex:
# <think>...</think> + one or more (<|canvas_start|><canvas><|canvas_end|><think>...</think>) + <answer>...</answer>
STRICT_FORMAT_RE = re.compile(
    r'^\s*<think>.*?</think>'
    r'(\s*<\|canvas_start\|><canvas><\|canvas_end\|>\s*<think>.*?</think>)+'
    r'\s*<answer>.*?</answer>\s*$',
    re.DOTALL,
)


def format_reward(predict: str) -> float:
    """Return 1.0 if *predict* matches the strict think-canvas-answer format."""
    if STRICT_FORMAT_RE.match(predict):
        return 1.0
    return 0.0


def has_answer_tag(predict: str) -> bool:
    """True iff *predict* contains a non-empty <answer>...</answer> block."""
    m = re.search(r"<answer>(.*?)</answer>", predict, re.DOTALL)
    return bool(m and m.group(1).strip())


def compute_char_level_repetition(text: str, sub_len: int = 8) -> float:
    """Character-level degenerate-repetition detector (catches no-space token spam)."""
    n = len(text)
    if n < sub_len * 4:
        return 0.0
    grams = [text[i:i + sub_len] for i in range(n - sub_len + 1)]
    if not grams:
        return 0.0
    counts = Counter(grams)
    _, top_count = counts.most_common(1)[0]
    coverage = min((top_count * sub_len) / n, 1.0)
    unique_ratio = len(counts) / len(grams)
    diversity_rep = 1.0 - unique_ratio
    return min(max(coverage, diversity_rep), 1.0)


def compute_repetition_penalty(text: str, ngram_size: int = 4, window_size: int = 50) -> float:
    """Detect repetition in *text* and return a score in [0, 1]."""
    clean_text = re.sub(r"<\|.*?\|>", " ", text)
    clean_text = re.sub(r"</?(?:think|answer)>", " ", clean_text)
    tokens = clean_text.split()
    char_rep_rate = compute_char_level_repetition(clean_text)

    if len(tokens) < ngram_size + 1:
        return min(char_rep_rate, 1.0)

    ngrams = [tuple(tokens[i:i + ngram_size]) for i in range(len(tokens) - ngram_size + 1)]
    ngram_rep_rate = 1.0 - len(set(ngrams)) / len(ngrams) if ngrams else 0.0

    max_consecutive_ratio = 0.0
    if len(tokens) >= window_size * 2:
        for ws in [window_size, window_size // 2]:
            if ws < 5:
                continue
            for i in range(len(tokens) - ws * 2 + 1):
                block_a = " ".join(tokens[i:i + ws])
                block_b = " ".join(tokens[i + ws:i + ws * 2])
                if block_a == block_b:
                    repeat_count = 2
                    pos = i + ws * 2
                    while pos + ws <= len(tokens):
                        if " ".join(tokens[pos:pos + ws]) == block_a:
                            repeat_count += 1
                            pos += ws
                        else:
                            break
                    max_consecutive_ratio = max(max_consecutive_ratio, repeat_count * ws / len(tokens))

    lines = [l.strip() for l in text.split('\n') if l.strip() and len(l.strip()) > 10]
    line_rep_rate = 1.0 - len(set(lines)) / len(lines) if len(lines) > 2 else 0.0

    return min(max(ngram_rep_rate, max_consecutive_ratio, line_rep_rate, char_rep_rate), 1.0)


# ---- Rule-based answer extraction & grading -----------------------------
# The original code relies on `mathruler.grader.grade_answer` (a pip package).
# We keep it optional so this demo stays self-contained: if mathruler is not
# installed we fall back to a simple normalized string comparison.
try:
    from mathruler.grader import extract_boxed_content, grade_answer  # type: ignore
    _HAS_MATHRULER = True
except Exception:  # noqa: BLE001
    _HAS_MATHRULER = False

    def _normalize(s):
        s = s.strip().lower()
        s = re.sub(r"\s+", " ", s)
        s = s.strip(".").strip()
        return s

    def extract_boxed_content(text):
        m = re.search(r"\\boxed\{(.*?)\}", text, re.DOTALL)
        return m.group(1).strip() if m else text.strip()

    def grade_answer(pred, gt, strict=False):
        if not pred or not gt:
            return False
        return _normalize(pred) == _normalize(gt)


def extract_and_check(predict: str, ground_truth: str):
    """Rule-based answer extraction and grading. Returns True/False."""
    answer_match = re.search(r"<answer>(.*?)</answer>", predict, re.DOTALL)
    answer = answer_match.group(1).strip() if answer_match else "None"
    return bool(grade_answer(answer, ground_truth))


# ===========================================================================
# 2. API judge (self-contained): prompt builder + caller + batch runner
#    Mirrors tools/api_judge.py.
# ===========================================================================

def judge_wrap_fn(pred, gt, question, repetition_penalty=False):
    if not repetition_penalty:
        sys_prompt = (
            "You are a strict and objective answer judge. Your sole task is to determine if the model's predicted answer matches the ground-truth answer based on the question provided.\n"
            "Important Rules:\n"
            "1. **Absolute Truth**: The Ground Truth Answer is the ONLY standard. Even if you think it is factually incorrect, you must judge based on it. Do not introduce your own knowledge.\n"
            "2. **Multiple Choice**: If the ground truth is an option (e.g., 'A' or 'A. Text'), the prediction is correct if it contains the same option letter OR the exact content of that option.\n"
            "3. **Numeric/Format**: Ignore case, punctuation, and minor formatting differences. Numeric values must be equivalent (e.g., 1.0 = 1).\n"
            "4. **Key Information**: If the ground truth is a long sentence or phrase, the prediction is correct if it captures the essential key information required by the question and ground truth.\n"
            "Output only 'yes' or 'no'."
        )
        user_prompt = (
            f"Question: {question if question is not None else ''}\n"
            f"Ground Truth Answer: {gt if gt is not None else ''}\n"
            f"Predicted Answer: {pred if pred is not None else ''}\n"
            "Judge: Does the predicted answer match the ground truth? Reply 'yes' or 'no'."
        )
    else:
        sys_prompt = (
            "You are a strict answer judge. Given the question, a model's predicted answer, and the ground-truth answer, you should:\n"
            "1. Determine if the prediction is correct. Consider semantic equivalence, case/format variations, "
            "and numeric equivalence if applicable. If the prediction is correct, reply with '1'.\n"
            "2. If the prediction is incorrect, then determine if the prediction contains repeatedly illogical contents. "
            "If the prediction doesn't contain such contents, reply with '0'. Else, reply with '-1'.\n"
            "Remember, you are only allowed to output '1', '0', or '-1', do not output anything else."
        )
        user_prompt = (
            f"Question: {question if question is not None else ''}\n\n"
            f"Ground Truth Answer: {gt if gt is not None else ''}\n\n"
            f"Predicted Answer (Check for garbled text/repetition FIRST, then judge correctness):\n{pred if pred is not None else ''}\n\n"
            "Your output (only '1' or '0'): "
        )
    return sys_prompt, user_prompt


def _api_call_wrapper(api_name, pred, gt, question, dataset_name, client=None,
                      api_kwargs=None, repetition_penalty=False, sample_idx=-1,
                      api_url=None, api_key=None, debug=False, dry_run=False):
    """Execute API-based judging with retries. Returns 1.0 / 0.0 / None."""
    if pred is None or gt is None or str(pred).strip() == "":
        print(f"[Judge Sample {sample_idx}] INCORRECT - Empty prediction or ground truth")
        return 0.0

    if debug:
        print(f"[DEMO][judge sample={sample_idx}] question={str(question)[:150]!r} "
              f"gt={str(gt)[:100]!r} pred={str(pred)[:150]!r}", flush=True)

    if dry_run:
        sys_prompt, user_prompt = judge_wrap_fn(pred, gt, question, repetition_penalty)
        print(f"\n----- [DRY-RUN] Judge Sample {sample_idx} -----")
        print(f"[system]\n{sys_prompt}\n")
        print(f"[user]\n{user_prompt}\n")
        return None

    attempts = 500
    for atpt in range(attempts):
        try:
            sys_prompt, user_prompt = judge_wrap_fn(pred, gt, question, repetition_penalty)
            final_api_kwargs = dict(api_kwargs) if api_kwargs else {}
            if 'temperature' not in final_api_kwargs:
                final_api_kwargs['temperature'] = 0.1

            # Venus: raw HTTP (bypasses the OpenAI SDK). This demo only wires
            # the Venus path; mirror get_api_response()'s branching if needed.
            use_venus = _is_venus_url(api_url)
            if use_venus:
                response = _venus_chat(
                    sys_prompt, user_prompt, model=api_name,
                    api_url=api_url, api_key=api_key,
                    temperature=final_api_kwargs.get('temperature', 0.1),
                    debug=debug,
                )
            else:
                raise RuntimeError("This demo only implements the Venus raw-HTTP path.")

            if response and isinstance(response, str) and response.strip():
                t = response.strip().lower()
                if not repetition_penalty:
                    if "yes" in t and "no" not in t:
                        if debug:
                            print(f"[DEMO][judge sample={sample_idx}] SCORE=1.0 (yes) "
                                  f"full={response[:300]!r}", flush=True)
                        return 1.0
                    if "no" in t and "yes" not in t:
                        if debug:
                            print(f"[DEMO][judge sample={sample_idx}] SCORE=0.0 (no) "
                                  f"full={response[:300]!r}", flush=True)
                        return 0.0
                    if debug:
                        print(f"[DEMO][judge sample={sample_idx}] SCORE=0.0 (ambiguous) "
                              f"full={response[:300]!r}", flush=True)
                    return 0.0
                else:
                    if "-1" in t:
                        if debug:
                            print(f"[DEMO][judge sample={sample_idx}] SCORE=0.0 (-1) "
                                  f"full={response[:300]!r}", flush=True)
                        return 0.0
                    elif "1" in t and "0" not in t:
                        if debug:
                            print(f"[DEMO][judge sample={sample_idx}] SCORE=1.0 "
                                  f"full={response[:300]!r}", flush=True)
                        return 1.0
                    elif "0" in t and "1" not in t:
                        if debug:
                            print(f"[DEMO][judge sample={sample_idx}] SCORE=0.0 "
                                  f"full={response[:300]!r}", flush=True)
                        return 0.0
                    if debug:
                        print(f"[DEMO][judge sample={sample_idx}] SCORE=0.0 (invalid) "
                              f"full={response[:300]!r}", flush=True)
                    return 0.0

            print(f"[Judge Sample {sample_idx}] Retry {atpt+1}/{attempts} - Empty/invalid response")
            continue
        except Exception as e:
            print(f"[Judge Sample {sample_idx}] Retry {atpt+1}/{attempts} - Exception: {e}")
            if atpt == attempts - 1:
                traceback.print_exc()
            continue

    print(f"[Judge Sample {sample_idx}] FAILED - All {attempts} attempts exhausted")
    return None


def api_batch_judge(questions, preds, gts, *, api_name=VENUS_DEFAULT_MODEL,
                    api_max_workers=32, api_kwargs=None, client=None,
                    dataset_name="", repetition_penalty=False, api_url=None,
                    api_key=None, debug=False, dry_run=False):
    """Batch API-based judging with parallel workers (ThreadPoolExecutor)."""
    start_time = time.time()
    if not (len(questions) == len(preds) == len(gts)):
        raise ValueError("Length mismatch: questions, preds, gts must be equal length.")
    n = len(preds)
    results = [0.0] * n
    max_workers = int(os.environ.get("API_JUDGE_WORKERS", api_max_workers))

    print(f"\n{'='*80}")
    print(f"[API Batch Judge] Starting judgment for {n} samples using API '{api_name}'")
    print(f"[API Batch Judge] Max workers: {max_workers}, Repetition penalty: {repetition_penalty}")
    if debug:
        print(f"[DEMO][api_batch_judge] api_url={api_url} debug=on")
    print(f"{'='*80}\n")

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = []
        for i in range(n):
            fut = ex.submit(
                _api_call_wrapper, api_name, preds[i], gts[i], questions[i],
                dataset_name, client=client, api_kwargs=api_kwargs,
                repetition_penalty=repetition_penalty, sample_idx=i,
                api_url=api_url, api_key=api_key, debug=debug, dry_run=dry_run,
            )
            futs.append((i, fut))
        for i, fut in futs:
            try:
                r = fut.result()
                results[i] = 0.0 if r is None else float(r)
            except Exception as e:
                traceback.print_exc()
                print(f"[Judge Sample {i}] EXCEPTION -> incorrect: {e}")
                results[i] = 0.0

    end_time = time.time()
    correct_count = sum(1 for r in results if r == 1.0)
    accuracy = correct_count / n if n > 0 else 0.0
    print(f"\n{'='*80}")
    print(f"[API Batch Judge] Completed in {end_time - start_time:.2f}s")
    print(f"[API Batch Judge] Results: {correct_count} correct | {n - correct_count} incorrect")
    print(f"[API Batch Judge] Accuracy: {accuracy:.2%} ({correct_count}/{n})")
    print(f"{'='*80}\n")
    return results


# ===========================================================================
# 3. Orchestrator: rule-based first, then API judge for the rest
#    Mirrors hylar_reward_function.py::rule_then_api_batch_judge.
# ===========================================================================

def rule_then_api_batch_judge(questions, preds, gts, *, api_name=VENUS_DEFAULT_MODEL,
                              api_max_workers=32, api_kwargs=None, client=None,
                              dataset_name="", repetition_penalty=False,
                              api_url=None, api_key=None, debug=False, dry_run=False):
    correctness_list = [extract_and_check(p, g) for p, g in zip(preds, gts)]

    questions_api, preds_api, gts_api = [], [], []
    for i, correct in enumerate(correctness_list):
        if not correct:
            questions_api.append(questions[i])
            preds_api.append(preds[i])
            gts_api.append(gts[i])

    n_rule_correct = sum(1 for c in correctness_list if c)
    print(f"[DEMO] rule_correct={n_rule_correct}/{len(preds)} "
          f"needs_api_judge={len(preds_api)} api_name={api_name}")

    if len(preds_api) > 0:
        api_correctness_list = api_batch_judge(
            questions_api, preds_api, gts_api, api_name=api_name,
            api_max_workers=api_max_workers, api_kwargs=api_kwargs, client=client,
            repetition_penalty=repetition_penalty, api_url=api_url, api_key=api_key,
            debug=debug, dry_run=dry_run,
        )
        idx = 0
        for i in range(len(correctness_list)):
            if not correctness_list[i]:
                if api_correctness_list[idx] is not None:
                    correctness_list[i] = api_correctness_list[idx]
                idx += 1

    n_final_correct = sum(1 for c in correctness_list if c)
    print(f"[DEMO] final_correct={n_final_correct}/{len(correctness_list)} "
          f"accuracy={n_final_correct / max(len(correctness_list), 1):.2%}")
    return correctness_list


# ===========================================================================
# 4. Reward computation (mirrors compute_score_w_prev_correctness)
# ===========================================================================

def compute_score_w_prev_correctness(predicts, correctness_list, questions=None,
                                     ground_truths=None, format_weight=0.1,
                                     length_penalty_weight=0.001, resp_lengths=None,
                                     ref_resp_lengths=None):
    scores = []
    for i, (predict, correctness) in enumerate(zip(predicts, correctness_list)):
        predict = re.sub(r"\s*(<|>|/)\s*", r"\1", predict)
        format_score = format_reward(predict)

        if isinstance(correctness, str):
            correctness = 0.0
        elif not isinstance(correctness, (int, float)):
            correctness = 0.0
        else:
            correctness = float(correctness)

        accuracy_score = 1.0 if correctness == 1.0 else 0.0
        repetition_score = compute_repetition_penalty(predict)
        is_repetitive = repetition_score > 0.5
        if is_repetitive:
            accuracy_score = -1.0
        has_answer = has_answer_tag(predict)
        if not has_answer:
            accuracy_score = -1.0

        accuracy_reward_part = (1 - format_weight) * accuracy_score
        format_reward_part = format_weight * format_score
        length_penalty_part = 0.0  # no length info in the demo
        overall = accuracy_reward_part + format_reward_part - length_penalty_part

        scores.append({
            "overall": overall,
            "format": format_score,
            "accuracy": accuracy_score,
            "repetition_score": repetition_score,
            "is_repetitive": is_repetitive,
            "has_answer": has_answer,
        })
    return scores


# ===========================================================================
# 5. Demo
# ===========================================================================

DEMO_SAMPLES = [
    {
        "question": "What color are the earrings on the bride's ears?",
        "ground_truth": "silver",
        "prediction": (
            "<think>To find the earrings I look at the bride's face.</think>\n"
            "<|canvas_start|><canvas><|canvas_end|>\n"
            "<think>The zoomed-in view shows the bride wearing silver earrings.</think>\n"
            "<answer>silver</answer>"
        ),
    },
    {
        "question": "How many candles are on the table?",
        "ground_truth": "Two",
        "prediction": (
            "<think>I count the candles on the table.</think>\n"
            "<|canvas_start|><canvas><|canvas_end|>\n"
            "<think>There are clearly two candles, one on each side.</think>\n"
            "<answer>2</answer>"
        ),
    },
    {
        "question": "What is the main object in the image?",
        "ground_truth": "A. teddy bear",
        "prediction": (
            "<think>The image shows a small plush toy.</think>\n"
            "<|canvas_start|><canvas><|canvas_end|>\n"
            "<think>It is a teddy bear.</think>\n"
            "<answer>A. teddy bear</answer>"
        ),
    },
    {
        "question": "What is the color of the sky in the image?",
        "ground_truth": "blue",
        "prediction": (
            "<think>The sky appears to be a clear daytime sky.</think>\n"
            "<|canvas_start|><canvas><|canvas_end|>\n"
            "<think>It is blue.</think>\n"
            "<answer>blue</answer>"
        ),
    },
]


def main():
    parser = argparse.ArgumentParser(description="Standalone API-evaluation demo.")
    parser.add_argument("--api-url", default=os.environ.get("VENUS_URL", VENUS_URL))
    parser.add_argument("--api-key", default=VENUS_DEFAULT_TOKEN)
    parser.add_argument("--api-name", default=VENUS_DEFAULT_MODEL)
    parser.add_argument("--repetition-penalty", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only print the judge prompts, do not call the API.")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    questions = [s["question"] for s in DEMO_SAMPLES]
    preds = [s["prediction"] for s in DEMO_SAMPLES]
    gts = [s["ground_truth"] for s in DEMO_SAMPLES]

    print(f"=== Standalone API-eval demo (dry_run={args.dry_run}) ===")
    correctness = rule_then_api_batch_judge(
        questions, preds, gts,
        api_name=args.api_name, api_max_workers=args.workers,
        repetition_penalty=args.repetition_penalty,
        api_url=args.api_url, api_key=args.api_key,
        debug=args.debug, dry_run=args.dry_run,
    )

    print("\n=== Reward scores ===")
    scores = compute_score_w_prev_correctness(preds, correctness, questions, gts)
    for i, (s, c) in enumerate(zip(scores, correctness)):
        print(f"sample {i}: correctness={c} overall={s['overall']:.3f} "
              f"format={s['format']} accuracy={s['accuracy']} "
              f"has_answer={s['has_answer']} repetitive={s['is_repetitive']}")


if __name__ == "__main__":
    main()
