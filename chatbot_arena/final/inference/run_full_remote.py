"""Full study, Chatbot Arena only (FULL_STUDY_BRIEF.md), for ONE judge size on an OpenAI-compatible server.

Blocks (request ids from manifest.py, so they match the contract):
  main-nothink / main-think  position_requests(position_pool) + format_requests(format_pool), deduplicated
  sampling_check             format_requests(check, size, False, sampling="think")
  prompt_check               format_requests(check, size, both modes, prompt=ALT_PROMPT)
All blocks of one size go into ONE request pool (one model load; vLLM batches across them), submitted in
the order given. One log per block: api/full_remote/<size>-<nothink|think|sampling_check|prompt_check>_log.jsonl.
Resumable: re-run the same command and only open requests are sent. Exit code 0 only when nothing is open.

  python scripts/run_full_remote.py --url http://localhost:8000/v1 --size 0.6B \
      --blocks main-nothink,main-think,sampling_check --workers 64
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dsc261 import common as C, judge as J, manifest as MF  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--size", required=True, help="0.6B / 1.7B (BF16) or 4B-awq / 8B-awq; goes into request ids")
ap.add_argument("--blocks", required=True, help="comma list: main-nothink,main-think,sampling_check,prompt_check")
ap.add_argument("--model", default=None, help="served model name (default: the HF repo id)")
ap.add_argument("--workers", type=int, default=64)
ap.add_argument("--timeout", type=float, default=1800.0)
ap.add_argument("--count-only", action="store_true", help="print request counts (total / still open) and exit")
ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
a = ap.parse_args()
assert a.size in J.MODEL_REVISIONS or a.size in J.QUANT_MODELS, a.size

rd = lambda name: pd.read_parquet(C.path("data", "processed", f"{name}.parquet"))  # noqa: E731
pos, fmt = rd("position_pool"), rd("format_pool")
check = fmt[fmt.pair_id.isin(rd("check_pairs").pair_id)]
arena = pd.concat([fmt, pos]).drop_duplicates("pair_id").set_index("pair_id")  # format rows carry plain_a/b
assert arena.loc[fmt.pair_id, ["plain_a", "plain_b"]].notna().all().all()


def dedup(rows):
    return list({r["request_id"]: r for r in reversed(rows)}.values())[::-1]  # first occurrence wins


def block(name):
    s = a.size
    if name.startswith("main-"):
        th = name == "main-think"
        return MF.config_name(s, th), dedup(MF.position_requests(pos, s, th) + MF.format_requests(fmt, s, th))
    if name == "sampling_check":
        return f"{s}-sampling_check", MF.format_requests(check, s, False, sampling="think", exp="sampling_check")
    if name == "prompt_check":
        return f"{s}-prompt_check", sum((MF.format_requests(check, s, th, prompt=MF.ALT_PROMPT, exp="prompt_check")
                                         for th in (False, True)), [])
    raise SystemExit(f"unknown block {name}")


def load_prior(log_path):
    prior = {}
    if os.path.exists(log_path):
        for line in open(log_path):
            x = json.loads(line)
            if x.get("error") is None:
                prior.setdefault(x["request_id"], []).append(x)
    return prior


def is_open(prior, rid):
    v = prior.get(rid, [])
    return len(v) < 2 and not any(x.get("verdict") for x in v)


os.makedirs(C.path("api", "full_remote"), exist_ok=True)
blocks = []  # (label, reqs, prior, log_path)
for b in a.blocks.split(","):
    label, reqs = block(b)
    log_path = C.path("api", "full_remote", f"{label}_log.jsonl")
    blocks.append((label, reqs, load_prior(log_path), log_path))
if a.count_only:
    for label, reqs, prior, _ in blocks:
        print(label, len(reqs), sum(is_open(prior, r["request_id"]) for r in reqs))
    raise SystemExit

repo = J.MODEL_REVISIONS[J.QUANT_MODELS.get(a.size, (a.size,))[0]][0]
backend = J.OpenAICompletionsBackend(a.url, a.api_key, {a.size: a.model or repo}, timeout=a.timeout)
backend.name = f"openai-compatible:{a.url}"
J.get_tokenizer(a.size)  # load once up front: transformers' lazy import is not thread-safe
lock = threading.Lock()


def one(r, prior, log_path):
    """Verdict with one retry; provider errors retried with backoff (never counted as attempts)."""
    p = arena.loc[r["pair_id"]]
    t = lambda ans, v: p[f"answer_{ans}"] if v == "orig" else p[f"plain_{ans}"]  # noqa: E731
    msgs = J.build_messages(p.question, t(r["slot1_answer"], r["slot1_variant"]),
                            t(r["slot2_answer"], r["slot2_variant"]), r["prompt_version"])
    attempt, errors = len(prior.get(r["request_id"], [])), 0
    while attempt < 2 and errors < 8:
        try:
            rec = J.judge_once(backend, msgs, a.size, r["thinking"], r["sampling_profile"], r["request_id"], attempt)
            rec["error"] = None
        except Exception as e:  # network / server error: logged, retried, not an attempt
            rec, errors = {"request_id": r["request_id"], "attempt": attempt, "error": repr(e)[:300], "verdict": None}, errors + 1
        with lock, open(log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if rec["error"] is not None:
            time.sleep(min(60, 2 ** errors))  # server restarting: back off instead of burning the error budget
            continue
        attempt += 1
        if rec["verdict"]:
            return


todo = [(label, r, prior, lp) for label, reqs, prior, lp in blocks for r in reqs if is_open(prior, r["request_id"])]
left = {label: sum(1 for t in todo if t[0] == label) for label, *_ in blocks}
for label, reqs, *_ in blocks:
    print(f"{label}: {left[label]}/{len(reqs)} to run", flush=True)
with ThreadPoolExecutor(a.workers) as ex:  # submitted in block order -> earlier blocks finish first
    futs = {ex.submit(one, r, prior, lp): label for label, r, prior, lp in todo}
    for f in as_completed(futs):
        f.result()
        label = futs[f]
        left[label] -= 1
        if left[label] % 500 == 0:
            print(f"  [{time.strftime('%T')}] {label} {left[label]} left", flush=True)
        if left[label] == 0:
            print(f"BLOCK_DONE {label}", flush=True)
still = 0
for _, reqs, _, lp in blocks:  # re-read each log once (not once per request)
    final = load_prior(lp)
    still += sum(is_open(final, r["request_id"]) for r in reqs)
print(f"open requests after pass: {still}", flush=True)
sys.exit(0 if still == 0 else 3)
