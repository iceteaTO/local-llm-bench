#!/usr/bin/env python3
"""Run one request file from prep_kimi.py against an OpenAI-compatible server and grade it (stdlib only).

  kimi_eval.py --base-url URL --model ID --requests data/gpqa_diamond.jsonl --out results/gpqa_diamond.jsonl \
      --concurrency 32 --max-tokens 81920 --temperature 1.0 --top-p 0.95 --seed 42 --run-name NAME --live-dir DIR

Requests go out in an order shuffled with --seed, so a run cut short by its time box still covers a random sample.
Each output line keeps the grade, the parsed answer, finish reason and token counts, not the full response.
The last stdout line is a JSON summary (graders and scores in README.md).
--live-dir writes state.json for live/index.html (harness_common.live_writer); '-' disables it.
"""
import argparse
import hashlib
import json
import os
import random
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness_common import (LIVE, LIVE_LOCK, LOOP_MIN_SPAN, LOOP_RE, code_version,  # noqa: E402
                            live_writer)


def exact_loop(text):
    # Exact repeats only: a check that ignores digits would also match legitimate enumerations
    # ("Item 1: ...", "Item 2: ..."), which counting questions produce and the official runs finish.
    m = LOOP_RE.search(text[-1500:])
    return m is not None and len(m.group(0)) >= LOOP_MIN_SPAN

# openai/simple-evals common.py ANSWER_PATTERN_MULTICHOICE; first match, no case folding of the group.
GPQA_RE = r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?"


def grade_gpqa(req, content):
    m = re.search(GPQA_RE, content)
    pred = m.group(1) if m else None
    return pred, pred == req["answer"], False


def mmmu_parse(response, all_choices, index2ans, rng):
    """Ported from MMMU-Benchmark/MMMU mmmu-pro/evaluate.py parse_multi_choice_response (Apache-2.0, see
    THIRD_PARTY_NOTICES.md). Modified: the random fallback uses rng (seeded per request) in place of the module-level
    random.seed(42), so the result does not depend on request order; returns (letter, used_fallback) in place of the
    letter; the non-str response branch is dropped (responses are always str here)."""
    last_answer_pos = response.rfind("Answer:")
    if last_answer_pos != -1:
        answer_str = response[last_answer_pos + len("Answer:"):].strip()
        matching_options = [option for option in all_choices if option in answer_str]
        if len(matching_options) == 1:
            return matching_options[0], False
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "
    index_ans = True
    ans_with_brack = False
    candidates = []
    for choice in all_choices:
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True
    if len(candidates) == 0:
        for choice in all_choices:
            if f"{choice} " in response:
                candidates.append(choice)
    if len(candidates) == 0:
        for choice in all_choices:
            if f"{choice}." in response:
                candidates.append(choice)
    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False
    if len(candidates) == 0:
        return rng.choice(all_choices), True
    if len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                start_indexes = [response.rfind(f"({can})") for can in candidates]
            else:
                start_indexes = [response.rfind(f" {can} ") for can in candidates]
        else:
            start_indexes = [response.lower().rfind(index2ans[can].lower()) for can in candidates]
        return candidates[start_indexes.index(max(start_indexes))], False  # np.argmax: first maximum
    return candidates[0], False


def grade_mmmu(req, content):
    letters = [chr(ord("A") + i) for i in range(len(req["options"]))]
    rng = random.Random("%s/%s" % (req["id"], req["rep"]))
    pred, fallback = mmmu_parse(content, letters, dict(zip(letters, req["options"])), rng)
    return pred, pred == req["answer"], fallback


def grade_zerobench(req, content):
    # jonathan-roberts1/zerobench README: last {...} of the lower-cased response, exact match.
    found = re.findall(r"\{(.*?)\}", content.strip().lower())
    pred = found[-1] if found else ""
    truth = req["answer"]
    ok = pred[:len(truth)].lower() == truth.strip().lower() and len(pred) == len(truth.strip())
    return pred, ok, False


GRADERS = {"gpqa": grade_gpqa, "mmmu": grade_mmmu, "zerobench": grade_zerobench}


def chat(a, req, live):
    content = [{"type": "text", "text": req["prompt"]}] + [
        {"type": "image_url", "image_url": {"url": u}} for u in req["images"]]
    payload = {
        "model": a.model, "messages": [{"role": "user", "content": content}],
        "max_tokens": a.max_tokens, "temperature": a.temperature, "top_p": a.top_p,
        "seed": a.seed * 1000 + req["rep"], "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": True},
    }
    http = urllib.request.Request(a.base_url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                  headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    text, reasoning, usage, finish = [], [], None, None
    tail_c, tail_r, since_check = "", "", 0
    with urllib.request.urlopen(http, timeout=4 * 3600) as r:
        for raw in r:
            if since_check >= 2000:
                since_check = 0
                if exact_loop(tail_c) or exact_loop(tail_r):
                    finish = "repetition"  # closing the stream makes vLLM abort the request
                    break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            ev = json.loads(body)
            if ev.get("error"):  # vLLM reports engine failures in the stream, then sends [DONE]
                raise RuntimeError("stream error: %s" % json.dumps(ev["error"])[:300])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                r_txt = d.get("reasoning_content") or d.get("reasoning") or ""
                c_txt = d.get("content") or ""
                since_check += len(r_txt) + len(c_txt)
                if r_txt:
                    reasoning.append(r_txt)
                    tail_r = (tail_r + r_txt)[-4000:]
                    live["reasoning_chars"] += len(r_txt)
                    live["reasoning"] = tail_r
                if c_txt:
                    text.append(c_txt)
                    tail_c = (tail_c + c_txt)[-4000:]
                    live["content"] = tail_c
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    if finish is None:
        raise RuntimeError("stream ended without finish_reason")
    return "".join(text), len("".join(reasoning)), usage or {}, finish, time.perf_counter() - t0


# Set by SIGTERM (the job time box): requests not yet started are skipped, and requests that fail after it are
# marked "cut" (the server is being stopped), so neither counts as an error.
STOP = threading.Event()
# Set when the server stays unhealthy for DOWN_AFTER_S: the rest of the set is left as not run, not graded.
DOWN = threading.Event()
DOWN_AFTER_S = 600
RETRIES_WHEN_HEALTHY = 3


def healthy(a):
    try:
        with urllib.request.urlopen(a.base_url + "/health", timeout=10) as r:
            return r.status == 200
    except Exception:
        return False


def run_one(a, req):
    if STOP.is_set() or DOWN.is_set():
        return None
    # Live view only: nothing here feeds the record. Images are not kept, only their count.
    key = "%s#%s" % (req["id"], req["rep"])
    images = "[이미지 %d장]\n" % len(req["images"]) if req["images"] else ""
    # GPQA prompts open with the fixed simple-evals instruction paragraph; show the question body instead.
    question = req["prompt"].split("\n\n", 1)[-1] if req["grader"] == "gpqa" else req["prompt"]
    live = {"id": key, "question": images + question[:600], "choices": req.get("options") or [],
            "answer": req["answer"], "start": time.time(), "reasoning": "", "content": "", "reasoning_chars": 0}
    with LIVE_LOCK:
        LIVE["inflight"][key] = live
    rec = None
    try:
        rec = attempt(a, req, live)
        return rec
    finally:
        with LIVE_LOCK:
            LIVE["inflight"].pop(key, None)
            if rec is not None and not rec.get("cut"):  # cut requests count as not run, as in summarize
                LIVE["done"] += 1
                LIVE["correct"] += bool(rec["correct"])
                LIVE["recent"] = ([{"id": key, "answer": rec["answer"], "pred": rec.get("pred"),
                                    "correct": rec["correct"], "finish": rec.get("finish"),
                                    "total_s": rec.get("seconds"), "completion_tokens": rec.get("completion_tokens"),
                                    "reasoning_tokens": None}] + LIVE["recent"])[:30]


def attempt(a, req, live):
    rec = {"set": req["set"], "id": req["id"], "rep": req["rep"], "answer": req["answer"]}
    tries, down_since, wait = 0, None, 1
    while True:
        try:
            live.update(reasoning="", content="", reasoning_chars=0)  # a retry starts its text over
            content, reasoning_chars, usage, finish, secs = chat(a, req, live)
            pred, ok, fallback = GRADERS[req["grader"]](req, content)
            rec.update(pred=pred, correct=ok, fallback=fallback, finish=finish, seconds=round(secs, 1),
                       prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                       reasoning_chars=reasoning_chars, content_tail=content[-300:], **({"retries": tries} if tries else {}))
            return rec
        except Exception as e:
            err = repr(e)
            if STOP.is_set() or DOWN.is_set():
                rec.update(error=err, correct=False, cut=True)
                return rec
            bad_request = isinstance(e, urllib.error.HTTPError) and e.code == 400
            if not bad_request:
                # simple-evals retries every failure except a bad request; a request that keeps failing while the
                # server is healthy is graded as below, and a server that stays down ends the set.
                if healthy(a):
                    down_since = None
                    tries += 1
                    if tries <= RETRIES_WHEN_HEALTHY:
                        time.sleep(wait)
                        wait = min(wait * 2, 30)
                        continue
                else:
                    down_since = down_since or time.monotonic()
                    if time.monotonic() - down_since < DOWN_AFTER_S:
                        time.sleep(wait)
                        wait = min(wait * 2, 30)
                        continue
                    DOWN.set()
                    rec.update(error=err, correct=False, cut=True)
                    return rec
            # Graded as an empty response, as the official code grades a failed or rejected request
            # (simple-evals: empty answer after a bad request; MMMU-Pro: random letter for an empty response).
            pred, ok, fallback = GRADERS[req["grader"]](req, "")
            rec.update(error=err, pred=pred, correct=ok, fallback=fallback, retries=tries)
            return rec


def summarize(recs, n_requests):
    recs = [r for r in recs if not r.get("cut")]  # in flight when the time box ended: counted as not run
    done = [r for r in recs if "error" not in r]
    tokens = [r["completion_tokens"] for r in done if r.get("completion_tokens") is not None]
    by_id = {}
    for r in recs:  # failed requests count with their empty-response grade, as in acc
        by_id.setdefault(r["id"], []).append(r["correct"])
    s = {"requests": n_requests, "answered": len(done), "errors": len(recs) - len(done),
         "not_run": n_requests - len(recs),
         # Failed requests stay in the denominator, graded as empty responses (see run_one).
         "acc": round(sum(r["correct"] for r in recs) / len(recs), 4) if recs else None,
         "items": len(by_id), "truncated": sum(r["finish"] == "length" for r in done),
         "repetition": sum(r["finish"] == "repetition" for r in done),
         "fallback": sum(bool(r.get("fallback")) for r in done),
         # vLLM sends usage in the last chunk only, so requests cut for repetition have no count
         "completion_tokens_mean": round(sum(tokens) / len(tokens)) if tokens else None,
         "completion_tokens_unknown": len(done) - len(tokens)}
    full = [v for v in by_id.values() if len(v) > 1]
    if full:  # repeated sets: pass@k (any correct) and pass^k (all correct) over items with every repeat answered
        k = max(len(v) for v in full)
        full = [v for v in full if len(v) == k]
        s.update({"k": k, "items_all_reps": len(full), "pass_at_k": round(sum(any(v) for v in full) / len(full), 4),
                  "pass_hat_k": round(sum(all(v) for v in full) / len(full), 4)})
    return s


def main():
    ap = argparse.ArgumentParser()
    for k in ("--base-url", "--model", "--requests", "--out", "--run-name"):
        ap.add_argument(k, required=True)
    for k in ("--concurrency", "--max-tokens", "--seed"):
        ap.add_argument(k, type=int, required=True)
    for k in ("--temperature", "--top-p"):
        ap.add_argument(k, type=float, required=True)
    ap.add_argument("--live-dir", required=True, help="directory for state.json; '-' disables the live view")
    a = ap.parse_args()
    a.base_url = a.base_url.rstrip("/")
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())  # PID 1 in the container: the default action is ignored
    with open(a.requests, "rb") as fh:
        data_sha = hashlib.sha256(fh.read()).hexdigest()
    reqs = [json.loads(line) for line in open(a.requests, encoding="utf-8") if line.strip()]
    order = list(range(len(reqs)))
    random.Random(a.seed).shuffle(order)
    version = code_version()
    t0 = time.perf_counter()
    stop, writer = threading.Event(), None
    if a.live_dir != "-":
        meta = {"run": a.run_name, "model": a.model, "dataset": os.path.basename(a.requests), "mode": "kimi",
                "sampling": "temperature %s, top_p %s" % (a.temperature, a.top_p), "thinking": "on",
                "max_tokens": a.max_tokens, "total": len(order), "started": time.time()}
        writer = threading.Thread(target=live_writer, args=(os.path.join(a.live_dir, "state.json"), meta, stop),
                                  daemon=True)
        writer.start()
    recs, lock = [], threading.Lock()
    with ThreadPoolExecutor(a.concurrency) as ex, open(a.out, "w", encoding="utf-8") as fh:
        futs = [ex.submit(run_one, a, reqs[i]) for i in order]
        del reqs  # each request's images are freed once its work item has run
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is None:
                continue
            with lock:
                recs.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
    stop.set()
    if writer is not None:
        writer.join()  # the last state.json shows the final counts and no request in flight
    out = {"run": a.run_name, "model": a.model, "requests_file": os.path.basename(a.requests),
           "requests_sha256": data_sha, "max_tokens": a.max_tokens, "temperature": a.temperature, "top_p": a.top_p,
           "seed": a.seed, "concurrency": a.concurrency, "wall_s": round(time.perf_counter() - t0, 1),
           "code_version": version, "stopped": STOP.is_set(), "server_down": DOWN.is_set(), "cut": sum(bool(r.get("cut")) for r in recs),
           **summarize(recs, len(order))}
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
