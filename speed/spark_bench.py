#!/usr/bin/env python3
"""Speed benchmark for an OpenAI-compatible vLLM server (stdlib only).

Sends prompts cut from a user-supplied text corpus (--corpus, required; no corpus ships
with this tool) at fixed input lengths and records, per request: time to first token
(TTFT), decode rate, token counts, and the server's speculative-decoding counters.
Each request starts with a unique nonce and a different corpus slice, so the server's
prefix cache cannot shorten prefill. The corpus must be several times longer than the
largest input target, or the slices come out shorter than the target (see context_tokens).
Uses the vLLM-specific /tokenize and /metrics endpoints.

Usage:
  python3 spark_bench.py --base-url http://127.0.0.1:8000 --model <id> \
      --corpus corpus.txt --out out/run1 --inputs 1000,8000,32000 \
      --thinking off,on --concurrency 1,4 --repeats 3 --max-tokens 1024 --seed 42
"""
import argparse
import json
import os
import random
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

INSTRUCTION = (
    "위 문서 내용을 근거로 핵심 내용을 한국어 5개 항목으로 요약하고, "
    "운영자가 주의할 점을 3개 적어 줘. 문서에 없는 내용은 쓰지 마."
)
SYSTEM = "너는 주어진 문서를 설명하는 기술 지원 도우미다."


def http_json(url, payload=None, timeout=60):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def read_metrics(base):
    with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
        text = r.read().decode()
    out = {}
    for key in (
        "spec_decode_num_accepted_tokens_total",
        "spec_decode_num_draft_tokens_total",
        "spec_decode_num_drafts_total",
        "num_requests_running",
        "generation_tokens_total",
    ):
        m = re.search(r"^vllm:%s\{[^}]*\} ([0-9.e+]+)$" % key, text, re.M)
        out[key] = float(m.group(1)) if m else None
    return out


def count_tokens(base, model, text):
    return http_json(base + "/tokenize", {"model": model, "prompt": text})["count"]


def make_context(base, model, corpus, target, rng):
    """Return a corpus slice of about `target` tokens starting at a random offset."""
    ratio = len(corpus) / count_tokens(base, model, corpus[:200000])
    n_chars = int(target * ratio)
    start = rng.randrange(0, max(1, len(corpus) - n_chars))
    chunk = corpus[start:start + n_chars]
    for _ in range(3):
        n = count_tokens(base, model, chunk)
        if abs(n - target) / target < 0.03:
            break
        n_chars = int(n_chars * target / n)
        chunk = corpus[start:start + n_chars]
    return chunk, count_tokens(base, model, chunk)


def one_request(base, model, context, thinking, max_tokens, seed, effort):
    nonce = "%016x" % random.getrandbits(64)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "[요청 %s]\n\n<문서>\n%s\n</문서>\n\n%s" % (nonce, context, INSTRUCTION)},
    ]
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
        # Models whose reasoning cannot be switched off (gpt-oss) take an effort level instead.
        **({"reasoning_effort": effort} if effort else {}),
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    running_before = read_metrics(base)["num_requests_running"]
    t0 = time.perf_counter()
    t_first = t_first_content = None
    content, reasoning, usage, finish = [], [], None, None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            ev = json.loads(body)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                r_txt = d.get("reasoning_content") or d.get("reasoning")
                c_txt = d.get("content")
                if (r_txt or c_txt) and t_first is None:
                    t_first = time.perf_counter()
                if c_txt and t_first_content is None:
                    t_first_content = time.perf_counter()
                if r_txt:
                    reasoning.append(r_txt)
                if c_txt:
                    content.append(c_txt)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    t_end = time.perf_counter()
    gen = usage["completion_tokens"] if usage else None
    decode_s = (t_end - t_first) if t_first else None
    prompt = usage["prompt_tokens"] if usage else None
    return {
        "nonce": nonce,
        "prompt_tokens": prompt,
        "completion_tokens": gen,
        "ttft_s": (t_first - t0) if t_first else None,
        "ttfc_s": (t_first_content - t0) if t_first_content else None,
        "total_s": t_end - t0,
        "decode_tps": ((gen - 1) / decode_s) if gen and decode_s and gen > 1 else None,
        # TTFT includes any wait for a free server slot (concurrency above --max-num-seqs).
        "prefill_tps": (prompt / (t_first - t0)) if prompt and t_first else None,
        "finish_reason": finish,
        "reasoning_chars": sum(map(len, reasoning)),
        "content": "".join(content),
        "running_before": running_before,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", required=True, help="comma list of input token targets")
    ap.add_argument("--thinking", required=True, help="comma list of off/on")
    ap.add_argument("--concurrency", required=True, help="comma list")
    ap.add_argument("--repeats", type=int, required=True, help="rounds per condition")
    ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                    help="sent as reasoning_effort (gpt-oss); omitted when not given")
    a = ap.parse_args()

    base = a.base_url.rstrip("/")
    os.makedirs(a.out, exist_ok=True)
    corpus = open(a.corpus, encoding="utf-8").read()
    # Offsets and nonces depend on the inputs too: separate calls per input length must not repeat
    # each other's nonce + document prefix, or the prefix cache shortens the later call's prefill.
    rng = random.Random("%d:%s" % (a.seed, a.inputs))
    random.seed("%d:%s:nonce" % (a.seed, a.inputs))
    meta = {"base_url": base, "model": a.model, "args": vars(a), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "models": http_json(base + "/v1/models")}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), ensure_ascii=False, indent=1)
    res_path = os.path.join(a.out, "requests.jsonl")
    lock = threading.Lock()

    for target in [int(x) for x in a.inputs.split(",")]:
        for think in [x == "on" for x in a.thinking.split(",")]:
            for conc in [int(x) for x in a.concurrency.split(",")]:
                cond = {"input_target": target, "thinking": think, "concurrency": conc}
                m0 = read_metrics(base)
                t0 = time.perf_counter()
                req_wall = 0.0  # seconds with requests in flight; excludes building the contexts between rounds
                for rnd in range(a.repeats):
                    ctxs = [make_context(base, a.model, corpus, target, rng) for _ in range(conc)]
                    t_round = time.perf_counter()
                    with ThreadPoolExecutor(conc) as ex:
                        futs = [ex.submit(one_request, base, a.model, c, think, a.max_tokens, a.seed,
                                          a.reasoning_effort) for c, _ in ctxs]
                        for i, f in enumerate(futs):
                            rec = dict(cond, round=rnd, slot=i, context_tokens=ctxs[i][1])
                            try:
                                rec.update(f.result())
                            except Exception as e:  # record and continue: one failed request must not end the run
                                rec["error"] = repr(e)
                            with lock, open(res_path, "a", encoding="utf-8") as fh:
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            print(json.dumps({k: rec.get(k) for k in (
                                "input_target", "thinking", "concurrency", "round", "slot", "prompt_tokens",
                                "completion_tokens", "ttft_s", "decode_tps", "running_before", "error")}), flush=True)
                    req_wall += time.perf_counter() - t_round
                m1 = read_metrics(base)
                cond_rec = dict(cond, wall_s=time.perf_counter() - t0, request_wall_s=req_wall,
                                metrics_before=m0, metrics_after=m1)
                with open(os.path.join(a.out, "conditions.jsonl"), "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(cond_rec) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
