#!/usr/bin/env python3
"""Summarize spark_bench.py output directories into one JSON table (stdlib only).

Usage: python3 -I summarize_speed.py <spark_bench --out dir>...
Each directory holds meta.json, requests.jsonl and conditions.jsonl; its base name labels its rows ("run").

One row per run x input x thinking x concurrency, over all requests of the condition: TTFT median, min and max;
prefill tok/s (input tokens / TTFT) median and max; decode tok/s median; server output tok/s (completion tokens of
the condition / seconds with its requests in flight); speculative-decoding acceptance from the server counters (null
when the server has none). Above concurrency 1, TTFT includes waiting behind the other requests' prefill and, above
the server's admission limit (--max-num-seqs, KV cache), for a free slot; the concurrency 1 rows are the per-request
prefill speed, and prefill_tps_max is the request that waited least. TTFT ends at the first streamed token: for
gpt-oss the harmony channel header comes first and is not streamed, so its TTFT includes a few decode steps (visible
at the 1000-token input only).
A condition cut short (the run was stopped) has requests but no conditions.jsonl line: its row has "complete": false
and no server-wide numbers. "missing" lists the cells of each run's --inputs x --thinking x --concurrency grid
without a complete row.
"""
import json
import os
import statistics
import sys


def cond_key(x):
    return x["input_target"], x["thinking"], x["concurrency"]


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


def ext(f, xs):
    xs = [x for x in xs if x is not None]
    return round(f(xs), 2) if xs else None


def lines(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def delta(cond, key):
    b, a = cond["metrics_before"].get(key), cond["metrics_after"].get(key)
    return a - b if a is not None and b is not None else None


def rows_for(run, d):
    with open(os.path.join(d, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    reqs = lines(os.path.join(d, "requests.jsonl"))
    conds = {cond_key(c): c for c in lines(os.path.join(d, "conditions.jsonl"))}
    out = []
    for key in sorted({cond_key(r) for r in reqs}):
        rs = [r for r in reqs if cond_key(r) == key]
        ok = [r for r in rs if not r.get("error")]
        c = conds.get(key)
        ttft = [r["ttft_s"] for r in ok]
        prefill = [r.get("prefill_tps") for r in ok]
        row = {"model": meta["model"], "run": run, "input": key[0], "thinking": key[1], "conc": key[2],
               "reasoning_effort": meta["args"].get("reasoning_effort"), "complete": c is not None,
               "n": len(rs), "errors": len(rs) - len(ok),
               "prompt_tok_med": med([r["prompt_tokens"] for r in ok]),
               "gen_tok_med": med([r["completion_tokens"] for r in ok]),
               "ttft_med_s": med(ttft), "ttft_min_s": ext(min, ttft), "ttft_max_s": ext(max, ttft),
               "prefill_tps_med": med(prefill), "prefill_tps_max": ext(max, prefill),
               "decode_tps_med": med([r["decode_tps"] for r in ok]),
               "server_out_tps": None, "accept_rate": None, "accepted_per_draft": None}
        if c:
            row["server_out_tps"] = round(sum(r["completion_tokens"] or 0 for r in ok) / c["request_wall_s"], 1)
            drafted, accepted, drafts = (delta(c, "spec_decode_num_%s_total" % k)
                                         for k in ("draft_tokens", "accepted_tokens", "drafts"))
            row["accept_rate"] = round(accepted / drafted, 3) if drafted else None
            row["accepted_per_draft"] = round(accepted / drafts, 2) if drafts else None
        out.append(row)
    return out


def main(run_dirs):
    rows, missing = [], []
    for d in run_dirs:
        run = os.path.basename(os.path.normpath(d))
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as fh:
            args = json.load(fh)["args"]
        run_rows = rows_for(run, d)
        done = {(r["input"], r["thinking"], r["conc"]) for r in run_rows if r["complete"]}
        grid = [(int(n), t == "on", int(c)) for n in args["inputs"].split(",") for t in args["thinking"].split(",")
                for c in args["concurrency"].split(",")]
        missing += [{"run": run, "input": n, "thinking": t, "conc": c} for n, t, c in grid if (n, t, c) not in done]
        rows += run_rows
    rows.sort(key=lambda r: (r["model"], r["run"], r["input"], r["thinking"], r["conc"]))
    json.dump({"rows": rows, "missing": missing}, sys.stdout, ensure_ascii=False, indent=1)
    print()


if __name__ == "__main__":
    main(sys.argv[1:])
