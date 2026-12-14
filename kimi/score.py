#!/usr/bin/env python3
"""Score kimi_eval outputs, including runs cut short by a time box.

  python3 -I kimi/score.py <prep_kimi out dir> <results dir> [<results dir> ...] > scores.json

Reads <results dir>/<set>.jsonl (the kimi_eval.py --out files, named after the set) and the request counts in
<prep_kimi out dir>/prep_meta.json. MMMU-Pro's headline is the mean of mmmu_std10 and mmmu_vision; GPQA's is the
mean over its 4 repeats; ZeroBench reports pass@1 (mean over 5 samples), pass@5 and pass^5.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kimi_eval import summarize  # noqa: E402


def main():
    meta = json.load(open(os.path.join(sys.argv[1], "prep_meta.json"), encoding="utf-8"))
    sets = {}
    for run in sys.argv[2:]:
        for name in meta:
            path = os.path.join(run, name + ".jsonl")
            if os.path.exists(path):
                recs = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
                sets[name] = dict(summarize(recs, meta[name]["requests"]), run=os.path.basename(run.rstrip("/")))
    if "mmmu_std10" in sets and "mmmu_vision" in sets:
        a, b = sets["mmmu_std10"]["acc"], sets["mmmu_vision"]["acc"]
        sets["mmmu_pro"] = {"acc": round((a + b) / 2, 4) if a is not None and b is not None else None}
    json.dump(sets, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
