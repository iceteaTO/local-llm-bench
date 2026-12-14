"""Shared pieces for kimi_eval.py: the degenerate-loop pattern and the live-view state writer (stdlib only).

The live view (live/index.html) polls <live dir>/state.json, which live_writer rewrites every second.
"""
import json
import os
import re
import threading
import time

# Live view state: in-flight requests (streamed text) and recent results, dumped to
# <live-dir>/state.json every second for the browser viewer.
LIVE = {"inflight": {}, "recent": [], "done": 0, "correct": 0}
LIVE_LOCK = threading.Lock()
# state.json carries only the longest-running in-flight requests (the viewer's 2x2 grid) plus a count of all of them.
LIVE_CARDS = 4
# Degenerate-loop guard: a tail made of one short unit repeated over at least LOOP_MIN_SPAN chars.
LOOP_RE = re.compile(r"(.{1,60}?)\1{7,}$", re.S)
LOOP_MIN_SPAN = 400


def code_version():
    """Contents of a VERSION file next to this module (e.g. `git rev-parse HEAD > kimi/VERSION`); 'unknown' if none."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "VERSION"), encoding="utf-8") as fh:
            return fh.read().strip()
    except FileNotFoundError:
        return "unknown"


def live_writer(path, meta, stop):
    while True:
        last = stop.is_set()  # one more write after stop, so a caller that joins sees the final state
        with LIVE_LOCK:
            snap = dict(meta, now=time.time(), done=LIVE["done"], correct=LIVE["correct"], recent=LIVE["recent"],
                        running=len(LIVE["inflight"]),
                        inflight=sorted(LIVE["inflight"].values(), key=lambda x: x["start"])[:LIVE_CARDS])
            data = json.dumps(snap, ensure_ascii=False)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(data)
        os.replace(tmp, path)
        if last:
            return
        stop.wait(1.0)
