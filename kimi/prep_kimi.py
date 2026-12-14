#!/usr/bin/env python3
"""Build the request files for the reproduced Kimi-K3.1-Pro eval rows from the pinned raw downloads.

  prep_kimi.py <raw dir> <out dir>      (needs pyarrow; check <raw dir> against SOURCES.txt first, see README.md)

One output line is one request: {"set", "id", "rep", "prompt", "images": [data URI, ...], "grader", "answer",
"options"}. Prompts, choice shuffling and image order follow each benchmark's official code (README.md here).
The raw files are data only; nothing in them is executed.
"""
import ast
import base64
import csv
import json
import os
import random
import re
import sys

import pyarrow.parquet as pq

# openai/simple-evals common.py QUERY_TEMPLATE_MULTICHOICE
GPQA_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your response should be of the following "
    "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering."
    "\n\n{Question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}")
GPQA_REPEATS = 4  # simple-evals gpqa_eval.py n_repeats default
# MMMU-Benchmark/MMMU mmmu-pro/prompts.yaml, cot
MMMU_COT = {
    "standard": "Answer the preceding multiple choice question. The last line of your response should be of the "
                "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of options. Think step by "
                "step before answering.",
    "vision": "Write out the multiple-choice question in the image and then solve it. The last line of your response "
              "should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of options. "
              "Think step by step before answering.",
}
# jonathan-roberts1/zerobench README
ZB_INSTRUCTION = "\n\n\nLet's think step by step and give the final answer in curly braces, like this: {final answer}"
ZB_SAMPLES = 5


def data_uri(b):
    for magic, mime in ((b"\x89PNG", "image/png"), (b"\xff\xd8", "image/jpeg"), (b"GIF8", "image/gif")):
        if b.startswith(magic):
            return "data:%s;base64,%s" % (mime, base64.b64encode(b).decode())
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "data:image/webp;base64," + base64.b64encode(b).decode()
    raise ValueError("unknown image format %r" % b[:12])


def rows(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
        yield from batch.to_pylist()


def gpqa(raw):
    with open(os.path.join(raw, "Idavidrein/gpqa/gpqa_diamond.csv"), encoding="utf-8", newline="") as fh:
        base = list(csv.DictReader(fh))
    rng = random.Random(0)
    # simple-evals: examples * n_repeats, then one rng.sample(range(4), 4) per example in that order.
    for i, row in enumerate(base * GPQA_REPEATS):
        perm = rng.sample(range(4), 4)
        choices = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
        choices = [choices[j] for j in perm]
        yield {"set": "gpqa_diamond", "id": "gpqa-%03d" % (i % len(base)), "rep": i // len(base),
               "prompt": GPQA_TEMPLATE.format(Question=row["Question"], A=choices[0], B=choices[1], C=choices[2],
                                              D=choices[3]),
               "images": [], "grader": "gpqa", "answer": "ABCD"[choices.index(row["Correct Answer"])], "options": None}


def mmmu_standard(raw):
    # Adapted from MMMU-Benchmark/MMMU mmmu-pro/infer/infer_gpt.py parse_options, construct_prompt and
    # replace_images_tokens (Apache-2.0, see THIRD_PARTY_NOTICES.md). Modified: inlined, images attached as data URIs.
    d = os.path.join(raw, "MMMU/MMMU_Pro/standard (10 options)")
    for f in sorted(os.listdir(d)):
        for doc in rows(os.path.join(d, f)):
            options = ast.literal_eval(str(doc["options"]))
            parsed = "\n".join("%s. %s" % (chr(ord("A") + i), o) for i, o in enumerate(options))
            text = "%s\n%s\n%s" % (doc["question"], parsed, MMMU_COT["standard"])
            order = [int(n) for n in re.findall(r"<image\s+(\d+)>", text)]  # repeats kept, as in infer_gpt.py
            text = re.sub(r"<image\s+\d+>", "<image>", text)
            yield {"set": "mmmu_std10", "id": doc["id"], "rep": 0, "prompt": text,
                   "images": [data_uri(doc["image_%d" % k]["bytes"]) for k in order], "grader": "mmmu",
                   "answer": doc["answer"], "options": options}


def mmmu_vision(raw):
    d = os.path.join(raw, "MMMU/MMMU_Pro/vision")
    for f in sorted(os.listdir(d)):
        for doc in rows(os.path.join(d, f)):
            yield {"set": "mmmu_vision", "id": doc["id"], "rep": 0, "prompt": MMMU_COT["vision"],
                   "images": [data_uri(doc["image"]["bytes"])], "grader": "mmmu", "answer": doc["answer"],
                   "options": ast.literal_eval(str(doc["options"]))}


def zerobench(raw):
    for doc in rows(os.path.join(raw, "jonathan-roberts1/zerobench/data/zerobench-00000-of-00001.parquet")):
        images = [data_uri(im["bytes"]) for im in doc["question_images_decoded"]]
        for rep in range(ZB_SAMPLES):
            yield {"set": "zerobench", "id": "zb-" + doc["question_id"], "rep": rep,
                   "prompt": doc["question_text"] + ZB_INSTRUCTION, "images": images, "grader": "zerobench",
                   "answer": doc["question_answer"], "options": None}


def main():
    raw, out = sys.argv[1], sys.argv[2]
    meta = {}
    for name, gen in (("gpqa_diamond", gpqa), ("mmmu_std10", mmmu_standard), ("mmmu_vision", mmmu_vision),
                      ("zerobench", zerobench)):
        n, ids, max_images = 0, set(), 0
        with open(os.path.join(out, name + ".jsonl"), "w", encoding="utf-8") as fh:
            for rec in gen(raw):
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                ids.add(rec["id"])
                max_images = max(max_images, len(rec["images"]))
        meta[name] = {"requests": n, "items": len(ids), "max_images": max_images}
        print(name, meta[name], flush=True)
    with open(os.path.join(out, "prep_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)


if __name__ == "__main__":
    main()
