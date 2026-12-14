"""Faithfulness check (RAGAS, Es et al. 2023) of answers against the evidence the answering model was given.

For every answer: (1) the judge model splits the answer into stand-alone claims, (2) the judge marks each claim
supported or not by the item's context and question, (3) score = supported / claims.
The judge runs on an OpenAI-compatible server (vLLM). Output: one JSON line per answer.

Inputs (JSONL):
  ITEMS.jsonl    {"id", "question", "context", optional "choices": [...]} per item
  ANSWERS.jsonl  {"id", "content", optional "correct"} per answer; every id must be in ITEMS.jsonl

usage: faith_judge.py --base-url URL --model NAME --dataset ITEMS.jsonl --answers LABEL=ANSWERS.jsonl ...
                      --out OUT.jsonl [--concurrency 8] [--reasoning-effort low]
"""
import argparse
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

LETTERS = "ABCD"
SYSTEM = "너는 답변이 근거 자료에 맞는지 검수하는 검수자다. 지시한 JSON 형식으로만 답한다."

DECOMPOSE = """아래 질문에 대한 답변을, 답변이 사실이라고 말하는 내용 단위의 주장 문장으로 나눠라.

규칙:
- 주장 하나에 사실 하나만 담는다. 대명사를 쓰지 말고 혼자 읽어도 뜻이 통하게 쓴다.
- 답변에 없는 내용을 더하지 않는다. 답변의 고유명사, 식별자, 숫자는 그대로 옮긴다.
- 질문을 되풀이한 문장, 인사말, 형식 줄은 뺀다.
- 답변이 보기를 골랐으면 「정답은 <고른 보기의 내용>이다」를 주장 하나로 넣는다.
- 주장은 최대 20개다.

<질문>
{question}
</질문>
{choices}
<답변>
{answer}
</답변>

JSON 으로만 답하라: {{"claims": ["주장 1", "주장 2"]}}"""

VERIFY = """아래 자료는 답변자에게 준 문서와 질문이다. 각 주장이 이 자료에 근거하는지 판정하라.

판정 기준:
- supported=true: 자료에 직접 쓰여 있거나, 자료만으로 논리적으로 도출된다.
- supported=false: 자료에 없거나, 자료와 다르거나, 자료 밖의 일반 지식에만 기댄다.
- 주장마다 근거를 한 문장으로 먼저 쓰고 판정한다.

<자료>
<문서>
{context}
</문서>
<질문>
{question}
</질문>
</자료>

<주장>
{claims}
</주장>

JSON 으로만 답하라: {{"verdicts": [{{"i": 1, "reason": "근거 한 문장", "supported": true}}]}}"""

SCHEMA_CLAIMS = {"type": "object", "properties": {"claims": {"type": "array", "items": {"type": "string"},
                                                            "maxItems": 20}}, "required": ["claims"]}
SCHEMA_VERDICTS = {"type": "object", "properties": {"verdicts": {"type": "array", "items": {
    "type": "object", "properties": {"i": {"type": "integer"}, "reason": {"type": "string"},
                                     "supported": {"type": "boolean"}},
    "required": ["i", "reason", "supported"]}}}, "required": ["verdicts"]}


def chat(a, prompt, schema, name):
    payload = {
        "model": a.model, "seed": 42, "temperature": 0, "max_tokens": a.max_tokens,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": schema}},
    }
    if a.reasoning_effort:
        payload["reasoning_effort"] = a.reasoning_effort
    req = urllib.request.Request(a.base_url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        res = json.loads(r.read())
    ch = res["choices"][0]
    text = ch["message"].get("content") or ""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)  # a server without the JSON grammar may wrap the object in prose
        obj = json.loads(m.group(0)) if m else None
    return obj, ch.get("finish_reason"), res.get("usage") or {}, text


def judge(a, label, item, row):
    rec = {"model": label, "id": row["id"], "correct": bool(row.get("correct")), "judge": a.model,
           "answer_chars": len(row.get("content") or "")}
    answer = (row.get("content") or "").strip()
    if not answer:
        rec["error"] = "empty answer"
        return rec
    choices = ""
    if item.get("choices"):
        choices = "<보기>\n%s\n</보기>\n" % "\n".join("%s. %s" % (LETTERS[i], c) for i, c in enumerate(item["choices"]))
    try:
        obj, fin, u1, text = chat(a, DECOMPOSE.format(question=item["question"], choices=choices, answer=answer),
                            SCHEMA_CLAIMS, "claims")
        claims = [c.strip() for c in (obj or {}).get("claims", []) if isinstance(c, str) and c.strip()][:20]
        rec.update(claims=claims, decompose_finish=fin)
        if not claims:
            rec.update(error="no claims", raw_reply=text[-2000:])
            return rec
        listing = "\n".join("%d. %s" % (i + 1, c) for i, c in enumerate(claims))
        obj, fin, u2, text = chat(a, VERIFY.format(context=item["context"], question=item["question"], claims=listing),
                            SCHEMA_VERDICTS, "verdicts")
        raw = [v for v in (obj or {}).get("verdicts", [])
               if isinstance(v, dict) and isinstance(v.get("i"), int) and isinstance(v.get("supported"), bool)]
        if not raw:
            rec.update(verify_finish=fin, error="no verdicts", raw_reply=text[-2000:])
            return rec
        idx = [v["i"] for v in raw]
        n = len(claims)
        # Verdicts pair with claims by number; a 0-based list is shifted, anything else is not guessed.
        if len(set(idx)) != len(idx) or not (set(idx) <= set(range(1, n + 1)) or set(idx) <= set(range(n))):
            rec.update(verify_finish=fin, raw_verdicts=(obj or {}).get("verdicts"))
            rec["error"] = "verdict numbers do not match the claims"
            return rec
        shift = 0 if set(idx) <= set(range(1, n + 1)) else 1
        by_i = {v["i"] + shift: v for v in raw}
        verdicts = [by_i.get(i + 1) for i in range(n)]
        rec.update(verify_finish=fin,
                   supported=[v["supported"] if v else None for v in verdicts],
                   reasons=[v.get("reason", "") if v else None for v in verdicts],
                   prompt_tokens=u1.get("prompt_tokens", 0) + u2.get("prompt_tokens", 0),
                   completion_tokens=u1.get("completion_tokens", 0) + u2.get("completion_tokens", 0))
        judged = [s for s in rec["supported"] if s is not None]
        rec["missing_verdicts"] = len(claims) - len(judged)
        rec["score"] = round(sum(judged) / len(judged), 4) if judged else None
    except Exception as e:  # record and continue: one failed answer must not end the run
        rec["error"] = repr(e)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--answers", nargs="+", required=True, help="LABEL=path to an answers .jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", default=None)
    a = ap.parse_args()
    items = {}
    for line in open(a.dataset, encoding="utf-8"):
        it = json.loads(line)
        items[it["id"]] = it
    work = []
    for spec in a.answers:
        label, path = spec.split("=", 1)
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            work.append((label, items[row["id"]], row))
    with ThreadPoolExecutor(a.concurrency) as ex, open(a.out, "w", encoding="utf-8") as fh:
        for rec in ex.map(lambda w: judge(a, *w), work):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
    recs = [json.loads(l) for l in open(a.out, encoding="utf-8")]
    summary = {"judge": a.model, "answers": len(recs), "errors": sum("error" in r for r in recs)}
    for label in dict.fromkeys(r["model"] for r in recs):
        rs = [r for r in recs if r["model"] == label]
        s = [r["score"] for r in rs if r.get("score") is not None]
        summary[label] = {"mean": round(sum(s) / len(s), 4) if s else None, "n_scored": len(s),
                          "n_error": sum("error" in r for r in rs),
                          "missing_verdicts": sum(r.get("missing_verdicts", 0) for r in rs)}
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
