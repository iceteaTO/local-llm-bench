#!/usr/bin/env python3
"""Write the SVG figures of docs/dgx-spark from speed_1node.csv. Standard library only.

    python3 -I docs/dgx-spark/figures/make_figures.py

Output (next to this script): decode_tps_1node.svg, ttft_16k_1node.svg, setup.svg,
and English versions of the two charts (*_en.svg) for the English README.
"""
import csv
import math
import os
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "'Noto Sans KR','Malgun Gothic','Apple SD Gothic Neo','Segoe UI',sans-serif"
INK, MUTED, GRID, BAR, ACCENT = "#1f2328", "#57606a", "#d8dee4", "#9aa3ad", "#2563eb"


def text(x, y, s, size=13, color=INK, anchor="start", weight="normal"):
    return ('<text x="%.1f" y="%.1f" font-size="%d" fill="%s" text-anchor="%s" font-weight="%s">%s</text>'
            % (x, y, size, color, anchor, weight, escape(s)))


def svg(width, height, body):
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" font-family="%s">\n'
            '<rect width="100%%" height="100%%" fill="#ffffff"/>\n%s\n</svg>\n'
            % (width, height, width, height, FONT, "\n".join(body)))


def nice_step(top):
    raw = top / 5
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)


def bar_chart(rows, key, title, axis, caption, best):
    """Horizontal bars, one per row in the given order; the row whose value is `best` gets the accent colour."""
    left, plot_w, row_h, top = 270, 460, 34, 64
    width = 860
    height = top + row_h * len(rows) + 46 + 20 * len(caption) + 12
    vmax = max(float(r[key]) for r in rows)
    step = nice_step(vmax)
    xmax = step * math.ceil(vmax / step)
    sx = plot_w / xmax
    body = [text(20, 30, title, 16, weight="bold")]
    base = top + row_h * len(rows)
    for i in range(int(round(xmax / step)) + 1):
        x = left + i * step * sx
        body.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s"/>' % (x, top - 6, x, base, GRID))
        body.append(text(x, base + 18, ("%g" % (i * step)), 12, MUTED, "middle"))
    body.append(text(left + plot_w / 2, base + 38, axis, 13, MUTED, "middle"))
    for i, r in enumerate(rows):
        v = float(r[key])
        y = top + i * row_h
        color = ACCENT if v == best else BAR
        label = "%s %s" % (r["model"], r["format"])
        if r["speculative"] != "none":
            label += " (+%s)" % r["speculative"].split()[0]
        body.append(text(left - 10, y + row_h / 2 + 5, label, 13, anchor="end"))
        body.append('<rect x="%d" y="%.1f" width="%.1f" height="%d" fill="%s"/>' % (left, y + 6, v * sx, row_h - 12, color))
        body.append(text(left + v * sx + 6, y + row_h / 2 + 5, "%.1f" % v, 13, weight="bold" if v == best else "normal"))
    for j, line in enumerate(caption):
        body.append(text(20, base + 64 + 20 * j, line, 12, MUTED))
    return svg(width, height, body)


def box(x, y, w, h, fill="#f6f8fa", stroke="#8c959f", dash=False):
    d = ' stroke-dasharray="6 4"' if dash else ""
    return ('<rect x="%d" y="%d" width="%d" height="%d" rx="8" fill="%s" stroke="%s" stroke-width="1.5"%s/>'
            % (x, y, w, h, fill, stroke, d))


def setup_diagram():
    nx = (40, 540)  # left edges of the two node columns
    nw = 300
    b = [text(20, 30, "GB10 노드 2대와 두 가지 사용 방식", 16, weight="bold")]
    # Hardware row
    for i, x in enumerate(nx):
        b.append(box(x, 50, nw, 76, "#ffffff", INK))
        b.append(text(x + nw / 2, 80, "노드 %d: NVIDIA GB10" % (i + 1), 14, anchor="middle", weight="bold"))
        b.append(text(x + nw / 2, 104, "통합 메모리 121.7 GiB (CPU·GPU 공용)", 13, anchor="middle"))
    for dy in (76, 100):
        b.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="3"/>' % (nx[0] + nw, dy, nx[1], dy, INK))
    b.append(text(440, 68, "200 Gb/s 링크 × 2", 12, anchor="middle"))
    # Way 1: one model per node
    b.append(text(20, 160, "방식 1. 노드마다 모델 1개 — 이 문서의 측정값(3장)은 모두 이 방식", 14, weight="bold"))
    for i, x in enumerate(nx):
        b.append(box(x, 172, nw, 58, "#eef4ff", ACCENT))
        b.append(text(x + nw / 2, 197, "vLLM 서버 %d (TP=1)" % (i + 1), 13, anchor="middle", weight="bold"))
        b.append(text(x + nw / 2, 218, "모델 하나를 통째로 이 노드 메모리에", 12, MUTED, "middle"))
    # Way 2: TP=2 across both nodes (untested here)
    b.append(text(20, 268, "방식 2. TP=2 — 모델 1개를 두 노드에 나눠 계산 (이 저장소 스크립트로는 미검증)", 14, weight="bold"))
    b.append(box(nx[0] - 10, 280, nx[1] + nw - nx[0] + 20, 84, "#ffffff", MUTED, dash=True))
    for i, x in enumerate(nx):
        b.append(box(x, 290, nw, 64, "#f6f8fa", MUTED, dash=True))
        b.append(text(x + nw / 2, 316, ("rank 0: API 서버" if i == 0 else "rank 1: --headless (계산만)"), 13,
                      anchor="middle", weight="bold"))
        b.append(text(x + nw / 2, 338, "가중치의 절반", 12, MUTED, "middle"))
    b.append('<line x1="%d" y1="322" x2="%d" y2="322" stroke="%s" stroke-width="2" stroke-dasharray="6 4"/>'
             % (nx[0] + nw, nx[1], MUTED))
    b.append(text(440, 314, "NCCL", 12, MUTED, "middle"))
    b.append(text(20, 392, "노드 이름, 주소, 인터페이스는 일부러 적지 않았다. 출처: docs/dgx-spark/README.md 1장, 5장.", 12, MUTED))
    return svg(880, 408, b)


def main():
    with open(os.path.join(HERE, "speed_1node.csv"), encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    common = "노드 1대, vLLM, greedy(temperature 0), thinking 끔(gpt-oss 는 reasoning effort low, 추론 토큰 포함)."
    src = "출처: docs/dgx-spark/figures/speed_1node.csv (측정 조건과 출처는 docs/dgx-spark/README.md 3장)."
    decode = sorted(rows, key=lambda r: -float(r["decode_tps_c4"]))
    out = {
        "decode_tps_1node.svg": bar_chart(
            decode, "decode_tps_c4", "요청당 생성 속도 (노드 1대, 높을수록 좋음)", "생성 속도 (tok/s, 요청당 중앙값)",
            ["조건: 한국어 객관식 질문(짧은 입력, 문서 없음), 동시 요청 4건.", common,
             "생성 속도 = (생성 토큰 − 1) ÷ (마지막 토큰 시각 − 첫 토큰 시각). 괄호는 추측 디코딩 방식.", src],
            max(float(r["decode_tps_c4"]) for r in rows)),
        "ttft_16k_1node.svg": bar_chart(
            sorted(rows, key=lambda r: float(r["ttft_16k_s"])), "ttft_16k_s",
            "약 16k 토큰 입력의 첫 토큰 시간 (노드 1대, 낮을수록 좋음)", "첫 토큰 시간 (s, 요청당 중앙값)",
            ["조건: 약 16k 토큰 한국어 기술 문서 문맥 + 질문, 동시 요청 2건.", common,
             "요청마다 문맥이 달라 prefix cache 가 prefill 을 줄이지 않는다. 괄호는 추측 디코딩 방식.", src],
            min(float(r["ttft_16k_s"]) for r in rows)),
        "setup.svg": setup_diagram(),
    }
    common_en = "1 node, vLLM, greedy (temperature 0), thinking off (gpt-oss: reasoning effort low, reasoning tokens counted)."
    src_en = "Source: docs/dgx-spark/figures/speed_1node.csv (conditions and sources: docs/dgx-spark/README.md section 3)."
    out["decode_tps_1node_en.svg"] = bar_chart(
        decode, "decode_tps_c4", "Decode speed per request (1 node, higher is better)", "Decode speed (tok/s, per-request median)",
        ["Prompts: short Korean multiple-choice questions (no document), concurrency 4.", common_en,
         "Decode speed = (generated tokens - 1) / (last token time - first token time). Brackets: speculative decoding.",
         src_en],
        max(float(r["decode_tps_c4"]) for r in rows))
    out["ttft_16k_1node_en.svg"] = bar_chart(
        sorted(rows, key=lambda r: float(r["ttft_16k_s"])), "ttft_16k_s",
        "Time to first token at ~16k input tokens (1 node, lower is better)", "Time to first token (s, per-request median)",
        ["Prompts: ~16k tokens of Korean technical-document context + a question, concurrency 2.", common_en,
         "Each request has different context, so the prefix cache does not shorten prefill. Brackets: speculative decoding.",
         src_en],
        min(float(r["ttft_16k_s"]) for r in rows))
    for name, data in out.items():
        with open(os.path.join(HERE, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(data)
        print(name)


if __name__ == "__main__":
    main()
