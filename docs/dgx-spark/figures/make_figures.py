#!/usr/bin/env python3
"""Write the SVG figures of docs/dgx-spark from speed_1node.csv and speed_grid.csv. Standard library only.

    python3 -I docs/dgx-spark/figures/make_figures.py

Output (next to this script): decode_tps_1node.svg, ttft_16k_1node.svg, setup.svg from speed_1node.csv;
decode_grid_1k.svg, server_out_c16.svg, tp2_vs_1node.svg from speed_grid.csv;
and English versions of the charts (*_en.svg) for the English README.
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


SERIES = ("#1d4ed8", "#60a5fa", "#9aa3ad")


def grouped_chart(groups, series, title, axis, caption):
    """Horizontal grouped bars: groups is [(label, [value per series])], series is [(name, colour)]."""
    left, plot_w, bar_h, top = 300, 440, 13, 84
    group_h = bar_h * len(series) + 12
    width = 880
    height = top + group_h * len(groups) + 46 + 20 * len(caption) + 12
    vmax = max(v for _, vs in groups for v in vs)
    step = nice_step(vmax)
    xmax = step * math.ceil(vmax / step)
    sx = plot_w / xmax
    body = [text(20, 30, title, 16, weight="bold")]
    lx = left
    for name, color in series:
        body.append('<rect x="%.1f" y="46" width="12" height="12" fill="%s"/>' % (lx, color))
        body.append(text(lx + 18, 57, name, 13))
        lx += 34 + sum(13 if ord(ch) > 127 else 7.5 for ch in name)
    base = top + group_h * len(groups)
    for i in range(int(round(xmax / step)) + 1):
        x = left + i * step * sx
        body.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s"/>' % (x, top - 6, x, base, GRID))
        body.append(text(x, base + 18, ("%g" % (i * step)), 12, MUTED, "middle"))
    body.append(text(left + plot_w / 2, base + 38, axis, 13, MUTED, "middle"))
    for i, (label, vs) in enumerate(groups):
        y = top + i * group_h
        body.append(text(left - 10, y + group_h / 2 + 3, label, 13, anchor="end"))
        for j, ((_, color), v) in enumerate(zip(series, vs)):
            by = y + 6 + j * bar_h
            body.append('<rect x="%d" y="%d" width="%.1f" height="%d" fill="%s"/>' % (left, by, v * sx, bar_h - 2, color))
            body.append(text(left + v * sx + 5, by + bar_h - 3, "%.1f" % v, 11))
    for j, line in enumerate(caption):
        body.append(text(20, base + 64 + 20 * j, line, 12, MUTED))
    return svg(width, height, body)


def setup_label(r):
    label = "%s %s" % (r["name"], r["weights"])
    if r["speculative"] != "none":
        label += " (+%s)" % r["speculative"].split()[0]
    if r["tp"] != "1":
        label += " TP=%s" % r["tp"]
    return label


def grid_figures(rows, ko):
    """Charts from the full grid: decode per request at 1k input, server output at c16, TP=2 vs 1 node."""
    def cell(r, key, inp, conc):
        return float(next(x[key] for x in rows if x["name"] == r["name"] and x["weights"] == r["weights"]
                          and x["tp"] == r["tp"] and x["input"] == inp and x["conc"] == conc))
    setups = [r for r in rows if r["input"] == "1000" and r["conc"] == "1"]
    common = ("노드 1대(TP=2 표시는 2대), vLLM, greedy, thinking 끔(gpt-oss 는 reasoning effort low, 추론 토큰 포함)." if ko else
              "1 node unless marked TP=2, vLLM, greedy, thinking off (gpt-oss: reasoning effort low, reasoning tokens counted).")
    prompt = ("입력: 한국어 기술 문서 말뭉치 조각 + 요약 지시. 최대 생성 512토큰, 조건마다 3회 반복." if ko else
              "Input: a slice of a Korean technical text corpus + a summary instruction. Max 512 new tokens, 3 rounds per cell.")
    src = ("출처: docs/dgx-spark/figures/speed_grid.csv (조건: docs/dgx-spark/README.md 3장, 5장)." if ko else
           "Source: docs/dgx-spark/figures/speed_grid.csv (conditions: docs/dgx-spark/README.md sections 3 and 5).")
    queue = ("서버 --max-num-seqs 8: 동시 16건이면 절반은 빈 자리를 기다린다." if ko else
             "Servers run --max-num-seqs 8: at concurrency 16 half the requests wait for a free slot.")
    out = {}
    conc = ("1", "4", "16")
    g = sorted(([setup_label(r), [cell(r, "decode_tps_med", "1000", c) for c in conc]] for r in setups),
               key=lambda x: -x[1][0])
    out["decode_grid_1k"] = grouped_chart(
        g, [(("동시 %s건" if ko else "concurrency %s") % c, col) for c, col in zip(conc, SERIES)],
        "요청당 생성 속도, 입력 1k 토큰 (높을수록 좋음)" if ko else "Decode speed per request at 1k input tokens (higher is better)",
        "생성 속도 (tok/s, 요청당 중앙값)" if ko else "Decode speed (tok/s, per-request median)",
        [prompt, common, queue, src])
    inputs = ("1000", "8000", "32000")
    g = sorted(([setup_label(r), [cell(r, "server_out_tps", i, "16") for i in inputs]] for r in setups),
               key=lambda x: -x[1][0])
    out["server_out_c16"] = grouped_chart(
        g, [(("입력 %dk" if ko else "input %dk") % (int(i) // 1000), col) for i, col in zip(inputs, SERIES)],
        "서버 전체 출력 속도, 동시 요청 16건 (높을수록 좋음)" if ko else "Server output tok/s at concurrency 16 (higher is better)",
        "출력 속도 (tok/s, 서버 전체)" if ko else "Output tok/s (whole server)",
        [("서버 전체 = 조건의 생성 토큰 합 ÷ 요청이 하나라도 처리 중이던 시간." if ko else
          "Whole server = generated tokens of the cell / seconds with any of its requests in flight."),
         prompt, common, queue, src])
    q38 = [r for r in setups if r["name"] == "Qwen3.8-27B"]
    q38.sort(key=lambda r: r["tp"])
    g = [["%dk · %s" % (int(i) // 1000, ("동시 %s" if ko else "c%s") % c), [cell(r, "decode_tps_med", i, c) for r in q38]]
         for i in inputs for c in conc]
    out["tp2_vs_1node"] = grouped_chart(
        g, [("노드 1대" if ko else "1 node", SERIES[2]), ("노드 2대 TP=2" if ko else "2 nodes TP=2", SERIES[0])],
        ("Qwen3.8-27B NVFP4 + DFlash2: 노드 2대 TP=2 와 노드 1대의 요청당 생성 속도" if ko else
         "Qwen3.8-27B NVFP4 + DFlash2: decode per request, 2 nodes TP=2 vs 1 node"),
        "생성 속도 (tok/s, 요청당 중앙값)" if ko else "Decode speed (tok/s, per-request median)",
        [("행: 입력 토큰 · 동시 요청 수. TP=2 는 200 Gb/s 링크 2개 위 NCCL(RoCE)." if ko else
          "Rows: input tokens · concurrency. TP=2 runs NCCL over RoCE on two 200 Gb/s links."),
         ("노드 1대 서버 2개를 따로 띄운 구성은 재지 않았다." if ko else
          "Two separate 1-node replicas were not measured."),
         prompt, queue, src])
    return out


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
    b.append(text(20, 160, "방식 1. 노드마다 모델 1개 — 3장의 측정값", 14, weight="bold"))
    for i, x in enumerate(nx):
        b.append(box(x, 172, nw, 58, "#eef4ff", ACCENT))
        b.append(text(x + nw / 2, 197, "vLLM 서버 %d (TP=1)" % (i + 1), 13, anchor="middle", weight="bold"))
        b.append(text(x + nw / 2, 218, "모델 하나를 통째로 이 노드 메모리에", 12, MUTED, "middle"))
    # Way 2: TP=2 across both nodes
    b.append(text(20, 268, "방식 2. TP=2 — 모델 1개를 두 노드에 나눠 계산 — 5장의 측정값", 14, weight="bold"))
    b.append(box(nx[0] - 10, 280, nx[1] + nw - nx[0] + 20, 84, "#ffffff", MUTED))
    for i, x in enumerate(nx):
        b.append(box(x, 290, nw, 64, "#eef4ff", ACCENT))
        b.append(text(x + nw / 2, 316, ("rank 0: API 서버" if i == 0 else "rank 1: --headless (계산만)"), 13,
                      anchor="middle", weight="bold"))
        b.append(text(x + nw / 2, 338, "가중치의 절반", 12, MUTED, "middle"))
    b.append('<line x1="%d" y1="322" x2="%d" y2="322" stroke="%s" stroke-width="2"/>' % (nx[0] + nw, nx[1], ACCENT))
    b.append(text(440, 314, "NCCL (RoCE)", 12, MUTED, "middle"))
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
    with open(os.path.join(HERE, "speed_grid.csv"), encoding="utf-8", newline="") as fh:
        grid = list(csv.DictReader(fh))
    for ko in (True, False):
        for name, data in grid_figures(grid, ko).items():
            out[name + (".svg" if ko else "_en.svg")] = data
    for name, data in out.items():
        with open(os.path.join(HERE, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(data)
        print(name)


if __name__ == "__main__":
    main()
