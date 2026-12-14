<h1 align="center">local-llm-bench</h1>

<p align="center">
  <b>Benchmark and serve local LLMs on NVIDIA DGX Spark (GB10).</b><br>
  Speed benchmark · frontier-eval reproduction · live eval viewer · faithfulness judge. Python standard library only.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776ab.svg">
  <img alt="Dependencies: stdlib only" src="https://img.shields.io/badge/deps-stdlib%20only-brightgreen.svg">
  <img alt="Hardware: DGX Spark GB10" src="https://img.shields.io/badge/hardware-DGX%20Spark%20%28GB10%29-76b900.svg">
  <img alt="Server: vLLM" src="https://img.shields.io/badge/server-vLLM-30a2ff.svg">
</p>

<p align="center"><b>English</b> · <a href="README.ko.md">한국어</a></p>

---

DGX Spark gives you 121.7 GiB of unified memory but only 273 GB/s of memory bandwidth, so the model you pick decides the speed more than any server flag. This repo collects the tools and the measured numbers we used to choose and serve models on two GB10 machines: what ran, how fast, and what broke.

- **Measured on real hardware.** Every number comes from a GB10 node, with the model revision and container digest pinned so you can reproduce it.
- **No dependencies.** The tools use only the Python standard library and talk to any OpenAI-compatible vLLM server.
- **Honest about gaps.** Anything not run yet is marked untested.

## Results at a glance

### Full speed grid (measured 2026-12-14/15)

<p align="center">
  <img src="docs/dgx-spark/figures/decode_grid_1k_en.svg" width="85%" alt="Decode speed per request at 1k input by concurrency">
  <img src="docs/dgx-spark/figures/server_out_c16_en.svg" width="85%" alt="Server output tok/s at concurrency 16">
</p>

| Model | Weights | Spec. decoding | Decode c1 | Decode c4 | Decode c16 | Server out c16 | TTFT 8k c1 | TTFT 32k c1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.6-35B-A3B** | NVFP4 | MTP 3 | **117.7** | **69.8** | **47.1** | **338.9** | **1.1 s** | 5.2 s |
| Qwen4-35B-A3B | FP8 | MTP 3 | 54.0 | 30.8 | 21.5 | 159.6 | 1.3 s | 5.2 s |
| gpt-oss-120b | MXFP4 | none | 34.8 | 22.6 | 16.3 | 122.8 | 1.6 s | 7.2 s |
| Qwen3.8-27B | NVFP4 | DFlash2 8 | 28.4 | 19.0 | 17.8 | 125.5 | 3.3 s | 16.2 s |
| Gemma-4-31B-it | NVFP4 | none | 6.8 | 6.6 | 6.1 | 44.8 | 5.5 s | 47.5 s |
| Gemma-4-31B-it | BF16 | none | 3.7 | 3.6 | 3.4 | 24.8 | 8.1 s | 57.2 s |

One node per server. Decode is tok/s per request (median) and server out is tok/s for the whole server, both at 1k input tokens; cN = N concurrent requests. Conditions: `speed/spark_bench.py`, input 1k/8k/32k tokens of a Korean technical text corpus plus a summary instruction, concurrency 1/4/16, 3 rounds per cell, max 512 new tokens, greedy, thinking off (gpt-oss: reasoning effort low, reasoning tokens counted), seed 42. Servers run `--max-num-seqs 8`, so at c16 half the requests wait for a slot and their TTFT includes the queue. All 63 cells finished with 0 errors. Every cell (TTFT min/max, prefill tok/s, acceptance) is in [`speed_grid.csv`](docs/dgx-spark/figures/speed_grid.csv).

- **Gemma-4-31B-IT NVFP4 decodes about 1.8x faster than BF16** (6.8 vs 3.7 tok/s at c1, 44.8 vs 24.8 server tok/s at c16). Prefill gains less: TTFT at 32k is 47.5 s vs 57.2 s.

### 2 nodes, TP=2 (Qwen3.8-27B NVFP4 + DFlash2)

<p align="center">
  <img src="docs/dgx-spark/figures/tp2_vs_1node_en.svg" width="85%" alt="Decode speed per request, 2 nodes TP=2 vs 1 node">
</p>

| Same grid, 1k input | 1 node | 2 nodes TP=2 | Ratio |
|---|---:|---:|---:|
| Decode per request, c1 | 28.4 | 48.1 | 1.69x |
| Decode per request, c4 | 19.0 | 31.6 | 1.66x |
| Decode per request, c16 | 17.8 | 21.9 | 1.23x |
| Server out tok/s, c16 | 125.5 | 153.9 | 1.23x |
| Decode per request, 32k c1 | 19.3 | 31.2 | 1.61x |
| TTFT, 32k c1 | 16.2 s | 11.5 s | 0.71x |

TP=2 over two nodes with NCCL over RoCE on both 200 Gb/s links (confirmed in the NCCL log). It lowers per-request latency, but at c16 the server gains only 1.23x for twice the hardware. Two separate 1-node replicas were not measured. DFlash2 acceptance is unchanged (0.15–0.28). Setup: [field notes section 5](docs/dgx-spark/README.md#5-노드-2대-tp2) (Korean).

### Earlier 1-node measurement (different conditions)

<p align="center">
  <img src="docs/dgx-spark/figures/decode_tps_1node_en.svg" width="85%" alt="Decode speed per request on one GB10 node">
  <img src="docs/dgx-spark/figures/ttft_16k_1node_en.svg" width="85%" alt="Time to first token at 16k input on one GB10 node">
</p>

| Model | Weights | Speculative decoding | Decode tok/s (per request) | TTFT @ 16k tokens |
|---|---|---|---:|---:|
| **Qwen3.6-35B-A3B** | NVFP4 | MTP 3 | **59.5** | **2.5 s** |
| Qwen4-35B-A3B | FP8 | MTP 3 | 23.0 | 3.1 s |
| gpt-oss-120b | MXFP4 | none | 20.5 | 3.5 s |
| Qwen3.8-27B | NVFP4 | DFlash2 8 | 18.7 | 7.7 s |
| Gemma-4-31B-it | BF16 | none | 3.7 | 23.1 s |

Not the grid above: decode speed is the per-request median on short prompts at concurrency 4 with up to 16,384 new tokens. TTFT is measured with about 16k tokens of document context at concurrency 2. Both use vLLM, greedy decoding and thinking off (gpt-oss: reasoning effort low). Full conditions, server arguments and caveats are in the [DGX Spark field notes](docs/dgx-spark/README.md) (Korean).

**Takeaway:** on GB10 the fastest setups combine a small-active-parameter MoE, 4-bit weights (NVFP4/MXFP4) and speculative decoding. A dense 31B model in BF16 stays under the bandwidth ceiling of about 4.4 tok/s whatever the server settings; its NVFP4 version reaches 6.8 tok/s.

## What's inside

| Tool | Path | What it does |
|---|---|---|
| Speed benchmark | [`speed/`](speed/) | TTFT, prefill and decode tok/s, server throughput and speculative-decoding acceptance over an input-length × concurrency grid |
| Frontier-eval reproduction | [`kimi/`](kimi/) | Runs the GPQA-Diamond, MMMU-Pro and ZeroBench rows of the Kimi-K3.1-Pro eval table with the official prompts and graders |
| Live eval viewer | [`live/`](live/) | A browser page that shows in-flight reasoning, answers, accuracy and progress while an eval runs |
| Faithfulness judge | [`faith/`](faith/) | RAGAS-style: splits an answer into claims and has a judge model check each claim against the given context |
| DGX Spark field notes | [`docs/dgx-spark/`](docs/dgx-spark/README.md) | Hardware limits, vLLM recipes per model, pitfalls and fixes, 2-node (TP=2) setup |

<p align="center">
  <img src="docs/dgx-spark/figures/live_viewer_synthetic.png" width="90%" alt="Live eval viewer (synthetic sample data)"><br>
  <sub>Live eval viewer, rendered with synthetic sample questions.</sub>
</p>

## Quick start

You need Python 3.12 and an OpenAI-compatible vLLM server. The serving recipes for each model are in the [field notes](docs/dgx-spark/README.md#2-서빙-레시피).

**1. Measure speed.** Bring your own UTF-8 text corpus, several times longer than the largest input.

```bash
python3 speed/spark_bench.py --base-url http://127.0.0.1:8000 --model <model id> \
    --corpus my_corpus.txt --out out/run1 \
    --inputs 1000,8000,32000 --concurrency 1,4,16 --thinking off \
    --repeats 3 --max-tokens 512 --seed 42
python3 -I speed/summarize_speed.py out/run1 > speed.json
```

**2. Reproduce eval rows.** Download the datasets yourself first (see [Data rules](#data-rules)).

```bash
python3 kimi/prep_kimi.py <raw dir> data/            # needs pyarrow
python3 kimi/kimi_eval.py --base-url http://127.0.0.1:8000 --model <model id> \
    --requests data/gpqa_diamond.jsonl --out results/gpqa_diamond.jsonl --run-name gpqa \
    --concurrency 32 --max-tokens 81920 --temperature 1.0 --top-p 0.95 --seed 42 --live-dir live
python3 -I kimi/score.py data results > scores.json
```

**3. Watch it live.**

```bash
python3 -m http.server 8090 -d live                  # open http://127.0.0.1:8090/
```

**4. Check faithfulness.** Input formats are in [faith/README.md](faith/README.md).

```bash
python3 faith/faith_judge.py --base-url http://127.0.0.1:8000 --model <judge model id> \
    --dataset items.jsonl --answers modelA=answers_a.jsonl --out faith.jsonl
```

## Repository layout

```
speed/            spark_bench.py, summarize_speed.py
kimi/             prep_kimi.py, kimi_eval.py, score.py, SOURCES.txt (dataset pins)
live/             index.html
faith/            faith_judge.py
docs/dgx-spark/   field notes + figures/ (CSV, make_figures.py, SVG)
```

## Roadmap

- [x] 1-node decode speed and 16k TTFT for five public models
- [x] Serving recipes and pitfalls for GB10
- [x] Full speed grid: input 1k/8k/32k × concurrency 1/4/16
- [x] Gemma-4-31B-IT-NVFP4 on GB10
- [x] 2-node TP=2 (Qwen3.8-27B + DFlash2) speed
- [ ] GPQA-Diamond, MMMU-Pro and ZeroBench scores for the same models (done so far: Qwen3.6-35B-A3B NVFP4, see below)

### Eval scores so far

Qwen3.6-35B-A3B NVFP4 (aggregate scores only; questions stay private):

| Benchmark | Score |
|---|---:|
| GPQA-Diamond | 83.3% (95% CI 78.8–87.4, mean of 4 runs) |
| MMMU-Pro | 74.9% (standard-10 75.0, vision 74.9) |
| ZeroBench | pass@1 4.6%, pass@5 13% |

The other models are not run yet.

## Contributing

Numbers from other GB10 / DGX Spark machines are very welcome. Open an issue or a pull request with:

- the `summarize_speed.py` JSON,
- the model ID and its Hugging Face revision,
- the vLLM version and container image digest,
- the `vllm serve` arguments you used.

Bug reports and fixes for the tools are welcome too.

## Data rules

- This repo contains no datasets, request files or model outputs, and never will.
- GPQA and ZeroBench are gated on Hugging Face: accept their terms and download them yourself. Download MMMU-Pro yourself as well. Pinned revisions and sha256 values are in [kimi/SOURCES.txt](kimi/SOURCES.txt).
- **Do not publish GPQA or ZeroBench questions.** GPQA asks users not to reveal examples online, and ZeroBench asks that its data stay out of training corpora. Request files, results, live-viewer screenshots and reports contain the questions, so keep them private.

## License and acknowledgements

MIT, see [LICENSE](LICENSE). Code ported from other projects keeps its own license (MIT, Apache-2.0); details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Thanks to [vLLM](https://github.com/vllm-project/vllm), [openai/simple-evals](https://github.com/openai/simple-evals), [MMMU-Benchmark/MMMU](https://github.com/MMMU-Benchmark/MMMU), [ZeroBench](https://github.com/jonathan-roberts1/zerobench) and the community DGX Spark vLLM images.

This is an independent project, not affiliated with NVIDIA or Lenovo.
