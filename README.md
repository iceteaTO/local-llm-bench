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

## Results at a glance (1 node)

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

Decode speed is the per-request median on short prompts at concurrency 4. TTFT is measured with about 16k tokens of document context at concurrency 2. Both use vLLM, greedy decoding and thinking off (gpt-oss: reasoning effort low). Full conditions, server arguments and caveats are in the [DGX Spark field notes](docs/dgx-spark/README.md) (Korean).

**Takeaway:** on GB10 the fastest setups combine a small-active-parameter MoE, 4-bit weights (NVFP4/MXFP4) and speculative decoding. A dense 31B model in BF16 stays under the bandwidth ceiling of about 4.4 tok/s whatever the server settings.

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
- [ ] Full speed grid: input 1k/8k/32k × concurrency 1/4/16
- [ ] Gemma-4-31B-IT-NVFP4 on GB10
- [ ] 2-node TP=2 (Qwen3.8-27B + DFlash2) speed
- [ ] GPQA-Diamond, MMMU-Pro and ZeroBench scores for the same models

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
