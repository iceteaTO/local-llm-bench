<h1 align="center">local-llm-bench</h1>

<p align="center">
  <b>NVIDIA DGX Spark (GB10) 에서 로컬 LLM 을 재고 서빙하기.</b><br>
  속도 측정 · 공개 평가표 재현 · 실시간 평가 보기 · 근거 점검 판정기. Python 표준 라이브러리만 쓴다.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776ab.svg">
  <img alt="Dependencies: stdlib only" src="https://img.shields.io/badge/deps-stdlib%20only-brightgreen.svg">
  <img alt="Hardware: DGX Spark GB10" src="https://img.shields.io/badge/hardware-DGX%20Spark%20%28GB10%29-76b900.svg">
  <img alt="Server: vLLM" src="https://img.shields.io/badge/server-vLLM-30a2ff.svg">
</p>

<p align="center"><a href="README.md">English</a> · <b>한국어</b></p>

---

DGX Spark 는 통합 메모리가 121.7 GiB 로 넉넉하지만 메모리 대역폭은 273 GB/s 다. 그래서 서버 옵션보다 어떤 모델을 고르느냐가 속도를 정한다. 이 저장소는 GB10 장비 2대에서 모델을 고르고 서빙하며 쓴 도구와 실측값을 모았다. 무엇이 돌았고, 얼마나 빨랐고, 무엇이 깨졌는지 적었다.

- **실제 장비에서 쟀다.** 모든 수치는 GB10 노드에서 나왔다. 모델 revision 과 컨테이너 digest 를 고정해 같은 조건으로 다시 잴 수 있다.
- **의존성이 없다.** 도구는 Python 표준 라이브러리만 쓰고, OpenAI 호환 vLLM 서버에 붙는다.
- **안 해 본 것은 안 해 봤다고 적었다.** 아직 돌리지 않은 것은 "미검증"으로 표시했다.

## 결과 요약

### 전체 속도 격자 (2026-12-14/15 측정)

<p align="center">
  <img src="docs/dgx-spark/figures/decode_grid_1k.svg" width="85%" alt="입력 1k 토큰, 동시 요청 수별 요청당 생성 속도">
  <img src="docs/dgx-spark/figures/server_out_c16.svg" width="85%" alt="동시 요청 16건의 서버 전체 출력 속도">
</p>

| 모델 | 가중치 | 추측 디코딩 | 생성 c1 | 생성 c4 | 생성 c16 | 서버 출력 c16 | 첫 토큰 8k c1 | 첫 토큰 32k c1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.6-35B-A3B** | NVFP4 | MTP 3 | **117.7** | **69.8** | **47.1** | **338.9** | **1.1 초** | 5.2 초 |
| Qwen4-35B-A3B | FP8 | MTP 3 | 54.0 | 30.8 | 21.5 | 159.6 | 1.3 초 | 5.2 초 |
| gpt-oss-120b | MXFP4 | 없음 | 34.8 | 22.6 | 16.3 | 122.8 | 1.6 초 | 7.2 초 |
| Qwen3.8-27B | NVFP4 | DFlash2 8 | 28.4 | 19.0 | 17.8 | 125.5 | 3.3 초 | 16.2 초 |
| Gemma-4-31B-it | NVFP4 | 없음 | 6.8 | 6.6 | 6.1 | 44.8 | 5.5 초 | 47.5 초 |
| Gemma-4-31B-it | BF16 | 없음 | 3.7 | 3.6 | 3.4 | 24.8 | 8.1 초 | 57.2 초 |

서버마다 노드 1대. 생성은 요청당 tok/s 중앙값, 서버 출력은 서버 전체 tok/s 이고 둘 다 입력 1k 토큰이다. cN 은 동시 요청 N건. 조건: `speed/spark_bench.py`, 한국어 기술 문서 말뭉치 1k/8k/32k 토큰 + 요약 지시, 동시 요청 1/4/16, 조건마다 3회 반복, 최대 생성 512토큰, greedy, thinking 끔(gpt-oss 는 reasoning effort low, 추론 토큰 포함), seed 42. 서버는 `--max-num-seqs 8` 이라 동시 16건이면 절반은 빈 자리를 기다리고, 그 대기 시간이 첫 토큰 시간에 들어간다. 63칸 모두 오류 0건으로 끝났다. 모든 칸(첫 토큰 최소/최대, prefill tok/s, 수락률)은 [`speed_grid.csv`](docs/dgx-spark/figures/speed_grid.csv)에 있다.

- **Gemma-4-31B-IT NVFP4 는 BF16 보다 생성이 약 1.8배 빠르다** (c1 6.8 대 3.7 tok/s, c16 서버 출력 44.8 대 24.8 tok/s). prefill 이득은 작다. 32k 첫 토큰은 47.5 초 대 57.2 초.

### 노드 2대 TP=2 (Qwen3.8-27B NVFP4 + DFlash2)

<p align="center">
  <img src="docs/dgx-spark/figures/tp2_vs_1node.svg" width="85%" alt="노드 2대 TP=2 와 노드 1대의 요청당 생성 속도">
</p>

| 같은 격자, 입력 1k | 노드 1대 | 노드 2대 TP=2 | 배율 |
|---|---:|---:|---:|
| 요청당 생성, c1 | 28.4 | 48.1 | 1.69배 |
| 요청당 생성, c4 | 19.0 | 31.6 | 1.66배 |
| 요청당 생성, c16 | 17.8 | 21.9 | 1.23배 |
| 서버 출력 tok/s, c16 | 125.5 | 153.9 | 1.23배 |
| 요청당 생성, 32k c1 | 19.3 | 31.2 | 1.61배 |
| 첫 토큰 시간, 32k c1 | 16.2 초 | 11.5 초 | 0.71배 |

두 노드를 NCCL(200 Gb/s 링크 2개 모두 RoCE, NCCL 로그로 확인)로 묶었다. 요청 하나의 지연은 줄지만, 동시 16건에서 서버 전체 처리량은 장비 2배에 1.23배만 는다. 노드 1대 서버 2개를 따로 띄운 구성은 재지 않았다. DFlash2 수락률은 그대로다(0.15–0.28). 설정은 [현장 기록 5장](docs/dgx-spark/README.md#5-노드-2대-tp2).

### 이전 노드 1대 측정 (조건이 다름)

<p align="center">
  <img src="docs/dgx-spark/figures/decode_tps_1node.svg" width="85%" alt="GB10 노드 1대의 요청당 생성 속도">
  <img src="docs/dgx-spark/figures/ttft_16k_1node.svg" width="85%" alt="GB10 노드 1대의 16k 입력 첫 토큰 시간">
</p>

| 모델 | 가중치 | 추측 디코딩 | 생성 tok/s (요청당) | 첫 토큰 시간 @ 16k |
|---|---|---|---:|---:|
| **Qwen3.6-35B-A3B** | NVFP4 | MTP 3 | **59.5** | **2.5 초** |
| Qwen4-35B-A3B | FP8 | MTP 3 | 23.0 | 3.1 초 |
| gpt-oss-120b | MXFP4 | 없음 | 20.5 | 3.5 초 |
| Qwen3.8-27B | NVFP4 | DFlash2 8 | 18.7 | 7.7 초 |
| Gemma-4-31B-it | BF16 | 없음 | 3.7 | 23.1 초 |

위 격자와 다른 측정이다. 생성 속도는 짧은 질문, 동시 요청 4건, 최대 생성 16,384토큰에서 잰 요청당 중앙값이다. 첫 토큰 시간은 약 16k 토큰 문서 문맥, 동시 요청 2건에서 쟀다. 둘 다 vLLM, greedy, thinking 끔(gpt-oss 는 reasoning effort low)이다. 자세한 조건, 서버 인자, 주의점은 [DGX Spark 현장 기록](docs/dgx-spark/README.md)에 있다.

**요점:** GB10 에서 빠른 구성은 활성 파라미터가 작은 MoE, 4비트 가중치(NVFP4/MXFP4), 추측 디코딩을 함께 쓴다. BF16 dense 31B 모델은 서버 설정을 바꿔도 대역폭 상한인 약 4.4 tok/s 를 넘지 못하고, 같은 모델의 NVFP4 판은 6.8 tok/s 다.

## 구성

| 도구 | 경로 | 하는 일 |
|---|---|---|
| 속도 측정 | [`speed/`](speed/) | 입력 길이 × 동시 요청 수 격자에서 첫 토큰 시간, prefill/decode tok/s, 서버 처리량, 추측 디코딩 수락률을 잰다 |
| 공개 평가표 재현 | [`kimi/`](kimi/) | Kimi-K3.1-Pro 평가표의 GPQA-Diamond, MMMU-Pro, ZeroBench 행을 공식 프롬프트와 채점 코드로 돌린다 |
| 실시간 평가 보기 | [`live/`](live/) | 평가가 도는 동안 처리 중인 생각 글, 답, 정답률, 진행 수를 브라우저에 보여 준다 |
| 근거 점검 판정기 | [`faith/`](faith/) | RAGAS 방식. 답을 주장 문장으로 나누고, 판정 모델이 주장마다 주어진 문맥으로 뒷받침되는지 가린다 |
| DGX Spark 현장 기록 | [`docs/dgx-spark/`](docs/dgx-spark/README.md) | 장비 한계, 모델별 vLLM 레시피, 함정과 해결, 노드 2대(TP=2) 설정 |

<p align="center">
  <img src="docs/dgx-spark/figures/live_viewer_synthetic.png" width="90%" alt="실시간 평가 보기 화면 (가짜 데이터)"><br>
  <sub>실시간 평가 보기 화면. 화면 예시용 가짜 문항으로 그렸다.</sub>
</p>

## 빠른 시작

Python 3.12 와 OpenAI 호환 vLLM 서버가 필요하다. 모델별 서빙 레시피는 [현장 기록 2장](docs/dgx-spark/README.md#2-서빙-레시피)에 있다.

**1. 속도 측정.** UTF-8 말뭉치 파일을 직접 준비한다. 가장 큰 입력 길이보다 몇 배 길어야 한다. 요청마다 다른 nonce 와 다른 말뭉치 구간으로 시작해 prefix cache 가 prefill 을 줄이지 못하게 한다.

```bash
python3 speed/spark_bench.py --base-url http://127.0.0.1:8000 --model <model id> \
    --corpus my_corpus.txt --out out/run1 \
    --inputs 1000,8000,32000 --concurrency 1,4,16 --thinking off \
    --repeats 3 --max-tokens 512 --seed 42
python3 -I speed/summarize_speed.py out/run1 > speed.json
```

**2. 평가표 재현.** 데이터셋은 먼저 직접 내려받는다([데이터 규칙](#데이터-규칙)). 자세한 설정은 [kimi/README.md](kimi/README.md).

```bash
python3 kimi/prep_kimi.py <raw dir> data/            # pyarrow 필요
python3 kimi/kimi_eval.py --base-url http://127.0.0.1:8000 --model <model id> \
    --requests data/gpqa_diamond.jsonl --out results/gpqa_diamond.jsonl --run-name gpqa \
    --concurrency 32 --max-tokens 81920 --temperature 1.0 --top-p 0.95 --seed 42 --live-dir live
python3 -I kimi/score.py data results > scores.json
```

**3. 실시간 보기.** `kimi_eval.py --live-dir live` 가 1초마다 쓰는 `live/state.json` 을 읽는다.

```bash
python3 -m http.server 8090 -d live                  # http://127.0.0.1:8090/ 을 연다
```

**4. 근거 점검.** 입력 형식은 [faith/README.md](faith/README.md).

```bash
python3 faith/faith_judge.py --base-url http://127.0.0.1:8000 --model <judge model id> \
    --dataset items.jsonl --answers modelA=answers_a.jsonl --out faith.jsonl
```

### 서버 요구 사항

- `/v1/chat/completions` 스트리밍과 `/v1/models`. 아래 기능은 vLLM 에 맞춰져 있다.
  - `speed/spark_bench.py`: `/tokenize`, `/metrics`(`vllm:` 카운터)
  - `kimi/kimi_eval.py`: `/health`
- thinking 을 켜고 끄는 모델은 `chat_template_kwargs.enable_thinking` 을 쓴다. gpt-oss 처럼 끌 수 없는 모델은 `--reasoning-effort` 를 쓴다.

## 저장소 구조

```
speed/            spark_bench.py, summarize_speed.py
kimi/             prep_kimi.py, kimi_eval.py, score.py, SOURCES.txt (데이터셋 고정 값)
live/             index.html
faith/            faith_judge.py
docs/dgx-spark/   현장 기록 + figures/ (CSV, make_figures.py, SVG)
```

## 로드맵

- [x] 공개 모델 5종의 노드 1대 생성 속도와 16k 첫 토큰 시간
- [x] GB10 서빙 레시피와 함정
- [x] 전체 속도 격자: 입력 1k/8k/32k × 동시 요청 1/4/16
- [x] Gemma-4-31B-IT-NVFP4 서빙
- [x] 노드 2대 TP=2 (Qwen3.8-27B + DFlash2) 속도
- [ ] 같은 모델들의 GPQA-Diamond, MMMU-Pro, ZeroBench 점수 (지금까지 Qwen3.6-35B-A3B NVFP4 만, 아래)

### 지금까지의 평가 점수

Qwen3.6-35B-A3B NVFP4 (전체 점수만 싣는다. 문항은 공개하지 않는다):

| 벤치마크 | 점수 |
|---|---:|
| GPQA-Diamond | 83.3% (95% CI 78.8–87.4, 4회 평균) |
| MMMU-Pro | 74.9% (standard-10 75.0, vision 74.9) |
| ZeroBench | pass@1 4.6%, pass@5 13% |

다른 모델은 아직 돌리지 않았다.

## 기여

다른 GB10 / DGX Spark 장비의 측정값을 환영한다. 아래를 붙여 issue 나 pull request 를 열어 주면 된다.

- `summarize_speed.py` 출력 JSON
- 모델 ID 와 Hugging Face revision
- vLLM 버전과 컨테이너 이미지 digest
- 사용한 `vllm serve` 인자

도구의 버그 제보와 수정도 환영한다.

## 데이터 규칙

- 이 저장소에는 데이터셋, 요청 파일, 모델 출력이 없고, 앞으로도 넣지 않는다.
- GPQA 와 ZeroBench 는 Hugging Face 게이트 데이터셋이다. 각자 이용 조건에 동의하고 직접 내려받는다. MMMU-Pro 도 직접 내려받는다. 고정 revision 과 sha256 은 [kimi/SOURCES.txt](kimi/SOURCES.txt).
- **GPQA 와 ZeroBench 문항은 공개하면 안 된다.** GPQA 는 문항을 온라인에 공개하지 않겠다는 동의를 받고, ZeroBench 는 데이터가 학습 말뭉치에 들어가지 않게 해 달라고 요청한다. 요청 파일, 결과 파일, 실시간 보기 화면, 보고서에 문항이 들어가므로 공개하지 않는다.

## 라이선스와 감사

MIT 라이선스다([LICENSE](LICENSE)). 다른 프로젝트에서 옮긴 코드는 각자의 라이선스(MIT, Apache-2.0)를 따르고, 자세한 내용은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있다.

[vLLM](https://github.com/vllm-project/vllm), [openai/simple-evals](https://github.com/openai/simple-evals), [MMMU-Benchmark/MMMU](https://github.com/MMMU-Benchmark/MMMU), [ZeroBench](https://github.com/jonathan-roberts1/zerobench), 커뮤니티 DGX Spark vLLM 이미지에 감사한다.

이 프로젝트는 개인 프로젝트이며 NVIDIA, Lenovo 와 관계가 없다.
