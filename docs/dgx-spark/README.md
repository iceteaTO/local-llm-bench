# DGX Spark (GB10) 현장 기록

NVIDIA GB10 장비 2대(Lenovo ThinkStation PGX, NVIDIA DGX Spark 의 OEM 판)에서 공개 모델을 vLLM 으로 서빙하며 확인한 사실을 모았다. 2026-12 기준이다.

- 수치는 이 장비에서 직접 잰 값이거나, 출처를 밝힌 공개 문서의 값이다. 출처를 댈 수 없는 수치는 넣지 않았다.
- 아직 돌려 보지 않은 것은 "미검증"으로 표시했다.
- 그림은 `figures/make_figures.py` 가 `figures/speed_1node.csv`, `figures/speed_grid.csv` 에서 만든다(표준 라이브러리만 쓴다). `python3 -I docs/dgx-spark/figures/make_figures.py`

![GB10 노드 2대와 두 가지 사용 방식](figures/setup.svg)

## 1. 장비

| 항목 | 값 |
|---|---|
| 장비 | Lenovo ThinkStation PGX 2대 (NVIDIA DGX Spark OEM) |
| GPU | NVIDIA GB10, 드라이버 580.196.07, CUDA 13.0 |
| CPU | Arm 20코어: Cortex-X925 10개, Cortex-A725 10개 |
| OS | DGX OS 7.4.0 (Ubuntu 24.04.5 LTS) |
| 메모리 | 노드당 통합 메모리 121.7 GiB. CPU 와 GPU 가 함께 쓴다 |
| 메모리 대역폭 | 공칭 273 GB/s. llmfit 1.1.22 측정 약 261 GB/s |
| 노드 간 링크 | 200 Gb/s 링크 2개 |
| 4비트 형식 | Blackwell 계열이라 NVFP4 가중치를 쓸 수 있다 |

- GPU 전용 메모리가 따로 없다. 가중치, KV 캐시, OS, 다른 프로세스가 121.7 GiB 를 나눠 쓴다. 모자라면 OS 가 vLLM 컨테이너를 강제 종료한다(OOM kill). 4장의 함정 대부분이 이것이다.
- vLLM 의 `--gpu-memory-utilization` 은 이 통합 메모리 전체에 대한 비율이다. 우리는 1노드에서 0.7–0.8 을 썼다.

### 생성 속도는 메모리 대역폭이 정한다

토큰 하나를 만들 때마다 활성 가중치를 메모리에서 한 번 읽는다. 그래서 요청 1건의 생성 속도는 대략 다음을 넘지 못한다.

```
생성 속도 상한 (tok/s) ≈ 메모리 대역폭 (GB/s) ÷ 토큰 하나에 읽는 가중치 (GB)
```

- 예: Gemma 4 31B BF16 은 가중치 파일이 62.5 GB(비전 타워 포함)다. 273 ÷ 62.5 ≈ 4.4 tok/s 가 상한이고, 실측은 3.7 tok/s 였다(3장). 서버 인자를 바꿔도 이 상한은 넘지 못한다.
- 빠르게 하는 길은 셋이다. 활성 파라미터가 작은 MoE 모델, 4비트 형식(NVFP4, MXFP4 는 BF16 의 약 1/4 바이트), 추측 디코딩(MTP, DFlash)이다. 3장에서 가장 빠른 모델은 이 셋을 모두 쓴다.
- MoE 모델이 토큰마다 실제로 읽는 바이트 수는 출처로 확인한 값이 없어서, "읽는 바이트 대비 실측 속도" 그림은 만들지 않았다.

## 2. 서빙 레시피

### 공통

모든 서버는 vLLM 컨테이너 하나를 아래 옵션으로 띄웠다. 모델은 미리 받아 두고 오프라인으로 읽는다.

```bash
docker run -d --gpus all --ipc host --network host --shm-size 16g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$HOME/models/hub:/models/hub:ro" -e HF_HUB_CACHE=/models/hub -e HF_HUB_OFFLINE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_FLOAT32_MATMUL_PRECISION=high \
  --entrypoint vllm <IMAGE> serve <모델 인자...> --host 127.0.0.1 --port 8000
```

- `VLLM_ENGINE_READY_TIMEOUT_S=3600`: 첫 기동은 컴파일과 autotune 으로 오래 걸린다. 기동 대기 시간을 늘려 둔다.
- 모델은 revision 을 고정해 받는다(`--revision`, `--tokenizer-revision`).
- 원격 코드는 실행하지 않는다(`--trust-remote-code` 를 쓰지 않는다).

쓴 이미지는 둘이다. sha256 은 우리 노드에서 `docker run` 에 넘긴 값이다. 태그로 받은 뒤 이 값과 대조하면 같은 이미지인지 알 수 있다.

| 이름 | 이미지 | vLLM | sha256 |
|---|---|---|---|
| 이미지 A | `eugr/spark-vllm` nightly-20261002 (커뮤니티 DGX Spark 용 이미지) | 0.30.1rc1.dev565 | `d8686cc0da9de31df2df477cebbb3f7f473ac771c8be1c0774f94e477d35220b` |
| 이미지 B | `vllm/vllm-openai` nightly (commit c6a0f55, 2026-12-12) | 0.35.0rc1.dev866 | `ce30ed09dd797dc3f846891fc6d87fafa2fe4251be4e2ed0d3d0f6fce1885026` (index digest) |

### 모델별 인자 (노드 1대)

모두 `--max-num-seqs 8 --enable-chunked-prefill --enable-prefix-caching` 을 함께 줬다. 아래에는 모델마다 다른 인자만 적었다.

**nvidia/Qwen3.6-35B-A3B-NVFP4** (MoE, 활성 약 3B, 가중치 23.4 GB). 이미지 A. 노드 1대에서 돌았다.

```
nvidia/Qwen3.6-35B-A3B-NVFP4 --revision 1355db6a052410cfd62085d94b58866fd0f2c3c5 \
  --kv-cache-dtype fp8 --attention-backend flashinfer --moe-backend marlin \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"moe_backend":"triton"}' \
  --gpu-memory-utilization 0.8 --max-model-len 262144 --max-num-batched-tokens 16384 \
  --load-format fastsafetensors --reasoning-parser qwen3
```

- [모델 카드](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)의 DGX Spark 인자(marlin MoE 백엔드, MTP 3토큰)를 따랐다.

**nvidia/Qwen3.8-27B-NVFP4** (밀집, 가중치 21.9 GB) + DFlash2 초안 모델. 이미지 A. 노드 1대에서 `--gpu-memory-utilization 0.7` 로 돌았다(0.8 은 실패, 4장).

```
nvidia/Qwen3.8-27B-NVFP4 --revision dbb8f445b3145f8a4c18ddc769f032d57d32867c \
  --kv-cache-dtype fp8 --gpu-memory-utilization 0.7 --max-model-len 262144 \
  --max-num-batched-tokens 16384 --async-scheduling --load-format safetensors --reasoning-parser qwen3 \
  --speculative-config '{"method":"dflash","model":"z-lab/Qwen3.8-27B-DFlash2",
    "revision":"50307d4c4cde6860d4eee73e2547cd786fe8e8a4","code_revision":"50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
    "num_speculative_tokens":8,"draft_tensor_parallel_size":1}'
```

**google/gemma-4-31B-it** (밀집, BF16, 가중치 62.5 GB). 이미지 A. 노드 1대에서 돌았다. 텍스트만 쓴다.

```
google/gemma-4-31B-it --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 \
  --kv-cache-dtype fp8 --gpu-memory-utilization 0.7 --max-model-len 65536 \
  --max-num-batched-tokens 4096 --load-format safetensors \
  --language-model-only --reasoning-parser gemma4
```

- `--language-model-only` 와 `--max-num-batched-tokens 4096` 이 없으면 기동 중 OOM 으로 죽는다(4장).
- thinking 은 요청의 `chat_template_kwargs.enable_thinking=false` 로 껐다.

**openai/gpt-oss-120b** (MoE, 활성 5.1B, MXFP4, 가중치 65.2 GB). 이미지 A. 노드 1대에서 돌았다.

```
openai/gpt-oss-120b --revision b5c939de8f754692c1647ca79fbf85e8c1e70f8a \
  --gpu-memory-utilization 0.7 --max-model-len 65536 --max-num-batched-tokens 16384 \
  --load-format safetensors --reasoning-parser openai_gptoss
```

- 추론(reasoning)을 끌 수 없다. 가장 낮은 `reasoning_effort: low` 로 돌렸다.
- 받을 때 `original/*`, `metal/*` 은 빼도 된다. 우리는 이 둘 없이 받아 서빙했다.

**Qwen/Qwen4-35B-A3B-FP8** (MoE, 활성 약 3B, FP8, 가중치 60.2 GB). **이미지 B** 가 필요하다(4장). 노드 1대에서 돌았다.

```
Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
  --tokenizer <스냅샷 경로>/tokenizer-compat --tokenizer-mode hf \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --gpu-memory-utilization 0.75 --max-model-len 262144 --max-num-batched-tokens 16384 \
  --language-model-only --reasoning-parser qwen4
```

- 인자는 vLLM 의 DGX Spark 레시피에서 가져왔다. 다만 `--trust-remote-code` 대신 저장소의 `tokenizer-compat/` 를 썼다(4장).
- 이 인자로 시험 기동은 280 s 에 준비되었다.

**nvidia/Gemma-4-31B-IT-NVFP4** (밀집, MLP 만 NVFP4, 체크포인트 32.7 GB). 이미지 A. 노드 1대에서 돌았다. 텍스트만 쓴다.

```
nvidia/Gemma-4-31B-IT-NVFP4 --revision 4135a98a9b728a548947683219633b25682223ac --quantization modelopt \
  --kv-cache-dtype fp8 --gpu-memory-utilization 0.7 --max-model-len 65536 \
  --max-num-batched-tokens 4096 --load-format safetensors \
  --language-model-only --reasoning-parser gemma4
```

- 인자는 BF16 판과 같고 `--quantization modelopt` 만 더했다. 이미지 A 와 B 모두 이것을 `modelopt_fp4`(NVFP4, W4A4)로 읽는다(GPU 없이 vLLM `ModelConfig` 를 만들어 확인). MLP 는 NVFP4, attention 과 비전 타워와 `lm_head` 는 BF16 이다.
- 체크포인트 크기는 32,666,144,105 바이트(약 32.7 GB)로 BF16 판의 약 절반이다. 대역폭 상한은 273 ÷ 32.7 ≈ 8.3 tok/s 이고, 실측 생성 속도는 6.8 tok/s(BF16 의 약 1.8배)였다(3장).
- KV 캐시 scale 이 체크포인트에 없다(4장 7번).

**LGAI-EXAONE/EXAONE-4.5-33B** — 이미지 A, BF16, Gemma 4 와 같은 메모리 인자(`--max-num-batched-tokens 4096`, `--language-model-only`)와 `--reasoning-parser qwen3` 로 노드 1대에서 돌았다. 라이선스가 비상업(EXAONE AI Model License 1.2 NC)이라 이 문서에는 측정값을 싣지 않는다.

## 3. 측정 속도 (노드 1대)

### 전체 격자 (2026-12-14/15)

`speed/spark_bench.py` 로 입력 길이 3개 × 동시 요청 수 3개를 쟀다. 7개 구성(노드 1대 6개 + 5장의 TP=2 1개), 63칸 모두 오류 0건이다. 모든 칸의 값(첫 토큰 최소/최대, prefill tok/s, 생성 토큰 수, 수락률)은 [`figures/speed_grid.csv`](figures/speed_grid.csv)에 있다.

![입력 1k 토큰, 동시 요청 수별 요청당 생성 속도](figures/decode_grid_1k.svg)

![동시 요청 16건의 서버 전체 출력 속도](figures/server_out_c16.svg)

요청당 생성 속도 (tok/s, 중앙값). 열은 입력 토큰 · 동시 요청 수다.

| 모델 | 1k c1 | 1k c4 | 1k c16 | 8k c1 | 8k c4 | 8k c16 | 32k c1 | 32k c4 | 32k c16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B NVFP4 | 117.7 | 69.8 | 47.1 | 103.8 | 60.9 | 34.4 | 104.3 | 41.8 | 13.2 |
| Qwen4-35B-A3B FP8 | 54.0 | 30.8 | 21.5 | 50.7 | 29.0 | 17.5 | 55.5 | 23.3 | 11.4 |
| gpt-oss-120b MXFP4 | 34.8 | 22.6 | 16.3 | 33.3 | 20.7 | 14.1 | 29.3 | 15.1 | 6.2 |
| Qwen3.8-27B NVFP4 | 28.4 | 19.0 | 17.8 | 21.6 | 14.1 | 9.8 | 19.3 | 10.4 | 4.0 |
| Gemma-4-31B-it NVFP4 | 6.8 | 6.6 | 6.1 | 6.7 | 5.9 | 4.2 | 6.4 | 3.3 | 1.2 |
| Gemma-4-31B-it BF16 | 3.7 | 3.6 | 3.4 | 3.7 | 3.2 | 2.5 | 3.5 | 2.2 | 0.9 |

서버 전체 출력 속도 (tok/s). 조건의 생성 토큰 합 ÷ 그 조건의 요청이 하나라도 처리 중이던 시간.

| 모델 | 1k c1 | 1k c4 | 1k c16 | 8k c1 | 8k c4 | 8k c16 | 32k c1 | 32k c4 | 32k c16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B NVFP4 | 106.6 | 248.8 | 338.9 | 85.4 | 164.7 | 205.1 | 50.7 | 67.6 | 73.4 |
| Qwen4-35B-A3B FP8 | 51.2 | 114.8 | 159.6 | 44.8 | 89.6 | 118.2 | 35.3 | 54.0 | 63.7 |
| gpt-oss-120b MXFP4 | 33.6 | 86.3 | 122.8 | 30.2 | 67.3 | 86.9 | 20.8 | 33.8 | 38.1 |
| Qwen3.8-27B NVFP4 | 26.9 | 66.5 | 125.5 | 18.8 | 40.0 | 60.8 | 11.9 | 18.8 | 22.4 |
| Gemma-4-31B-it NVFP4 | 6.7 | 24.2 | 44.8 | 6.3 | 20.0 | 31.1 | 4.0 | 7.3 | 8.5 |
| Gemma-4-31B-it BF16 | 3.7 | 13.0 | 24.8 | 3.5 | 11.5 | 18.7 | 2.5 | 5.3 | 6.5 |

첫 토큰 시간 (s, 중앙값). 동시 16건은 자리 대기 시간이 들어간다.

| 모델 | 1k c1 | 1k c4 | 1k c16 | 8k c1 | 8k c4 | 8k c16 | 32k c1 | 32k c4 | 32k c16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B NVFP4 | 0.2 | 0.6 | 5.9 | 1.1 | 3.9 | 14.1 | 5.2 | 17.6 | 51.4 |
| Qwen4-35B-A3B FP8 | 0.3 | 1.0 | 12.8 | 1.3 | 4.5 | 22.1 | 5.2 | 15.3 | 53.6 |
| gpt-oss-120b MXFP4 | 0.5 | 1.1 | 17.5 | 1.6 | 5.9 | 33.3 | 7.2 | 26.3 | 89.2 |
| Qwen3.8-27B NVFP4 | 0.6 | 1.9 | 16.1 | 3.3 | 13.5 | 46.7 | 16.2 | 58.4 | 162.8 |
| Gemma-4-31B-it NVFP4 | 0.6 | 2.2 | 33.6 | 5.5 | 15.1 | 90.3 | 47.5 | 121.2 | 455.1 |
| Gemma-4-31B-it BF16 | 1.1 | 3.7 | 62.5 | 8.1 | 20.1 | 141.7 | 57.2 | 145.5 | 567.7 |

측정 조건:

- 노드 1대에 서버 1개, 2장의 서버 인자 그대로(모두 `--max-num-seqs 8`). 한 노드에서 한 번에 서버 하나만 돌렸다.
- 입력: 한국어 기술 문서 말뭉치에서 자른 1k/8k/32k 토큰 조각 + 요약 지시. 요청마다 다른 nonce 와 다른 말뭉치 구간으로 시작해 prefix cache 가 prefill 을 줄이지 않는다.
- 동시 요청 1/4/16, 조건마다 3회 반복(요청 수 = 3 × 동시 요청 수), 최대 생성 512토큰, greedy(temperature 0), thinking 끔, seed 42. gpt-oss 는 `reasoning_effort: low` 이고 추론 토큰도 생성 속도에 들어간다.
- 서버가 `--max-num-seqs 8` 이라 동시 16건이면 절반은 빈 자리를 기다린다. 그래서 c16 의 첫 토큰 시간은 대기 시간을 포함하고, 최대값은 중앙값의 약 2배다(예: Gemma BF16 32k c16 최대 1,086 초).

읽는 법:

- 동시 요청 1건의 prefill 속도(입력 토큰 ÷ 첫 토큰 시간, 8k 기준): Qwen3.6 7,491, Qwen4 6,182, gpt-oss 5,087, Qwen3.8 2,488, Gemma NVFP4 1,471, Gemma BF16 1,014 tok/s.
- 추측 디코딩 수락률(수락 토큰 ÷ 초안 토큰): Qwen3.6 MTP 0.54–0.60, Qwen4 MTP 0.59–0.66, Qwen3.8 DFlash2 0.15–0.28. DFlash2 는 입력 1k 에서 가장 높고 32k 에서 가장 낮다.
- **Gemma NVFP4 와 BF16:** 생성은 약 1.8배(입력 1k 에서 c1 1.85배, c4 1.84배, c16 1.80배, c16 서버 출력 44.8 대 24.8). prefill 이득은 입력이 길수록 작다. 동시 1건 첫 토큰이 1k 0.55 대 1.06 초, 8k 5.5 대 8.1 초, 32k 47.5 대 57.2 초다.
- Qwen4 FP8 의 요청당 생성 속도는 격자의 모든 칸에서 Qwen3.6 NVFP4 보다 낮고, 동시 1–4건에서는 절반 이하다(1k c1 54.0 대 117.7, 4장 5번).

### 이전 측정 (조건이 다름)

격자보다 먼저 잰 값이다. 위 격자와 질문, 동시 요청 수, 생성 길이가 다르므로 두 표의 숫자를 섞어 비교하지 않는다.

| 모델 | 형식 | 추측 디코딩 | 요청당 생성 속도 (tok/s) | 약 16k 토큰 입력의 첫 토큰 (s) |
|---|---|---|---|---|
| Qwen3.6-35B-A3B | NVFP4 | MTP 3토큰 | 59.5 | 2.5 |
| Qwen4-35B-A3B | FP8 | MTP 3토큰 | 23.0 | 3.1 |
| gpt-oss-120b | MXFP4 | 없음 | 20.5 | 3.5 |
| Qwen3.8-27B | NVFP4 | DFlash2 8토큰 | 18.7 | 7.7 |
| Gemma 4 31B | BF16 | 없음 | 3.7 | 23.1 |

![요청당 생성 속도](figures/decode_tps_1node.svg)

![약 16k 토큰 입력의 첫 토큰 시간](figures/ttft_16k_1node.svg)

측정 조건:

- 노드 1대, 2장의 서버 인자 그대로. 요청은 OpenAI 호환 `/v1/chat/completions` 스트리밍이다.
- greedy(temperature 0), thinking 끔(`enable_thinking=false`). gpt-oss 는 추론을 끌 수 없어 `reasoning_effort: low` 이고, 답 앞의 추론 토큰(요청당 중앙값 30–70토큰)도 생성 속도에 들어간다. 그래서 체감 속도는 표보다 느리다.
- 생성 속도: 한국어 객관식 질문(짧은 입력, 문서 없음)을 동시 4건으로 보냈다. 요청마다 (생성 토큰 − 1) ÷ (마지막 토큰 시각 − 첫 토큰 시각)을 구하고, 그 중앙값을 적었다. 최대 생성 16,384토큰.
- 첫 토큰 시간: 약 16k 토큰의 한국어 기술 문서 문맥과 질문을 동시 2건으로 보냈다. 요청을 보낸 뒤 첫 토큰까지의 시간의 중앙값이다. 요청마다 문맥 조각의 순서가 달라 prefix cache 가 prefill 을 줄이지 않는다.
- 모델마다 서버 인자가 조금 다르다. Gemma 4 는 `--max-num-batched-tokens 4096`, 나머지는 16384 다. `--gpu-memory-utilization` 은 0.7–0.8 이다. Qwen4 만 이미지 B 다.

## 4. 함정과 해결

**1. Gemma 4 31B 가 기동 중 OOM 으로 죽는다 (영상 입력 프로파일링)**

- 증상: 가중치 58.9 GiB 를 올린 뒤 `Encoder cache will be initialized with a budget of 16384 tokens, and profiled with 6 video items of the maximum feature size.` 직후 컨테이너가 `exit=137 oom_killed=true` 로 끝난다.
- 원인: `--limit-mm-per-prompt '{"image": 0}'` 은 이미지만 막는다. Gemma 4 는 영상(과 오디오) 입력도 받아서, vLLM 이 영상 입력 최대치로 인코더를 프로파일링했다.
- 해결: `--language-model-only`. 모든 모달리티 한도가 0 이 되고 비전 타워를 올리지 않는다.
- 확인: 다음 기동은 이 단계를 지나갔다. 다만 바로 다음 함정(2번)으로 다시 죽었다.

**2. 밀집 BF16 모델이 첫 프로파일링 실행에서 OOM 으로 죽는다 (`--max-num-batched-tokens 16384`)**

- 증상: Gemma 4 31B 가 가중치 57.8 GiB 로드와 torch.compile 뒤, 첫 프로파일링 실행 중 `exit=137 oom_killed=true`. 같은 크기대의 다른 BF16 밀집 모델(EXAONE 4.5 33B)도 같았다.
- 원인: 앞 서버의 메모리가 덜 풀린 것은 아니다. 118 GiB 가 비어 있는 노드에서 같은 인자로 띄워도 같은 단계에서 죽었다. 한 번에 16384 토큰을 처리하는 프로파일링의 메모리가 60 GB 급 가중치 위에 얹혀 모자란 것으로 본다(추정).
- 해결: `--max-num-batched-tokens 4096`. chunked prefill 이라 16k 토큰 이상 입력도 그대로 처리한다.
- 확인: 같은 노드에서 4096 으로 기동했다. KV 캐시 25.14 GiB(273,595 토큰), 시험 요청 정상. 기동 중 최소 가용 메모리가 1 GiB 로 여유는 작다. 이후 이 인자로 전체 측정을 마쳤다.

**3. Qwen3.8-27B NVFP4 + DFlash2 가 노드 1대, `--gpu-memory-utilization 0.8` 에서 죽는다**

- 증상: 한 번은 KV 캐시 61.2 GiB 할당 뒤 FlashInfer autotune(fp4_gemm) 도중 서버가 끝났다. 다른 날은 0.8 에서 OOM kill 되었다.
- 원인: 첫 경우는 컨테이너가 지워져 종료 코드가 남지 않아 확인하지 못했다. 둘째 경우는 메모리 부족이다.
- 해결: `--gpu-memory-utilization 0.7`. 서버가 죽으면 컨테이너를 지우기 전에 `docker inspect -f '{{json .State}}' <컨테이너>` 를 남긴다. `OOMKilled` 와 `ExitCode` 로 원인을 가른다.
- 확인: 0.7 로 기동해 3장의 측정을 마쳤다.

**4. Qwen4-35B-A3B 가 이미지 A 에서 뜨지 않고, 공식 토크나이저는 원격 코드를 요구한다**

- 증상: 구조 `qwen4_moe` 를 이미지 A 의 vLLM(0.30.1)이 모른다. 공식 토크나이저(`tokenization_qwen4.py`, `encoding_qwen4.py`)는 `trust_remote_code=True` 가 필요하다.
- 해결: 이미지 B(vLLM 0.35.0rc1.dev866) + `--tokenizer <스냅샷>/tokenizer-compat --tokenizer-mode hf`. `tokenizer-compat/` 는 tokenizer.json 과 Jinja 템플릿이라 코드 실행 없이 읽힌다. 이 구조의 기본 토크나이저 모드(qwen4)는 저장소의 파이썬 인코더를 요구해 요청에 400 을 낸다.
- 확인: 시험 기동에서 `enable_thinking=false` 요청은 reasoning 토큰 0 개, `true` 는 78토큰 생각 뒤 같은 답을 냈다.
- 한계: compat 템플릿은 공식 인코더와 프롬프트 토큰이 다를 수 있다(저장소 README 는 "backward compatibility only" 라고 적는다). 비교하려면 원격 코드를 실행해야 해서 하지 않았다.

**5. Qwen4-35B-A3B FP8 의 생성 속도가 낮다 (원인 미확인)**

- 증상: 활성 파라미터가 같은 크기인 Qwen3.6-35B-A3B NVFP4 가 59.5 tok/s 인데, Qwen4-35B-A3B FP8 은 23.0 tok/s 다(3장). FP8 은 4비트보다 읽을 바이트가 약 2배라 느린 것은 당연하지만, 차이가 그보다 크다.
- 의심: GB10(SM_121)에서 vLLM 의 FP8 MoE 백엔드가 느린 경로(TRITON)로 떨어지는 문제가 보고되어 있다: [vllm-project/vllm#43507](https://github.com/vllm-project/vllm/issues/43507). 이 이슈는 tensor/token-scaled FP8 에 관한 것이라, 이 체크포인트의 scale 방식과 맞는지부터 확인해야 한다.
- 확인 방법(아직 하지 않음): 서버 로그에서 `Using ... Fp8 MoE backend` 줄을 찾는다. 공식 4비트 판이 나오면 다시 잰다.

**6. greedy(temperature 0)인데 실행마다 답이 달라진다 (원인 미확인)**

- 증상: 같은 서버에 같은 문항을 두 번 보내면, 생성 한도에 걸리지 않은 문항끼리도 출력이 다르고 일부는 최종 답이 바뀐다.
- 추정: 서버가 요청을 묶어 계산하는 배치 구성(동시 요청 수)에 따라 부동소수점 결과가 조금씩 달라지고, 점수가 비슷한 두 후보가 뒤바뀐 뒤 생성이 갈라진다. 추측 디코딩과 NVFP4 커널도 배치에 따라 결과가 달라질 수 있다.
- 대응: 모델이나 설정을 비교할 때 한 번 실행으로 결론 내지 않는다. 핵심 비교는 반복하고 변동 폭을 함께 적는다.

**7. Gemma-4-31B-IT-NVFP4 는 FP8 KV 캐시를 선언하지만 scale 이 없다**

- 체크포인트 설정은 FP8 KV 캐시를 선언하지만 `k_scale`/`v_scale` 텐서가 0개다. vLLM 은 scale 1.0 을 쓴다. BF16 판을 `--kv-cache-dtype fp8` 로 띄운 것과 같은 조건이다.
- 확인: 체크포인트 index 와 vLLM 코드를 읽어 확인했다. 이 상태로 서버를 띄워 3장의 격자를 쟀다. scale 1.0 이 답의 품질에 주는 영향은 재지 않았다.

## 5. 노드 2대 (TP=2)

nvidia/Qwen3.8-27B-NVFP4 + DFlash2 를 두 노드에 TP=2 로 나눠 띄우고, 3장과 같은 격자를 쟀다(2026-12-15, 9칸 모두 오류 0건).

![노드 2대 TP=2 와 노드 1대의 요청당 생성 속도](figures/tp2_vs_1node.svg)

| 입력 · 동시 | 요청당 생성 1대 | 요청당 생성 TP=2 | 서버 출력 1대 | 서버 출력 TP=2 | 첫 토큰 1대 (s) | 첫 토큰 TP=2 (s) |
|---|---:|---:|---:|---:|---:|---:|
| 1k · 1 | 28.4 | 48.1 | 26.9 | 45.6 | 0.6 | 0.4 |
| 1k · 4 | 19.0 | 31.6 | 66.5 | 112.2 | 1.9 | 1.3 |
| 1k · 16 | 17.8 | 21.9 | 125.5 | 153.9 | 16.1 | 13.3 |
| 8k · 1 | 21.6 | 34.7 | 18.8 | 30.0 | 3.3 | 2.3 |
| 8k · 4 | 14.1 | 22.6 | 40.0 | 62.1 | 13.5 | 10.0 |
| 8k · 16 | 9.8 | 12.7 | 60.8 | 80.6 | 46.7 | 34.7 |
| 32k · 1 | 19.3 | 31.2 | 11.9 | 18.3 | 16.2 | 11.5 |
| 32k · 4 | 10.4 | 16.0 | 18.8 | 28.5 | 58.4 | 37.8 |
| 32k · 16 | 4.0 | 5.5 | 22.4 | 31.5 | 162.8 | 115.3 |

- 요청 하나의 생성 속도는 동시 1–4건에서 1.5–1.7배다(1k c1 48.1 대 28.4). 동시 16건에서는 1.2–1.4배로 줄고, 1k c16 서버 출력은 1.23배(153.9 대 125.5)다. 장비를 2배 쓰고 처리량은 그만큼 늘지 않는다.
- 32k 동시 1건의 첫 토큰은 16.2 초에서 11.5 초로 준다(prefill 1,986 → 2,799 tok/s).
- DFlash2 수락률은 노드 1대와 같다(0.15–0.28).
- **노드 1대 서버 2개를 따로 띄운 구성은 재지 않았다.** 처리량만 보면 그쪽이 나을 수 있지만 수치가 없다.
- TP=2 는 두 노드를 모두 쓰고, 한 노드가 멈추면 서버 전체가 멈춘다.

### 설정

- 두 노드에 같은 이미지, 같은 모델 스냅샷(같은 경로)을 둔다.
- 두 노드의 `vllm serve` 인자는 같고, `--node-rank` 와 `--headless` 만 다르다. rank 0 이 API 를 열고, rank 1 은 `--headless` 로 계산만 한다.

```
# 두 노드 공통
nvidia/Qwen3.8-27B-NVFP4 --revision dbb8f445b3145f8a4c18ddc769f032d57d32867c \
  --tensor-parallel-size 2 --nnodes 2 --master-addr <rank 0 의 200G 링크 주소> --master-port <포트> \
  --kv-cache-dtype fp8 --gpu-memory-utilization 0.8 --max-model-len 262144 --max-num-seqs 8 \
  --max-num-batched-tokens 16384 --enable-chunked-prefill --async-scheduling --enable-prefix-caching \
  --speculative-config '{"method":"dflash", ... ,"num_speculative_tokens":8,"draft_tensor_parallel_size":2}' \
  --load-format safetensors --reasoning-parser qwen3
# rank 0: --node-rank 0          rank 1: --node-rank 1 --headless
```

- 노드 간 통신(NCCL)을 200G 링크의 RDMA(RoCE)로 보내려고 컨테이너에 다음을 더한다. 인터페이스와 장치 이름은 노드마다 `ip link`, `ibv_devices` 로 확인한다.

```
--device /dev/infiniband \
-e NCCL_SOCKET_IFNAME=<200G 인터페이스> -e GLOO_SOCKET_IFNAME=<200G 인터페이스> -e TP_SOCKET_IFNAME=<200G 인터페이스> \
-e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=<RoCE 장치 2개, 쉼표로> -e NCCL_IGNORE_CPU_AFFINITY=1 \
-e NCCL_DEBUG=INFO      # 실제로 쓰는 전송 방식을 로그에 남긴다
```

- 확인: 서버 로그에 `NET/IB : Using [0]<RoCE 장치 1>:1/RoCE [1]<RoCE 장치 2>:1/RoCE` 와 `Using network IB` 가 찍혔다. 링크 2개가 모두 NCCL 에 쓰이고, 소켓(TCP)으로 떨어지지 않았다.
- TP=2 에서는 노드마다 가중치의 절반만 읽는다. 그래서 밀집 모델의 생성 속도 상한이 1노드보다 높다. 위 표의 동시 1건 1.6–1.7배가 그 효과다.
