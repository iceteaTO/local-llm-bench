# local-llm-bench

OpenAI 호환 [vLLM](https://github.com/vllm-project/vllm) 서버에 올린 로컬 LLM 을 재는 작은 도구 모음이다. 모두 Python 표준 라이브러리만 쓴다(`kimi/prep_kimi.py` 만 pyarrow 가 필요하다).

## 요구 사항

- Python 3.12
- OpenAI 호환 서버(`/v1/chat/completions` 스트리밍, `/v1/models`). 아래 기능은 vLLM 에 맞춰져 있다.
  - `speed/spark_bench.py`: `/tokenize`, `/metrics`(`vllm:` 카운터)
  - `kimi/kimi_eval.py`: `/health`
  - 모든 도구: `chat_template_kwargs.enable_thinking`(thinking 을 켜고 끄는 모델용). gpt-oss 처럼 끌 수 없는 모델은 `--reasoning-effort` 를 쓴다(속도, 근거 점검).

## 도구

### 1. 속도 측정 — `speed/`

입력 길이와 동시 요청 수를 바꿔 가며 TTFT, prefill/decode 속도, 서버 출력 속도, speculative decoding 수락률을 잰다.

- 말뭉치(`--corpus`)는 **직접 준비해야 한다**(필수, 저장소에 없다). UTF-8 텍스트 파일이고, 가장 큰 `--inputs` 값보다 몇 배 길어야 한다. 프롬프트 지시문은 한국어 요약 요청이다.
- 요청마다 다른 nonce 와 다른 말뭉치 구간으로 시작해 서버의 prefix cache 가 prefill 을 줄이지 못하게 한다.

```bash
python3 speed/spark_bench.py --base-url http://127.0.0.1:8000 --model <id> --corpus my_corpus.txt \
    --out out/run1 --inputs 1000,8000,32000 --thinking off --concurrency 1,4,16 \
    --repeats 3 --max-tokens 1024 --seed 42
python3 -I speed/summarize_speed.py out/run1 [out/run2 ...] > speed.json
```

### 2. Kimi-K3.1-Pro 평가표 일부 재현 — `kimi/`

[Kimi-K3.1-Pro 모델 카드](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)의 평가표 중 GPQA-Diamond, MMMU-Pro(standard 10지선다, vision), ZeroBench 를 공식 프롬프트와 채점 코드대로 돌린다. 자세한 설정과 실행 순서는 [kimi/README.md](kimi/README.md).

```bash
python3 kimi/prep_kimi.py <raw dir> data/          # pyarrow 필요
python3 kimi/kimi_eval.py --base-url http://127.0.0.1:8000 --model <id> \
    --requests data/gpqa_diamond.jsonl --out results/gpqa_diamond.jsonl --run-name gpqa \
    --concurrency 32 --max-tokens 81920 --temperature 1.0 --top-p 0.95 --seed 42 --live-dir live
python3 -I kimi/score.py data results > scores.json
```

### 3. 실시간 보기 — `live/index.html`

`kimi_eval.py --live-dir live` 가 1초마다 쓰는 `live/state.json` 을 읽어, 처리 중인 요청 4건의 생각 글과 답, 진행 수, 정답률, 최근 끝난 문항을 보여 준다.

![실시간 보기 화면 (가짜 데이터로 그린 예시)](docs/dgx-spark/figures/live_viewer_synthetic.png)

위 화면은 화면 예시용 가짜 문항(`Sample question 1` 등)으로 그렸다. 실제 평가 문항은 들어 있지 않다.

```bash
python3 -m http.server 8090 -d live      # 브라우저에서 http://127.0.0.1:8090/
```

### 4. 근거 점검(faithfulness) — `faith/`

RAGAS 방식으로 답변을 주장 문장으로 나누고, 주장마다 답변 모델에게 준 근거 문서로 뒷받침되는지 판정 모델이 가린다. 입력 형식은 [faith/README.md](faith/README.md).

```bash
python3 faith/faith_judge.py --base-url http://127.0.0.1:8000 --model <judge id> \
    --dataset items.jsonl --answers modelA=answers_a.jsonl --out faith.jsonl
```

## DGX Spark (GB10) 현장 기록

NVIDIA GB10 장비(DGX Spark 계열) 2대에서 공개 모델을 vLLM 으로 서빙하며 확인한 장비 한계, 돌아간 서빙 인자, 함정과 해결, 노드 1대 실측 속도는 [docs/dgx-spark/README.md](docs/dgx-spark/README.md).

## 데이터 규칙

- 이 저장소에는 데이터셋, 요청 파일, 모델 출력이 없고, 앞으로도 넣지 않는다.
- GPQA 와 ZeroBench 는 Hugging Face 게이트 데이터셋이다. 각자 이용 조건에 동의하고 직접 내려받는다. MMMU-Pro 도 직접 내려받는다. 고정 revision 과 sha256 은 [kimi/SOURCES.txt](kimi/SOURCES.txt).
- **GPQA 와 ZeroBench 문항은 공개하면 안 된다.** GPQA 는 접근 조건으로 문항을 온라인에 평문이나 그림으로 공개하지 않겠다는 동의를 받고, ZeroBench 는 데이터가 학습 말뭉치에 들어가지 않게 해 달라고 요청한다. 요청 파일, 결과 파일, 실시간 보기 화면, 보고서에 문항이 들어가므로 공개 저장소나 공개 페이지에 올리지 않는다.

## 라이선스

- 이 패키지는 MIT 라이선스다([LICENSE](LICENSE)). 다른 프로젝트에서 옮긴 코드는 각자의 라이선스(MIT, Apache-2.0)를 따른다.
- 다른 프로젝트에서 옮긴 코드와 그 라이선스는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
