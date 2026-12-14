# Kimi-K3.1-Pro 평가표의 정답 대조 항목

[Kimi-K3.1-Pro 모델 카드](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)(3. Evaluation Results)의 평가표 가운데, 오프라인에서 정답과 대조해 채점할 수 있는 세 항목을 OpenAI 호환 서버의 모델로 돌린다.

## 항목과 채점

| 세트 | 요청 수 | 프롬프트와 채점의 출처 | 대표값 |
|---|---|---|---|
| gpqa_diamond | 198문항 × 4회 = 792 | [openai/simple-evals](https://github.com/openai/simple-evals) `gpqa_eval.py`, `common.py` | 4회 평균 정답률 |
| mmmu_std10 | 1,730 | [MMMU-Benchmark/MMMU](https://github.com/MMMU-Benchmark/MMMU) `mmmu-pro/prompts.yaml`(cot), `infer/infer_gpt.py`, `evaluate.py` | std10 과 vision 정답률의 평균 |
| mmmu_vision | 1,730 | 같은 곳 | 위와 같음 |
| zerobench | 100문항 × 5회 = 500 | [jonathan-roberts1/zerobench](https://github.com/jonathan-roberts1/zerobench) README | pass@1(5회 평균), pass@5, pass^5 |

- GPQA: 선택지는 `random.Random(0)` 으로 섞는다. 행 목록을 4번 이어 붙인 순서대로 행마다 `rng.sample(range(4), 4)` 를 뽑는다. 채점은 `Answer: X` 정규식의 첫 일치다.
- MMMU-Pro standard: 질문 다음에 `A. 보기` 줄들과 CoT 지시를 붙인다. `<image N>` 은 `<image>` 로 바꾸고, 이미지는 텍스트 뒤에 등장 순서대로 붙인다. 반복 참조도 그대로 보낸다(한 문항은 35장). vision 은 지시문 하나와 이미지 한 장이다.
- MMMU-Pro 채점: `parse_multi_choice_response` 를 그대로 옮겼다. 답을 못 읽으면 임의로 고르는 대체 경로가 있다. 원본은 모듈 전역 `random.seed(42)` 를 써서 결과가 요청 순서에 달렸다. 여기서는 문항 id 로 시드를 정한 난수를 쓰고, 대체 경로를 쓴 수를 `fallback` 으로 센다.
- ZeroBench: 질문 뒤에 공식 지시문을 붙이고, 소문자로 바꾼 답의 마지막 `{...}` 를 정답과 정확히 비교한다.
- 옮겨 온 코드와 라이선스는 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) 에 있다.

## 설정

- Kimi 평가표와 같은 temperature 1.0, top-p 0.95 다. thinking 을 켜고(`chat_template_kwargs.enable_thinking`) 최대 생성은 81,920 토큰이다(Qwen 모델 카드의 어려운 문제 권장값). 나머지 샘플링 값은 모델의 `generation_config.json` 이 정한다.
- 시스템 프롬프트는 없다(infer_gpt.py 의 "You are ChatGPT…" 는 쓰지 않는다). 요청 시드는 `seed*1000 + 반복 번호` 다.
- 마지막 1,500자 안에서 60자 이하의 같은 조각이 8번 넘게, 400자 이상 그대로 반복되면 요청을 끊고 `finish: repetition` 으로 적는다. 숫자만 다른 줄의 반복(`Item 1: …`, `Item 2: …`)은 세기 문항의 정상 답일 수 있어서 끊지 않는다. 끊은 답도 그때까지의 내용으로 원본 채점기를 그대로 거친다. 원본 실행이라면 최대 토큰까지 반복했을 답이라, 답 줄이 없으면 GPQA 와 ZeroBench 는 틀리고 MMMU-Pro 는 무작위 보기를 고른다.
- 요청은 `--seed` 로 섞은 순서로 보낸다. SIGTERM 을 받으면(시간 상자) 시작하지 않은 요청은 보내지 않고, 그때 처리 중이던 요청은 `cut` 으로 적는다. 둘 다 오류로 세지 않고 `not_run` 에 넣는다.
- 요청이 실패하면 다시 보낸다(simple-evals 와 같다). 서버가 스트림 안에 오류를 보내거나 `finish_reason` 없이 끝낸 응답도 실패다.
  - HTTP 400(요청 거부)은 다시 보내지 않는다.
  - 서버가 정상(`/health`)인데 같은 요청이 3번 더 실패하면 그만 보낸다.
  - 그만 보낸 요청과 HTTP 400 은 빈 답으로 채점해 정답률과 pass@k, pass^k 의 분모에 남긴다(`error`). 원본 코드도 빈 답으로 채점한다. GPQA 와 ZeroBench 는 오답이 되고, MMMU-Pro 는 무작위 보기를 골라 약 10 % 확률로 맞는다. 실패 수는 요약의 `errors` 에 따로 남는다.
  - 원본과 다른 점: simple-evals 는 400 이 아닌 실패를 끝없이 다시 보낸다. 여기서는 서버가 정상일 때 3번까지만 다시 보낸다.
  - 서버가 600초 넘게 비정상이면 세트를 멈춘다(`server_down`). 그때 처리 중이던 요청은 `cut`, 나머지는 `not_run` 이다.
- 주의: 끊긴 세트의 점수는 무작위 표본에 가깝지만 같지 않다. 끊길 때 처리 중이던 요청(최대 동시 요청 수만큼)은 생각이 긴 요청이 많고, 이런 요청은 더 자주 틀린다. 그래서 끊긴 세트의 정답률은 약간 높게 나올 수 있다.

## 데이터

- GPQA 와 ZeroBench 는 Hugging Face 게이트 데이터다. 각자 이용 조건에 동의하고 직접 내려받는다. MMMU-Pro 는 게이트가 없지만 역시 직접 내려받는다. 이 저장소에는 데이터가 없다.
- 고정한 저장소 revision 과 원본 파일 sha256 은 [SOURCES.txt](SOURCES.txt) 에 있다. 내려받은 폴더(`<raw dir>`)가 그 경로 구조를 따라야 한다.
- GPQA 는 접근 조건으로 문항을 온라인에 공개하지 않겠다는 동의를 받고, ZeroBench 는 학습 말뭉치에 넣지 말라고 요청한다. 데이터, 요청 파일(`prep_kimi.py` 출력), 모델 출력은 커밋하거나 공개하지 않고, 보고서에 문항을 싣지 않는다.

## 실행

1. 원본 확인: `cd <raw dir> && grep -v '^#' <repo>/kimi/SOURCES.txt | grep . | sha256sum -c`
2. 요청 파일 만들기(pyarrow 가 필요하다): `python3 kimi/prep_kimi.py <raw dir> data/`
   - `data/{gpqa_diamond,mmmu_std10,mmmu_vision,zerobench}.jsonl` 과 `prep_meta.json` 이 생긴다.
3. 세트마다 실행한다(표준 라이브러리만 쓴다). 결과 파일 이름은 세트 이름으로 둔다.

   ```bash
   python3 kimi/kimi_eval.py --base-url http://127.0.0.1:8000 --model <id> \
       --requests data/gpqa_diamond.jsonl --out results/gpqa_diamond.jsonl --run-name gpqa \
       --concurrency 32 --max-tokens 81920 --temperature 1.0 --top-p 0.95 --seed 42 --live-dir live
   ```

   - 마지막 줄은 JSON 요약이다. 결과 파일 한 줄은 요청 하나의 채점, 읽은 답, finish 이유, 토큰 수다(전체 응답은 남기지 않는다).
   - `code_version` 은 `kimi/VERSION` 파일 내용이다(없으면 `unknown`). 예: `git rev-parse HEAD > kimi/VERSION`.
4. 진행은 실시간 보기(`live/index.html`)로 본다. `--live-dir live` 로 주면 `live/state.json` 을 1초마다 쓴다(`--live-dir -` 는 끈다). `python3 -m http.server 8090 -d live` 로 열고 브라우저에서 `http://127.0.0.1:8090/` 을 본다.
   - 문항 이름은 `<id>#<반복 번호>` 다. 이미지가 든 요청은 질문 글 앞에 `[이미지 N장]` 만 적고 이미지는 보이지 않는다. GPQA 는 앞의 고정 지시문을 빼고 질문 본문부터 보인다.
   - 카드는 가장 오래 걸린 4건만 보인다(2x2 격자). 동시 요청이 더 많으면 머리줄에 `요청 중 N` 으로 전체 수를 적는다.
   - 다시 보낸 요청은 같은 칸에서 생각 글과 답을 처음부터 다시 보인다. `cut` 과 보내지 않은 요청은 진행 수와 정답 수에 넣지 않는다(요약과 같다).
   - 최근 문항 표의 토큰 칸은 비어 있다(추론 토큰을 세지 않는다). 실시간 보기는 결과 파일과 요약에 영향을 주지 않는다.
5. 점수: `python3 -I kimi/score.py data results > scores.json`. 결과 폴더를 여러 개 줄 수 있다(세트를 다른 서버에서 나눠 돌린 경우). 시간 상자로 끊긴 세트도 끝난 요청으로 점수를 낸다(`not_run` 이 남은 요청 수다).
