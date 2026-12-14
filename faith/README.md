# 근거 점검 (faithfulness)

답변이 모델에게 준 근거(문서와 질문)에 있는 내용만 말하는지 잰다. 방법은 RAGAS(Es et al., [arXiv 2309.15217](https://arxiv.org/abs/2309.15217))의 faithfulness 다. 정답 여부는 재지 않는다. 코드는 RAGAS 에서 옮기지 않았고, 프롬프트도 새로 썼다.

## 방법

1. 판정 모델이 답을 주장 문장으로 나눈다(최대 20개). 객관식(`choices` 가 있는 문항)은 「정답은 <고른 보기의 내용>이다」를 주장 하나로 넣는다.
2. 판정 모델이 주장마다 근거 한 문장을 쓰고 supported 를 판정한다. 자료에 없거나, 자료와 다르거나, 일반 지식에만 기대면 false 다.
3. 점수 = supported 주장 수 / 판정된 주장 수.

- 두 단계 모두 temperature 0, seed 42, thinking 끔이고, JSON schema(`response_format`)로 답을 받는다. 판정 프롬프트는 한국어다.

## 입력과 출력

- `--dataset ITEMS.jsonl`: 문항 한 줄에 `{"id", "question", "context", "choices"(선택)}`. `context` 는 답변 모델에게 준 근거 문서다.
- `--answers LABEL=ANSWERS.jsonl`(여러 개 가능): 답 한 줄에 `{"id", "content", "correct"(선택)}`. `LABEL` 은 답변 모델 이름이다.
- `--out OUT.jsonl`: 답 하나에 한 줄(model, id, correct, claims, supported, reasons, score). 마지막에 stdout 으로 요약 한 줄(답 모델마다 mean, n_scored, n_error, missing_verdicts)을 쓴다.

```bash
python3 faith/faith_judge.py --base-url http://127.0.0.1:8000 --model <judge id> \
    --dataset items.jsonl --answers modelA=answers_a.jsonl modelB=answers_b.jsonl --out faith.jsonl
```

## 한계

- 판정 모델도 틀린다. 일부 표본을 사람이 따로 판정해 일치율을 재 두는 것이 좋다.
- 판정 모델과 같은 계열 모델의 답은 후하게 판정될 수 있다.
- 주장 나누기가 판정 모델마다 다르므로 두 판정 모델의 주장 수준 일치는 비교하지 않는다. 답 단위 점수만 비교한다.
