# 연구실 인수인계 노트 (Step 3: 데이터 확장 · 파인튜닝)

자연어처리 Term Project #2 · Step 3. Step 2 프로토타입의 가장 큰 오류였던 **"메모에 없는 값을 지어내는 것"**을 줄이기 위해,
규칙 기반 합성 데이터로 학습 데이터를 늘리고 로컬 모델(Qwen2.5-3B-Instruct)을 QLoRA로 파인튜닝했다. 비용 0원.

## 구성

| 파일 | 내용 |
|---|---|
| `data/gen_synth.py` | 합성 학습 데이터 생성기 → `train.jsonl`(1,000), `dev.jsonl`(100). 정답은 "메모에 적힌 값만", 참조 표현("같은조건")은 null |
| `data/gen_synth.py --v2` | 보강 데이터(v2): 방해 숫자, 설정/측정 병기, 재측정, 3파장 메모 추가 → `train_v2.jsonl`, `dev_v2.jsonl` |
| `data/build_test2.py` | 독립 평가 세트 2: 생성기와 무관하게 손으로 쓴 다른 문체 메모 12건 → `test2.jsonl` |
| `src/train_lora.py` | QLoRA 학습 (4비트 NF4, LoRA r=16, 1 epoch, 손실은 정답 JSON 토큰에만) |
| `src/eval_struct.py` | 메모 → 연구노트 평가 (Step 2 규칙 채점 재사용) |
| `src/qa_downstream.py` | 파인튜닝 모델이 만든 노트로 Step 2 질의응답을 다시 실행 |
| `src/errs.py` | 항목별 오답 목록 출력 (오류 분석용) |
| `src/make_figs.py` | 보고서 그림 |
| `src/run_experiments.sh` | 데이터 양 실험(250/500건)과 v2 학습·평가를 순서대로 실행 |
| `report/` | Technical report (`1102543003_step3.pdf`, 원본 `report.html`) |
| `src/common.py` | 경로·프롬프트·JSON 파싱 |
| `outputs/struct_results.json` | 모델 × 평가 세트별 결과 |

평가 세트 3종
- `step2test`: Step 2의 메모 24건 (학습에 쓰지 않음)
- `test2`: 문체가 다른 손글씨형 메모 12건 (학습에 쓰지 않음)
- `dev`: 합성 검증 100건 (학습 데이터와 같은 분포)

## 실행

```bash
python -m venv --system-site-packages .venv   # 기존 torch(CUDA) 재사용
.venv/Scripts/pip install "numpy<2" peft==0.12.0 accelerate==0.33.0
.venv/Scripts/pip install --no-deps bitsandbytes==0.43.3
python data/gen_synth.py && python data/build_test2.py
python src/train_lora.py --epochs 1 --n 1000
python src/train_lora.py --train train_v2.jsonl --out outputs/lora_qwen3b_v2
python src/eval_struct.py --system ft3b --set test2 --adapter outputs/lora_qwen3b_v2 --tag ft3b_v2
python src/eval_struct.py --system ft3b --set step2test   # base3b / ollama7b, test2 / dev
python src/eval_struct.py --system base3b_short --set step2test   # 원본 3B + 짧은 지시문 비교
python src/qa_downstream.py --tag ft3b_v2               # Ollama qwen2.5:7b 필요
```

Step 2 코드(`../step2-prototype/src`, 로컬에서는 `../step2/src`)의 분야 팩과 채점 함수를 가져다 쓴다.

## 결과

메모 → 연구노트 정리, 사실 항목 15개 기준 (자세한 내용은 `report/1102543003_step3.pdf`)

| 모델 | step2test 정확도 | 지어낸 값 | test2 정확도 | 지어낸 값 |
|---|---|---|---|---|
| Qwen2.5 3B 원본 (긴 지시문) | 0.600 | 0.233 | 0.600 | 0.244 |
| Qwen2.5 7B 원본 (Step 2 시스템) | 0.853 | 0.111 | 0.772 | 0.183 |
| 3B QLoRA v1 (합성 1,000건) | 0.947 | 0.022 | 0.944 | 0.006 |
| 3B QLoRA v2 (보강 1,000건)* | 0.975 | 0.003 | 1.000 | 0.000 |

\* v2는 v1의 시험 세트 오류를 보고 생성기를 보강했으므로 시험 세트 수치는 참고값이다.

- 학습 데이터 양(v1, 1 epoch): 250건 0.789, 500건 0.903, 1,000건 0.947 (step2test). 250, 500건 모델은 JSON 파싱 실패가 2~3건 있었다.
- 파인튜닝 모델은 메모에 적힌 원인·다음 할 일(서술 항목)을 대부분 비워 둔다(step2test 24건 중 5건만 채움).
- 그래서 이 노트로 Step 2 질의응답을 다시 돌려도 나아지지 않았다. 구조화 노트만 검색하면 정답률은 Step 2 0.30, v1 0.30, v2 0.22였고, 원문 메모를 함께 넣으면 0.42, 0.40, 0.40이었다.

## 한계

- 학습 데이터는 모두 합성이고, 시험 세트(24건, 12건)는 작으며 모두 본인이 썼다.
- 서술 항목 손실은 사실 항목 채점에 잡히지 않는다. 다음 보강에서 먼저 고칠 부분이다.
- 학습 seed 1개, 학습 1회 결과다.

## 저장소에 넣지 않은 것

LoRA 가중치(`outputs/lora_*`, 각 126MB)와 `outputs/ckpt`, `.venv`는 용량 때문에 제외했다. 위 명령으로 다시 만들 수 있다. 예측 결과(`outputs/preds_*.json`)와 합성 데이터(`data/*.jsonl`)는 포함했다.
