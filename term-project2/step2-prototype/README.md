# 연구실 인수인계 노트 (Step 2 프로토타입)

자연어처리 Term Project #2 · Step 2. 실험실 대학원생의 실험 메모를 **연구노트 초안**으로 정리하고, 쌓인 기록으로 **신입생 질문에 답하고**, 졸업 때 **인수인계 문서**를 만드는 LLM 파이프라인.

- LLM: 로컬 오픈소스 모델 **Qwen2.5 7B** (Ollama). 비용이 들지 않고 연구실 데이터가 PC 밖으로 나가지 않는다.
- 선택: `LLM_BACKEND=claude`로 Claude API로 바꿔 실행할 수 있다.

## 파이프라인

| 단계 | 입력 | 출력 |
|---|---|---|
| ① 연구노트 정리 `structure_memo` | 짧은 실험 메모 + 파일 날짜·기록자 | 분야 팩 18개 항목의 연구노트 초안(JSON) + 빠진 필수 항목에 대한 되묻기 |
| ② 기록 받아 쓰기 `answer` | 질문 | 연구노트 검색(문자 n-gram TF-IDF, 상위 5건) → 근거 ID가 붙은 답변 |
| ③ 인수인계 문서 `handover` | 쌓인 연구노트 전체 | 기준 조건, 규칙, 실패 사례, 남은 과제 (항목마다 근거 ID) |

분야별 차이는 `packs/optics.json`(기록 항목, 용어집)에 둔다. 다른 분야는 이 파일만 바꾸면 된다.

## 데이터 (toy dataset, 합성)

`data/build_toy.py`가 생성한다. 가상의 졸업생 '박선배'가 1년간 남긴 HOE(홀로그래픽 광학소자) 기록 실험 메모 24건.

- `data/memos/N01~N24.txt` : 약어와 누락이 섞인 원문 메모
- `data/gold/N01~N24.json` : 정답 연구노트
- `data/questions.jsonl` : 신입생 질문 50개와 정답, 근거 노트
- `data/handover_checklist.json` : 인수인계 문서가 담아야 할 핵심 항목 12개

최적 노출 시간, 필름 노화, 습도·온도, UV 경화, 테이블 진동 대기 같은 연구실 노하우가 여러 메모에 흩어지도록 구성했다. 실제 연구노트가 아닌 합성 데이터이며, 공공 데이터(ScienceON 국가 R&D 보고서)와 실제 연구노트로의 확장은 Step 3에서 한다.

## 실행

```bash
# 1) Ollama 설치 후 모델 받기
ollama pull qwen2.5:7b
# 2) 환경
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
python data/build_toy.py
# 3) 평가 (결과: outputs/results.json, 중간 결과는 outputs/에 캐시)
python src/run_eval.py all
python src/repeat_handover.py      # 인수인계 반복 생성 (temperature 0.7, 3회)
python src/generic_handover.py     # 주제 힌트 없는 프롬프트 비교
python src/make_figures.py
# 4) 직접 사용
python src/app.py note "오늘 532 20초 5mW 1:1 DE 70% 습도 50"
python src/app.py ask "532 기준 노출 조건은?"
python src/app.py handover
```

## 평가 방법

- **연구노트 정리**: 정답 연구노트와 항목별 비교. 숫자·날짜·판정은 정확 일치, 짧은 글 항목은 숫자·핵심어 규칙으로 비교. 지어낸 값(정답은 비었는데 채움)과 놓친 값 비율도 계산. 서술 항목(실험 종류, 원인, 다음 할 일)은 문자 bigram F1로 따로 집계.
- **질의응답**: 50문항. 기록 없이 답하기(closed book) / 원문 메모 검색 / 구조화 노트 검색 / 노트+원문 검색 네 방식 비교. 정답률, 검색 recall@5, 정답 근거 인용률.
- **인수인계 문서**: 체크리스트 12항목 점수. 입력을 구조화 노트 / 원문 메모 / 핵심 수치+원문 한 줄 요약으로 바꿔 비교.

로컬 모델 판정은 같은 값도 오답으로 판정하는 등 신뢰하기 어려워, 연구노트는 규칙 채점, 인수인계 문서는 작성자 수동 채점(`outputs/handover_manual_eval.json`)을 쓴다. 질의응답만 로컬 모델 판정을 쓰며, 22문항을 직접 판정해 20개 일치를 확인했다(`outputs/qa_judge_manual_check.json`).

## 결과 (Qwen2.5 7B, 비용 0원)

| 단계 | 지표 | 결과 |
|---|---|---|
| 연구노트 정리 | 사실 항목 정확도 / 지어낸 값 / 놓친 값 | 85.3% / 11.1% / 1.4% |
| 질의응답 | 정답률: 기록 없이 / 원문 검색 / 구조화 노트 검색 / 노트+원문 검색 | 4% / 36% / 30% / **42%** (사람 판정 52%, recall@5 92%) |
| 인수인계 문서 | 체크리스트 수동 점수 4회 평균: 구조화 노트 / 원문 메모 / 핵심 수치+원문 | 4.5 / **8.75** / 7.75 (12점 만점) |

- 질의응답 오답 29건 중 검색 실패는 3건, 나머지는 답변 생성 단계의 오류 (`outputs/qa_failure_analysis.json`).
- 인수인계 점수는 프롬프트에 적은 주제 힌트(파장별 조건, 습도·필름 보관·진동 등)가 체크리스트와 겹쳐 낙관적이다. 힌트를 빼면 4.5~5.5점 (`src/generic_handover.py`).
- 주요 오류: 메모에 없는 매질·필름 상태를 연구실 기본값으로 채움, 검색된 근거를 답변에서 잘못 사용, 긴 요약에서 기록과 반대되는 문장.

자세한 내용은 `report/1102543003_step2.pdf`.

`data/gold_v1/`과 `outputs/results_v1_original_gold.json`은 정답을 "메모에 적힌 값만" 기준으로 고치기 전의 정답과 결과다.
