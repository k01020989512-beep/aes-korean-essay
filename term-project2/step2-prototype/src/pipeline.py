"""연구실 인수인계 노트: 핵심 파이프라인 3단계.

1) structure_memo : 말·메모 -> 분야 팩 형식의 연구노트 초안(+ 빠진 항목 질문)
2) answer         : 질문 -> 연구노트 검색(RAG) -> 출처가 붙은 답변
3) handover       : 쌓인 연구노트 -> 인수인계 문서
"""
import json, pathlib, re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from llm import call_json, nullable, ROOT

PACK = json.loads((ROOT / "packs" / "optics.json").read_text(encoding="utf-8"))
FIELDS = PACK["fields"]


# ---------- 1. 메모 -> 연구노트 초안 ----------
def record_schema() -> dict:
    props = {}
    for f in FIELDS:
        if "enum" in f:
            props[f["key"]] = {"type": "string", "enum": f["enum"]}
        else:
            props[f["key"]] = nullable(f["type"])
    props["missing_questions"] = {"type": "array", "items": {"type": "string"}}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


STRUCT_SYSTEM = """당신은 실험 연구실의 연구노트 정리 도우미다. 연구자가 남긴 짧은 메모를 정해진 항목의 연구노트 초안으로 정리한다.
규칙:
- 메모에 명시되었거나 메모 안에서 분명히 가리키는 값만 채운다. 추측하지 말고, 알 수 없으면 null.
- 날짜는 메모의 월/일과 기록 파일 날짜의 연도를 합쳐 YYYY-MM-DD로 쓴다. 실험자는 기록자 정보를 쓴다.
- 숫자 항목은 단위 없이 숫자만 쓴다 (예: 20초 -> 20).
- outcome은 메모의 결과로 판단한다: 목표에 맞는 결과면 '성공', 개선이 필요하면 '부분 성공', 기록 자체가 망가졌으면 '실패', 결과가 없으면 '미정'.
- cause와 next_action은 메모에 적힌 판단이나 교훈을 짧게 옮긴다.
- missing_questions: 필수 항목(아래 목록에서 필수) 중 메모에 없어 null로 남긴 것에 대해, 연구자에게 되물을 짧은 질문을 쓴다.
분야 팩 항목:
""" + "\n".join(f"- {f['key']}: {f['desc']}{' (필수)' if f.get('required') else ''}" for f in FIELDS) + \
    "\n용어집: " + ", ".join(f"{k}={v}" for k, v in PACK["glossary"].items())


def structure_memo(memo: str, file_date: str, author: str) -> dict:
    user = f"기록 파일 날짜: {file_date}\n기록자: {author}\n\n메모:\n{memo}"
    return call_json(STRUCT_SYSTEM, user, record_schema(), tag="structure")


UNIT = {"wavelength_nm": " nm", "exposure_time_s": "초", "power_mw": " mW", "temperature_c": "°C",
        "humidity_pct": "%", "efficiency_pct": "%"}


def render_note(nid: str, rec: dict, memo: str | None = None) -> str:
    """연구노트 초안을 사람이 읽는 텍스트로 (검색 색인과 인수인계 입력에 사용). memo를 주면 원문 메모도 붙인다."""
    lines = [f"[{nid}] 연구노트 초안 (본인 확인 전)"]
    for f in FIELDS:
        v = rec.get(f["key"])
        if v is not None:
            lines.append(f"- {f['desc'].split(' (')[0]}: {v}{UNIT.get(f['key'], '')}")
    if memo:
        lines.append(f"- 원문 메모: {memo}")
    return "\n".join(lines)


# ---------- 2. 검색 + 답변 ----------
class Index:
    """한국어 메모에 맞게 문자 n-gram TF-IDF로 노트를 색인한다."""

    def __init__(self, docs: dict):
        self.ids = list(docs)
        self.texts = [docs[i] for i in self.ids]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.X = self.vec.fit_transform(self.texts)

    def search(self, query: str, k: int = 5):
        s = (self.X @ self.vec.transform([query]).T).toarray().ravel()
        top = np.argsort(-s)[:k]
        return [(self.ids[i], self.texts[i]) for i in top]


ANSWER_SCHEMA = {"type": "object", "properties": {
    "answer": {"type": "string"},
    "citations": {"type": "array", "items": {"type": "string"}},
}, "required": ["answer", "citations"], "additionalProperties": False}

ANSWER_SYSTEM = """당신은 연구실 선배의 실험 기록을 바탕으로 신입생 질문에 답하는 도우미다.
- 주어진 기록에 있는 내용만으로 짧게 답한다. 기록에 없으면 '기록에서 찾을 수 없음'이라고 답한다.
- citations에는 답의 근거가 된 기록 ID(예: N02)만 넣는다."""

CLOSED_SYSTEM = """당신은 실험실 신입생의 질문에 답하는 도우미다. 이 연구실의 기록은 볼 수 없다.
아는 범위에서 짧게 답하고, 이 연구실 고유의 조건이라 알 수 없으면 '알 수 없음'이라고 답한다. citations는 빈 배열로 둔다."""


def answer(question: str, index: "Index | None", k: int = 5) -> dict:
    if index is None:
        out = call_json(CLOSED_SYSTEM, question, ANSWER_SCHEMA, tag="qa_closed")
        out["retrieved"] = []
        return out
    hits = index.search(question, k)
    ctx = "\n\n".join(t for _, t in hits)
    out = call_json(ANSWER_SYSTEM, f"기록:\n{ctx}\n\n질문: {question}", ANSWER_SCHEMA, tag="qa_rag")
    out["retrieved"] = [i for i, _ in hits]
    return out


# ---------- 3. 인수인계 문서 ----------
HANDOVER_SCHEMA = {"type": "object", "properties": {
    "standard_conditions": {"type": "array", "items": {"type": "object", "properties": {
        "setting": {"type": "string"}, "condition": {"type": "string"}, "sources": {"type": "array", "items": {"type": "string"}}},
        "required": ["setting", "condition", "sources"], "additionalProperties": False}},
    "rules": {"type": "array", "items": {"type": "object", "properties": {
        "rule": {"type": "string"}, "reason": {"type": "string"}, "sources": {"type": "array", "items": {"type": "string"}}},
        "required": ["rule", "reason", "sources"], "additionalProperties": False}},
    "failures": {"type": "array", "items": {"type": "object", "properties": {
        "case": {"type": "string"}, "cause": {"type": "string"}, "sources": {"type": "array", "items": {"type": "string"}}},
        "required": ["case", "cause", "sources"], "additionalProperties": False}},
    "open_issues": {"type": "array", "items": {"type": "string"}},
}, "required": ["standard_conditions", "rules", "failures", "open_issues"], "additionalProperties": False}

HANDOVER_SYSTEM = """당신은 졸업하는 대학원생의 실험 기록 전체를 받아 후배에게 줄 인수인계 문서를 만든다.
반드시 한국어로만 쓴다. 중국어나 영어 문장을 쓰지 않는다.
- standard_conditions: 레이저 파장별(532, 633, 473 nm, 3파장 순차 기록)로 가장 좋은 결과를 낸 기록의 조건을 수치 그대로 쓴다
- rules: 기록의 교훈에서 확인된 반드시 지킬 규칙과 그 이유 (습도, 온도, 필름 보관, 진동, UV 경화, 레이저 출력 등)
- failures: 효율이 낮았던 사례와 원인
- open_issues: 아직 확인되지 않은 점이나 후배가 이어서 확인할 점
- sources에는 그 내용이 직접 나온 기록 ID만 1~3개 넣는다. 모든 기록을 나열하지 않는다. 기록에 없는 내용은 쓰지 않는다."""


# 체크리스트 주제(습도, 필름 보관, 진동, 3파장 등)를 프롬프트에 적지 않은 일반 버전. 힌트 효과를 확인하는 비교용.
HANDOVER_SYSTEM_GENERIC = """당신은 졸업하는 대학원생의 실험 기록 전체를 받아 후배에게 줄 인수인계 문서를 만든다.
반드시 한국어로만 쓴다. 중국어나 영어 문장을 쓰지 않는다.
- standard_conditions: 실험 조건별로 가장 좋은 결과를 낸 기록의 조건을 수치 그대로 쓴다
- rules: 기록의 교훈에서 확인된 반드시 지킬 규칙과 그 이유
- failures: 효율이 낮았던 사례와 원인
- open_issues: 아직 확인되지 않은 점이나 후배가 이어서 확인할 점
- sources에는 그 내용이 직접 나온 기록 ID만 1~3개 넣는다. 모든 기록을 나열하지 않는다. 기록에 없는 내용은 쓰지 않는다."""


def digest_note(nid: str, rec: dict, memo: str) -> str:
    """인수인계 입력용 한 줄 요약: 핵심 수치 + 판정 + 원문 메모."""
    keys = ["date", "laser", "exposure_time_s", "power_mw", "beam_ratio", "humidity_pct", "temperature_c",
            "efficiency_pct", "outcome"]
    vals = " | ".join(f"{k}={rec[k]}" for k in keys if rec.get(k) not in (None, ""))
    return f"[{nid}] {vals} | 원문: {memo}"


HAN = re.compile(r"[一-鿿]")


def handover(notes: dict, retries: int = 2, temperature: float = 0.0, seed: int | None = None, generic: bool = False) -> dict:
    ctx = "\n".join(notes[i] for i in sorted(notes))
    for _ in range(retries + 1):
        doc = call_json(HANDOVER_SYSTEM_GENERIC if generic else HANDOVER_SYSTEM, f"실험 기록 {len(notes)}건:\n{ctx}", HANDOVER_SCHEMA,
                        effort="high", max_tokens=6000, num_ctx=16384, tag="handover",
                        temperature=temperature, seed=seed if seed is None else seed + _)
        if not HAN.search(json.dumps(doc, ensure_ascii=False)):  # 중국어가 섞이면 다시 생성
            break
    return doc


def handover_markdown(doc: dict) -> str:
    src = lambda s: " [" + ", ".join(s) + "]" if s else ""
    md = ["# 인수인계 문서 (초안)", "", "## 1. 기준 조건"]
    md += [f"- **{c['setting']}**: {c['condition']}{src(c['sources'])}" for c in doc["standard_conditions"]]
    md += ["", "## 2. 반드시 지킬 규칙"]
    md += [f"- {r['rule']} — {r['reason']}{src(r['sources'])}" for r in doc["rules"]]
    md += ["", "## 3. 실패 사례와 원인"]
    md += [f"- {f['case']}: {f['cause']}{src(f['sources'])}" for f in doc["failures"]]
    md += ["", "## 4. 이어서 확인할 점"] + [f"- {x}" for x in doc["open_issues"]]
    return "\n".join(md)
