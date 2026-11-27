"""Toy dataset으로 파이프라인 3단계를 실행하고 평가한다. 결과는 outputs/에 캐시되어 재실행 시 API를 다시 부르지 않는다.

python src/run_eval.py [structure|qa|handover|all]
"""
import json, sys, pathlib
from llm import call_json, ROOT
import pipeline as P

D, O = ROOT / "data", ROOT / "outputs"
(O / "records").mkdir(parents=True, exist_ok=True)
IDS = sorted(p.stem for p in (D / "memos").glob("N*.txt"))
MEMO = {i: (D / "memos" / f"{i}.txt").read_text(encoding="utf-8") for i in IDS}
GOLD = {i: json.loads((D / "gold" / f"{i}.json").read_text(encoding="utf-8")) for i in IDS}
QS = [json.loads(l) for l in (D / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
CHECK = json.loads((D / "handover_checklist.json").read_text(encoding="utf-8"))

NUM = [f["key"] for f in P.FIELDS if f["type"] == "number"]
EXACT = ["date", "outcome", "beam_ratio"]
TEXT = [f["key"] for f in P.FIELDS if f["key"] not in NUM + EXACT]
NARR = ["experiment", "cause", "next_action"]  # 서술 항목: 표현이 주관적이라 사실 항목과 따로 집계


def cached(path: pathlib.Path, fn):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    out = fn()
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def records():
    # 실제 사용에서는 파일 저장 시각과 로그인 계정이 메타데이터로 들어온다. 여기서는 연도와 기록자만 준다.
    return {i: cached(O / "records" / f"{i}.json",
                      lambda i=i: P.structure_memo(MEMO[i], GOLD[i]["date"][:4] + "년", "박선배")) for i in IDS}


# ---------- 1. 연구노트 정리 평가 ----------
# 짧은 사실 항목은 규칙으로, 서술 항목은 문자 bigram F1로 채점한다.
# (처음에는 로컬 모델 판정을 썼으나, 글자까지 같은 값도 틀렸다고 판정하는 오류가 많아 규칙 채점으로 바꿨다.)
import re
NUMS = lambda v: sorted(re.findall(r"\d+(?:\.\d+)?", str(v)))
CANON = lambda v: re.sub(r"\s|\(.*?\)", "", str(v)).replace("PP", "포토폴리머").replace("필름(A사)", "필름")


def fact_match(k, gv, pv) -> bool:
    if gv is None or pv is None or str(pv).strip() == "":
        return gv is None and (pv is None or str(pv).strip() == "")
    if k == "experimenter":
        return CANON(gv) == CANON(pv)
    if k == "laser":  # 파장(세 자리 숫자)만 비교
        wl = lambda v: sorted(re.findall(r"(?<!\d)\d{3}(?!\d)", str(v)))
        return wl(gv) == wl(pv)
    if k == "angle_deg":
        return NUMS(gv) == NUMS(pv)
    if k == "material":  # '필름' vs '포토폴리머 필름'처럼 한쪽이 다른 쪽을 포함하면 같은 매질로 본다
        a, b = CANON(gv), CANON(pv)
        return a in b or b in a
    if k == "material_lot":
        return ("새" in str(gv)) == ("새" in str(pv)) and NUMS(gv) == NUMS(pv)
    if k == "post_process":
        neg = lambda v: any(w in str(v) for w in ("안", "생략", "깜빡"))
        return NUMS(gv) == NUMS(pv) and neg(gv) == neg(pv)
    return CANON(gv) == CANON(pv)


def bigram_f1(a, b) -> float:
    if a is None or b is None:
        return float(a is None and b is None)
    g = lambda s: [s[i:i + 2] for i in range(len(s) - 1)] or [s]
    A, B = g(re.sub(r"\s", "", str(a))), g(re.sub(r"\s", "", str(b)))
    common = sum(min(A.count(x), B.count(x)) for x in set(A))
    return 0.0 if common == 0 else 2 * common / (len(A) + len(B))


def eval_structure():
    R = records()
    FACT = [k for k in NUM + EXACT + TEXT if k not in NARR]
    stats = {k: {"correct": 0, "total": 0, "halluc": 0, "miss": 0} for k in FACT}
    narr = {k: [] for k in NARR}
    n_q, n_q_valid = 0, 0
    for i in IDS:
        g, p = GOLD[i], R[i]
        for k in FACT:
            gv, pv = g[k], p[k]
            pv = None if isinstance(pv, str) and not pv.strip() else pv
            if k in NUM:
                ok = (gv is None and pv is None) or (gv is not None and pv is not None and abs(float(gv) - float(pv)) < 1e-6)
            else:
                ok = fact_match(k, gv, pv)
            s = stats[k]
            s["total"] += 1; s["correct"] += ok
            s["halluc"] += (gv is None and pv is not None)
            s["miss"] += (gv is not None and pv is None)
        for k in NARR:
            narr[k].append(bigram_f1(g[k], p[k]))
        req_missing = [f["key"] for f in P.FIELDS if f.get("required") and g[f["key"]] is None]
        if req_missing:  # 빠진 필수 항목이 있는 메모에서 되묻기 질문을 했는가
            n_q += 1; n_q_valid += len(p["missing_questions"]) > 0
    tot = sum(s["total"] for s in stats.values())
    return {"fact_field_accuracy": sum(s["correct"] for s in stats.values()) / tot,
            "hallucination_rate": sum(s["halluc"] for s in stats.values()) / tot,
            "miss_rate": sum(s["miss"] for s in stats.values()) / tot,
            "per_field": {k: round(s["correct"] / s["total"], 3) for k, s in stats.items()},
            "narrative_bigram_f1": {k: round(sum(v) / len(v), 3) for k, v in narr.items()},
            "asked_when_required_missing": f"{n_q_valid}/{n_q}"}


# ---------- 2. 질의응답 평가 ----------
JUDGE_QA_SCHEMA = {"type": "object", "properties": {"correct": {"type": "boolean"}}, "required": ["correct"], "additionalProperties": False}
JUDGE_QA_SYSTEM = "질문에 대한 답변이 정답의 핵심 수치·사실을 담고 있고 틀린 내용이 없으면 correct=true. '알 수 없음' 류는 false."


def eval_qa():
    R = records()
    variants = {
        "closed_book": None,
        "rag_raw_memo": P.Index({i: f"[{i}] {MEMO[i]}" for i in IDS}),
        "rag_structured": P.Index({i: P.render_note(i, R[i]) for i in IDS}),
        "rag_structured_plus_memo": P.Index({i: P.render_note(i, R[i], MEMO[i]) for i in IDS}),
    }
    out = {}
    for name, idx in variants.items():
        path = O / f"qa_{name}.json"
        prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for q in QS:
            if q["qid"] in prev:
                continue
            a = P.answer(q["question"], idx)
            j = call_json(JUDGE_QA_SYSTEM, f"질문: {q['question']}\n정답: {q['answer']}\n답변: {a['answer']}",
                          JUDGE_QA_SCHEMA, effort="low", tag="judge_qa")
            prev[q["qid"]] = {**a, "correct": j["correct"]}
            path.write_text(json.dumps(prev, ensure_ascii=False, indent=1), encoding="utf-8")
        n = len(QS)
        acc = sum(prev[q["qid"]]["correct"] for q in QS) / n
        rec5 = sum(any(s in prev[q["qid"]]["retrieved"] for s in q["sources"]) for q in QS) / n
        cite = sum(any(s in prev[q["qid"]]["citations"] for s in q["sources"]) for q in QS) / n
        out[name] = {"accuracy": acc, "recall@5": rec5 if idx else None, "cites_gold_source": cite if idx else None}
    return out


# ---------- 3. 인수인계 문서 평가 ----------
JUDGE_HO_SCHEMA = {"type": "object", "properties": {c["id"]: {"type": "boolean"} for c in CHECK},
                   "required": [c["id"] for c in CHECK], "additionalProperties": False}
JUDGE_HO_SYSTEM = "인수인계 문서가 각 체크리스트 항목의 핵심 내용(수치 포함)을 담고 있으면 true."


def eval_handover():
    R = records()
    inputs = {"from_structured_notes": {i: P.render_note(i, R[i]) for i in IDS},
              "from_raw_memos": {i: f"[{i}] {MEMO[i]}" for i in IDS},
              "from_digest": {i: P.digest_note(i, R[i], MEMO[i]) for i in IDS}}
    out = {}
    for name, notes in inputs.items():
        doc = cached(O / f"handover_{name}.json", lambda: P.handover(notes))
        md = P.handover_markdown(doc)
        (O / f"handover_{name}.md").write_text(md, encoding="utf-8")
        j = cached(O / f"handover_{name}.judge.json", lambda: call_json(
            JUDGE_HO_SYSTEM, "체크리스트:\n" + "\n".join(f"{c['id']}: {c['item']}" for c in CHECK) + "\n\n문서:\n" + md,
            JUDGE_HO_SCHEMA, effort="low", tag="judge_handover"))
        items = doc["standard_conditions"] + doc["rules"] + doc["failures"]
        cited = [s for it in items for s in it["sources"]]
        out[name] = {"checklist_coverage": sum(j.values()) / len(CHECK),
                     "missed": [c["item"] for c in CHECK if not j[c["id"]]],
                     "items_with_source": sum(bool(it["sources"]) for it in items) / max(1, len(items)),
                     "invalid_source_ids": sorted(set(s for s in cited if s not in IDS))}
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = json.loads((O / "results.json").read_text(encoding="utf-8")) if (O / "results.json").exists() else {}
    if what in ("structure", "all"): res["structure"] = eval_structure()
    if what in ("qa", "all"): res["qa"] = eval_qa()
    if what in ("handover", "all"): res["handover"] = eval_handover()
    (O / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: (v if k != "structure" else {kk: vv for kk, vv in v.items() if kk != "per_note"}) for k, v in res.items()},
                     ensure_ascii=False, indent=1))
