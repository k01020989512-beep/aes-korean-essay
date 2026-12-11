"""파인튜닝 모델이 정리한 연구노트로 Step 2 질의응답을 다시 돌려, 정리 품질이 하류 작업에 주는 효과를 본다.
답변 생성·판정은 Step 2와 같은 Qwen2.5 7B(Ollama)이며, 바뀌는 것은 검색 대상 노트뿐이다.

python src/qa_downstream.py [--tag ft3b_v2]
"""
import argparse, json
from common import ROOT, STEP2
import run_eval as S2
import pipeline as P2
from llm import call_json

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="ft3b"); args = ap.parse_args()
preds = {x["id"]: (x["pred"] or {}) for x in json.loads((ROOT / "outputs" / f"preds_{args.tag}_step2test.json").read_text(encoding="utf-8"))}
variants = {"rag_structured": P2.Index({i: P2.render_note(i, preds[i]) for i in S2.IDS}),
            "rag_structured_plus_memo": P2.Index({i: P2.render_note(i, preds[i], S2.MEMO[i]) for i in S2.IDS})}
out = {}
for name, idx in variants.items():
    path = ROOT / "outputs" / f"qa_{args.tag}_{name}.json"
    prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for q in S2.QS:
        if q["qid"] in prev:
            continue
        a = P2.answer(q["question"], idx)
        j = call_json(S2.JUDGE_QA_SYSTEM, f"질문: {q['question']}\n정답: {q['answer']}\n답변: {a['answer']}",
                      S2.JUDGE_QA_SCHEMA, effort="low", tag="judge_qa")
        prev[q["qid"]] = {**a, "correct": j["correct"]}
        path.write_text(json.dumps(prev, ensure_ascii=False, indent=1), encoding="utf-8")
    n = len(S2.QS)
    out[name] = {"accuracy": sum(prev[q["qid"]]["correct"] for q in S2.QS) / n,
                 "recall@5": sum(any(s in prev[q["qid"]]["retrieved"] for s in q["sources"]) for q in S2.QS) / n,
                 "cites_gold_source": sum(any(s in prev[q["qid"]]["citations"] for s in q["sources"]) for q in S2.QS) / n}
step2 = json.loads((STEP2 / "outputs" / "results.json").read_text(encoding="utf-8"))["qa"]
res = {"notes_from": args.tag, "with_ft_notes": out,
       "step2_reference": {k: step2[k] for k in ("rag_structured", "rag_structured_plus_memo", "rag_raw_memo")}}
(ROOT / "outputs" / f"qa_downstream_{args.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
