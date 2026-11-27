"""힌트 없는 일반 프롬프트로 인수인계 문서를 방식별 1회(temperature 0) 생성 -> outputs/handover_generic/"""
import json
import pipeline as P
from run_eval import IDS, MEMO, records, O

R = records()
INPUTS = {"from_structured_notes": {i: P.render_note(i, R[i]) for i in IDS},
          "from_raw_memos": {i: f"[{i}] {MEMO[i]}" for i in IDS},
          "from_digest": {i: P.digest_note(i, R[i], MEMO[i]) for i in IDS}}
out = O / "handover_generic"; out.mkdir(exist_ok=True)
for name, notes in INPUTS.items():
    doc = P.handover(notes, generic=True)
    (out / f"{name}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / f"{name}.md").write_text(P.handover_markdown(doc), encoding="utf-8")
    print("done", name, flush=True)
