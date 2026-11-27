"""인수인계 문서를 입력 방식별로 여러 번 생성해 점수가 안정적인지 본다 (temperature 0.7, seed 1~3).
결과: outputs/handover_repeats/{방식}_s{seed}.md  (채점은 작성자가 수동으로 handover_manual_eval.json에 기록)"""
import json
import pipeline as P
from run_eval import IDS, MEMO, records, O

R = records()
INPUTS = {"from_structured_notes": {i: P.render_note(i, R[i]) for i in IDS},
          "from_raw_memos": {i: f"[{i}] {MEMO[i]}" for i in IDS},
          "from_digest": {i: P.digest_note(i, R[i], MEMO[i]) for i in IDS}}
out = O / "handover_repeats"; out.mkdir(exist_ok=True)
for name, notes in INPUTS.items():
    for seed in (1, 2, 3):
        f = out / f"{name}_s{seed}.md"
        if f.exists():
            continue
        doc = P.handover(notes, temperature=0.7, seed=seed * 100)
        (out / f"{name}_s{seed}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        f.write_text(P.handover_markdown(doc), encoding="utf-8")
        print("done", f.name, flush=True)
