"""사실 항목은 파인튜닝 모델(v3), 원인·다음 할 일(cause, next_action)은 원본 3B(Step 2 긴 지시문)에서 가져와 합친다.
추가 학습이나 추론 없이 이미 만든 예측만 합친다. 결과는 tag 'hybrid'로 저장하고 eval_struct.py --rescore로 채점한다.

python src/merge_hybrid.py
"""
import json
from common import ROOT
NARR = ("cause", "next_action")  # experiment는 파인튜닝 모델 쪽이 더 정확해 그대로 둔다
for st in ("step2test", "test2", "test3"):
    ft = json.loads((ROOT / "outputs" / f"preds_ft3b_v3_{st}.json").read_text(encoding="utf-8"))
    base = {x["id"]: x["pred"] or {} for x in json.loads((ROOT / "outputs" / f"preds_base3b_{st}.json").read_text(encoding="utf-8"))}
    out = []
    for x in ft:
        p = dict(x["pred"] or {})
        for k in NARR:
            p[k] = base[x["id"]].get(k)
        out.append({"id": x["id"], "raw": json.dumps(p, ensure_ascii=False), "pred": p})
    (ROOT / "outputs" / f"preds_hybrid_{st}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok")
