import json,sys
from common import ROOT, load_jsonl, parse_json
import run_eval as S2
FACT=[k for k in S2.NUM+S2.EXACT+S2.TEXT if k not in S2.NARR]
tag,st=sys.argv[1],sys.argv[2]
preds=json.loads((ROOT/"outputs"/f"preds_{tag}_{st}.json").read_text(encoding="utf-8"))
gold={i:S2.GOLD[i] for i in S2.IDS} if st=="step2test" else {r["id"]:r["gold"] for r in load_jsonl(ROOT/"data"/f"{st}.jsonl")}
for x in preds:
    g=gold[x["id"]]; p=x["pred"]
    if p is None: print(x["id"],"PARSE FAIL", x["raw"][:200].replace("\n"," ")); continue
    for k in FACT:
        gv,pv=g.get(k),p.get(k)
        pv=None if isinstance(pv,str) and not pv.strip() else pv
        if k in S2.NUM:
            try: ok=(gv is None and pv is None) or (gv is not None and pv is not None and abs(float(gv)-float(pv))<1e-6)
            except: ok=False
        else: ok=S2.fact_match(k,gv,pv)
        if not ok: print(x["id"],k,"gold=",gv,"pred=",pv)
    if not p.get("missing_questions"): print(x["id"],"no missing_questions")
