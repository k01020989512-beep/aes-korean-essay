"""메모 -> 연구노트 정리 평가.

python src/eval_struct.py --system ft3b|base3b|ollama7b --set step2test|dev [--adapter DIR] [--tag NAME]
- step2test: Step 2의 손으로 쓴 메모 24건 (학습에 쓰지 않음, 정답은 Step 2의 '메모에 적힌 값만' 기준)
- dev: 합성 검증 세트 100건
채점은 Step 2의 규칙 채점(run_eval.fact_match)을 그대로 쓴다.
"""
import argparse, json, time
from common import ROOT, STEP2, BASE_MODEL, ADAPTER_DIR, SHORT_SYSTEM, KEYS, user_msg, parse_json, load_jsonl
import run_eval as S2  # Step 2 채점 함수와 분야 팩
import pipeline as P2

ap = argparse.ArgumentParser()
ap.add_argument("--system", required=True); ap.add_argument("--set", required=True)
ap.add_argument("--adapter", default=str(ADAPTER_DIR)); ap.add_argument("--tag", default=None)
ap.add_argument("--rescore", action="store_true")
args = ap.parse_args()
tag = args.tag or args.system
FACT = [k for k in S2.NUM + S2.EXACT + S2.TEXT if k not in S2.NARR]


def load_set(name):
    if name == "step2test":
        return [{"id": i, "memo": S2.MEMO[i], "file_year": S2.GOLD[i]["date"][:4] + "년", "author": "박선배",
                 "gold": S2.GOLD[i]} for i in S2.IDS]
    return load_jsonl(ROOT / "data" / f"{name}.jsonl")  # dev (합성) 또는 test2 (손으로 쓴 다른 문체)


BASE_SYSTEM = P2.STRUCT_SYSTEM + "\n\n출력은 JSON 객체 하나로만 한다. 키: " + ", ".join(KEYS) + ". 값이 없으면 null."


def run_hf(rows, use_adapter):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(BASE_MODEL); tok.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, torch_dtype=torch.bfloat16, device_map={"": 0})
    if use_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    system = SHORT_SYSTEM if use_adapter or args.system == "base3b_short" else BASE_SYSTEM  # base3b_short: 지시문 차이만 보는 비교
    outs = []
    for b in range(0, len(rows), 8):
        batch = rows[b:b + 8]
        prompts = [tok.apply_chat_template([{"role": "system", "content": system},
                                            {"role": "user", "content": user_msg(r["memo"], r["file_year"], r["author"])}],
                                           tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(0)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=tok.eos_token_id)
        for r, g in zip(batch, gen[:, enc["input_ids"].shape[1]:]):
            outs.append(tok.decode(g, skip_special_tokens=True))
        print(f"{b + len(batch)}/{len(rows)}", flush=True)
    return outs


def run_ollama(rows):
    if args.set == "step2test":  # Step 2에서 이미 만든 결과를 그대로 쓴다
        return [json.dumps(json.loads((STEP2 / "outputs" / "records" / f"{r['id']}.json").read_text(encoding="utf-8")),
                           ensure_ascii=False) for r in rows]
    return [json.dumps(P2.structure_memo(r["memo"], r["file_year"], r["author"]), ensure_ascii=False) for r in rows]


def score(rows, preds):
    stats = {k: {"correct": 0, "total": 0, "halluc": 0, "miss": 0} for k in FACT}
    nf = {k: [0, 0, 0, 0] for k in ("cause", "next_action")}
    narr = {k: [] for k in S2.NARR}; parse_fail = 0; asked = [0, 0]; per = []
    for r, p in zip(rows, preds):
        g = r["gold"]
        if p is None:
            parse_fail += 1; p = {}
        ok_n = 0
        for k in FACT:
            gv, pv = g.get(k), p.get(k)
            pv = None if isinstance(pv, str) and not pv.strip() else pv
            if k in S2.NUM:
                try:
                    ok = (gv is None and pv is None) or (gv is not None and pv is not None and abs(float(gv) - float(pv)) < 1e-6)
                except (TypeError, ValueError):
                    ok = False
            else:
                ok = S2.fact_match(k, gv, pv)
            s = stats[k]; s["total"] += 1; s["correct"] += ok; ok_n += ok
            s["halluc"] += (gv is None and pv is not None); s["miss"] += (gv is not None and pv is None)
        for k in S2.NARR:
            narr[k].append(S2.bigram_f1(g.get(k), p.get(k)))
        for k in ("cause", "next_action"):  # 서술 항목을 채웠는지: 정답이 있을 때 채운 비율, 없을 때 지어낸 비율
            gk, pk = bool(g.get(k)), bool(isinstance(p.get(k), str) and p.get(k).strip())
            nf[k][0] += gk and pk; nf[k][1] += gk; nf[k][2] += (not gk) and pk; nf[k][3] += not gk
        req_missing = [f["key"] for f in P2.FIELDS if f.get("required") and g.get(f["key"]) is None]
        if req_missing:
            asked[1] += 1; asked[0] += bool(p.get("missing_questions"))
        per.append(ok_n / len(FACT))
    tot = sum(s["total"] for s in stats.values())
    return {"n": len(rows), "parse_fail": parse_fail,
            "fact_field_accuracy": round(sum(s["correct"] for s in stats.values()) / tot, 4),
            "hallucination_rate": round(sum(s["halluc"] for s in stats.values()) / tot, 4),
            "miss_rate": round(sum(s["miss"] for s in stats.values()) / tot, 4),
            "per_field": {k: round(s["correct"] / s["total"], 3) for k, s in stats.items()},
            "per_field_halluc": {k: s["halluc"] for k, s in stats.items()},
            "narrative_bigram_f1": {k: round(sum(v) / len(v), 3) for k, v in narr.items()},
            "narrative_filled": {k: f"{v[0]}/{v[1]}" for k, v in nf.items()},
            "narrative_invented": {k: f"{v[2]}/{v[3]}" for k, v in nf.items()},
            "asked_when_required_missing": f"{asked[0]}/{asked[1]}", "per_note": per}


rows = load_set(args.set)
t0 = time.time()
prev_p = ROOT / "outputs" / f"preds_{tag}_{args.set}.json"
if args.rescore:  # 이미 만든 예측을 새 지표로 다시 채점
    raw = [x["raw"] for x in json.loads(prev_p.read_text(encoding="utf-8"))]
else:
    raw = run_ollama(rows) if args.system == "ollama7b" else run_hf(rows, use_adapter=(args.system.startswith("ft")))
sec = time.time() - t0
preds = [parse_json(x) for x in raw]
res = score(rows, preds); res["seconds"] = round(sec, 1)
out = ROOT / "outputs"; out.mkdir(exist_ok=True)
(out / f"preds_{tag}_{args.set}.json").write_text(json.dumps([{"id": r["id"], "raw": x, "pred": p} for r, x, p in zip(rows, raw, preds)],
                                                             ensure_ascii=False, indent=1), encoding="utf-8")
allres_p = out / "struct_results.json"
allres = json.loads(allres_p.read_text(encoding="utf-8")) if allres_p.exists() else {}
if args.rescore:
    res["seconds"] = allres.get(f"{tag}|{args.set}", {}).get("seconds")
allres[f"{tag}|{args.set}"] = res
allres_p.write_text(json.dumps(allres, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k not in ("per_note", "per_field_halluc")}, ensure_ascii=False))
