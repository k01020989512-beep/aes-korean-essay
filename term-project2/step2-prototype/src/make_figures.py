"""보고서용 그림: outputs/results.json, handover_manual_eval.json -> outputs/fig_*.png"""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

O = pathlib.Path(__file__).resolve().parents[1] / "outputs"
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
R = json.loads((O / "results.json").read_text(encoding="utf-8"))
M = json.loads((O / "handover_manual_eval.json").read_text(encoding="utf-8"))
BLUE, GRAY = "#2f5bd3", "#9aa2b1"

# 1. 질의응답 방식별 정답률 / recall@5
qa = R["qa"]; names = {"closed_book": "기록 없이", "rag_raw_memo": "원문 메모 검색", "rag_structured": "구조화 노트 검색",
                       "rag_structured_plus_memo": "노트+원문 검색"}
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ks = list(names); acc = [qa[k]["accuracy"] for k in ks]
bars = ax.bar([names[k] for k in ks], acc, color=[GRAY, BLUE, BLUE, BLUE])
for b, v in zip(bars, acc): ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center")
ax.set_ylabel("정답률 (50문항)"); ax.set_ylim(0, 0.6); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(O / "fig_qa.png", dpi=200); plt.close()

# 2. 연구노트 항목별 결과: 정답 / 지어낸 값 / 놓친 값 / 다른 값
import sys; sys.path.insert(0, str(pathlib.Path(__file__).parent))
import os; os.environ.setdefault("LLM_BACKEND", "ollama")
from run_eval import IDS, GOLD, records, fact_match, NUM, NARR, EXACT, TEXT
Rr = records(); FACT = [k for k in NUM + EXACT + TEXT if k not in NARR]
label = {"wavelength_nm": "파장", "exposure_time_s": "노출 시간", "power_mw": "출력", "temperature_c": "온도", "humidity_pct": "습도",
         "efficiency_pct": "회절 효율", "date": "날짜", "outcome": "판정", "beam_ratio": "빔 비", "experimenter": "실험자",
         "laser": "레이저", "material": "매질", "material_lot": "필름 상태", "angle_deg": "각도", "post_process": "후처리"}
cnt = {}
for k in FACT:
    c = {"정답": 0, "지어낸 값": 0, "놓친 값": 0, "다른 값": 0}
    for i in IDS:
        g, p = GOLD[i][k], Rr[i][k]
        p = None if isinstance(p, str) and not p.strip() else p
        ok = ((g is None and p is None) or (g is not None and p is not None and abs(float(g) - float(p)) < 1e-6)) if k in NUM else fact_match(k, g, p)
        c["정답" if ok else "지어낸 값" if g is None else "놓친 값" if p is None else "다른 값"] += 1
    cnt[k] = c
order = sorted(FACT, key=lambda k: cnt[k]["정답"])
fig, ax = plt.subplots(figsize=(6.6, 4.4)); left = [0] * len(order)
for cat, col in [("정답", BLUE), ("지어낸 값", "#e0533d"), ("놓친 값", "#f2b134"), ("다른 값", GRAY)]:
    v = [cnt[k][cat] for k in order]
    ax.barh([label[k] for k in order], v, left=left, color=col, label=cat)
    left = [a + b for a, b in zip(left, v)]
ax.set_xlim(0, 24); ax.set_xlabel("메모 수 (24건)"); ax.legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.45, 1.0), frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(O / "fig_fields.png", dpi=200); plt.close()

# 3. 인수인계 문서 체크리스트 (수동 채점, 4회: temperature 0 1회 + 0.7 3회)
hv = {"from_structured_notes": "구조화 노트", "from_raw_memos": "원문 메모", "from_digest": "핵심 수치+원문"}
fig, ax = plt.subplots(figsize=(5.4, 3.0))
for x, k in enumerate(hv):
    runs = [M[k]["total"]] + [d["total"] for d in M[k]["repeats"].values()]
    ax.bar(x, M[k]["mean_of_4"], color=BLUE if k == "from_raw_memos" else GRAY, width=0.6)
    ax.scatter([x] * len(runs), runs, color="black", s=14, zorder=3)
    ax.text(x, max(runs) + 0.4, f"평균 {M[k]['mean_of_4']:g}", ha="center", fontsize=9)
    ax.scatter([x + 0.22], [M["generic_prompt"][k]["total"]], marker="x", color="#e0533d", s=40, zorder=4,
               label="주제 힌트 없는 프롬프트" if x == 0 else None)
ax.legend(fontsize=8, frameon=False, loc="upper right")
ax.set_xticks(range(3), list(hv.values())); ax.set_ylim(0, 12); ax.set_ylabel("체크리스트 점수 (12점 만점)")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(O / "fig_handover.png", dpi=200); plt.close()
print("ok")
