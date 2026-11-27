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

# 2. 연구노트 항목별 정확도
pf = R["structure"]["per_field"]
label = {"wavelength_nm": "파장", "exposure_time_s": "노출 시간", "power_mw": "출력", "temperature_c": "온도", "humidity_pct": "습도",
         "efficiency_pct": "회절 효율", "date": "날짜", "outcome": "판정", "beam_ratio": "빔 비", "experimenter": "실험자",
         "laser": "레이저", "material": "매질", "material_lot": "필름 상태", "angle_deg": "각도", "post_process": "후처리"}
items = sorted(pf.items(), key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.barh([label[k] for k, _ in items], [v for _, v in items], color=[BLUE if v >= 0.8 else "#e0533d" for _, v in items])
ax.set_xlim(0, 1); ax.set_xlabel("정확도 (24건)"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(O / "fig_fields.png", dpi=200); plt.close()

# 3. 인수인계 문서 체크리스트 (수동 채점)
hv = {"from_structured_notes": "구조화 노트", "from_raw_memos": "원문 메모", "from_digest": "핵심 수치+원문"}
fig, ax = plt.subplots(figsize=(5.4, 3.0))
vals = [M[k]["total"] for k in hv]
bars = ax.bar(list(hv.values()), vals, color=[GRAY, GRAY, BLUE])
for b, v in zip(bars, vals): ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:g}/12", ha="center")
ax.set_ylim(0, 12); ax.set_ylabel("체크리스트 점수 (수동)"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(O / "fig_handover.png", dpi=200); plt.close()
print("ok")
