"""보고서 그림: 모델별 정확도/지어낸 값, 학습 데이터 양에 따른 변화."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT
plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
R = json.loads((ROOT / "outputs" / "struct_results.json").read_text(encoding="utf-8"))
OUT = ROOT / "report" / "fig"
sets = [("step2test", "Step 2 메모\n24건"), ("test2", "다른 문체\n12건"), ("dev", "합성\n100건")]
models = [("base3b", "3B 원본"), ("ollama7b", "7B 원본 (Step 2)"), ("ft3b", "3B 파인튜닝 v1"), ("ft3b_v2", "3B 파인튜닝 v2")]

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
for ax, metric, title in [(axes[0], "fact_field_accuracy", "사실 항목 정확도"), (axes[1], "hallucination_rate", "지어낸 값 비율 (낮을수록 좋음)")]:
    w = 0.2
    for mi, (m, lab) in enumerate(models):
        xs = [si + (mi - 1.5) * w for si in range(len(sets))]
        ys = [R[f"{m}|{s}"][metric] for s, _ in sets]
        ax.bar(xs, ys, w * 0.9, color=C[mi], label=lab, edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(len(sets))); ax.set_xticklabels([l for _, l in sets])
    ax.set_title(title, fontsize=9, loc="left"); ax.grid(axis="y", color="#e5e5e5", linewidth=0.6); ax.set_axisbelow(True)
axes[0].set_ylim(0, 1.1); axes[1].set_ylim(0, 0.3)
h, l = axes[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.legend(h, l, ncol=4, fontsize=7, frameon=False, loc="lower center")
fig.savefig(OUT / "fig_models.png", dpi=200, bbox_inches="tight"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
ns = [250, 500, 1000]; tags = ["ft3b_n250", "ft3b_n500", "ft3b"]
for ax, metric, title in [(axes[0], "fact_field_accuracy", "사실 항목 정확도"), (axes[1], "parse_fail", "JSON 파싱 실패 건수")]:
    for si, (s, lab) in enumerate(sets):
        ys = [R[f"{t}|{s}"][metric] for t in tags]
        ax.plot(ns, ys, color=C[si], linewidth=2, marker="o", markersize=5, label=lab.replace("\n", " "))
    ax.set_xticks(ns); ax.set_xlabel("학습 메모 수 (v1 데이터, 1 epoch)"); ax.set_title(title, fontsize=9, loc="left")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
axes[0].set_ylim(0.7, 1.02); axes[1].set_ylim(-0.3, 4.5); axes[1].set_yticks(range(5))
axes[0].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "fig_datasize.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("ok")
