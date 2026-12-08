"""画严格档退化主表：3 个查询字体 × 5 档 × 5 方法。读 scripts/bench_strict.json。"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = json.load(open(os.path.join(REPO, "scripts", "bench_strict.json"), encoding="utf-8"))
res, nclass = J["res"], J["n_class"]
LV = J["levels"]
STY = [("hei", "黑体查询（同风格）"), ("kai", "楷体查询（跨字体）"), ("hand", "行楷查询（未见风格）")]
METHODS = [("本方案(仅嵌入)", "#2f6fd0"), ("本方案(嵌入+网格)", "#7fa6e8"),
           ("像素32×32", "#8d8d8d"), ("DINOv2-small", "#2a9d8f"), ("DINOv2-base", "#9b6bd6")]

fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), sharey=True)
w = 0.16
x = np.arange(len(LV))
for ax, (sk, title) in zip(axes, STY):
    for i, (m, c) in enumerate(METHODS):
        vals = [res.get(f"{sk}|{lv}|{m}", {}).get("top1", np.nan) for lv in LV]
        ax.bar(x + (i - 2) * w, vals, w, label=m if sk == "hei" else None, color=c)
    ax.set_xticks(x); ax.set_xticklabels(LV)
    ax.set_title(f"{title}\n{nclass} 类 · 零训练 · 同一批损坏图", fontsize=11)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Top-1 %")
axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
plt.tight_layout()
out = os.path.join(REPO, "docs", "img", "degrade_strict.png")
plt.savefig(out, dpi=160)
print("saved", out)