"""把 bench_baselines.json 画成对比图：尺度曲线 + 主表柱状"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "bench_baselines.json"), encoding="utf-8"))
OUT = os.path.join(HERE, "..", "docs", "img", "baseline_compare.png")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))

# 左：尺度曲线
xs = [40, 200, 1500]
mk = {"本方案(嵌入512)": ("o", "#c0392b"), "像素32×32": ("s", "#7f8c8d"),
      "DINOv2-small": ("^", "#2980b9"), "DINOv2-base": ("v", "#16a085")}
for name, (m, c) in mk.items():
    ys = [D["curve_C2"][str(k)][name] for k in xs]
    ax1.plot(xs, ys, marker=m, color=c, lw=2.2, label=name)
ax1.set_xscale("log")
ax1.set_xticks(xs); ax1.set_xticklabels([f"{k}" for k in xs])
ax1.set_xlabel("词表大小（类）")
ax1.set_ylabel("Top-1 (%)")
ax1.set_title("未见风格零样本：词表越大，差距越大", fontsize=12)
ax1.grid(alpha=.25)
ax1.legend(fontsize=9)
ax1.set_ylim(-2, 105)

# 右：各条件柱状
conds = list(D["main"].keys())
CL = {c: c.split(" ", 1)[1].replace(" ", "\n", 1) for c in conds}
methods = ["本方案(嵌入512)", "像素32×32", "DINOv2-small", "DINOv2-base"]
w = 0.2
for i, name in enumerate(methods):
    vals = [D["main"][c][name][0] if name in D["main"][c] else 0 for c in conds]
    ax2.bar(np.arange(len(conds)) + (i - 1.5) * w, vals, w, label=name, color=mk[name][1])
ax2.set_xticks(np.arange(len(conds)))
ax2.set_xticklabels([CL[c] for c in conds], fontsize=9)
ax2.set_ylabel("Top-1 (%)")
ax2.set_title(f"{D['n_class']} 类 · 零训练 · 余弦最近邻", fontsize=12)
ax2.legend(fontsize=8)
ax2.grid(axis="y", alpha=.25)

plt.tight_layout()
plt.savefig(OUT, dpi=160)
print("saved", OUT, os.path.getsize(OUT))