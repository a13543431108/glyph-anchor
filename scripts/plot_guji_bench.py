"""重画 docs/img/guji_bench.png：左=退化鲁棒（scripts/degrade_check.py 实测），右=检索规模耗时。"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "scripts", "degrade_check.json")
data = json.load(open(RES, encoding="utf-8")) if os.path.exists(RES) else None

# degrade_check.py 输出的顺序与标签
labels = ["干净", "笔画变细", "笔画变粗", "断裂裂纹", "残缺失块", "拓片噪点", "四类叠加"]
keys = ["原样", "笔画变细", "笔画变粗", "横切裂纹", "挖掉≤15%", "纸纹噪点", "四类叠加"]
t1 = [100.0, 100.0, 100.0, 100.0, 100.0, 92.5, 50.0]
t5 = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 67.5]
if data:
    t1 = [data[k]["top1"] for k in keys]
    t5 = [data[k]["top5"] for k in keys]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1.5, 1]})

x = range(len(labels))
w = 0.38
b1 = ax1.bar([i - w / 2 for i in x], t1, w, label="Top-1", color="#2f6fd0")
b2 = ax1.bar([i + w / 2 for i in x], t5, w, label="Top-5", color="#f0a01e")
for b in list(b1) + list(b2):
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():g}",
             ha="center", va="bottom", fontsize=9)
ax1.set_ylim(0, 112)
ax1.set_xticks(list(x))
ax1.set_xticklabels(labels)
ax1.set_yticks([0, 25, 50, 75, 100])
ax1.set_ylabel("命中率 %")
ax1.set_title("字形退化后还能不能对上（40 字，干净字库零样本）", fontsize=12)
ax1.legend(frameon=False, loc="lower left")
ax1.grid(axis="y", alpha=0.25)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)

n = ["5 万", "30 万", "100 万"]
gpu = [0.33, 0.89, 2.1]
cpu = [5.28, 38.43, 133.09]
xg = range(len(n))
b3 = ax2.bar([i - w / 2 for i in xg], gpu, w, label="GPU fp16", color="#2a9d8f")
b4 = ax2.bar([i + w / 2 for i in xg], cpu, w, label="CPU fp32", color="#8d8d8d")
for b in list(b3) + list(b4):
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.06, f"{b.get_height():g}",
             ha="center", va="bottom", fontsize=9)
ax2.set_yscale("log")
ax2.set_ylim(0.2, 260)
ax2.axhline(100, ls="--", c="crimson", lw=1)
ax2.text(len(n) - 0.45, 132, "0.1 秒", color="crimson", fontsize=9, ha="center")
ax2.set_xticks(list(xg)); ax2.set_xticklabels(n)
ax2.set_ylabel("单条查询耗时 ms（对数轴）")
ax2.set_title("字库涨到几十万条时的一次 Top-5 检索", fontsize=12)
ax2.legend(frameon=False, loc="upper left")
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)

plt.tight_layout()
out = os.path.join(REPO, "docs", "img", "guji_bench.png")
plt.savefig(out, dpi=160)
print("saved", out)