"""压缩视角两张图：
左·同一协议下三种"知识载体"（0 参数压缩 / 330 MB 通用底座 / 18–69 MB 本方案）在未见风格上的 Top-1
右·库侧比特预算：每类 128 B → 1024 B 的精度曲线（GPU 实算）
读 scripts/bench_gzip.json、bench_libbits.json、bench_strict.json
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = json.load(open(os.path.join(REPO, "scripts", "bench_gzip.json"), encoding="utf-8"))["res"]
L = json.load(open(os.path.join(REPO, "scripts", "bench_libbits.json"), encoding="utf-8"))["res"]
S = json.load(open(os.path.join(REPO, "scripts", "bench_strict.json"), encoding="utf-8"))["res"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 4.7), gridspec_kw={"width_ratios": [1.02, 1.15]})

# ── 左：三种载体，行楷干净档，每类库预算 1 张模板
items = [
    ("gzip-增益\n0 参数 · 2 KB/类", G.get("hand|干净|gzip-增益", {}).get("top1", 0), "#b0553a"),
    ("像素 32×32\n0 参数 · 2 KB/类", S.get("hand|干净|像素32×32", {}).get("top1", 0), "#8d8d8d"),
    ("DINOv2-base\n330 MB · 1 KB/类", S.get("hand|干净|DINOv2-base", {}).get("top1", 0), "#9b6bd6"),
    ("本方案 融合 0.8/0.2\n69 MB · 1 KB/类", S.get("hand|干净|本方案(嵌入+网格)", {}).get("top1", 0), "#7fa6e8"),
    ("本方案 仅嵌入\n69 MB · 1 KB/类", S.get("hand|干净|本方案(仅嵌入)", {}).get("top1", 0), "#2f6fd0"),
]
labels = [i[0] for i in items]
vals = [i[1] for i in items]
cols = [i[2] for i in items]
y = np.arange(len(items))[::-1]
ax1.set_xscale("log")
ax1.set_xlim(0.07, 260)
for yy, v, c in zip(y, vals, cols):
    ax1.plot([0.09, max(v, 0.09)], [yy, yy], color=c, lw=1.6, alpha=0.55, zorder=1)
    ax1.scatter([v], [yy], s=42, color=c, zorder=2)
    ax1.text(max(v, 0.09) * 1.1, yy, f"{v:.1f}", va="center", fontsize=9.5, color="#333")
ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=8.2)
ax1.set_xticks([0.1, 1, 10, 100])
ax1.set_xticklabels(["0.1", "1", "10", "100"])
ax1.set_xlabel("Top-1 %（行楷查询，未见风格，1500 类；对数轴）", fontsize=9)
ax1.set_title("未见风格（行楷）Top-1 ｜ 每类 1 张模板", fontsize=10.5, pad=8)
ax1.grid(axis="x", alpha=0.22)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)

# ── 右：库侧比特预算
B = L
bs = [16, 8, 6, 4, 3, 2]
bytes_per = [B[f"hei|干净|b{b}"]["bytes_per_class"] for b in bs]
series = [("hei|干净", "黑体（同风格）", "#2f6fd0"), ("kai|干净", "楷体（跨字体）", "#2a9d8f"),
          ("hand|干净", "行楷（未见风格）", "#c05a2e")]
for key, nm, c in series:
    ax2.plot(bytes_per, [B[f"{key}|b{b}"]["top1"] for b in bs], "-o", color=c, lw=1.9, ms=5, label=nm)
ax2.set_xscale("log", base=2)
ax2.set_xticks(bytes_per)
ax2.set_xticklabels([f"{int(b)}" for b in bytes_per], fontsize=8.5)
ax2.set_xlabel("每类库侧字节数（512 维，逐维量化）", fontsize=9)
ax2.set_ylabel("Top-1 %", fontsize=9)
ax2.set_ylim(60, 104)
ax2.set_title("每类库侧字节 vs Top-1 ｜ 256 B（2 kbit）已不损精度", fontsize=10.5, pad=8)
ax2.grid(alpha=0.22)
ax2.legend(frameon=False, fontsize=8.5, loc="lower left")
ax2.axvline(256, color="#999", ls="--", lw=1)
ax2.text(262, 63, "2 kbit/类", fontsize=8, color="#666")
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)

plt.tight_layout()
out = os.path.join(REPO, "docs", "img", "compress_compare.png")
plt.savefig(out, dpi=170)
print("saved", out)

