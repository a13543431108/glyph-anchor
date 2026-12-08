"""生成 README 用的架构示意图 docs/img/pipeline.png（纯示意图，不含实测数字）。
拓扑：输入 → 归一化 → CNN 主干 → 8×8 网格特征 →（分两路）嵌入 / 网格 PCA → 融合检索 → 输出；
模板库在下方作为被查对象，输出经人工确认后固化写回。所有文字横排。
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

fig, ax = plt.subplots(figsize=(15.5, 4.55))
ax.set_xlim(0, 15.5); ax.set_ylim(0.30, 4.82); ax.axis("off")

C_IN, C_NORM, C_ENC, C_GRID, C_EMB, C_PCA, C_FUSE, C_OUT, C_DB = (
    "#e8f0fb", "#e6f4ef", "#eaf1e6", "#eaf1e6", "#dbe8fb", "#fbeee0", "#efefef", "#f7e6e6", "#efeaf7")
EDGE = "#5f5f5f"


def box(x, y, w, h, text, color, fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.10",
                                linewidth=1.0, edgecolor=EDGE, facecolor=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.55)


def arrow(p, q, color="#3f3f3f", lw=1.15, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12,
                                 linewidth=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


ax.text(0.30, 4.62, "glyph-anchor：单字字形检索", fontsize=14.5, fontweight="bold")
ax.text(0.30, 4.33, "零训练、可增量；检索的是结构，不是像素颜色", fontsize=9.5, color="#666666")

# 主链（串行，统一基线）
Y, H = 2.95, 1.15
box(0.30, Y, 1.55, H, "输入字形\n单字图 / 已切好的框", C_IN)
box(2.10, Y, 1.75, H, "几何归一化\n裁墨迹 → 长边 100\n→ 居中 128×128", C_NORM)
box(4.10, Y, 1.70, H, "CNN 主干\n卷积 + 双池化\navg + max", C_ENC)
box(6.05, Y, 1.55, H, "8×8 网格特征\n（结构表示）", C_GRID, bold=True)

# 两条通道
box(8.05, 3.55, 2.15, 0.85, "展平 → 全连接\n512 维嵌入（权重 0.8）", C_EMB)
box(8.05, 2.25, 2.15, 0.85, "8×8 双池化 + PCA\n网格通道（权重 0.2）", C_PCA)

# 融合与输出
box(10.75, 2.68, 1.95, 1.78, "余弦最近邻\n同字多模板取最大\n\n0.8 · 嵌入\n+ 0.2 · 网格", C_FUSE)
box(12.95, 3.00, 2.30, 1.35, "输出\nTop-5 候选 + 余弦\n+ 校准概率 + 命中模板", C_OUT)

# 模板库（下方）
box(5.85, 1.02, 5.30, 0.78, "模板库（锚点）：每字 2 条印刷模板\n加一张样本即生效、可精确删除", C_DB, fs=8.8)
arrow((10.95, 1.80), (11.55, 2.68), color="#8a5fb0", lw=1.1)

# 固化写回（虚线）
arrow((14.10, 3.00), (11.16, 1.79), color="#8a5fb0", lw=1.0, rad=-0.22, ls="--")
ax.text(11.42, 2.22, "固化写回（人工确认后）", fontsize=8.3, color="#8a5fb0", ha="left")

# 主链箭头（全部水平，端点贴框）
arrow((1.85, 3.52), (2.10, 3.52))
arrow((3.85, 3.52), (4.10, 3.52))
arrow((5.80, 3.52), (6.05, 3.52))
arrow((7.60, 3.72), (8.05, 3.95))
arrow((7.60, 3.38), (8.05, 2.68))
arrow((10.20, 3.95), (10.75, 3.72))
arrow((10.20, 2.68), (10.75, 2.95))
arrow((12.70, 3.68), (12.95, 3.68))

ax.text(7.75, 0.55, "同一编码器 / 同一索引：异体归并、查重、候选检索、断代分组、释读辅助共用",
        fontsize=8.8, color="#666666", ha="center")

plt.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
out = os.path.join(REPO, "docs", "img", "pipeline.png")
plt.savefig(out, dpi=180)
print("saved", out)