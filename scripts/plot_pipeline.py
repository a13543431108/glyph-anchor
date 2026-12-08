"""生成 README 用的架构示意图 docs/img/pipeline.png（纯示意图，不含实测数字）。
拓扑必须是串行的：输入 → 归一化 → CNN 主干 → 8×8 网格特征 →（分两路）嵌入 / 网格 PCA → 融合检索 → 输出。
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

fig, ax = plt.subplots(figsize=(16, 5.6))
ax.set_xlim(0, 16); ax.set_ylim(0, 5.6); ax.axis("off")

C_IN, C_NORM, C_ENC, C_GRID, C_EMB, C_PCA, C_FUSE, C_OUT, C_DB = (
    "#e8f0fb", "#e6f4ef", "#eaf1e6", "#eaf1e6", "#dbe8fb", "#fbeee0", "#f0f0f0", "#f7e6e6", "#efeaf7")


def box(x, y, w, h, text, color, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                                linewidth=1.0, edgecolor="#5a5a5a", facecolor=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.5)


def arrow(x1, y1, x2, y2, color="#444444", lw=1.2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                 linewidth=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


ax.text(0.2, 5.25, "glyph-anchor：单字字形检索", fontsize=15, fontweight="bold")
ax.text(0.2, 4.88, "零训练、可增量；检索的是结构，不是像素颜色", fontsize=10, color="#555555")

# 主链（串行）
box(0.25, 2.45, 1.65, 1.35, "输入字形\n（单字图 / 已切好的框）", C_IN, fs=9.5)
box(2.15, 2.45, 1.75, 1.35, "几何归一化\n裁墨迹 → 长边 100\n→ 居中 128×128", C_NORM, fs=9.5)
box(4.15, 2.45, 1.7, 1.35, "CNN 主干\n（卷积 + 双池化\navg + max）", C_ENC, fs=9.5)
box(6.15, 2.45, 1.6, 1.35, "8×8 网格特征\n（结构表示）", C_GRID, fs=9.5, bold=True)

# 分两路
box(8.2, 3.35, 2.3, 0.85, "展平 → 全连接\n512 维嵌入（权重 0.8）", C_EMB, fs=9.5)
box(8.2, 2.0, 2.3, 0.85, "8×8 双池化 + PCA\n网格通道（权重 0.2）", C_PCA, fs=9.5)

# 融合与输出
box(11.05, 2.0, 2.05, 2.15, "余弦最近邻\n同字多模板取最大\n\n0.8 · 嵌入\n+ 0.2 · 网格", C_FUSE, fs=9.5)
box(13.55, 2.3, 2.3, 1.55, "输出\nTop-5 候选 + 余弦\n+ 校准概率 + 命中模板", C_OUT, fs=9.0)

# 模板库（右侧上方）
box(9.6, 4.55, 5.4, 0.62, "模板库（锚点）：每字 2 条印刷模板；加一张样本即生效，可精确删除", C_DB, fs=9.0)
arrow(10.6, 4.55, 10.6, 4.15, color="#8a5fb0", lw=1.1)

# 锚点闭环：输出 → 人工确认 → 固化写回模板库（虚线）
ax.add_patch(FancyArrowPatch((14.05, 3.85), (14.05, 4.55), arrowstyle="-|>", mutation_scale=13,
                             linewidth=1.1, color="#8a5fb0", linestyle="dashed",
                             connectionstyle="arc3,rad=-0.25"))
ax.text(14.35, 4.28, "人工确认后固化写回", fontsize=8.5, color="#8a5fb0", rotation=90, va="center", ha="left")

# 主链箭头
arrow(1.9, 3.12, 2.15, 3.12)
arrow(3.9, 3.12, 4.15, 3.12)
arrow(5.85, 3.12, 6.15, 3.12)
arrow(7.75, 3.35, 8.2, 3.6, color="#444444", rad=0.0)
arrow(7.75, 2.9, 8.2, 2.42, color="#444444", rad=0.0)
arrow(10.5, 3.6, 11.05, 3.5)
arrow(10.5, 2.42, 11.05, 2.6)
arrow(13.1, 3.1, 13.55, 3.1)

ax.text(8.4, 1.35, "同一编码器 / 同一索引：异体归并、查重、候选检索、断代分组、释读辅助共用",
        fontsize=9.0, color="#555555", ha="left")

plt.tight_layout()
out = os.path.join(REPO, "docs", "img", "pipeline.png")
plt.savefig(out, dpi=170)
print("saved", out)