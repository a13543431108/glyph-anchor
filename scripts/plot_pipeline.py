"""生成 README 用的架构示意图 docs/img/pipeline.png（纯示意图，不含实测数字）。"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

fig, ax = plt.subplots(figsize=(15, 5.2))
ax.set_xlim(0, 15); ax.set_ylim(0, 5.2); ax.axis("off")

C_IN, C_NORM, C_ENC, C_EMB, C_GRID, C_OUT, C_DB = "#e8f0fb", "#e6f4ef", "#eaf1e6", "#dbe8fb", "#fbeee0", "#f7e6e6", "#efeaf7"


def box(x, y, w, h, text, color, fs=10.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=1.0, edgecolor="#5a5a5a", facecolor=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.5)


def arrow(x1, y1, x2, y2, style="-|>", color="#444444", lw=1.2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                                 linewidth=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


ax.text(0.2, 4.85, "glyph-anchor：单字字形检索", fontsize=15, fontweight="bold")
ax.text(0.2, 4.45, "零训练、可增量；检索的是结构，不是像素颜色", fontsize=10, color="#555555")

box(0.25, 2.55, 1.75, 1.45, "输入字形\n（单字图 / 已切好的框）", C_IN)
box(2.45, 2.55, 1.8, 1.45, "几何归一化\n裁墨迹 → 长边 100\n→ 居中 128×128", C_NORM)

box(4.7, 3.25, 2.1, 0.95, "CNN 主干\n双池化 avg + max", C_ENC)
box(4.7, 2.0, 2.1, 0.9, "8×8 网格特征", C_ENC, fs=10)

box(7.25, 3.35, 2.25, 0.85, "512 维嵌入\n（结构通道，权重 0.8）", C_EMB)
box(7.25, 2.15, 2.25, 0.85, "8×8 双池化 + PCA\n（网格通道，权重 0.2）", C_GRID, fs=9.5)

box(10.0, 2.0, 2.15, 2.2, "余弦最近邻\n同字多模板取最大\n\n两通道加权融合\n0.8 · 嵌入 + 0.2 · 网格", "#f0f0f0", fs=9.5)
box(12.5, 2.35, 2.3, 1.5, "输出\nTop-5 候选 + 余弦\n+ 校准概率 + 命中模板", C_OUT, fs=10)

box(10.0, 4.35, 4.8, 0.65, "模板库（锚点）：每字 2 条印刷模板；加一张样本即生效，可精确删除", C_DB, fs=9.5)
arrow(12.35, 4.35, 12.35, 3.9, style="-|>", color="#8a5fb0")
box(11.0, 0.75, 3.8, 0.6, "人工确认 → 点「固化」→ 新锚点写回模板库（不重训、不遗忘）", "#f3f3f3", fs=9.0)
arrow(14.0, 1.35, 14.0, 1.6, style="-|>", color="#8a5fb0", lw=1.0)
arrow(13.55, 2.35, 13.55, 1.35, style="-|>", color="#8a5fb0", lw=1.0)

arrow(2.0, 3.27, 2.45, 3.27)
arrow(4.25, 3.27, 4.7, 3.6)
arrow(4.25, 3.05, 4.7, 2.55, rad=0.0)
arrow(6.8, 3.6, 7.25, 3.75)
arrow(6.8, 2.45, 7.25, 2.55)
arrow(9.5, 3.75, 10.0, 3.6)
arrow(9.5, 2.55, 10.0, 2.7)
arrow(12.15, 3.1, 12.5, 3.1)
arrow(11.05, 4.35, 11.05, 3.7, style="-|>", color="#8a5fb0", lw=1.0)

ax.text(8.4, 1.65, "同一编码器、同一索引：五个任务共用（异体归并 / 查重 / 候选检索 / 断代分组 / 释读辅助）",
        fontsize=9.5, color="#555555", ha="center")

plt.tight_layout()
out = os.path.join(REPO, "docs", "img", "pipeline.png")
plt.savefig(out, dpi=170)
print("saved", out)