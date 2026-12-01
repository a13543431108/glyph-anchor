"""字形结构描述子：把"像不像"拆成可命名、可核对的一堆具体特征。

每个描述子在 0~1 之间取值（128×128 归一化字形），由 scripts/feat_bench.py 在
HUST-OBC 上测出"单靠这一条特征检索能命中多少"，即 docs/feature_power.json 里的 power。
app.py 把它当作"特征证据"输出：一致性 + 这条特征本身有多可信。
"""
import cv2
import numpy as np

# (键, 中文名, 说明)
SPEC = [
    ("density",   "墨量密度",   "笔画占总面积的比例，反映字形的疏密"),
    ("cx",        "重心偏左偏右", "墨迹重心横向位置"),
    ("cy",        "重心偏上偏下", "墨迹重心纵向位置"),
    ("aspect",    "整体宽窄",   "外框宽高比"),
    ("fill",      "外框填充率",  "墨迹占外接矩形的比例，反映字形紧凑度"),
    ("ncomp",     "部件分离度",  "互不相连的墨迹块数量，一体的字少、拆开的字多"),
    ("holes",     "封闭空间数",  "被墨迹围起来的空白区域个数（口、日这类）"),
    ("ends",      "笔画端点数",  "只有一条邻居的墨迹点，反映笔画收尾与出头"),
    ("junc",      "笔画交叉数",  "三条以上邻居的墨迹点，反映交接结构"),
    ("q_tl",      "左上分量",   "左上四分之一墨量占比"),
    ("q_tr",      "右上分量",   "右上四分之一墨量占比"),
    ("q_bl",      "左下分量",   "左下四分之一墨量占比"),
    ("q_br",      "右下分量",   "右下四分之一墨量占比"),
    ("sym_h",     "左右对称度",  "水平翻转后与原字的吻合程度"),
    ("sym_v",     "上下对称度",  "垂直翻转后与原字的吻合程度"),
    ("ent_h",     "横向层次",   "逐行墨量分布的熵，越大说明横向分布越均匀"),
    ("ent_v",     "纵向层次",   "逐列墨量分布的熵"),
    ("thick",     "笔画粗细",   "墨迹内部平均到边缘的距离，反映线条肥瘦"),
]
KEYS = [k for k, _, _ in SPEC]
ZH = {k: z for k, z, _ in SPEC}


def _ink(img):
    a = np.asarray(img, np.float32)
    if a.max() > 1.0:
        a = a / 255.0
    return (a > 0.5).astype(np.uint8)


def _entropy(p):
    p = p.astype(np.float64)
    p = p / (p.sum() + 1e-9)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(len(p) + 1e-9))


_K8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)


def describe(img):
    """返回 dict：键 -> 0~1 的数值（未标准化，标准化在比对时用数据集均值方差）"""
    b = _ink(img)
    H, W = b.shape
    tot = float(b.sum())
    if tot < 4:
        return {k: 0.0 for k in KEYS}
    ys, xs = np.nonzero(b)
    out = {}
    out["density"] = tot / (H * W)

    bb_w = xs.max() - xs.min() + 1
    bb_h = ys.max() - ys.min() + 1
    out["cx"] = float((xs.mean() - W / 2) / (W / 2) + 1) / 2      # 0=最左 1=最右
    out["cy"] = float((ys.mean() - H / 2) / (H / 2) + 1) / 2
    out["aspect"] = min(1.0, float(bb_w) / max(1, bb_h) / 2.0)
    out["fill"] = tot / (bb_w * bb_h)

    _, lab, stats, _ = cv2.connectedComponentsWithStats(b, 8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    ncomp = int((areas >= max(3, 0.002 * tot)).sum())
    out["ncomp"] = min(1.0, np.log1p(ncomp) / np.log(12.0))

    inv = (1 - b).astype(np.uint8)
    _, lb, st, _ = cv2.connectedComponentsWithStats(inv, 8)
    # 贴着边框的背景不算"洞"
    border_ids = set(lb[0, :].tolist()) | set(lb[-1, :].tolist()) | set(lb[:, 0].tolist()) | set(lb[:, -1].tolist())
    holes = sum(1 for i in range(1, st.shape[0])
                if i not in border_ids and st[i, cv2.CC_STAT_AREA] >= max(3, 0.002 * tot))
    out["holes"] = min(1.0, np.log1p(holes) / np.log(6.0))

    nb = cv2.filter2D(b, -1, _K8, borderType=cv2.BORDER_CONSTANT)
    nb = nb * b
    out["ends"] = min(1.0, float(((nb == 1) & (b == 1)).sum()) / 40.0)
    out["junc"] = min(1.0, float(((nb >= 3) & (b == 1)).sum()) / 40.0)

    h2, w2 = H // 2, W // 2
    for k, sl in (("q_tl", np.s_[:h2, :w2]), ("q_tr", np.s_[:h2, w2:]),
                  ("q_bl", np.s_[h2:, :w2]), ("q_br", np.s_[h2:, w2:])):
        out[k] = float(b[sl].sum()) / tot

    out["sym_h"] = 1.0 - float(np.abs(b - b[:, ::-1]).sum()) / (2 * tot)
    out["sym_v"] = 1.0 - float(np.abs(b - b[::-1, :]).sum()) / (2 * tot)
    out["ent_h"] = _entropy(b.sum(axis=1))
    out["ent_v"] = _entropy(b.sum(axis=0))

    dt = cv2.distanceTransform((b * 255).astype(np.uint8), cv2.DIST_L2, 3)
    out["thick"] = min(1.0, float(dt[b > 0].mean()) / 8.0)
    return out
