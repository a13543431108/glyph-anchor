"""两条与结构特征有关的量，都必须在真数据上测，不能拍脑袋：

1) power：这条特征单独排序能命中多少（≈随机就说明它单独不足以定字，只能做核对）
2) 校准：这条特征"一致度"高的时候，候选正确的比例是多少（这才是能写进接口的"特征概率"）

用法：
    set OBC_CACHE=<prep_obc.npz 路径>
    （在装了权重和字库缓存的目录下运行）
    python scripts/feat_bench.py docs/feature_power.json
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import describe, SPEC, KEYS

CACHE = os.environ.get("OBC_CACHE", "prep_obc.npz")
OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/feature_power.json"

d = np.load(CACHE)
X, lab = d["X"], d["labels"]
classes = sorted(set(lab.tolist()))
rng = np.random.RandomState(7)
sel = [classes[i] for i in rng.choice(len(classes), min(800, len(classes)), replace=False)]
lib_i, q_i = [], []
for c in sel:
    idx = np.where(lab == c)[0]
    order = rng.permutation(len(idx))
    lib_i.append(idx[order[0]])
    q_i.append(idx[order[1]] if len(idx) > 1 else idx[order[0]])

print("算描述子...")
DL = np.array([[describe(X[i])[k] for k in KEYS] for i in lib_i], np.float32)
DQ = np.array([[describe(X[i])[k] for k in KEYS] for i in q_i], np.float32)
llab, qlab = np.asarray(lab)[lib_i], np.asarray(lab)[q_i]
mu, sd = DL.mean(0), DL.std(0) + 1e-6
ZL, ZQ = (DL - mu) / sd, (DQ - mu) / sd

# ---- 1) 单特征排序命中 ----
power = {}
for j, k in enumerate(KEYS):
    diff = np.abs(ZQ[:, j][:, None] - ZL[:, j][None, :])
    power[k] = float((llab[diff.argmin(1)] == qlab).mean())

# ---- 2) 全模型 top-1（用嵌入原始余弦，与 prob_table 口径一致）----
import torch
import app as A

def embed(cvs):
    vs = []
    for i in range(0, len(cvs), 256):
        t = torch.tensor(cvs[i:i + 256].astype(np.float32) / 255.).unsqueeze(1).to(A.device)
        v, _ = A.forward_dual(t)
        vs.append(v.cpu())
    return torch.cat(vs).float()

LV, QV = embed(X[lib_i]), embed(X[q_i])
raw = (QV / QV.norm(dim=1, keepdim=True)) @ (LV / LV.norm(dim=1, keepdim=True)).T
best = raw.argmax(1)
base_acc = float((llab[best.numpy()] == qlab).mean())
print("全模型 top-1 = %.1f%%（800 类，每类 1 查询 1 锚点）" % (base_acc * 100))

# ---- 3) 每条特征的一致度 -> 候选正确的比例 ----
def agree_of(zq, zl):
    return float(np.exp(-0.5 * (zq - zl) ** 2))

feats = []
for j, k in enumerate(KEYS):
    ag = np.array([agree_of(ZQ[i, j], ZL[best[i], j]) for i in range(len(q_i))])
    ok = (llab[best.numpy()] == qlab).astype(np.float32)
    bins = []
    for lo in np.arange(0, 1.0, 0.2):
        m = (ag >= lo) & (ag < lo + 0.2 + (0.2 if lo >= 0.8 else 0))
        n = int(m.sum())
        bins.append([round(float(lo), 1), round(float(min(1.0, lo + 0.2)), 1), n,
                     None if n < 20 else round(float(ok[m].mean()) * 100, 1)])
    feats.append({"key": k, "zh": dict((a, b) for a, b, _ in SPEC)[k],
                  "power": round(power[k] * 100, 1), "bins": bins})
    print("  %-8s %-9s 单特征 %4.1f%% | 一致>0.8 时正确率 %s" %
          (k, dict((a, b) for a, b, _ in SPEC)[k], power[k] * 100, bins[-1][3]))

obj = {"dataset": "HUST-OBC 800类（每类1查询1锚点）", "n": int(len(q_i)),
       "baseline_top1": round(base_acc * 100, 1), "random": round(100 / len(sel), 2),
       "note": "power 是单特征排序命中率；bins 是『特征一致度→候选正确比例』的实测校准",
       "mu": [round(float(v), 5) for v in mu], "sd": [round(float(v), 5) for v in sd],
       "keys": KEYS, "zh": [dict((a, b) for a, b, _ in SPEC)[k] for k in KEYS],
       "features": feats}
json.dump(obj, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved", OUT)
