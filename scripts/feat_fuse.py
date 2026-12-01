"""验证"结构特征一致性"能不能真的提升 top-1（用户提的组合思路）。

做法：全模型给出 top-5 候选 -> 用结构描述子的"一致度"给候选加权 -> 看重排后命中率变化。
"""
import json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import describe, KEYS
import app as A

CACHE = os.environ.get("OBC_CACHE", "prep_obc.npz")
FP = os.environ.get("FEAT_JSON", os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "docs", "feature_power.json"))
d = np.load(CACHE)
X, lab = d["X"], d["labels"]
classes = sorted(set(lab.tolist()))
rng = np.random.RandomState(7)
sel = [classes[i] for i in rng.choice(len(classes), min(800, len(classes)), replace=False)]
lib_i, q_i = [], []
for c in sel:
    idx = np.where(lab == c)[0]
    o = rng.permutation(len(idx))
    lib_i.append(idx[o[0]]); q_i.append(idx[o[1]] if len(idx) > 1 else idx[o[0]])

# 只用"有一点点判别力"的特征，别让噪声进去
FJ = json.load(open(FP, encoding="utf-8"))
USE = [i for i, k in enumerate(KEYS) if FJ["features"][i]["power"] >= 0.4]
print("参与组合的特征：", [FJ["features"][i]["zh"] for i in USE])

DL = np.array([[describe(X[i])[k] for k in KEYS] for i in lib_i], np.float32)
DQ = np.array([[describe(X[i])[k] for k in KEYS] for i in q_i], np.float32)
mu = np.array(FJ["mu"], np.float32); sd = np.array(FJ["sd"], np.float32)
ZL, ZQ = (DL - mu) / sd, (DQ - mu) / sd
llab, qlab = np.asarray(lab)[lib_i], np.asarray(lab)[q_i]

def embed(cvs):
    vs = []
    for i in range(0, len(cvs), 256):
        t = torch.tensor(cvs[i:i + 256].astype(np.float32) / 255.).unsqueeze(1).to(A.device)
        v, _ = A.forward_dual(t); vs.append(v.cpu())
    return torch.cat(vs).float()

LV, QV = embed(X[lib_i]), embed(X[q_i])
raw = ((QV / QV.norm(dim=1, keepdim=True)) @ (LV / LV.norm(dim=1, keepdim=True)).T).numpy()
top5 = np.argsort(-raw, axis=1)[:, :5]

agree = np.exp(-0.5 * (ZQ[:, None, USE] - ZL[None, :, USE]) ** 2).mean(2)   # 800×800 平均一致度
base = float((llab[top5[:, 0]] == qlab).mean())
print("baseline top-1 %.1f%%   top-5 %.1f%%" % (base * 100, 100 * np.mean([qlab[i] in llab[top5[i]] for i in range(len(q_i))])))

for lam in (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0):
    best = []
    for i in range(len(q_i)):
        c = top5[i]
        s = raw[i, c] + lam * agree[i, c]
        best.append(c[np.argmax(s)])
    acc = (llab[best] == qlab).mean()
    print("  λ=%.1f  top-1 %.1f%%" % (lam, acc * 100))

# 一致性也对"已命中"和"未命中"做区分？看命中/未命中的一致性均值
hit = llab[top5[:, 0]] == qlab
ag1 = agree[np.arange(len(q_i)), top5[:, 0]]
print("命中组一致度均值 %.2f | 未命中组 %.2f" % (ag1[hit].mean(), ag1[~hit].mean()))
