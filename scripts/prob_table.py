"""由甲骨实测数据生成"余弦 -> 正确率"的概率表（供 app.py 输出 prob 用）。

用法（在仓库根目录）：
    set OBC_CACHE=<prep_obc.npz 路径>
    set OCR_MODEL=<base 权重 .pth 路径>
    python scripts/prob_table.py docs/prob_table.json [每类锚点数=1]
"""
import json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as A  # 复用模型加载与双通道打分

CACHE = os.environ.get("OBC_CACHE", "prep_obc.npz")
OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/prob_table.json"
ANCHOR = int(sys.argv[2]) if len(sys.argv) > 2 else 1
NBIN = 20

d = np.load(CACHE)
X, lab = d["X"], d["labels"]
classes = sorted(set(lab.tolist()))
rng = np.random.RandomState(7)
sel = [classes[i] for i in rng.choice(len(classes), min(800, len(classes)), replace=False)]

lib_idx, q_idx = [], []
for c in sel:
    idx = np.where(lab == c)[0]
    order = rng.permutation(len(idx))
    lib_idx += idx[order[:ANCHOR]].tolist()
    q_idx += idx[order[ANCHOR:]].tolist()
    if len(idx) <= ANCHOR + 1:
        q_idx += idx[order[:1]].tolist()   # 样本太少的类，锚点复制一张当查询

def embed(cvs):
    vs, gs = [], []
    for i in range(0, len(cvs), 256):
        t = torch.tensor(cvs[i:i + 256].astype(np.float32) / 255.).unsqueeze(1).to(A.device)
        if t.shape[1] == 0:
            continue
        v, g = A.forward_dual(t)
        vs.append(v.cpu()); gs.append(g.cpu())
    return torch.cat(vs), torch.cat(gs)

LV, LG = embed(X[lib_idx])
QV, QG = embed(X[q_idx])
lib_lab = lab[lib_idx]; q_lab = lab[q_idx]

# raw 余弦（嵌入通道，绝对分）——排序仍由 app.py 的双通道分负责，这里校准的是"绝对把握"
raw = (QV / QV.norm(dim=1, keepdim=True)) @ (LV / LV.norm(dim=1, keepdim=True)).T
best_raw, best_i = raw.max(dim=1)
correct = (np.asarray(lib_lab)[best_i.numpy()] == np.asarray(q_lab)).astype(np.float32)

edges = np.linspace(0, 1, NBIN + 1)
bins = []
for i in range(NBIN):
    m = (best_raw.numpy() >= edges[i]) & (best_raw.numpy() < edges[i + 1])
    n = int(m.sum())
    acc = float(correct[m].mean()) if n else None
    bins.append([round(float(edges[i]), 3), round(float(edges[i + 1]), 3), n, None if acc is None else round(acc * 100, 1)])

# 单调化（bins 少的用最近有效值补，保证 prob 随 cos 单调不减）
last = 0.0
for b in bins:
    if b[3] is None:
        b[3] = last
    else:
        b[3] = max(b[3], last); last = b[3]

obj = {"model": os.path.basename(os.environ.get("OCR_MODEL", "base")),
       "dataset": "HUST-OBC(deciphered) 800类", "anchor_per_class": ANCHOR,
       "n_query": int(len(q_idx)), "bins": bins}
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(obj, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("查询数", len(q_idx), "顶1命中 %.1f%%" % (100 * correct.mean()))
for b in bins:
    print("  cos [%.2f,%.2f) n=%-5d 正确率 %.1f%%" % (b[0], b[1], b[2], b[3]))
print("saved", OUT)
