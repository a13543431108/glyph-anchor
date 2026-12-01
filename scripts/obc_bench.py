# -*- coding: utf-8 -*-
"""在 HUST-OBC（真实甲骨字形）上做检索评测：零训练，只做嵌入 + 最近邻。

用法：
    set OBC_ROOT=D:\\HUST-OBC\\deciphered      # 指向 HUST-OBC 解压后的 deciphered 目录
    python obc_bench.py

指标：每类取 1 张做查询，其余按 k=1/3/5 张入库（"字典里放了几张"），
      类级聚合（同一字的多个模板取最高分），看 Top-1 / Top-5。
"""
import sys, os, glob, json, random
import numpy as np, torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); os.chdir(HERE)
import app as A

ROOT = os.environ.get("OBC_ROOT", os.path.join(HERE, "HUST-OBC", "deciphered"))
MAX_CLASSES = int(os.environ.get("MAX_CLASSES", "800"))
if not os.path.isdir(ROOT):
    raise SystemExit("找不到 %s，请先下载 HUST-OBC 并设置 OBC_ROOT" % ROOT)


def load(path):
    g = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    return A.photo_char_canvas(255 - g)          # 白底黑字 -> 黑底白字


def emb(cvs):
    t = torch.tensor(np.stack(cvs).astype(np.float32) / 255.0)[:, None].to(A.device)
    v, g = A.forward_dual(t, A.model)
    return v.cpu(), g.cpu()


def prepare(k_anchor, seed=7):
    random.seed(seed); np.random.seed(seed)
    cls = []
    for d in sorted(os.listdir(ROOT)):
        p = os.path.join(ROOT, d)
        if os.path.isdir(p):
            fs = sorted(glob.glob(os.path.join(p, "*.png")))
            if len(fs) >= max(6, k_anchor + 1):
                cls.append((d, fs))
    cls = cls[:MAX_CLASSES]
    cache = {}
    for cid, fs in cls:
        idx = list(range(len(fs))); random.shuffle(idx)
        for i in idx[:max(8, k_anchor + 1)]:
            c = load(fs[i])
            if c is not None:
                cache[(cid, i)] = c
    lib_cv, lib_lab, qs, qlab = [], [], [], []
    for cid, fs in cls:
        usable = [i for i in range(len(fs)) if (cid, i) in cache]
        if len(usable) < k_anchor + 1:
            continue
        random.shuffle(usable)
        qs.append(cache[(cid, usable[0])]); qlab.append(cid)
        for a in usable[1:1 + k_anchor]:
            lib_cv.append(cache[(cid, a)]); lib_lab.append(cid)
    lv, lg = emb(lib_cv)
    lp = torch.nn.functional.normalize(lg @ A.PCA_BASIS.cpu(), p=2, dim=1)
    las = torch.tensor([A._aspect_of(c) for c in lib_cv], dtype=torch.float32)
    qv, qg = emb(qs)
    qas = torch.tensor([A._aspect_of(c) for c in qs], dtype=torch.float32)
    s = A.score_templates(qv, qg, lv, lp, A.PCA_BASIS.cpu(), qas, las)
    return qs, qlab, lib_cv, lib_lab, s


def class_topk(s, lib_lab, k=5):
    classes = sorted(set(lib_lab))
    cmap = {c: i for i, c in enumerate(classes)}
    idx = torch.tensor([cmap[c] for c in lib_lab])
    cs = torch.full((s.shape[0], len(classes)), -1e4)
    cs.scatter_reduce_(1, idx.expand(s.shape[0], -1), s, reduce="amax", include_self=True)
    vals, ids = torch.sort(cs, dim=1, descending=True)
    return classes, ids[:, :k], vals[:, :k]


if __name__ == "__main__":
    for k in (1, 3, 5):
        qs, qlab, lib_cv, lib_lab, s = prepare(k)
        classes, top, vals = class_topk(s, lib_lab, 5)
        labs = [[classes[j] for j in top[i].tolist()] for i in range(len(qs))]
        t1 = 100 * np.mean([labs[i][0] == qlab[i] for i in range(len(qs))])
        t5 = 100 * np.mean([qlab[i] in labs[i] for i in range(len(qs))])
        print("k=%d  类 %d 模板 %d  Top-1 %.1f%%  Top-5 %.1f%%"
              % (k, len(qs), len(lib_cv), t1, t5))
