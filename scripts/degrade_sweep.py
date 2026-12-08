"""退化强度扫描：同一套模型，按"轻/中/重"三档施加退化，并区分同字体查询与跨字体查询。
目的：把"是否优化过协议"变成可核查的曲线，而不是一个孤立的 100%。"""
import os, sys, random
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

REPO = r"C:\Users\AAAA\Desktop\python已完成\新建文件夹 (2)\_hw\_publish\glyph-anchor"
sys.path.insert(0, REPO)
from train import GenerativeRetrievalOCR, get_chars

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FP = {"hei": "C:/Windows/Fonts/simhei.ttf", "song": "C:/Windows/Fonts/simsun.ttc", "kai": "C:/Windows/Fonts/simkai.ttf"}
N = 40
OUT = 128


def render(ch, fp, size=90):
    img = Image.new("L", (256, 256), 255)
    f = ImageFont.truetype(fp, size); d = ImageDraw.Draw(img)
    bb = d.textbbox((0, 0), ch, font=f)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((256 - w) / 2 - bb[0], (256 - h) / 2 - bb[1]), ch, font=f, fill=0)
    return np.array(img)


def normalize(white, out=OUT):
    ys, xs = np.nonzero((white < 200).astype(np.uint8))
    crop = (255.0 - white[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)) / 255.0
    h, w = crop.shape
    sc = 100.0 / max(h, w)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    crop = np.array(Image.fromarray((crop * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS), np.float32) / 255.0
    canvas = np.zeros((out, out), np.float32)
    canvas[(out - nh) // 2:(out - nh) // 2 + nh, (out - nw) // 2:(out - nw) // 2 + nw] = crop
    return canvas


def dil(c):
    p = np.pad(c, 1)
    return np.max(np.stack([p[dy:dy + c.shape[0], dx:dx + c.shape[1]] for dy in range(3) for dx in range(3)]), 0)


def ero(c):
    p = np.pad(c, 1)
    return np.min(np.stack([p[dy:dy + c.shape[0], dx:dx + c.shape[1]] for dy in range(3) for dx in range(3)]), 0)


def thin(c, k=1, hard=False):
    o = (c > 0.5).astype(np.float32) if hard else c
    for _ in range(k):
        o = ero(o)
    return o


def thick(c, k=1, hard=False):
    o = (c > 0.5).astype(np.float32) if hard else c
    for _ in range(k):
        o = dil(o)
    return o


def crack(c, k=1, seed=0):
    r = random.Random(seed); o = c.copy()
    for _ in range(2 * k):
        y = r.randint(8, o.shape[0] - 8)
        o[y:y + 2, :] = 0
    return o


def chip(c, ratio=0.15, seed=0):
    """挖块落在墨迹上：按墨迹分布取样，保证真的挖掉笔画而非空白。"""
    r = random.Random(seed); o = c.copy()
    ys, xs = np.nonzero((c > 0.3).astype(np.uint8))
    target = int(len(ys) * ratio); cut = 0
    while cut < target and len(ys):
        i = r.randrange(len(ys))
        y0, x0 = ys[i], xs[i]
        w, h = r.randint(8, 18), r.randint(8, 18)
        y1, x1 = max(0, y0 - h // 2), max(0, x0 - w // 2)
        o[y1:y1 + h, x1:x1 + w] = 0
        cut += w * h
    return o


def noise(c, density=0.03, seed=0):
    m = (np.random.RandomState(seed).rand(*c.shape) < density).astype(np.float32)
    return np.clip(c + m * 0.5, 0, 1)


def stack(c, lvl, seed=0):
    hard = lvl >= 2
    c = thin(c, lvl, hard)
    c = crack(c, lvl, seed)
    c = chip(c, {0: 0.05, 1: 0.15, 2: 0.30}[lvl], seed)
    c = noise(c, {0: 0.01, 1: 0.03, 2: 0.06}[lvl], seed)
    return c


chars = [c for c in get_chars(N + 50) if c.strip()][:N]
lib = [normalize(render(ch, fp)) for ch in chars for fp in (FP["hei"], FP["song"])]
lch = [ch for ch in chars for _ in range(2)]

m = GenerativeRetrievalOCR().to(DEV).eval()
m.load_state_dict(torch.load(r"C:\Users\AAAA\Desktop\python已完成\ocr_最强版\model_hw2.pth", map_location=DEV))
H = {}
m.embedding.register_forward_pre_hook(lambda mod, inp: H.__setitem__("g", inp[0]))


@torch.no_grad()
def enc(arrs):
    V, G = [], []
    for i in range(0, len(arrs), 64):
        b = torch.tensor(np.stack(arrs[i:i + 64])).unsqueeze(1).to(DEV)
        v, _ = m(b)
        V.append(v.float().cpu()); G.append(H["g"].float().cpu())
    return F.normalize(torch.cat(V), 1), F.normalize(torch.cat(G), 1)


LV, LG = enc(lib)
pos = {c: i for i, c in enumerate(chars)}
idx = torch.tensor([pos[c] for c in lch])


def score(qarr):
    QV, QG = enc(qarr)
    s = 0.8 * (QV @ LV.T) + 0.2 * (QG @ LG.T)
    cs = torch.full((s.shape[0], len(chars)), -1e9)
    cs.scatter_reduce_(1, idx.unsqueeze(0).expand(s.shape[0], -1), s, reduce="amax")
    top = cs.topk(5, 1).indices.tolist()
    t1 = sum(top[i][0] == pos[c] for i, c in enumerate(chars)) / len(chars) * 100
    t5 = sum(pos[c] in [j for j in top[i]] for i, c in enumerate(chars)) / len(chars) * 100
    return t1, t5


conds = []
for style in ("hei", "kai"):
    base = [normalize(render(ch, FP[style])) for ch in chars]
    conds.append((style, "干净", base))
    for lvl, tag in ((1, "轻"), (2, "中"), (3, "重")):
        conds.append((style, f"变细-{tag}", [thin(b, lvl) for b in base]))
        conds.append((style, f"变粗-{tag}", [thick(b, lvl) for b in base]))
        conds.append((style, f"裂纹-{tag}", [crack(b, lvl, 3) for b in base]))
        conds.append((style, f"挖块-{tag}", [chip(b, {1: 0.05, 2: 0.15, 3: 0.30}[lvl], 5) for b in base]))
        conds.append((style, f"噪点-{tag}", [noise(b, {1: 0.01, 2: 0.03, 3: 0.06}[lvl], 7) for b in base]))
        conds.append((style, f"叠加-{tag}", [stack(b, lvl - 1, 9) for b in base]))

print(f"{'查询字体':6}{'条件':12}{'Top-1':>8}{'Top-5':>8}")
res = {}
for style, name, arrs in conds:
    t1, t5 = score(arrs)
    res[f"{style}|{name}"] = {"top1": round(t1, 1), "top5": round(t5, 1)}
    print(f"{style:6}{name:12}{t1:8.1f}{t5:8.1f}")

import json
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "degrade_sweep.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)