"""复核 README 里的退化鲁棒表：同风格（黑体库→黑体查询）+ 单因素与叠加退化，40 字。"""
import os, sys, random
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

REPO = r"C:\Users\AAAA\Desktop\python已完成\新建文件夹 (2)\_hw\_publish\glyph-anchor"
sys.path.insert(0, REPO)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from train import GenerativeRetrievalOCR, get_chars

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FP = {"hei": "C:/Windows/Fonts/simhei.ttf", "song": "C:/Windows/Fonts/simsun.ttc"}
N = 40


def render(ch, fp, size=90):
    img = Image.new("L", (256, 256), 255)
    f = ImageFont.truetype(fp, size); d = ImageDraw.Draw(img)
    bb = d.textbbox((0, 0), ch, font=f)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((256 - w) / 2 - bb[0], (256 - h) / 2 - bb[1]), ch, font=f, fill=0)
    return np.array(img)


def normalize(white, out=128):
    ys, xs = np.nonzero((white < 200).astype(np.uint8))
    crop = (255.0 - white[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)) / 255.0
    h, w = crop.shape
    sc = 100.0 / max(h, w)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    crop = np.array(Image.fromarray((crop * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS), np.float32) / 255.0
    canvas = np.zeros((out, out), np.float32)
    canvas[(out - nh) // 2:(out - nh) // 2 + nh, (out - nw) // 2:(out - nw) // 2 + nw] = crop
    return canvas


def minfilt(c):
    p = np.pad(c, 1, constant_values=0)
    return np.min(np.stack([p[dy:dy + c.shape[0], dx:dx + c.shape[1]] for dy in range(3) for dx in range(3)]), 0)


def maxfilt(c):
    p = np.pad(c, 1, constant_values=0)
    return np.max(np.stack([p[dy:dy + c.shape[0], dx:dx + c.shape[1]] for dy in range(3) for dx in range(3)]), 0)


def d_thin(c):
    return minfilt(c)


def d_thick(c):
    return maxfilt(c)


def d_crack(c, seed=0):
    r = random.Random(seed); o = c.copy()
    for _ in range(r.randint(2, 5)):
        y = r.randint(10, o.shape[0] - 10)
        o[y:y + 2, :] = 0
    return o


def d_chip(c, seed=0):
    r = random.Random(seed); o = c.copy()
    area = max(1, int((c > 0.3).sum() * 0.15)); cut = 0
    while cut < area:
        w, h = r.randint(6, 16), r.randint(6, 16)
        x0, y0 = r.randint(0, 128 - w), r.randint(0, 128 - h)
        o[y0:y0 + h, x0:x0 + w] = 0; cut += w * h
    return o


def d_noise(c, seed=0):
    m = (np.random.RandomState(seed).rand(*c.shape) < 0.03).astype(np.float32)
    return np.clip(c + m * 0.5, 0, 1)


def d_all(c, seed=0):
    return d_noise(d_chip(d_crack(d_thin(c), seed), seed), seed)


chars = [c for c in get_chars(N + 50) if c.strip()][:N]
lib, lch = [], []
for ch in chars:
    for fp in FP.values():
        lib.append(normalize(render(ch, fp))); lch.append(ch)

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

cases = {
    "原样": lambda c: c,
    "笔画变细": lambda c: d_thin(c),
    "笔画变粗": lambda c: d_thick(c),
    "横切裂纹": lambda c: d_crack(c, 3),
    "挖掉≤15%": lambda c: d_chip(c, 5),
    "纸纹噪点": lambda c: d_noise(c, 7),
    "四类叠加": lambda c: d_all(c, 9),
}

res = {}
print(f"{'退化类型':12}{'Top-1':>8}{'Top-5':>8}")
for name, fn in cases.items():
    q, qc = [], []
    for ch in chars:
        base = normalize(render(ch, FP["hei"]))
        q.append(base if name == "原样" else fn(base))
        qc.append(ch)
    QV, QG = enc(q)
    s = 0.8 * (QV @ LV.T) + 0.2 * (QG @ LG.T)
    pos = {c: j for j, c in enumerate(chars)}
    idx = torch.tensor([pos[c] for c in lch])
    cs = torch.full((s.shape[0], len(chars)), -1e9)
    cs.scatter_reduce_(1, idx.unsqueeze(0).expand(s.shape[0], -1), s, reduce="amax")
    top = cs.topk(5, 1).indices.tolist()
    t1 = sum(chars[r[0]] == c for r, c in zip(top, qc)) / len(qc) * 100
    t5 = sum(c in [chars[j] for j in r] for r, c in zip(top, qc)) / len(qc) * 100
    print(f"{name:12}{t1:8.1f}{t5:8.1f}")
    res[name] = {"top1": t1, "top5": t5}

import json
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "degrade_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)