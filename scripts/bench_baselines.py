"""同协议横向评测：字形检索 vs 冻结通用视觉底座（零训练 + 余弦最近邻）
   唯一变量是特征来源；库=黑体/宋体渲染，查询=楷体 或 未见风格行楷（含退化）。
"""
import os, sys, json, random
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

REPO = r"C:\Users\AAAA\Desktop\python已完成\新建文件夹 (2)\_hw\_publish\glyph-anchor"
sys.path.insert(0, REPO)
from train import GenerativeRetrievalOCR, get_chars

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FP = {"hei": "C:/Windows/Fonts/simhei.ttf", "song": "C:/Windows/Fonts/simsun.ttc",
     "kai": "C:/Windows/Fonts/simkai.ttf", "hand": "C:/Windows/Fonts/STXINGKA.TTF"}
N_CLASS = 1500


def render(ch, fp, size, rot=0.0, jx=0, jy=0):
    img = Image.new("L", (256, 256), 255)
    f = ImageFont.truetype(fp, size); d = ImageDraw.Draw(img)
    bb = d.textbbox((0, 0), ch, font=f)
    if bb[2] - bb[0] <= 0 or bb[3] - bb[1] <= 0:
        return None
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((256 - w) / 2 - bb[0] + jx, (256 - h) / 2 - bb[1] + jy), ch, font=f, fill=0)
    if rot:
        img = img.rotate(rot, resample=Image.BICUBIC, fillcolor=255)
    return np.array(img)


def normalize(white, out=128):
    ys, xs = np.nonzero((white < 200).astype(np.uint8))
    if len(ys) == 0:
        return None
    crop = (255.0 - white[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)) / 255.0
    h, w = crop.shape
    sc = 100.0 / max(h, w)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    crop = np.array(Image.fromarray((crop * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS), np.float32) / 255.0
    canvas = np.zeros((out, out), np.float32)
    canvas[(out - nh) // 2:(out - nh) // 2 + nh, (out - nw) // 2:(out - nw) // 2 + nw] = crop
    return canvas


def erode3(c):
    """3x3 最小滤波（变细），不依赖 cv2"""
    p = np.pad(c, 1, mode="constant", constant_values=0)
    st = np.stack([p[dy:dy + c.shape[0], dx:dx + c.shape[1]]
                   for dy in range(3) for dx in range(3)])
    return st.min(0)


def degrade(c, seed=0):
    r = random.Random(seed)
    out = erode3((c > 0.30).astype(np.float32))          # 变细
    for _ in range(r.randint(2, 5)):                      # 横切裂纹
        y = r.randint(10, c.shape[0] - 10)
        out[max(0, y - 1):y + 2, :] = 0.0
    area = max(1, int((out > 0.3).sum() * 0.15)); cut = 0
    while cut < area:                                     # 挖块 ≤15%
        w, h = r.randint(6, 18), r.randint(6, 18)
        x0, y0 = r.randint(0, 128 - w), r.randint(0, 128 - h)
        out[y0:y0 + h, x0:x0 + w] = 0.0; cut += w * h
    mask = (np.random.RandomState(seed).rand(128, 128) < 0.04).astype(np.float32)  # 纸纹噪点
    return np.clip(out + mask * 0.6, 0, 1)


def pick_w():
    for p in (os.path.join(REPO, "model_hw2.pth"),
              r"C:\Users\AAAA\Desktop\python已完成\ocr_最强版\model_hw2.pth"):
        if os.path.exists(p):
            return p
    raise SystemExit("找不到 model_hw2.pth")


class OursFeat:
    name = "本方案"

    def __init__(self):
        self.m = GenerativeRetrievalOCR().to(DEV).eval()
        self.m.load_state_dict(torch.load(pick_w(), map_location=DEV))
        self._h = {}
        self.m.embedding.register_forward_pre_hook(lambda mod, inp: self._h.__setitem__("g", inp[0]))

    @torch.no_grad()
    def __call__(self, arrs):
        V, G = [], []
        for i in range(0, len(arrs), 256):
            b = torch.tensor(np.stack(arrs[i:i + 256])).unsqueeze(1).to(DEV)
            v, _ = self.m(b)
            V.append(v.float().cpu()); G.append(self._h["g"].float().cpu())
        return F.normalize(torch.cat(V), dim=1), F.normalize(torch.cat(G), dim=1)


class TimmFeat:
    def __init__(self, mid, name):
        import timm
        self.name = name
        self.m = timm.create_model(mid, pretrained=True, num_classes=0).to(DEV).eval()
        cfg = timm.data.resolve_data_config({}, model=self.m)
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1).to(DEV)
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1).to(DEV)
        self.size = cfg["input_size"][-1]

    @torch.no_grad()
    def __call__(self, arrs):
        outs = []
        for i in range(0, len(arrs), 96):
            chunk = np.stack([np.array(Image.fromarray((a * 255).astype(np.uint8)).resize((self.size, self.size),
                             Image.BILINEAR), np.float32) / 255.0 for a in arrs[i:i + 96]])
            x = torch.tensor(chunk).unsqueeze(1).repeat(1, 3, 1, 1).to(DEV)
            f = self.m((x - self.mean) / self.std)
            f = f[0] if isinstance(f, (tuple, list)) else f
            outs.append(F.normalize(f.float().cpu(), dim=1))
        return torch.cat(outs), None


class PixelFeat:
    name = "像素32×32"

    @torch.no_grad()
    def __call__(self, arrs):
        v = torch.tensor(np.stack([np.array(Image.fromarray((a * 255).astype(np.uint8)).resize((32, 32),
                             Image.BILINEAR), np.float32).ravel() / 255.0 for a in arrs]))
        return F.normalize(v, dim=1), None


print("▸ 构建字形数据 ...", flush=True)
charset = [c for c in get_chars(N_CLASS + 300) if c.strip()]
rows_data = []
kept = []
for ch in charset:
    a1 = normalize(render(ch, FP["hei"], 90)); a2 = normalize(render(ch, FP["song"], 90))
    if a1 is None or a2 is None:
        continue
    kept.append(ch)
    rr = random.Random(abs(hash(ch)) % 9999)
    lh = normalize(render(ch, FP["hand"], 88, rot=rr.uniform(-2, 2),
                          jx=rr.randint(-2, 2), jy=rr.randint(-2, 2)))
    qk = normalize(render(ch, FP["kai"], 90))
    rows_data.append((ch, "lib_hei", a1))
    rows_data.append((ch, "lib_song", a2))
    rows_data.append((ch, "query_kai", qk))
    rows_data.append((ch, "lib_hand", lh))
    for k in range(3):
        rr = random.Random(abs(hash(ch)) % 9999 + 31 * k)
        rows_data.append((ch, "query_hand", normalize(render(ch, FP["hand"], rr.randint(76, 96),
                            rot=rr.uniform(-6, 6), jx=rr.randint(-4, 4), jy=rr.randint(-4, 4)))))
    bh = normalize(render(ch, FP["hand"], 92))
    bh2 = normalize(render(ch, FP["hei"], 92))
    if bh is not None:
        for k in range(2):
            rows_data.append((ch, "query_degr", degrade(bh, seed=abs(hash(ch)) % 9999 + k)))
            if bh2 is not None:
                rows_data.append((ch, "query_hei_degr", degrade(bh2, seed=abs(hash(ch)) % 9999 + 77 + k)))
    if len(kept) >= N_CLASS:
        break
rows_data = [r for r in rows_data if r[2] is not None]
chars = kept[:N_CLASS]
CH = [r[0] for r in rows_data]; ROLE = [r[1] for r in rows_data]; ARR = [r[2] for r in rows_data]
print(f"  类数 {len(chars)}，图像 {len(ARR)} 张", flush=True)

ext_specs = [("本方案(嵌入512)", OursFeat, None),
             ("像素32×32", PixelFeat, None),
             ("DINOv2-small", TimmFeat, "vit_small_patch14_dinov2.lvd142m"),
             ("DINOv2-base", TimmFeat, "vit_base_patch14_dinov2.lvd142m"),
             ]

feats = {}
for name, cls, mid in ext_specs:
    try:
        print(f"▸ {name} ...", flush=True)
        ext = cls(mid, name) if mid else cls()
        feats[name] = ext(ARR)
        print("  ok", flush=True)
    except Exception as e:
        print("  skip:", str(e)[:140], flush=True)

CONDS = {
    "C1 跨字体 印刷→楷体": (["lib_hei", "lib_song"], ["query_kai"]),
    "C2 零样本 印刷→行楷": (["lib_hei", "lib_song"], ["query_hand"]),
    "C3 1-shot 印刷+行楷→行楷": (["lib_hei", "lib_song", "lib_hand"], ["query_hand"]),
    "C4 同风格退化 黑体→黑体+三叠加": (["lib_hei", "lib_song"], ["query_hei_degr"]),
    "C5 跨风格+退化 印刷→行楷+三叠加": (["lib_hei", "lib_song"], ["query_degr"]),
}


def evaluate(cond, subset, method, use_grid=False, scale=1.0):
    lib_r, q_r = CONDS[cond]
    il = [i for i, (c, r) in enumerate(zip(CH, ROLE)) if r in lib_r and c in subset]
    iq = [i for i, (c, r) in enumerate(zip(CH, ROLE)) if r in q_r and c in subset]
    V, G = feats[method]
    s = (V[iq] @ V[il].T) * scale
    if use_grid and G is not None:
        s = s + 0.25 * (G[iq] @ G[il].T)
    names = sorted(subset, key=lambda c: c)
    pos = {c: j for j, c in enumerate(names)}
    cls_s = torch.full((s.shape[0], len(names)), -1e9)
    idx = torch.tensor([pos[c] for c in [CH[i] for i in il]])
    cls_s.scatter_reduce_(1, idx.unsqueeze(0).expand(s.shape[0], -1), s, reduce="amax")
    k = min(5, len(names))
    top = cls_s.topk(k, dim=1).indices.tolist()
    tq = [CH[i] for i in iq]
    t1 = t5 = mrr = 0.0
    for row, c in zip(top, tq):
        preds = [names[j] for j in row]
        if preds[0] == c:
            t1 += 1; t5 += 1; mrr += 1.0
        elif c in preds:
            t5 += 1; mrr += 1.0 / (preds.index(c) + 1)
    n = len(tq)
    return t1 / n * 100, t5 / n * 100, mrr / n, n


print("\n" + "=" * 82)
print(f"主表：{len(chars)} 类 · 零训练 · 余弦最近邻 · 同字多模板取最大")
print("=" * 82)
head = f"{'方法':24}" + "".join(f"{c.split()[0] + ' T1':>9}" for c in CONDS) + f"{'C3 T5':>9}{'C3 MRR':>9}"
print(head)
res = {}
for m in feats:
    line = f"{m:24}"
    for c in CONDS:
        t1, t5, mrr, n = evaluate(c, set(chars), m)
        res.setdefault(c, {})[m] = (t1, t5, mrr)
        line += f"{t1:9.1f}"
    line += f"{res['C3 1-shot 印刷+行楷→行楷'][m][1]:9.1f}{res['C3 1-shot 印刷+行楷→行楷'][m][2]:9.2f}"
    print(line)
if "本方案(嵌入512)" in feats:
    line = f"{'本方案(嵌入+网格)':24}"
    for c in CONDS:
        t1, t5, mrr, _ = evaluate(c, set(chars), "本方案(嵌入512)", use_grid=True)
        res.setdefault(c, {})["本方案(嵌入+网格)"] = (t1, t5, mrr)
        line += f"{t1:9.1f}"
    line += f"{res['C3 1-shot 印刷+行楷→行楷']['本方案(嵌入+网格)'][1]:9.1f}{res['C3 1-shot 印刷+行楷→行楷']['本方案(嵌入+网格)'][2]:9.2f}"
    print(line)

print("\n" + "=" * 82)
print("尺度曲线（C2 零样本跨风格，5 次随机类抽样均值）")
print("=" * 82)
print(f"{'方法':24}" + "".join(f"{'n=' + str(k):>10}" for k in (40, 200, 1500)))
curve = {}
for k in (40, 200, 1500):
    vals = {m: [] for m in feats}
    for _ in range(10 if k < 1500 else 1):
        sub = set(random.sample(chars, k))
        for m in feats:
            vals[m].append(evaluate("C2 零样本 印刷→行楷", sub, m)[0])
    curve[k] = {m: float(np.mean(v)) for m, v in vals.items()}
for m in feats:
    print(f"{m:24}" + "".join(f"{curve[k][m]:10.1f}" for k in (40, 200, 1500)))

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_baselines.json")
json.dump({"n_class": len(chars), "n_img": len(ARR),
           "main": {c: {m: list(v) for m, v in d.items()} for c, d in res.items()},
           "curve_C2": curve}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n▸ 已存", out)