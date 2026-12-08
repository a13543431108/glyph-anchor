"""严格档退化主表（一版到位）
- 渲染 360 px，退化在 360 上做，几何量按"笔画半径的百分比"校准（不是二值腐蚀掉半边笔画）
- 框用干净图的检测框，退化后不再重新裁框、不再修图
- 5 档：干净 / 轻 / 中 / 重 / 重+20px低清；3 种查询：黑体(同风格)、楷体、行楷
- 5 个方法：本方案(嵌入+网格=0.8/0.2)、本方案(仅嵌入)、像素32、DINOv2-s、DINOv2-b
- 编码全部在 GPU 上做缩放，基线特征 float16 缓存
"""
import os, sys, json, time
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import cv2

REPO = r"C:\Users\AAAA\Desktop\python已完成\新建文件夹 (2)\_hw\_publish\glyph-anchor"
sys.path.insert(0, REPO)
from train import GenerativeRetrievalOCR, get_chars

DEV = "cuda" if torch.cuda.is_available() else "cpu"
HALF = DEV == "cuda"
FP = {"hei": "C:/Windows/Fonts/simhei.ttf", "song": "C:/Windows/Fonts/simsun.ttc",
      "kai": "C:/Windows/Fonts/simkai.ttf", "hand": "C:/Windows/Fonts/STXINGKA.TTF"}
N_CLASS = 1500
R = 360                       # 渲染边长
LV = ["干净", "轻", "中", "重", "重+低清"]
# 三档强度：笔画削去比例 / 裂纹条数 / 裂纹宽度(px@360) / 挖块占墨迹比例 / 噪点密度
SEV = {1: dict(thin=0.06, ncr=2, cw=4, chip=0.05, noise=0.010),
       2: dict(thin=0.18, ncr=3, cw=6, chip=0.15, noise=0.030),
       3: dict(thin=0.35, ncr=5, cw=9, chip=0.30, noise=0.060)}


def render(ch, fp, size=R * 0.36):
    img = Image.new("L", (R, R), 255); d = ImageDraw.Draw(img)
    f = ImageFont.truetype(fp, int(size))
    bb = d.textbbox((0, 0), ch, font=f)
    if bb[2] - bb[0] <= 1 or bb[3] - bb[1] <= 1:
        return None
    d.text((R / 2 - (bb[2] - bb[0]) / 2 - bb[0], R / 2 - (bb[3] - bb[1]) / 2 - bb[1]), ch, font=f, fill=0)
    return np.array(img)


def box_of(white):
    ys, xs = np.nonzero((white < 200).astype(np.uint8))
    if len(ys) == 0:
        return None
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def to_128(white, box, out=128):
    y0, y1, x0, x1 = box
    crop = 255.0 - white[y0:y1, x0:x1].astype(np.float32)
    h, w = crop.shape
    sc = 100.0 / max(h, w)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    crop = np.array(Image.fromarray(crop.astype(np.uint8)).resize((nw, nh), Image.LANCZOS), np.float32) / 255.0
    canvas = np.zeros((out, out), np.float32)
    canvas[(out - nh) // 2:(out - nh) // 2 + nh, (out - nw) // 2:(out - nw) // 2 + nw] = crop
    return canvas


def damage(img, box, lvl, seed=0):
    """在 360 图上、框内施加损坏；返回 0-255 图。lvl=0 原样。"""
    if lvl == 0:
        return img
    s = dict(SEV[3] if lvl == 4 else SEV[lvl])
    rng = np.random.RandomState(seed)
    y0, y1, x0, x1 = box
    ink = ((img < 128).astype(np.uint8))[y0:y1, x0:x1]
    h, w = ink.shape
    # 1) 笔画变细：按笔画半径比例削（距离变换，比盲腐蚀温和且可解释）
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    rad = float(np.percentile(dist[dist > 0], 90)) if (dist > 0).sum() else 2.0
    ink = ((dist >= s["thin"] * rad) & (ink > 0)).astype(np.uint8)
    # 2) 裂纹：横/竖白线，宽度随强度
    for _ in range(s["ncr"]):
        if rng.rand() < 0.7:
            y = rng.randint(2, max(3, h - 2)); ink[y:y + s["cw"], :] = 0
        else:
            x = rng.randint(2, max(3, w - 2)); ink[:, x:x + s["cw"]] = 0
    # 3) 挖块：锚点必落在墨迹上，按比例吃掉墨迹面积
    ys, xs = np.nonzero(ink)
    if s["chip"] > 0 and len(ys):
        target = int(len(ys) * s["chip"]); cut = 0
        while cut < target and len(ys):
            i = rng.randint(len(ys)); cy, cx = ys[i], xs[i]
            bh, bw = rng.randint(10, 26), rng.randint(10, 26)
            yy0, xx0 = max(0, cy - bh // 2), max(0, cx - bw // 2)
            ink[yy0:yy0 + bh, xx0:xx0 + bw] = 0
            cut += bh * bw
    # 4) 墨迹缺失（白点）+ 纸纹脏点（黑点），只落在框内
    miss = rng.rand(h, w) < s["noise"]; ink[miss] = 0
    dirt = rng.rand(h, w) < s["noise"] * 0.25
    out = (1 - ink) * 255
    out[dirt] = 0
    full = img.copy(); full[y0:y1, x0:x1] = out.astype(np.uint8)
    return full


def low_res(white, box, px=20, out=128):
    a = to_128(white, box, out)
    a = np.array(Image.fromarray((a * 255).astype(np.uint8)).resize((px, px), Image.BICUBIC)
                 .resize((out, out), Image.BICUBIC), np.float32) / 255.0
    return a


def pick_w():
    for p in (os.path.join(REPO, "model_hw2.pth"),
              r"C:\Users\AAAA\Desktop\python已完成\ocr_最强版\model_hw2.pth"):
        if os.path.exists(p):
            return p
    raise SystemExit("找不到 model_hw2.pth")


def gpu_resize(chunk_u8, size):
    """chunk_u8: (B,128,128) uint8 -> (B,1,size,size) float32 on GPU"""
    x = torch.from_numpy(chunk_u8).to(DEV).float().div_(255.0).unsqueeze(1)
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x


class Ours:
    def __init__(self, name, use_grid):
        self.name = name; self.use_grid = use_grid
        self.m = GenerativeRetrievalOCR().to(DEV).eval()
        self.m.load_state_dict(torch.load(pick_w(), map_location=DEV))
        self._h = {}
        self.m.embedding.register_forward_pre_hook(lambda mod, inp: self._h.__setitem__("g", inp[0]))

    @torch.no_grad()
    def __call__(self, arrs):
        V, G = [], []
        for i in range(0, len(arrs), 256):
            x = torch.from_numpy(arrs[i:i + 256]).to(DEV).float().div_(255.0).unsqueeze(1)
            v, _ = self.m(x)
            V.append(v.float().cpu())
            if self.use_grid:
                G.append(F.normalize(self._h["g"].float(), dim=1).cpu())
        return F.normalize(torch.cat(V), 1), (torch.cat(G) if G else None)


class Timm:
    def __init__(self, mid, name):
        import timm
        self.name = name
        self.m = timm.create_model(mid, pretrained=True, num_classes=0).to(DEV).eval()
        if HALF:
            self.m = self.m.half()
        cfg = timm.data.resolve_data_config({}, model=self.m)
        self.mean = torch.tensor(cfg["mean"], device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"], device=DEV).view(1, 3, 1, 1)
        if HALF:
            self.mean = self.mean.half(); self.std = self.std.half()
        self.size = cfg["input_size"][-1]

    @torch.no_grad()
    def __call__(self, arrs):
        outs = []
        for i in range(0, len(arrs), 192):
            x = gpu_resize(arrs[i:i + 192], self.size).repeat(1, 3, 1, 1)
            if HALF:
                x = x.half()
            f = self.m((x - self.mean) / self.std)
            f = f[0] if isinstance(f, (tuple, list)) else f
            outs.append(F.normalize(f.float().cpu(), 1))
        return torch.cat(outs), None


class Pixel:
    name = "像素32×32"

    @torch.no_grad()
    def __call__(self, arrs):
        vs = []
        for i in range(0, len(arrs), 512):
            x = gpu_resize(arrs[i:i + 512], 32)
            vs.append(x.flatten(1).cpu())
        return F.normalize(torch.cat(vs).float(), 1), None


t0 = time.time()
print("▸ 生成数据（360 渲染 + 框内退化）...", flush=True)
chars, lib, qs = [], {}, {}
for ch in [c for c in get_chars(N_CLASS + 400) if c.strip()]:
    imgs = {k: render(ch, v) for k, v in FP.items()}
    if any(v is None for v in imgs.values()):
        continue
    boxes = {k: box_of(imgs[k]) for k in imgs}
    if any(b is None for b in boxes.values()):
        continue
    lib.setdefault("lib_hei", []).append(to_128(imgs["hei"], boxes["hei"]))
    lib.setdefault("lib_song", []).append(to_128(imgs["song"], boxes["song"]))
    for style in ("hei", "kai", "hand"):
        for lv in range(5):
            sd = (sum(ord(x) for x in ch) * 131) % 9999 + 29 * lv
            if lv == 4:
                q = low_res(damage(imgs[style], boxes[style], 3, sd), boxes[style])
            else:
                q = to_128(damage(imgs[style], boxes[style], lv, sd), boxes[style])
            qs.setdefault(f"{style}|{LV[lv]}", []).append(q)
    chars.append(ch)
    if len(chars) >= N_CLASS:
        break

AR = {k: (np.stack(v) * 255).astype(np.uint8) for k, v in {**lib, **qs}.items()}
CH = {k: chars[:] for k in AR}
print(f"  类数 {len(chars)}，图 {sum(v.shape[0] for v in AR.values())} 张，用时 {time.time() - t0:.0f}s", flush=True)

methods = [Ours("本方案(嵌入+网格)", True), Ours("本方案(仅嵌入)", False)]
for nm, mid in (("DINOv2-small", "vit_small_patch14_dinov2.lvd142m"),
                ("DINOv2-base", "vit_base_patch14_dinov2.lvd142m")):
    try:
        methods.append(Timm(mid, nm))
    except Exception as e:
        print("  skip", nm, str(e)[:120], flush=True)
methods.append(Pixel())

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".feat_cache")
os.makedirs(CACHE, exist_ok=True)
feats = {}
for m in methods:
    cp = "" if "本方案" in m.name else os.path.join(CACHE, m.name.replace("×", "x") + ".npz")
    if cp and os.path.exists(cp):
        z = np.load(cp)
        feats[m.name] = {k: (torch.from_numpy(z[k + "__v"]),
                            None if z[k + "__g"].size == 0 else torch.from_numpy(z[k + "__g"])) for k in AR}
        print(f"▸ {m.name} 缓存命中", flush=True)
        continue
    t1 = time.time()
    V, S = {}, {}
    for k in AR:
        v, g = m(AR[k]); V[k] = v; S[k] = g
    feats[m.name] = {k: (V[k], S[k]) for k in AR}
    print(f"▸ {m.name} 编码 {time.time() - t1:.0f}s", flush=True)
    if cp:
        np.savez(cp, **{k + "__v": V[k].numpy().astype(np.float16) for k in AR},
                 **{k + "__g": (np.array([], np.float32) if S[k] is None else S[k].numpy().astype(np.float16)) for k in AR})


def evaluate(qkey, mname):
    D = feats[mname]
    qv, qg = D[qkey]
    lv = torch.cat([D["lib_hei"][0], D["lib_song"][0]])
    lc = CH["lib_hei"] + CH["lib_song"]
    s = qv.float() @ lv.float().T
    if qg is not None:
        lg = torch.cat([D["lib_hei"][1], D["lib_song"][1]])
        s = 0.8 * s + 0.2 * (qg.float() @ lg.float().T)
    names = sorted(set(CH[qkey]))
    pos = {c: j for j, c in enumerate(names)}
    cs = torch.full((s.shape[0], len(names)), -1e9)
    cs.scatter_reduce_(1, torch.tensor([pos[c] for c in lc]).unsqueeze(0).expand(s.shape[0], -1), s, reduce="amax")
    top = cs.topk(min(5, len(names)), 1).indices.tolist()
    tq = CH[qkey]
    t1 = sum(names[r[0]] == c for r, c in zip(top, tq)) / len(tq) * 100
    t5 = sum(c in [names[x] for x in r] for r, c in zip(top, tq)) / len(tq) * 100
    return round(t1, 1), round(t5, 1)


print("\n" + "=" * 86)
print(f"严格档（{len(chars)} 类 · 零训练 · 余弦最近邻 · 损坏在原始渲染图上，退化后不再裁框）")
print("=" * 86)
res = {}
for style, sname in (("hei", "黑体查询（同风格，最宽条件）"),
                     ("kai", "楷体查询（印刷内跨字体）"),
                     ("hand", "行楷查询（未见风格）")):
    print(f"\n【{sname}】 Top-1 %")
    print(f"{'方法':22}" + "".join(f"{v:>10}" for v in LV))
    for m in feats:
        line = f"{m:22}"
        for lv in LV:
            t1, t5 = evaluate(f"{style}|{lv}", m)
            res[f"{style}|{lv}|{m}"] = {"top1": t1, "top5": t5}
            line += f"{t1:10.1f}"
        print(line)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_strict.json")
json.dump({"n_class": len(chars), "levels": LV, "severity": SEV, "res": res},
          open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\n▸ 已存 {out}；总用时 {time.time() - t0:.0f}s")