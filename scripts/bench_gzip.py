"""压缩基线：gzip-NCD（"压缩即智能"的可操作版本之一）

同协议复刻 bench_strict.py 的数据生成（360 渲染 → 框内退化 → 128 归一化），
不训练任何模型，只用 zlib 压缩长度做最近邻：

    NCD(x, y) = ( C(xy) - min(C(x), C(y)) ) / max(C(x), C(y))

- 二值化后按位打包（128×128 → 2048 B），压缩等级 6
- 模板库与严格档一致：每类 hei / song 两张；类分数 = 该类下模板的最小 NCD
- 15 个条件：hei / kai / hand × 干净/轻/中/重/重+低清
输出 scripts/bench_gzip.json
"""
import os, sys, json, time, zlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from multiprocessing import Pool

FP = {"hei": "C:/Windows/Fonts/simhei.ttf", "song": "C:/Windows/Fonts/simsun.ttc",
      "kai": "C:/Windows/Fonts/simkai.ttf", "hand": "C:/Windows/Fonts/STXINGKA.TTF"}
N_CLASS = int(os.environ.get("GZ_N", 1500))
R = 360
LV = ["干净", "轻", "中", "重", "重+低清"]
SEV = {1: dict(thin=0.06, ncr=2, cw=4, chip=0.05, noise=0.010),
       2: dict(thin=0.18, ncr=3, cw=6, chip=0.15, noise=0.030),
       3: dict(thin=0.35, ncr=5, cw=9, chip=0.30, noise=0.060)}
LEVEL = 6

# ---- 与 bench_strict.py 逐行同协议的渲染/裁框/归一化/退化 ----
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
    if lvl == 0:
        return img
    s = dict(SEV[3] if lvl == 4 else SEV[lvl])
    rng = np.random.RandomState(seed)
    y0, y1, x0, x1 = box
    ink = ((img < 128).astype(np.uint8))[y0:y1, x0:x1]
    h, w = ink.shape
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    rad = float(np.percentile(dist[dist > 0], 90)) if (dist > 0).sum() else 2.0
    ink = ((dist >= s["thin"] * rad) & (ink > 0)).astype(np.uint8)
    for _ in range(s["ncr"]):
        if rng.rand() < 0.7:
            y = rng.randint(2, max(3, h - 2)); ink[y:y + s["cw"], :] = 0
        else:
            x = rng.randint(2, max(3, w - 2)); ink[:, x:x + s["cw"]] = 0
    ys, xs = np.nonzero(ink)
    if s["chip"] > 0 and len(ys):
        target = int(len(ys) * s["chip"]); cut = 0
        while cut < target and len(ys):
            i = rng.randint(len(ys)); cy, cx = ys[i], xs[i]
            bh, bw = rng.randint(10, 26), rng.randint(10, 26)
            yy0, xx0 = max(0, cy - bh // 2), max(0, cx - bw // 2)
            ink[yy0:yy0 + bh, xx0:xx0 + bw] = 0
            cut += bh * bw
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


# ---- 压缩侧 ----
def pack(a):
    """0-1 浮点（墨迹为 1）→ 打包位图字节；直接 zlib 压缩长度即为描述长度。"""
    return np.packbits((a > 0.5).reshape(-1)).tobytes()


def cz(b):
    return len(zlib.compress(b, LEVEL))


def cz_dict(y, d):
    """以 d 作预设字典压缩 y：即条件描述长度 C(y|d)。"""
    co = zlib.compressobj(LEVEL, zlib.DEFLATED, 15, 8, 0, d)
    return len(co.compress(y)) + len(co.flush())


_G = None
_GC = None
_GL = None


def _init(gbytes, glabs):
    global _G, _GC, _GL
    _G, _GC, _GL = gbytes, [cz(b) for b in gbytes], glabs


def _row(args):
    i, qb = args
    qc = cz(qb)
    ncd, gain = [], []
    for j, gb in enumerate(_G):
        # ① 经典 NCD（Jiang et al. 的 gzip-kNN 形式）
        cxy = cz(qb + gb)
        m = _GC[j] if _GC[j] > qc else qc
        ncd.append((cxy - m) / m)
        # ② 条件描述长度：库项 gb 当字典，能把 qb 压到多小
        cq_g = cz_dict(qb, gb)
        gain.append(1.0 - cq_g / qc)
    return i, ncd, gain


def ranking(qbytes, gbytes, glabs, pool):
    """返回每张查询的 Top-5 类名（先按 ②压缩增益，再按 ①NCD）"""
    out_ncd, out_gain = [], []
    for i, ncd, gain in pool.imap(_row, [(i, b) for i, b in enumerate(qbytes)], chunksize=4):
        for metric, arr, out in (("ncd", ncd, out_ncd), ("gain", gain, out_gain)):
            d = np.array(arr, np.float32)
            cs = {}
            for j, c in enumerate(glabs):
                v = d[j]
                if c not in cs or (v < cs[c] if metric == "ncd" else v > cs[c]):
                    cs[c] = v
            order = sorted(cs, key=lambda c: cs[c])[:5] if metric == "ncd" else sorted(cs, key=lambda c: -cs[c])[:5]
            out.append(order)
    return out_ncd, out_gain


if __name__ == "__main__":
    t0 = time.time()
    print("▸ 渲染同协议数据...", flush=True)
    chars, lib, qs = [], {"lib_hei": [], "lib_song": []}, {}
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from train import get_chars
    for ch in [c for c in get_chars(N_CLASS + 400) if c.strip()]:
        imgs = {k: render(ch, v) for k, v in FP.items()}
        if any(v is None for v in imgs.values()):
            continue
        boxes = {k: box_of(imgs[k]) for k in imgs}
        if any(b is None for b in boxes.values()):
            continue
        lib["lib_hei"].append(pack(to_128(imgs["hei"], boxes["hei"])))
        lib["lib_song"].append(pack(to_128(imgs["song"], boxes["song"])))
        for style in ("hei", "kai", "hand"):
            for lv in range(5):
                sd = (sum(ord(x) for x in ch) * 131) % 9999 + 29 * lv
                if lv == 4:
                    q = low_res(damage(imgs[style], boxes[style], 3, sd), boxes[style])
                else:
                    q = to_128(damage(imgs[style], boxes[style], lv, sd), boxes[style])
                qs.setdefault(f"{style}|{LV[lv]}", []).append(pack(q))
        chars.append(ch)
        if len(chars) >= N_CLASS:
            break
    gbytes = lib["lib_hei"] + lib["lib_song"]
    glabs = chars + chars
    print(f"  类数 {len(chars)}，库 {len(gbytes)} 张，查询 {sum(len(v) for v in qs.values())} 张，{time.time() - t0:.0f}s", flush=True)

    res = {}
    with Pool(8, initializer=_init, initargs=(gbytes, glabs)) as pool:
        for style, sname in (("hei", "黑体查询（同风格）"), ("kai", "楷体查询（印刷内跨字体）"), ("hand", "行楷查询（未见风格）")):
            print(f"\n【{sname}】压缩基线 Top-1 / Top-5 %", flush=True)
            for lv in LV:
                t1 = time.time()
                key = f"{style}|{lv}"
                tops_ncd, tops_gain = ranking(qs[key], gbytes, glabs, pool)
                truth = chars[:len(tops_gain)]
                for nm, tops in (("gzip-NCD", tops_ncd), ("gzip-增益", tops_gain)):
                    a1 = sum(t[0] == c for t, c in zip(tops, truth)) / len(truth) * 100
                    a5 = sum(c in t for t, c in zip(tops, truth)) / len(truth) * 100
                    res[f"{style}|{lv}|{nm}"] = {"top1": round(a1, 1), "top5": round(a5, 1)}
                    print(f"  {lv:8} {nm:10} Top-1 {a1:6.1f}  Top-5 {a5:6.1f}", flush=True)
                print(f"  {'':8} 用时 {time.time() - t1:.0f}s", flush=True)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_gzip.json")
    json.dump({"n_class": len(chars), "levels": LV, "res": res}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n总用时 {time.time() - t0:.0f}s → {out}")

