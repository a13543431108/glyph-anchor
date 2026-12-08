"""库侧比特预算实验（GPU）

问的是"压缩即智能"另一面：认识一个字，需要存多少比特？

- 协议与 bench_strict / bench_gzip 完全一致（360 渲染 → 框内退化 → 128 归一化）
- 库：每类 hei + song 两张；查询：hei|干净、kai|干净、hand|干净
- 只量化**库侧嵌入**（查询侧是运行时输入，不计入存储）：
  逐维对称量化，b ∈ {16, 8, 6, 4, 3, 2}，每类字节数 = 512·b/8
- 相似度、编码全部在 RTX 5070 Ti 上算（py -3.12 + torch 2.11 cu128）
输出 scripts/bench_libbits.json
"""
import os, sys, json, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_gzip import FP, LV, render, box_of, to_128, damage, low_res  # 同协议
from train import GenerativeRetrievalOCR, get_chars

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
N_CLASS = int(os.environ.get("LB_N", 1500))
BITS = [16, 8, 6, 4, 3, 2]


def pick_w():
    for p in (os.path.join(REPO, "model_hw2.pth"),
              r"C:\Users\AAAA\Desktop\python已完成\ocr_最强版\model_hw2.pth"):
        if os.path.exists(p):
            return p
    raise SystemExit("找不到 model_hw2.pth")


def quant(v, b):
    """v: (N,D) float32 库嵌入；逐维对称量化后反量化，返回 (dequant, bytes/class)"""
    if b >= 16:
        return v.half().float(), v.shape[1] * 2
    amax = v.abs().amax(0).clamp_min(1e-8)
    qmax = 2 ** (b - 1) - 1
    step = amax / qmax
    q = torch.clamp(torch.round(v / step), -qmax, qmax)
    return q * step, v.shape[1] * b / 8.0


@torch.no_grad()
def encode(model, arrs, bs=192):
    out = []
    for i in range(0, len(arrs), bs):
        x = torch.from_numpy(arrs[i:i + bs]).to(DEV).float().div_(255.0).unsqueeze(1)
        v, _ = model(x)
        out.append(F.normalize(v.float(), dim=1))
    return torch.cat(out)


def topk(qlib, q, truth, names, lib_labels):
    """q: (Nq,D)；qlib: (Ng,D)；truth: Nq 个类名"""
    cs = {}
    # 同类取最大相似度
    sim = q @ qlib.T
    m = torch.full((q.shape[0], len(names)), -1e9, device=sim.device)
    idx = torch.tensor([name2i[c] for c in lib_labels], device=sim.device)
    m.scatter_reduce_(1, idx.unsqueeze(0).expand(q.shape[0], -1), sim, reduce="amax")
    top = m.topk(5, 1).indices.tolist()
    a1 = sum(names[r[0]] == c for r, c in zip(top, truth)) / len(truth) * 100
    a5 = sum(c in [names[x] for x in r] for r, c in zip(top, truth)) / len(truth) * 100
    return round(a1, 1), round(a5, 1)


if __name__ == "__main__":
    print(f"▸ device={torch.cuda.get_device_name(0)}  torch={torch.__version__}", flush=True)
    t0 = time.time()
    chars, lib, qs = [], {"hei": [], "song": []}, {}
    for ch in [c for c in get_chars(N_CLASS + 400) if c.strip()]:
        imgs = {k: render(ch, v) for k, v in FP.items()}
        if any(v is None for v in imgs.values()):
            continue
        boxes = {k: box_of(imgs[k]) for k in imgs}
        if any(b is None for b in boxes.values()):
            continue
        for st in ("hei", "song"):
            lib[st].append(to_128(imgs[st], boxes[st]))
        for qst in ("hei", "kai", "hand"):
            qs.setdefault(f"{qst}|干净", []).append(to_128(imgs[qst], boxes[qst]))
        chars.append(ch)
        if len(chars) >= N_CLASS:
            break
    print(f"  类数 {len(chars)}，渲染 {time.time() - t0:.0f}s", flush=True)

    model = GenerativeRetrievalOCR().to(DEV).eval()
    model.load_state_dict(torch.load(pick_w(), map_location=DEV))
    A = {k: (np.stack(v) * 255).astype(np.uint8) for k, v in {**lib, **qs}.items()}
    t1 = time.time()
    V = {k: encode(model, A[k]) for k in A}
    print(f"  GPU 编码 {time.time() - t1:.0f}s", flush=True)

    lib_labels = chars + chars
    name2i = {c: i for i, c in enumerate(chars)}
    names = chars
    lib_v = torch.cat([V["hei"], V["song"]])  # 逐维尺度全库共用
    res = {}
    for b in BITS:
        q, nbytes = quant(lib_v, b)
        for qk in ("hei|干净", "kai|干净", "hand|干净"):
            a1, a5 = topk(q, V[qk], chars[:V[qk].shape[0]], names, lib_labels)
            res[f"{qk}|b{b}"] = {"top1": a1, "top5": a5, "bytes_per_class": round(nbytes, 1)}
            print(f"  {b:2} bit  每类 {nbytes:6.0f} B   {qk:10} Top-1 {a1:5.1f}  Top-5 {a5:5.1f}", flush=True)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_libbits.json")
    json.dump({"n_class": len(chars), "bits": BITS, "dim": int(lib_v.shape[1]), "res": res},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"总用时 {time.time() - t0:.0f}s → {out}")

