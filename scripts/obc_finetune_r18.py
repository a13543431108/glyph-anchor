# -*- coding: utf-8 -*-
"""把骨干换成 ResNet18 重训甲骨字形（同样的评测口径）。
   需要 torchvision；预览权重从头训，不依赖联网下载。"""
import os, sys, glob, random, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torchvision

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); os.chdir(HERE)
import app as A

ROOT = os.environ.get("OBC_ROOT", os.path.join(HERE, "HUST-OBC", "deciphered"))
CACHE = os.environ.get("OBC_CACHE", os.path.join(HERE, "prep_obc.npz"))
OUT = os.environ.get("OUT_MODEL", os.path.join(HERE, "model_obc_r18.pth"))
EPOCHS = int(os.environ.get("EPOCHS", "14"))
BS = int(os.environ.get("BS", "256"))
LR = float(os.environ.get("LR", "3e-4"))
UNSEEN_RATIO = 0.20
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not os.path.exists(CACHE):
    imgs, labs = [], []
    from PIL import Image
    for d in sorted(os.listdir(ROOT)):
        p = os.path.join(ROOT, d)
        if not os.path.isdir(p):
            continue
        fs = sorted(glob.glob(os.path.join(p, "*.png")))
        if len(fs) < 4:
            continue
        for f in fs:
            c = A.photo_char_canvas(255 - np.array(Image.open(f).convert("L"), dtype=np.uint8))
            if c is not None:
                imgs.append(c); labs.append(d)
    np.savez_compressed(CACHE, X=np.stack(imgs).astype(np.uint8), labels=np.array(labs),
                        paths=np.array([""] * len(labs)))

d = np.load(CACHE, allow_pickle=True)
X, LAB = d["X"], d["labels"]
classes = sorted(set(LAB.tolist()))
random.seed(0); perm = classes[:]; random.shuffle(perm)
UNSEEN = set(perm[:int(len(classes) * UNSEEN_RATIO)])
SEEN = set(perm[int(len(classes) * UNSEEN_RATIO):])
idx_of = {c: np.where(LAB == c)[0] for c in classes}
for c in classes:
    if len(idx_of[c]) > 1:
        idx_of[c] = idx_of[c][:-1]
train_c = [c for c in classes if c in SEEN]
cmap = {c: i for i, c in enumerate(train_c)}
Xall = torch.from_numpy(X).to(torch.uint8)


class Net(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        m = torchvision.models.resnet18(weights=None)
        self.back = nn.Sequential(*list(m.children())[:-1])
        self.emb = nn.Linear(512, 512)
        self.head = nn.Parameter(torch.randn(n_cls, 512, device=dev) * 0.01)
    def forward(self, x):
        return F.normalize(self.emb(self.back(x.repeat(1, 3, 1, 1)).flatten(1)), p=2, dim=1)


net = Net(len(train_c)).to(dev)


def augment(x, gen):
    B = x.shape[0]
    ang = (torch.rand(B, generator=gen, device=dev) * 2 - 1) * 18
    sc = 0.78 + torch.rand(B, generator=gen, device=dev) * 0.45
    tx = (torch.rand(B, generator=gen, device=dev) * 2 - 1) * 0.09
    ty = (torch.rand(B, generator=gen, device=dev) * 2 - 1) * 0.09
    cos, sin = torch.cos(ang * np.pi / 180), torch.sin(ang * np.pi / 180)
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0] = cos / sc; th[:, 0, 1] = -sin / sc; th[:, 0, 2] = tx
    th[:, 1, 0] = sin / sc; th[:, 1, 1] = cos / sc; th[:, 1, 2] = ty
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False),
                      padding_mode="zeros", align_corners=False)
    r = torch.rand(B, generator=gen, device=dev).view(B, 1, 1, 1)
    x = torch.where(r < 0.25, F.max_pool2d(x, 3, 1, 1), x)
    x = torch.where((r >= 0.25) & (r < 0.5), -F.max_pool2d(-x, 3, 1, 1), x)
    for i in range(B):
        if random.random() < 0.4:
            h = x.shape[2]; w = int(random.uniform(0.08, 0.25) * h); s = random.randint(0, 3)
            if s == 0:   x[i, :, :w, :] = 0
            elif s == 1: x[i, :, h - w:, :] = 0
            elif s == 2: x[i, :, :, :w] = 0
            else:        x[i, :, :, h - w:] = 0
    return (x + torch.randn_like(x) * 0.04).clamp(0, 1)


def arcface(v, w, label, s=32.0, m=0.30):
    cos = (v.float() @ F.normalize(w.float(), p=2, dim=1).T).float()
    idx = torch.arange(v.size(0), device=v.device)
    ct = cos[idx, label].clamp(-1 + 1e-6, 1 - 1e-6)
    cos = cos.clone(); cos[idx, label] = torch.cos(torch.acos(ct) + m)
    return F.cross_entropy(s * cos, label), (cos.argmax(1) == label).float().mean()


opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
steps = max(1, sum(len(idx_of[c]) for c in train_c) // BS)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * steps, eta_min=LR * 0.03)
scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
gen = torch.Generator(device=dev).manual_seed(7)

for ep in range(EPOCHS):
    net.train(); tot = acc = 0.0
    for st in range(steps):
        pick = random.sample(train_c, min(BS, len(train_c)))
        ids = [int(idx_of[c][torch.randint(0, len(idx_of[c]), (1,))]) for c in pick]
        x = Xall[torch.tensor(ids)].to(dev).float().div(255.0)[:, None]
        y = torch.tensor([cmap[c] for c in pick], device=dev)
        with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
            loss, a = arcface(net(augment(x, gen)), net.head, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tot += loss.item(); acc += float(a)
    print("--- ep%d loss %.3f acc %.1f%% ---" % (ep + 1, tot / steps, acc / steps * 100), flush=True)
    torch.save({"back": net.back.state_dict(), "emb": net.emb.state_dict()}, OUT)


@torch.no_grad()
def embed(ids):
    net.eval(); o = []
    for s in range(0, len(ids), 256):
        o.append(net(Xall[torch.tensor(ids[s:s + 256])].to(dev).float().div(255.0)[:, None]))
    return torch.cat(o)


@torch.no_grad()
def evaluate(tag, cls_list, k):
    lid, llab, qid, qlab = [], [], [], []
    for c in cls_list:
        ids = np.where(LAB == c)[0]
        if len(ids) < k + 1:
            continue
        qid.append(int(ids[-1])); qlab.append(c)
        for a in ids[:k]:
            lid.append(int(a)); llab.append(c)
    lv, qv = embed(lid), embed(qid)
    names = sorted(set(llab)); cm = {c: i for i, c in enumerate(names)}
    ix = torch.tensor([cm[c] for c in llab], device=dev)
    cs = torch.full((qv.shape[0], len(names)), -1e4, device=dev)
    cs.scatter_reduce_(1, ix.expand(qv.shape[0], -1), qv.float() @ lv.float().T, reduce="amax", include_self=True)
    top = torch.sort(cs, dim=1, descending=True).indices[:, :5]
    labs = [[names[j] for j in t.tolist()] for t in top]
    t1 = 100 * np.mean([labs[i][0] == qlab[i] for i in range(len(qlab))])
    t5 = 100 * np.mean([qlab[i] in labs[i] for i in range(len(qlab))])
    print("[%s] k=%d 类 %d  Top-1 %5.1f%%  Top-5 %5.1f%%" % (tag, k, len(qlab), t1, t5), flush=True)


for name, cs in (("未见类", sorted(UNSEEN)), ("已见类", sorted(SEEN)[:600])):
    for k in (1, 3, 5):
        evaluate(name, cs, k)
