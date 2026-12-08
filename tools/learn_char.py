# -*- coding: utf-8 -*-
"""把你的字喂给字库（自训练入口）：每张图一个字符，图名不用管，字符写在参数里。

用法：
    python learn_char.py 大 a.png b.png        # 同一个字的多个样本
    python learn_char.py 端 截图.png --clear   # 先清空这个字的旧样本再写入

样本要求：白底黑字或黑底白字都行，图里只放这一个字（截图里裁一条也行，会自动墨迹裁切）。
写入 personal_templates/<字符>[_n].png，下次启动自动并入字库并重建缓存。
"""
import os, sys
import cv2
import numpy as np

NEW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(NEW)
PDIR = os.path.join(NEW, "personal_templates")
os.makedirs(PDIR, exist_ok=True)

def read_gray(p):
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise SystemExit("读不了这张图：" + p)
    return im

def normalize(im, size=100, pad=128):
    """墨迹裁切 + 最长边缩到 100 + 居中贴到 128×128（和识别时用的口径一致）"""
    coords = cv2.findNonZero((im < 200).astype(np.uint8))
    if coords is None:
        raise SystemExit("图里没有墨迹（全白？）")
    x, y, w, h = cv2.boundingRect(coords)
    crop = (255 - im[y:y+h, x:x+w]).astype(np.float32) / 255.0
    sc = size / max(w, h)
    crop = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    out = np.zeros((pad, pad), np.float32)
    y0, x0 = (pad - crop.shape[0]) // 2, (pad - crop.shape[1]) // 2
    out[y0:y0+crop.shape[0], x0:x0+crop.shape[1]] = crop
    return (255 - out * 255).astype(np.uint8)      # 存成白底黑字

if len(sys.argv) < 3:
    raise SystemExit(__doc__)

char = sys.argv[1]
clear = "--clear" in sys.argv
files = [a for a in sys.argv[2:] if not a.startswith("--")]

if clear:
    for fn in os.listdir(PDIR):
        if fn.split(".")[0].split("_")[0] == char and fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            os.remove(os.path.join(PDIR, fn))
            print("删除旧样本", fn)

base = os.path.join(PDIR, char)
for i, p in enumerate(files):
    im = normalize(read_gray(p))
    if i == 0:
        out = base + ".png"
    else:
        out = "%s_%d.png" % (base, i + 1)
    cv2.imencode(".png", im)[1].tofile(out)
    print("写入", os.path.basename(out))

print("\n完成。下次启动 app 时会自动重建字库（第一次约十几秒）。")
print("想立刻验证：python -c \"import app; print(app.TEMPLATE_CHARS.count('%s'))\"" % char)
