# -*- coding: utf-8 -*-
"""把识别网络导出成 ONNX（fp32）+ 动态量化 INT8，并测体积"""
import os, sys, time
import torch, torch.nn as nn
NEW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, NEW); os.chdir(NEW)
from train import GenerativeRetrievalOCR

class Wrap(nn.Module):
    """只导出识别要用的两路输出：512 维嵌入 + 32768 维网格特征"""
    def __init__(self, m):
        super().__init__()
        self.layer1, self.layer2, self.layer3, self.layer4 = m.layer1, m.layer2, m.layer3, m.layer4
        self.avg, self.maxp, self.emb = m.grid_pool_avg, m.grid_pool_max, m.embedding
        # 128×128 输入 → feat4 为 16×16，AdaptivePool(8) 等价于 2×2 平均/最大池化（ONNX 可直接导出）
        self._avg2, self._max2 = nn.AvgPool2d(2), nn.MaxPool2d(2)

    def forward(self, x):
        f = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        if f.shape[-1] == 16:      # 128 输入固定到 16×16，8×8 就是 2×2 池化，等价且可导出
            avg, mx = self._avg2(f), self._max2(f)
        else:
            avg, mx = self.avg(f), self.maxp(f)
        g = torch.cat([avg, mx], dim=1).reshape(x.size(0), -1)
        return torch.nn.functional.normalize(self.emb(g), p=2, dim=1), g

def build(path):
    m = GenerativeRetrievalOCR()
    sd = torch.load(path, map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith("localization.")}
    m.load_state_dict(sd, strict=True); m.eval()
    return Wrap(m).eval()

for src, dst in (("model_hw2.pth", "model_hw2.onnx"), ("model_tiny.pth", "model_tiny.onnx")):
    if not os.path.exists(src):
        print("跳过（缺权重）:", src); continue
    w = build(src)
    x = torch.randn(1, 1, 128, 128)
    try:
        torch.onnx.export(w, x, dst, input_names=["x"], output_names=["vec", "grid"],
                          opset_version=20, do_constant_folding=True,
                          dynamic_axes={"x": {0: "b"}, "vec": {0: "b"}, "grid": {0: "b"}})
        print("%s -> %s  %.1f MB" % (src, dst, os.path.getsize(dst) / 1e6))
    except Exception as e:
        print("导出失败", src, type(e).__name__, str(e)[:300])
