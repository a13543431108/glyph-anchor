# glyph-anchor

**字形检索 OCR：不联网、零样本可用、加一张图就能学会一个新字。**

识别不是分类，是在字形空间里做最近邻检索：每个字压成 512 维嵌入，与字库的 4216 条模板做双通道余弦直查（嵌入 0.8 + 8×8 网格 PCA 0.2）。速度快、分数可解释、可以随时增量。

## 实测（本机，GPU fp16）

| 指标 | 数值 |
|---|---|
| 整行 14 字 / 30 字 | 41.3 ms / 57.7 ms |
| 15px 单字 | 12.7 ms（27 例 93%） |
| 画板单字 | 3~6 ms |
| 手写（书写者无关 Top1） | 78.6% |
| 显存 / 常驻内存 | 0.45 GB / 1.7 GB |
| 未见风格，每字 1 张样本 | 77.5% → **100%**（40 字，行楷） |

最后一行是这套架构的核心：**few-shot 不是微调，是加锚点**。样本直接成为模板，一张即时生效、可精确删除、可解释（能给出"匹配的是你第几张图、余弦 0.94"），不会带来灾难性遗忘。

## 怎么跑

本仓库不含训练权重（成品不随源码分发），两种方式：

1. **用自己的权重**：把 `model_hw2.pth`（常规）与 `model_tiny.pth`（小字，可选）放到仓库根目录，首次启动会建字库缓存（约 12 秒）。
2. **自己训练**：`train.py` 是对比学习训练脚本（需要 HWDB 或字体渲染数据），训练完按上面的文件名放置。

```powershell
python -m venv .venv
.venv\Scripts\pip install torch flask opencv-python pillow numpy
.venv\Scripts\python app.py
```

常用开关：`OCR_DEVICE=cpu`（无显卡）、`OCR_FP16=0`（关半精度）、`OCR_BACKEND=onnx8`（ONNX 量化后端，CPU 约快 1.6×）、`OCR_TINY_MODEL=xxx.pth`（换小字权重）。

## 加字 / 裁剪字库

```powershell
python learn_char.py 龘 样本1.png 样本2.png    # 一张起效，两张是保险
python make_charset.py ui                     # 生成 custom_chars.txt 裁剪字库
```

## 目录

```
app.py           Flask 服务 + 切分 + 双通道打分
train.py         网络定义 + 对比学习训练
export_onnx.py   导出 ONNX + INT8 量化（69.5MB → 18.3MB）
learn_char.py    加字工具（样本写入 personal_templates/）
make_charset.py  字库裁剪工具
docs/            基准原始数据（ours / paddle 的 JSON）与三张实测图
```

## 已知边界

- 字高 <13px：准确率显著下降（10px 约 40%），单字检索架构的物理边界，调参补不回来。
- 复杂版面 / 表格 / 公式 / 整段语言先验：不具备。
- 全角半角同形（`＋` / `+`）：形状不可分，按模板命中率给结果。

## 许可

MIT，见 `LICENSE`。训练权重与个人样本库不在授权范围内。
