from flask import Flask, request, jsonify, send_file
import torch
import torch.nn.functional as F
import cv2
import numpy as np
import base64
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
import os, webbrowser, threading, time, string, traceback, json

from train import GenerativeRetrievalOCR, FONT_PATHS

app = Flask(__name__)
# 后端：torch（GPU/CPU 原生）| onnx（fp32 ONNX）| onnx8（MatMul 量化 INT8，体积 69→19MB 且更快）
BACKEND = os.environ.get("OCR_BACKEND", "torch").lower()
_FORCE_CPU = os.environ.get("OCR_DEVICE", "").lower() == "cpu" or BACKEND.startswith("onnx")
device = torch.device("cuda" if (torch.cuda.is_available() and not _FORCE_CPU) else "cpu")
# 半精度只用在 GPU：CPU 的 fp16 矩阵乘反而慢。OCR_FP16=0 可关。
USE_FP16 = (device.type == "cuda") and os.environ.get("OCR_FP16", "1") != "0"

class OnnxNet:
    """ONNX 后端：接口对齐 torch 模型（返回 512 维嵌入 + 32768 维网格特征）"""
    def __init__(self, pth):
        import onnxruntime as ort
        base = os.path.splitext(os.path.abspath(pth))[0]
        prefs = [base + ".onnx"] if BACKEND == "onnx" else [base + "_int8m.onnx", base + "_int8.onnx", base + ".onnx"]
        path = next((p for p in prefs if os.path.exists(p)), None)
        if path is None:
            raise FileNotFoundError("找不到 ONNX 权重（先跑 export_onnx.py）: " + base)
        so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        print(f"🔧 ONNX 后端：{os.path.basename(path)}")

    def run_np(self, x):
        return self.sess.run(None, {"x": x.astype(np.float32)})

def load_model(path):
    if BACKEND.startswith("onnx"):
        return OnnxNet(path)
    m = GenerativeRetrievalOCR().to(device)
    try:
        sd = torch.load(path, map_location=device)
    except RuntimeError:                     # 权重是在 CUDA 上存的，换到纯 CPU 机器要先落到 cpu
        sd = torch.load(path, map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith("localization.")}  # 旧权重里的 STN 参数已废弃
    m.load_state_dict(sd, strict=True)
    m.eval()
    if USE_FP16:
        m.half()                             # 显存/带宽减半，输出再转回 float32 打分
    return m

# 大字/手写/画板用 HWDB 手写微调权重（书写者无关 Top1 78.6%）
MODEL_PATH = 'model_hw2.pth' if os.path.exists('model_hw2.pth') else 'model.pth'
# 极小字（<26px）单独走小字专用权重，避免小字训练把大字/楷体细笔画压平
# OCR_TINY_MODEL=model_tiny_crisp.pth 可以临时换用实验权重（字库缓存会跟着失效重建）
TINY_MODEL_PATH = (os.environ.get("OCR_TINY_MODEL")
                   or ('model_tiny.pth' if os.path.exists('model_tiny.pth') else None))

# 打分权重：微调后 W 通道成为主力（实测 0.8/0.2 最优）
W_WEIGHT = 0.8
G_WEIGHT = 0.2
TINY_PX = 26          # 字框最长边 ≤ 此值视为"极小字"，切到小字专用权重/字库
ASP_K = 0.25          # 宽高比先验强度（分数量级约 0.1~0.2，够翻掉 l/1 这类同形窄字）
ASP_DEAD = 0.25       # 宽高比差异小于此值不做惩罚（全角/半角同形的情况识别不了，别硬压）
PREUP_MIN = 18        # 整行字高低于此值：先把整张图放大再做切分（切分比识别更怕小）
PREUP_TARGET = 28     # 放大后目标字高（px）

# 1. 加载模型与字库
model = load_model(MODEL_PATH)
print(f"====== 纯净特征直查引擎加载成功！设备: {device} 权重: {MODEL_PATH} ======")

# 标点与符号：GB2312 的符号区(0xA1)不在 176~214 行里，必须单独补
PUNCT_EXTRA = ("（），。、：；！？《》〈〉“”‘’【】〖〗〔〕…—·～％＃＠＆＊＋－＝／＜＞［］｛｝｜"
               + string.punctuation)

def get_all_chars_for_search():
    chars = set()
    for high in range(176, 215):
        for low in range(161, 255):
            try: chars.add(bytes([high, low]).decode('gb2312'))
            except: pass
    for c in string.ascii_letters + string.digits + PUNCT_EXTRA:
        if c.strip(): chars.add(c)
    return sorted(list(chars))

# 非汉字字符额外用"界面常用字体"再渲染一遍：截图里多半是微软雅黑，黑体模板对不上
UI_FONTS = ["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf"]
LATIN_SET = set(string.ascii_letters + string.digits + PUNCT_EXTRA)

SEARCH_CHARS = get_all_chars_for_search()

# ================= 双通道字库：W 嵌入 + 8×8 网格(PCA-512) =================
_HOOK = {}

def _capture_grid(module, inputs):
    _HOOK["grid"] = inputs[0]

def forward_dual(batch, mdl=None):
    """一次前向同时拿到 512 维嵌入 和 32768 维(8×8×256×2)网格特征；统一以 float32 返回"""
    m = mdl or model
    if isinstance(m, OnnxNet):                      # ONNX 后端：走 ORT，回来仍旧是 torch 张量好打分
        v, g = m.run_np(batch.detach().cpu().numpy())
        return torch.from_numpy(v), torch.from_numpy(g)
    _HOOK.clear()
    h = m.embedding.register_forward_pre_hook(_capture_grid)
    try:
        x = batch.to(device)
        if next(m.parameters()).dtype == torch.float16:
            x = x.half()
        with torch.no_grad():
            vec, _ = m(x)
    finally:
        h.remove()
    return vec.float(), _HOOK["grid"].float()

def normalize_glyph(white_uint8):
    """白底黑字 -> 黑底白字、墨迹裁切、最长边=100、居中 128（模板与查询共用同一套）"""
    coords = cv2.findNonZero((white_uint8 < 200).astype(np.uint8))
    if coords is None:
        return np.zeros((128, 128), np.float32)
    x, y, w, h = cv2.boundingRect(coords)
    crop = (255 - white_uint8[y:y+h, x:x+w]).astype(np.float32) / 255.0
    sc = 100.0 / max(w, h)
    crop = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc)),), interpolation=cv2.INTER_AREA)
    out = np.zeros((128, 128), np.float32)
    y0, x0 = (128 - crop.shape[0]) // 2, (128 - crop.shape[1]) // 2
    out[y0:y0+crop.shape[0], x0:x0+crop.shape[1]] = crop
    return out

def render_glyph(char, font):
    img = Image.new('L', (128, 128), color=255)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), char, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if w <= 0 or h <= 0:
        return None
    draw.text(((128 - w) / 2 - bbox[0], (128 - h) / 2 - bbox[1]), char, font=font, fill=0)
    return np.array(img)

CACHE_VERSION = "v4"          # 改字库构成/字体/打分口径就加一，旧缓存自动作废
LIB_HALF = os.environ.get("OCR_LIB_HALF", "1") != "0"   # 字库是否按 fp16 存（省一半磁盘，10px 档可能有极小影响）
CASE_PRIOR = os.environ.get("OCR_CASE_PRIOR", "1") != "0"   # 字母串里的大小写先验
CACHE_DIR = os.path.dirname(os.path.abspath(__file__))

# ===== 字库裁剪：custom_chars.txt 存在时只保留其中列出的字（ASCII/数字/标点始终保留）=====
CHARSET_FILE = os.path.join(CACHE_DIR, "custom_chars.txt")
if os.path.exists(CHARSET_FILE):
    try:
        with open(CHARSET_FILE, encoding="utf-8") as _f:
            keep = {c for c in _f.read() if not c.isspace()}
        keep |= {c for c in string.ascii_letters + string.digits + PUNCT_EXTRA if c.strip()}
        full = len(SEARCH_CHARS)
        SEARCH_CHARS = [c for c in SEARCH_CHARS if c in keep]
        print(f"📚 custom_chars.txt 生效：{full} 字 → {len(SEARCH_CHARS)} 字")
    except Exception as e:
        print("custom_chars.txt 读取失败，用全字库：", e)

def _cache_key(tag, extra="", pdir=None, fonts=True):
    """字库指纹：字集 + 字体文件 + 个人模板 +（可选）权重身份，任一处变了就重建"""
    import hashlib
    h = hashlib.md5()
    h.update(("fonts=%d|" % (1 if fonts else 0)).encode("utf-8"))
    if fonts:
        h.update("|".join(SEARCH_CHARS).encode("utf-8"))
    h.update(("|%s|%s|%s|%s|%s" % (tag, CACHE_VERSION, "h" if LIB_HALF else "f", BACKEND, extra)).encode("utf-8"))
    if fonts:
        for f in (FONT_PATHS[0],) + tuple(UI_FONTS):
            if os.path.exists(f):
                h.update(("|%s:%d" % (os.path.basename(f), os.path.getmtime(f))).encode("utf-8"))
    pdir = pdir or os.path.join(CACHE_DIR, "personal_templates")
    if os.path.isdir(pdir):
        for fn in sorted(os.listdir(pdir)):
            p = os.path.join(pdir, fn)
            h.update(("|%s:%d" % (fn, os.path.getsize(p))).encode("utf-8"))
    return h.hexdigest()[:16]

def _aspect_of(canvas):
    """墨迹宽高比：半角 + 和全角 ＋ 在归一化后都是"方块"外的比例差异，靠它区分"""
    ys, xs = np.nonzero(canvas > 0.02)
    if xs.size == 0:
        return 1.0
    return float((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))

# ===== 模板风格标签（"这个候选是哪种字体/载体命中的"）=====
_FONT_LABELS = {"simhei": "黑体", "simsun": "宋体", "simkai": "楷体", "arial": "Arial",
                "stxingka": "行楷", "simli": "隶书", "stfangso": "舒体",
                "msyh": "雅黑", "msyhbd": "雅黑粗体", "sthupo": "琥珀", "stxinwei": "新魏"}
_LAST_STYLES = []


def _font_label(path):
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    return _FONT_LABELS.get(stem, os.path.splitext(os.path.basename(path))[0])


def build_template_library(mdl=None, tag="", extra_key="", pdir=None, fonts=True):
    global _LAST_STYLES
    cpath = os.path.join(CACHE_DIR, "templates_cache_%s.pt" % (tag or "main"))
    key = _cache_key(tag, extra_key, pdir=pdir, fonts=fonts)
    if os.path.exists(cpath):
        try:
            obj = torch.load(cpath, map_location="cpu", weights_only=False)
            if obj.get("key") == key:
                if obj["W"].shape[0] != obj["PCA"].shape[0]:
                    print("⚠️ 缓存内两条通道行数不一致，删除缓存重建")
                    try:
                        os.remove(cpath)
                    except Exception:
                        pass
                else:
                    print(f"⚡ 字库缓存命中{'[' + tag + ']' if tag else ''}：{tuple(obj['W'].shape)}")
                    # 旧缓存没有 styles 字段：给空串占位，前端自动不显示风格标签
                    _LAST_STYLES = obj.get("styles") or [""] * len(obj["chars"])
                    return (obj["W"].float(), obj["PCA"].float(), obj["basis"].float(),
                            obj["chars"], obj["aspect"])
            print("字库缓存指纹不符（字体/个人模板有更新），重建")
        except Exception:
            print("字库缓存读取失败，重建")

    print(f"正在构建双通道字库 ({len(SEARCH_CHARS) if fonts else 0}字){'[' + tag + ']' if tag else ''}...")
    font = ImageFont.truetype(FONT_PATHS[0], int(128 * 0.7))
    ui_fonts = []
    for p in UI_FONTS:
        if os.path.exists(p):
            ui_fonts.append((p.split("/")[-1], ImageFont.truetype(p, int(128 * 0.7))))
    imgs, chars_list, styles_list = [], [], []
    for char in (SEARCH_CHARS if fonts else []):
        g = render_glyph(char, font)
        if g is None:
            continue
        imgs.append(normalize_glyph(g))
        chars_list.append(char)
        styles_list.append(_font_label(FONT_PATHS[0]))
        # 字母/数字/符号：每个再用界面字体渲染一次（同一字在字库里有多条模板，谁分高算谁）
        if char in LATIN_SET:
            for uname, fi in ui_fonts:
                gj = render_glyph(char, fi)
                if gj is not None:
                    imgs.append(normalize_glyph(gj))
                    chars_list.append(char)
                    styles_list.append(_font_label(uname))

    Ws, Gs = [], []
    for i in range(0, len(imgs), 192):
        t = torch.tensor(np.stack(imgs[i:i+192]))[:, None].to(device)
        v, g = forward_dual(t, mdl)
        Ws.append(v.cpu())
        Gs.append(g.cpu())
    if not Ws:                       # 纯图像字库：先放一个占位，最后会被个人模板替换掉
        W = torch.zeros((0, 512))
        G = torch.zeros((0, 32768))
    else:
        W = torch.cat(Ws)
        G = torch.cat(Gs)
    asps = [_aspect_of(im) for im in imgs]

    # ===== 个人模板 / 图像字库：目录下每张 PNG 以字命名（大.png / 大_1.png / 宿_0550.png …）=====
    pdir = pdir or os.path.join(CACHE_DIR, "personal_templates")
    n_ps = 0
    pch = []
    pst = []
    if os.path.isdir(pdir):
        pf, pch, pst, pim = [], [], [], []
        for fn in sorted(os.listdir(pdir)):
            if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")): continue
            ch = fn.split(".")[0].split("_")[0]
            p = os.path.join(pdir, fn)
            im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
            if im is None: continue
            if im.mean() < 127:      # 黑底白字 -> 转成白底黑字
                im = 255 - im
            pf.append(p); pch.append(ch); pim.append(normalize_glyph(im))
            # 载体标签：甲骨库的图是拓片，其余是人工固化进来的自定义写法
            pst.append("甲骨拓片" if tag == "甲骨" else "自定义")
        if pim:
            pv, pg = [], []
            for i in range(0, len(pim), 192):
                v, g = forward_dual(torch.tensor(np.stack(pim[i:i+192]))[:, None].to(device), mdl)
                pv.append(v.cpu()); pg.append(g.cpu())
            W = torch.cat([W, torch.cat(pv)])
            G = torch.cat([G, torch.cat(pg)])
            asps += [_aspect_of(im) for im in pim]
            n_ps = len(pim)
            print(f"个人模板 {n_ps} 张（{', '.join(pch[:8])}{'…' if len(pch) > 8 else ''}）已并入字库")
    if n_ps:
        chars_list = list(chars_list) + list(pch)
        styles_list = list(styles_list) + list(pst)
    if len(chars_list) == 0:
        print("⚠️ 字库为空：既没有字体模板，也没有图像模板")
        return None

    torch.manual_seed(0)
    _, _, V = torch.pca_lowrank(G.to(device), q=560, niter=3)
    basis = V[:, :512].contiguous()
    Ps = []
    for i in range(0, len(G), 512):
        Ps.append(F.normalize(G[i:i+512].to(device) @ basis, p=2, dim=1).cpu())
    PCA = torch.cat(Ps)

    # 统一按 fp16 精度落地（再转回 float32 使用）：这样"现建"和"读缓存"两条路径的打分逐位一致
    Wn = F.normalize(W, p=2, dim=1)
    if LIB_HALF:
        Wn = Wn.half().float(); PCA = PCA.half().float(); basis = basis.half().float()
    asp_t = torch.tensor(asps, dtype=torch.float32)
    try:
        # 缓存用 fp16 存：161MB -> 约 80MB，读回来再转 float32 参与打分
        store = (lambda t: t.half()) if LIB_HALF else (lambda t: t)
        torch.save({"key": key, "W": store(Wn), "PCA": store(PCA), "basis": store(basis),
                    "chars": chars_list, "aspect": asp_t, "styles": styles_list}, cpath)
        print(f"💾 字库已缓存到 {os.path.basename(cpath)}")
    except Exception as e:
        print("字库缓存写入失败（不影响使用）:", e)

    print(f"双通道就绪{'[' + tag + ']' if tag else ''}：W={tuple(Wn.shape)}  PCA={tuple(PCA.shape)}  基矩阵={basis.numel()*basis.element_size()/1e6:.0f}MB")
    if Wn.shape[0] != PCA.shape[0]:
        print("⚠️ 双通道行数不一致：W=%d PCA=%d（这次重建作废，继续用旧字库）" % (Wn.shape[0], PCA.shape[0]))
        return None
    _LAST_STYLES = list(styles_list)
    return Wn, PCA, basis, chars_list, asp_t

TEMPLATE_VECS, TEMPLATE_PCA, PCA_BASIS, TEMPLATE_CHARS, TEMPLATE_ASPECT = build_template_library(model, tag="主")
TEMPLATE_STYLES = list(_LAST_STYLES)   # 每条模板来自哪个字体/载体，与 TEMPLATE_CHARS 逐条对齐
TEMPLATE_VECS = TEMPLATE_VECS.to(device)
TEMPLATE_PCA = TEMPLATE_PCA.to(device)
PCA_BASIS = PCA_BASIS.to(device)
TEMPLATE_ASPECT = TEMPLATE_ASPECT.to(device)
CHAR_IDX = {}
for _i, _c in enumerate(TEMPLATE_CHARS):
    CHAR_IDX.setdefault(_c, []).append(_i)
UPPER_SET = set(string.ascii_uppercase)
print(f"字库指纹构建完成！（W 通道 + 网格 PCA 通道，打分 {W_WEIGHT}/{G_WEIGHT} 融合）")

# ===== 甲骨字形库：包内自带 oracle_lib/，首次切换时建索引（不是训练）=====
ORACLE_DIR = os.path.join(CACHE_DIR, 'oracle_lib')
_ORACLE = {'ready': False, 'vecs': None, 'pca': None, 'basis': None,
           'chars': None, 'aspect': None}
_ORACLE_LOCK = threading.Lock()


def oracle_available():
    return os.path.isdir(ORACLE_DIR) and any(
        f.lower().endswith(('.png', '.jpg', '.bmp')) for f in os.listdir(ORACLE_DIR))


def ensure_oracle():
    """把 oracle_lib/ 里的甲骨字形建成检索索引（约 1~3 分钟，只做一次）"""
    if _ORACLE['ready']:
        return True
    if not oracle_available():
        return False
    with _ORACLE_LOCK:
        if _ORACLE['ready']:
            return True
        try:
            t0 = time.time()
            print("🦴 首次加载甲骨字形库（只建索引，不训练）…")
            res = build_template_library(model, tag="甲骨", fonts=False, pdir=ORACLE_DIR)
            if res is None:
                return False
            V, P, B, C, As = res
            _ORACLE.update({'ready': True, 'vecs': V.to(device), 'pca': P.to(device),
                            'basis': B.to(device), 'chars': C, 'aspect': As.to(device),
                            'styles': list(_LAST_STYLES)})
            print("✅ 甲骨字形库就绪：%d 条模板，用时 %.1fs" % (len(C), time.time() - t0))
            return True
        except Exception:
            traceback.print_exc()
            return False

def score_templates(vec_w, grid_feat, vecs=None, pca=None, basis=None, asp=None, asp_t=None, k=None):
    """双通道融合分数：0.8*标准化(W余弦) + 0.2*标准化(网格PCA余弦)，每个样本内部标准化
    asp/asp_t 给了就再加一条"墨迹宽高比"先验：半角 + 与全角 ＋ 这类同形异宽的模板才分得开"""
    V = TEMPLATE_VECS if vecs is None else vecs
    Pc = TEMPLATE_PCA if pca is None else pca
    B = PCA_BASIS if basis is None else basis
    cw = vec_w @ V.T
    # 防御：字库重建出错时两条通道行数可能不一致，此时只用嵌入通道，不让整个页面 500
    if cw.shape[1] != Pc.shape[0]:
        zc1 = lambda x: (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-8)
        return zc1(cw)
    cp = F.normalize(grid_feat @ B, p=2, dim=1) @ Pc.T
    zc = lambda x: (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-8)
    s = W_WEIGHT * zc(cw) + G_WEIGHT * zc(cp)
    T = TEMPLATE_ASPECT if asp_t is None else asp_t
    if asp is not None and T is not None:
        ratio = (asp.reshape(-1, 1) / T.reshape(1, -1)).clamp(min=1e-3)
        # 死区 0.25：半角 + 与全角 ＋ 这种"同形"其实切不平，硬压只会把 ；/; 这类压错
        s = s - (ASP_K if k is None else k) * (ratio.log().abs() - ASP_DEAD).clamp(min=0.0, max=1.2)
    return s


def cos_of(vec_w, grid_feat, vecs=None, pca=None, basis=None):
    """真实相似度（0~1），用于界面显示：0.9 以上是可靠命中，0.6 左右基本是硬猜"""
    V = TEMPLATE_VECS if vecs is None else vecs
    Pc = TEMPLATE_PCA if pca is None else pca
    B = PCA_BASIS if basis is None else basis
    cw = vec_w @ V.T
    cp = F.normalize(grid_feat @ B, p=2, dim=1) @ Pc.T
    return W_WEIGHT * cw + G_WEIGHT * cp

# ===== 极小字专用字库：首次遇到小字才加载，不拖慢常规启动 =====
_TINY = {'ready': False, 'model': None, 'vecs': None, 'pca': None, 'basis': None, 'chars': None, 'aspect': None}
_TINY_LOCK = threading.Lock()

# ===== 白盒证据层：每个候选给「校准过的概率 + 图库字形图」 =====
# prob 不是原始余弦，而是把余弦映射成"在这个数据集上答对的频率"（docs/prob_table.json，
# 由 scripts/prob_table.py 在 HUST-OBC 上实测生成）。没有表就退回保守线性近似并自报未校准。
_PROB_TABLE = None
for _p in (os.path.join(CACHE_DIR, "docs", "prob_table.json"), "prob_table.json"):
    if os.path.exists(_p):
        try:
            _PROB_TABLE = json.load(open(_p, encoding="utf-8"))
            print("📊 概率校准表已加载：%s（%d 个分箱）" % (_p, len(_PROB_TABLE["bins"])))
            break
        except Exception as e:
            print("概率表读取失败：", e)
_PROB_X = _PROB_Y = None
if _PROB_TABLE:
    _PROB_X = np.array([(b[0] + b[1]) / 2 for b in _PROB_TABLE["bins"]])
    _PROB_Y = np.array([b[3] / 100.0 for b in _PROB_TABLE["bins"]])

def prob_of(cos):
    """余弦 -> 答对概率（0~1）。表内插值，表外取端点。"""
    if _PROB_X is None:
        return float(max(0.0, min(0.95, (cos - 0.55) / 0.40 * 0.9)))   # 未校准的粗估
    return float(np.interp(cos, _PROB_X, _PROB_Y))

_FEAT_TABLE = None
_FT_MU = _FT_SD = None
try:
    from features import describe as _describe_glyph, KEYS as _FKEYS
    for _p in (os.path.join(CACHE_DIR, "docs", "feature_power.json"), "feature_power.json"):
        if os.path.exists(_p):
            _FEAT_TABLE = json.load(open(_p, encoding="utf-8"))
            _FT_MU = np.array(_FEAT_TABLE["mu"], np.float32)
            _FT_SD = np.array([s if s > 1e-6 else 1.0 for s in _FEAT_TABLE["sd"]], np.float32)
            print("🔍 结构特征表已加载：%s（%d 条）" % (_p, len(_FEAT_TABLE["features"])))
            break
except Exception as _e:
    print("结构特征不可用（不影响识别）：", _e)
    _describe_glyph = None
_FEAT_USE = []
if _FEAT_TABLE:
    # 只用有一点点判别力的特征做佐证，噪声特征不参与
    _FEAT_USE = [i for i, f in enumerate(_FEAT_TABLE["features"]) if f["power"] >= 0.4]

# 结构特征给人看的说法（内部 key -> 大白话），术语留给代码，界面只讲人话
_FEAT_PLAIN = {
    "density": "笔画疏密", "cx": "重心偏左还是偏右", "cy": "重心偏上还是偏下",
    "aspect": "整体宽窄", "fill": "外框占得满不满", "ncomp": "部件是不是分开的",
    "holes": "封闭的圈数", "ends": "笔画末梢有几处", "junc": "笔画交叉几处",
    "q_tl": "左上角的笔画多少", "q_tr": "右上角的笔画多少",
    "q_bl": "左下角的笔画多少", "q_br": "右下角的笔画多少",
    "sym_h": "左右是否对称", "sym_v": "上下是否对称",
    "ent_h": "横向分成几层", "ent_v": "纵向分成几层", "thick": "笔画粗细",
}


def feat_evidence(qimg, cimg, k=6):
    """查询 vs 候选的结构特征逐条对照。
    只回答两件事：哪几处对得上、哪几处对不上。
    不再暴露 power（那是"单条特征单独排序的命中率"，0.x% 的数字对外行等于劝退）。"""
    if _describe_glyph is None or not _FEAT_USE:
        return None, None
    try:
        qd = _describe_glyph(qimg); cd_ = _describe_glyph(cimg)
        zq = (np.array([qd[_FKEYS[i]] for i in _FEAT_USE], np.float32) - _FT_MU[_FEAT_USE]) / _FT_SD[_FEAT_USE]
        zc = (np.array([cd_[_FKEYS[i]] for i in _FEAT_USE], np.float32) - _FT_MU[_FEAT_USE]) / _FT_SD[_FEAT_USE]
        ag = np.exp(-0.5 * (zq - zc) ** 2)
        rows = []
        for j, fi in enumerate(_FEAT_USE):
            ft = _FEAT_TABLE["features"][fi]
            a = int(round(float(ag[j]) * 100))
            rows.append({"zh": ft["zh"],
                         "plain": _FEAT_PLAIN.get(ft["key"], ft["zh"]),
                         "agree": a,
                         "pro": bool(a >= 70)})
        rows.sort(key=lambda r: -r["agree"])   # 先给最像的，人关心的是"哪一处像"
        return rows[:k], int(round(float(ag.mean()) * 100))
    except Exception:
        return None, None

_GLYPH_FONT = None
def glyph_render(ch):
    global _GLYPH_FONT
    if _GLYPH_FONT is None:
        _GLYPH_FONT = ImageFont.truetype(FONT_PATHS[0], int(128 * 0.7))
    return render_glyph(ch, _GLYPH_FONT)

def glyph_png_b64(ch):
    """渲染这个字的「图库那一张图」，直接给专家看结构（白底黑字 PNG）。"""
    try:
        g = glyph_render(ch)
        if g is None:
            return None
        ok, buf = cv2.imencode(".png", g)
        return base64.b64encode(buf.tobytes()).decode() if ok else None
    except Exception:
        return None

# ===== 出处（典藏条目）数据接口 =====
# 这一层只负责"留位置"，不生成内容、不猜页码、不推断卷次。
# 数据方把 provenance.json 放在 app.py 同目录即可，格式：
#     {"日": "《甲骨文编》卷一·〇〇三", "月": "..."}
# 文件不存在 / 字不在表里 -> src 为空串，前端自动不占位。
PROV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'provenance.json')
try:
    with open(PROV_PATH, encoding='utf-8') as _pf:
        _raw = json.load(_pf)
    # 以 _ 开头的键（_说明/_格式提示）是给数据方看的注释，不当字处理
    PROVENANCE = {k: v for k, v in _raw.items() if not str(k).startswith('_')} if isinstance(_raw, dict) else {}
    print(f"📖 出处表已载入：{len(PROVENANCE)} 条")
except FileNotFoundError:
    PROVENANCE = {}
except Exception as _e:
    PROVENANCE = {}
    print("⚠️ provenance.json 读取失败，出处栏留空：", _e)


# 辞例表：与出处表分开。出处=这个字形著录在哪本书哪一页；辞例=它在卜辞里的原文。
# 两者都由外部数据方提供，本层只读、只渲染、不生成。
CONTEXT = {}
try:
    _ctx_path = os.path.join(CACHE_DIR, "context.json")
    if os.path.exists(_ctx_path):
        import json as _json2
        with open(_ctx_path, encoding="utf-8") as _f2:
            _raw2 = _json2.load(_f2)
        CONTEXT = {k: v for k, v in _raw2.items() if not str(k).startswith('_')} if isinstance(_raw2, dict) else {}
        print(f"📜 辞例表已载入：{len(CONTEXT)} 条")
except Exception as _e2:
    CONTEXT = {}
    print("⚠️ context.json 读取失败，辞例栏留空：", _e2)


def topk_by_char(s, cs, C, styles=None, k=5):
    """按「字」归并取最高分：同一字在库里有多个风格模板时，只占一个候选位。
    之前直接对模板 topk，会出现「稼 88% / 稼 39.5%」这种同一字占两个坑的情况。
    返回 (indices, metas)：indices 是每字最高分那条模板的位置；metas 含
      style    这条命中的是哪种字体/载体（旧库没有该信息时为空串）
      variants 这个字在库里一共有几条模板
      gap      本字最高分 − 下一个字最高分（比绝对分数更干净的"有没有把握"）"""
    sv = s.detach().float().cpu().numpy()
    cvv = cs.detach().float().cpu().numpy()
    best, count = {}, {}
    for idx in range(len(sv)):
        ch = C[idx]
        count[ch] = count.get(ch, 0) + 1
        if ch not in best or sv[idx] > best[ch][0]:
            best[ch] = (float(sv[idx]), idx)
    order = sorted(best.items(), key=lambda kv: -kv[1][0])
    idx_out, metas = [], []
    for rank, (ch, (sc, idx)) in enumerate(order[:k]):
        nxt = order[rank + 1][1][0] if rank + 1 < len(order) else 0.0
        st = styles[idx] if (styles and idx < len(styles)) else ""
        idx_out.append(idx)
        metas.append({"style": st, "variants": count[ch], "gap": round(sc - nxt, 4)})
    return idx_out, metas


def _thin(bin_img, max_iter=40):
    """Zhang-Suen 细化：把笔画压成 1 像素宽的骨架。纯 numpy，128×128 约 3.3 ms。"""
    img = bin_img.astype(np.uint8).copy()
    changed, it = True, 0
    while changed and it < max_iter:
        changed, it = False, it + 1
        for step in (0, 1):
            P = np.pad(img, 1)
            p2 = P[:-2, 1:-1]; p3 = P[:-2, 2:]; p4 = P[1:-1, 2:]; p5 = P[2:, 2:]
            p6 = P[2:, 1:-1]; p7 = P[2:, :-2]; p8 = P[1:-1, :-2]; p9 = P[:-2, :-2]
            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            A = sum(((seq[k] == 0) & (seq[k + 1] == 1)).astype(np.uint8) for k in range(8))
            if step == 0:
                cond = ((img == 1) & (B >= 2) & (B <= 6) & (A == 1)
                        & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0))
            else:
                cond = ((img == 1) & (B >= 2) & (B <= 6) & (A == 1)
                        & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0))
            if cond.any():
                img[cond] = 0; changed = True
    return img


def stroke_mix(gray, n=4, stride=2):
    """骨架走向占比：横 / 撇·捺 / 竖 / 捺·撇。返回 (占比列表, 骨架像素数)。

    为什么必须走骨架：笔画边缘的梯度方向是"笔锋朝向"，不是笔画走向。
    实测行楷「三」用梯度算出 59% 横，用骨架是 97% 横（黑体 99%）。
    书法体的起收笔、提按、飞白会把梯度方向整个带偏，只有骨架量的是笔画本身往哪走。
    """
    a = np.asarray(gray, np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    if a.mean() > 0.5:                     # 白底黑字 -> 墨=高
        a = 1.0 - a
    s = _thin((a > 0.35).astype(np.uint8))
    ys, xs = np.nonzero(s)
    total = int(len(ys))
    if total < 10:
        return [0.0] * n, total
    hh, ww = s.shape
    angs = []
    for y, x in zip(ys[::stride], xs[::stride]):
        y0, y1 = max(0, y - 2), min(hh, y + 3)
        x0, x1 = max(0, x - 2), min(ww, x + 3)
        pts = np.argwhere(s[y0:y1, x0:x1] > 0).astype(np.float32)
        if len(pts) < 4:
            continue
        pts -= pts.mean(0)
        w, v = np.linalg.eigh(pts.T @ pts)
        main = v[:, np.argmax(w)]
        angs.append(np.degrees(np.arctan2(-main[0], main[1])) % 180.0)
    if not angs:
        return [0.0] * n, total
    angs = np.array(angs)
    edges = np.linspace(0, 180, n + 1)
    h = np.zeros(n, np.float32)
    for k in range(n):
        if k < n - 1:
            m = (angs >= edges[k]) & (angs < edges[k + 1])
        else:
            m = (angs >= edges[k]) | (angs < edges[0])
        h[k] = m.sum()
    h /= max(h.sum(), 1e-8)
    return [round(float(x), 3) for x in h], total


def _ink_profile(img, n=3):
    """把字形切成 n×n 格，返回每格墨量占比（0~1）。
    只比"这块有多少笔画"，不比逐像素位置——刻度位置差一点不会归零，
    这正好对应专家口中的"这块分量像不像"。"""
    a = np.asarray(img, np.float32)
    if a.max() <= 1.0:
        a = a * 255.0
    if a.mean() > 127:          # 白底黑字 -> 黑底白字（墨=高值）
        a = 255.0 - a
    a = (a > 60).astype(np.float32)
    h, w = a.shape
    ys = np.linspace(0, h, n + 1).astype(int)
    xs = np.linspace(0, w, n + 1).astype(int)
    prof = np.zeros(n * n, np.float32)
    k = 0
    for i in range(n):
        for j in range(n):
            cell = a[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            prof[k] = float(cell.mean()) if cell.size else 0.0
            k += 1
    return prof


def grid_match(qimg, cimg, n=8):
    """查询 vs 候选：逐格墨量对照，默认 8×8——网格与网络的空间粒度对齐
    （128×128 图切 8 格，每格 16 像素，正好是特征图一个单元覆盖的范围）。
    另附 3×3 汇总，供"粗看"用。"""
    pq = _ink_profile(qimg, n); pc = _ink_profile(cimg, n)
    scale = 0.20 if n >= 8 else 0.12      # 格子小，墨量本身波动大，尺度放宽一点
    d = (pq - pc) / scale
    sim = np.exp(-0.5 * d * d)
    cells = []
    for k in range(n * n):
        cells.append({"i": k // n, "j": k % n,
                      "sim": int(round(float(sim[k]) * 100)),
                      "q": round(float(pq[k]), 3),
                      "c": round(float(pc[k]), 3),
                      "blank": bool(pq[k] < 0.03 and pc[k] < 0.03)})
    out = {"n": n, "cells": cells}
    # ---- 汇总：只在"至少一侧有笔画"的格里统计，空白格不算相似 ----
    valid = [k for k in range(n * n) if not (pq[k] < 0.03 and pc[k] < 0.03)]
    if valid:
        def _sm(k):
            i0, j0 = k // n, k % n
            vs = [float(sim[ii * n + jj])
                  for ii in range(max(0, i0 - 1), min(n, i0 + 2))
                  for jj in range(max(0, j0 - 1), min(n, j0 + 2))
                  if not (pq[ii * n + jj] < 0.03 and pc[ii * n + jj] < 0.03)]
            return float(np.mean(vs)) if vs else float(sim[k])
        # 低分片区：把相邻的低分格并起来，比单格坐标更好指认（"右上偏中那一带"）
        simsm = dict((k, _sm(k)) for k in valid)      # 邻域平滑后的分数，用来划片区
        lowmask = set(k for k in valid if simsm[k] < 0.62)
        seen = set(); zones = []
        for k in sorted(lowmask):
            if k in seen:
                continue
            stack = [k]; seen.add(k); comp = []
            while stack:
                q = stack.pop(); comp.append(q)
                qi, qj = q // n, q % n
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ii, jj = qi + di, qj + dj
                    if 0 <= ii < n and 0 <= jj < n:
                        kk = ii * n + jj
                        if kk in lowmask and kk not in seen:
                            seen.add(kk); stack.append(kk)
            if len(comp) >= 2:
                zones.append({"r0": min(c // n for c in comp) + 1, "r1": max(c // n for c in comp) + 1,
                              "c0": min(c % n for c in comp) + 1, "c1": max(c % n for c in comp) + 1,
                              "mean": int(round(float(np.mean([simsm[c] for c in comp])) * 100)),
                              "low": int(round(float(min(sim[c] for c in comp)) * 100)),
                              "size": len(comp)})
        zones.sort(key=lambda z: (z["mean"], -z["size"]))
        worst = sorted(valid, key=_sm)[:5]
        out["stats"] = {
            "valid": len(valid), "total": n * n,
            "mean": int(round(float(np.mean([sim[k] for k in valid])) * 100)),
            "low": int(round(float(min(sim[k] for k in valid)) * 100)),
            "worst": [{"i": k // n, "j": k % n,
                       "sim": int(round(float(sim[k]) * 100)),
                       "sm": int(round(_sm(k) * 100))} for k in worst],
        }
        out["stats"]["zones"] = zones[:3]
    if n > 3:
        out["coarse"] = grid_match(qimg, cimg, n=3)
    return out


def pack_candidates(chars, scores, coss, qimg=None, img_fn=None, metas=None):
    """统一的候选包：char / 余弦 / 校准概率 / 图库图 / 结构特征逐条对照。
    这四样齐了专家才看得懂"凭什么"，也才有资格说这是候选而不是结论。
    img_fn：甲骨模式下用来取"字库里那张甲骨图"，不传则渲染字体字形。"""
    qmix = None
    if qimg is not None:
        try:
            qmix = stroke_mix(qimg)
        except Exception:
            qmix = None
    out = []
    for i, ch in enumerate(chars):
        c = float(coss[i]) if coss is not None else float(scores[i])
        img_arr = None
        if img_fn is not None:
            try:
                img_arr = img_fn(ch)
            except Exception:
                img_arr = None
        g = img_arr if img_arr is not None else glyph_render(ch)
        ev, cons = (None, None)
        if qimg is not None and g is not None:
            # g 是白底黑字，描述子吃的是黑底白字，必须翻一次
            ev, cons = feat_evidence(qimg, (255 - g).astype(np.uint8))
        item = {"char": ch,
                "score": round(c, 3),      # 真实余弦，别再用融合分充数
                "prob": round(prob_of(c) * 100, 1),
                # 出处占位：留给典藏/字典数据方填入（书名·卷·页·条号）。
                # 本层不生成、不推断、不猜页码；空串时前端不占位置。
                "src": str(PROVENANCE.get(ch, "")),
                # 辞例占位：卜辞原文/编号，由辞例库填；本层不生成
                "ctx": str(CONTEXT.get(ch, "")),
                "img": (base64.b64encode(cv2.imencode('.png', g)[1].tobytes()).decode()
                        if img_arr is not None else glyph_png_b64(ch))}
        if ev is not None:
            item["feats"] = ev          # 只给逐条提示，不给合成一致度（实测会误导：龍认成靛也有 91%）
        if qimg is not None and g is not None:
            try:
                item["grid"] = grid_match(qimg, g, n=8)   # 8×8：对齐网络空间粒度，另附 3×3 汇总
            except Exception:
                pass
        if qmix is not None and g is not None:
            try:
                cmix = stroke_mix(g)
                item["mix"] = {"q": qmix[0], "c": cmix[0], "ql": qmix[1], "cl": cmix[1]}
            except Exception:
                pass
        if metas and i < len(metas):
            item.update({k: v for k, v in metas[i].items() if v not in ("", None)})
        out.append(item)
    return out

def ensure_tiny():
    """懒加载小字权重 + 小字字库；失败返回 False（回退主链路）"""
    if _TINY['ready']:
        return True
    if not TINY_MODEL_PATH:
        return False
    with _TINY_LOCK:
        if _TINY['ready']:
            return True
        try:
            t0 = time.time()
            print("🐜 首次遇到极小字，加载小字专用权重与字库…")
            tm = load_model(TINY_MODEL_PATH)
            vecs, pca, basis, chars, asp = build_template_library(
                tm, tag="小字", extra_key="%s:%d" % (os.path.basename(TINY_MODEL_PATH),
                                                    int(os.path.getmtime(TINY_MODEL_PATH))))
            vecs, pca, basis, asp = vecs.to(device), pca.to(device), basis.to(device), asp.to(device)
            _TINY.update({'ready': True, 'model': tm, 'vecs': vecs, 'pca': pca,
                          'basis': basis, 'chars': chars, 'aspect': asp})
            print(f"✅ 小字链路就绪（{time.time()-t0:.1f}s）")
            return True
        except Exception:
            traceback.print_exc()
            return False

def _is_crisp(im):
    """截图/位图字 vs 照片字：前者像素几乎都在两端（黑或白），后者有大量灰度过渡。
    截图字放大时必须用最近邻，插值+模糊会把它抹成灰团，实测 10~15px 掉 10 个点。"""
    if im.size == 0:
        return False
    v = im.ravel()
    hist = np.bincount(v.astype(np.uint8), minlength=256).astype(np.float32)
    extreme = (hist[:26].sum() + hist[230:].sum()) / max(1.0, hist.sum())
    return extreme >= 0.85

def photo_char_canvas(crop_black_bg):
    """真实照片/截图单字 -> 128 画布（黑底白字）
    截图（位图）走最近邻保形，照片走超分+轻模糊；两者都不丢细笔灰度"""
    if crop_black_bg.size == 0:
        return None
    h, w = crop_black_bg.shape[:2]
    im = crop_black_bg
    sigma = 1.0
    # 试过"位图保形放大"（最近邻、不模糊）：10~12px 单点有 +5 个点，但做成规则后与现役互有胜负（噪声级），
    # 且 15px 会掉 15 个点，故默认关闭，留 OCR_CANVAS_NEAREST=1 供以后和"位图模板"一起用
    crisp = os.environ.get("OCR_CANVAS_NEAREST", "0") == "1"
    if max(h, w) <= 26:                                 # 极小字（~15px）
        interp = cv2.INTER_NEAREST if crisp else cv2.INTER_LANCZOS4
        im = cv2.resize(im, None, fx=6, fy=6, interpolation=interp)
        sigma = 0.0 if crisp else 0.3
    elif max(h, w) < 96:                                # 小图先超分，细节才留得住
        im = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST if crisp else cv2.INTER_CUBIC)
        if crisp: sigma = 0.0
    _, b = cv2.threshold(im, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(b)
    if coords is None:
        return None
    x, y, w2, h2 = cv2.boundingRect(coords)
    tight = b[y:y+h2, x:x+w2]
    sc = 100.0 / max(w2, h2)
    nw, nh = max(1, int(w2 * sc)), max(1, int(h2 * sc))
    rz = cv2.resize(tight, (nw, nh),
                    interpolation=cv2.INTER_NEAREST if crisp else cv2.INTER_AREA)
    cv_ = np.zeros((128, 128), np.uint8)
    sx, sy = (128 - nw) // 2, (128 - nh) // 2
    cv_[sy:sy+nh, sx:sx+nw] = rz
    return cv2.GaussianBlur(cv_, (3, 3), sigma) if sigma > 0 else cv_


# ================= 字级切分：连通域按"字尺寸先验"合并 =================
def _seg_components(ink):
    n, lab, st, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 8 or h < 5: continue
        out.append([x, y, w, h, a])
    return out

def _seg_merge(ink, comps, L, max_w=1.35, gap_r=0.22, dy_r=0.35):
    """同一字的多个部件合到一个框里（地=土+也、识=讠+只）。
    合并是否成立由"识别分"决定：把两块合成一个框，如果它的相似度比单独看任何一块还低，
    说明这本来就该是两个字符（全角括号+字母就是这种），不并。"""
    cs = sorted(comps, key=lambda c: c[0])
    n = len(cs)
    if n == 0: return []
    # 一次性把"单块"和"相邻两块"的图都做出来，一次前向拿余弦（比逐对调模型快得多）
    crops, idx = [], []
    for i, c in enumerate(cs):
        crops.append((c[0], c[1], c[2], c[3])); idx.append((i, i))
    for i in range(n - 1):
        a, b = cs[i], cs[i + 1]
        x1 = a[0]; y1 = min(a[1], b[1]); x2 = max(a[0] + a[2], b[0] + b[2]); y2 = max(a[1] + a[3], b[1] + b[3])
        crops.append((x1, y1, x2 - x1, y2 - y1)); idx.append((i, i + 1))
    cans = []
    for (x, y, w, h) in crops:
        c = photo_char_canvas(ink[y:y+h, x:x+w])
        cans.append(c if c is not None else np.zeros((128, 128), np.uint8))
    cosv = []
    for i in range(0, len(cans), 192):
        t = torch.tensor(np.stack(cans[i:i+192]).astype(np.float32) / 255.0)[:, None].to(device)
        qw, qg = forward_dual(t)
        cosv.append(cos_of(qw, qg).max(1).values.cpu().numpy())
    cosv = np.concatenate(cosv)
    sing = cosv[:n]                                   # 单块得分（本图水平基准，字号/字体不同会变）
    thr = max(0.60, float(np.median(sing)) - 0.06)    # 合并后的分至少要和本图单块水平持平
    pair_cos = {}
    for k, (i, j) in enumerate(idx):
        if j > i:
            pair_cos[(i, j)] = cosv[k]
    groups = [[cs[0]]]
    cur_end = 0
    for k in range(1, n):
        c = cs[k]; g = groups[-1]
        gx1 = min(x for x, y, w, h, a in g); gx2 = max(x + w for x, y, w, h, a in g)
        gy1 = min(y for x, y, w, h, a in g); gy2 = max(y + h for x, y, w, h, a in g)
        dx = c[0] - gx2
        dy = max(0, max(gy1, c[1]) - min(gy2, c[1] + c[3]))
        nw = max(gx2, c[0] + c[2]) - gx1
        geo_ok = (dx <= gap_r * L and dy <= dy_r * L and nw <= max_w * L)
        if geo_ok and len(g) == 1:
            # 两块合成一个字的相似度，不能比其中任意一块单独看更低
            # 部件几乎贴着、合起来正好一个字宽 → 基本都是同一字的部首，直接并；
            # 间隙接近字间距时才交给识别分判断（全角括号/字母就在这里被拦下）
            if dx <= 0.05 * L and nw <= 1.05 * L:
                geo_ok = True
            else:
                geo_ok = pair_cos.get((cur_end, k), 1.0) >= thr
        if geo_ok:
            g.append(c)
        else:
            groups.append([c])
        cur_end = k
    return [(min(x for x, y, w, h, a in g), min(y for x, y, w, h, a in g),
             max(x + w for x, y, w, h, a in g) - min(x for x, y, w, h, a in g),
             max(y + h for x, y, w, h, a in g) - min(y for x, y, w, h, a in g)) for g in groups]

def _seg_split_wide(ink, boxes, L):
    """两个粘连字（框宽超过 1.65 倍字高）按墨迹最少的列切开"""
    fin = []
    for (x, y, w, h) in boxes:
        while w > 1.65 * L:
            cols = ink[y:y+h, x:x+w].sum(0).astype(np.float32)
            lo, hi = int(w * 0.45), max(int(w * 0.85), int(w * 0.45) + 1)
            cut = lo + int(np.argmin(cols[lo:hi]))
            if cut <= 2: break
            fin.append((x, y, cut, h)); x += cut; w -= cut
        fin.append((x, y, w, h))
    return fin

def _seg_split_latin(ink, boxes, L):
    """字母/符号串：块内部件多、每个都窄、整块又矮 -> 部件之间必然隔着空白列，
    在这里切开才不会伤字（汉字部件里总有宽部件，不会被误切）"""
    cs = _seg_components(ink)
    out = []
    for (x, y, w, h) in boxes:
        atom = [tuple(c[:4]) for c in cs if c[0] >= x - 1 and c[0] + c[2] <= x + w + 1
                and c[1] >= y - 2 and c[1] + c[3] <= y + h + 2]
        narrow = atom and all(a[2] <= 0.9 * a[3] for a in atom)
        if len(atom) >= 2 and narrow and h <= 0.85 * L:
            # 合并竖排的"点"（i 的点、！？的点和主体）
            merged = []
            for a in sorted(atom, key=lambda c: c[0]):
                if merged:
                    p = merged[-1]
                    ox = min(p[0] + p[2], a[0] + a[2]) - max(p[0], a[0])
                    gy = max(0, max(p[1], a[1]) - min(p[1] + p[3], a[1] + a[3]))
                    if ox > 0 and gy <= 0.30 * min(p[3], a[3]) and min(p[3], a[3]) <= 0.45 * max(p[3], a[3]):
                        merged[-1] = (min(p[0], a[0]), min(p[1], a[1]),
                                      max(p[0] + p[2], a[0] + a[2]) - min(p[0], a[0]),
                                      max(p[1] + p[3], a[1] + a[3]) - min(p[1], a[1]))
                        continue
                merged.append(a)
            out.extend(merged)
        else:
            out.append((x, y, w, h))
    return out

def segment_chars(ink):
    """黑底白字二值图 -> 单字框列表（按行、按列排好）"""
    comps = _seg_components(ink)
    if not comps: return []
    L = float(np.percentile([c[3] for c in comps], 90))     # 字高先验
    L = max(L, 8.0)
    boxes = _seg_split_wide(ink, _seg_merge(ink, comps, L), L)
    boxes = _seg_split_latin(ink, boxes, L)          # 字母/符号串再按空白列细分
    return boxes


# ================= 前端 HTML (保持之前的交互不变) =================
HTML_PAGE = """
<!DOCTYPE html>
<html lang="zh">
<head>
    <meta charset="UTF-8">
    <title>端到端 OCR 识别系统</title>
    <style>
        body { font-family: 'Microsoft YaHei', sans-serif; text-align: center; margin-top: 20px; background-color: #f4f4f9; }
        .container { display: flex; justify-content: center; gap: 30px; align-items: flex-start; }
        .panel { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 8px rgba(0,0,0,0.1); }
        canvas { border: 2px dashed #ccc; border-radius: 8px; cursor: crosshair; background: #000; }
        #paste-area { width: 400px; min-height: 200px; border: 2px dashed #3498db; border-radius: 8px; display: flex; align-items: center; justify-content: center; color: #7f8c8d; background: #eaf2f8; position: relative;}
        #paste-area img { max-width: 100%; max-height: 300px; display: none; border-radius: 8px;}
        #result-container { margin-top: 20px; position: relative; display: inline-block; width: 80%; max-width: 800px;}
        #result-text { width: 100%; min-height: 80px; font-size: 24px; font-weight: bold; color: #2c3e50; padding: 15px; border: 1px solid #ccc; border-radius: 8px; background: #fff; text-align: left; white-space: pre-wrap; line-height: 1.5; box-sizing: border-box; outline: none; resize: vertical;}
        #btn-copy { position: absolute; right: 10px; top: 10px; background: #3498db; color: white; border: none; padding: 5px 15px; border-radius: 5px; cursor: pointer; font-size: 14px; }
        #btn-copy:hover { background: #2980b9; }
        #topk-container { font-size: 16px; color: #34495e; background: #ecf0f1; padding: 15px; border-radius: 8px; display: inline-block; margin-top: 15px; display: none;}
        .topk-btn { display: inline-block; margin: 5px 8px; font-weight: bold; font-size: 20px; padding: 5px 15px; border-radius: 6px; border: 1px solid #bdc3c7; background: #fff; color: #2c3e50; cursor: pointer; transition: all 0.2s; }
        .topk-btn:hover { background: #3498db; color: white; border-color: #3498db; }
        .score { color: #e67e22; font-size: 12px; }
        .glyph { display: block; width: 56px; height: 56px; margin: 0 auto 2px; image-rendering: -webkit-optimize-contrast; }
        .gch { display: block; text-align: center; line-height: 1.1; }
        .topk-btn { text-align: center; vertical-align: top; }
        .topk-btn:hover .score { color: #f1c40f; }
        .buttons { margin-top: 20px; }
        .buttons button { font-size: 18px; padding: 10px 20px; margin: 0 10px; cursor: pointer; border-radius: 5px; border: none; color: white; }
        #btn-clear { background-color: #e74c3c; }
        #btn-recognize { background-color: #3498db; }
        #btn-recognize-paste { background-color: #27ae60; }
        .title { font-size: 20px; font-weight: bold; margin-bottom: 10px; color: #2c3e50; }
        #debug-panel { display: none; margin-top: 20px; }
        #debug-img { max-width: 800px; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.1); }
    </style>
</head>
<body>
    <h2>端到端 OCR 识别 (纯净输出版)</h2>
    <div class="container">
        <div class="panel">
            <div class="title">手写板</div>
            <canvas id="canvas" width="256" height="256"></canvas>
            <div class="buttons">
                <button id="btn-clear">清空</button>
                <button id="btn-recognize">识别画板</button>
            </div>
        </div>
        <div class="panel">
            <div class="title">多字截图粘贴 (Ctrl+V)</div>
            <div id="paste-area">
                <span id="paste-hint">点击这里，粘贴截图</span>
                <img id="pasted-img" src="" alt="截图预览">
            </div>
            <div class="buttons">
                <button id="btn-recognize-paste">识别截图</button>
            </div>
        </div>
    </div>
    <div id="result-container">
        <textarea id="result-text" placeholder="识别结果将在此显示..."></textarea>
        <button id="btn-copy">复制</button>
    </div>
    <div id="topk-container">
        <span style="font-weight: normal; font-size: 14px; color: #7f8c8d;">备选结果 (点击修改):</span><br>
        <div id="topk-list" style="margin-top: 10px;"></div>
    </div>
    <div id="debug-panel" class="panel">
        <div class="title" style="color: #e74c3c;">长截图切分透视眼</div>
        <img id="debug-img" src="">
    </div>
<script>
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');
    let isDrawing = false;
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 10; 
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    canvas.addEventListener('mousedown', (e) => { isDrawing = true; ctx.beginPath(); ctx.moveTo(e.offsetX, e.offsetY); });
    canvas.addEventListener('mousemove', (e) => { if (isDrawing) { ctx.lineTo(e.offsetX, e.offsetY); ctx.stroke(); } });
    canvas.addEventListener('mouseup', () => { isDrawing = false; });
    canvas.addEventListener('mouseleave', () => { isDrawing = false; });
    const pastedImg = document.getElementById('pasted-img');
    const pasteHint = document.getElementById('paste-hint');
    const resultText = document.getElementById('result-text');
    let currentImageBase64 = null;
    document.addEventListener('paste', function(e) {
        let items = e.clipboardData.items;
        for (let i = 0; i < items.length; i++) {
            if (items[i].type.indexOf('image') !== -1) {
                let blob = items[i].getAsFile();
                let reader = new FileReader();
                reader.onload = function(event) {
                    currentImageBase64 = event.target.result;
                    pastedImg.src = currentImageBase64;
                    pastedImg.style.display = 'block';
                    pasteHint.style.display = 'none';
                };
                reader.readAsDataURL(blob);
                break;
            }
        }
    });
    document.getElementById('btn-clear').addEventListener('click', () => {
        ctx.fillStyle = '#000'; ctx.fillRect(0, 0, canvas.width, canvas.height);
        resultText.value = '';
        document.getElementById('debug-panel').style.display = 'none';
        document.getElementById('topk-container').style.display = 'none';
    });
    document.getElementById('btn-copy').addEventListener('click', () => {
        if(!resultText.value) return;
        resultText.select();
        document.execCommand('copy');
        const btn = document.getElementById('btn-copy');
        btn.innerText = '已复制!';
        setTimeout(() => btn.innerText = '复制', 1500);
    });
    async function sendToBackend(dataURL, isCanvas) {
        resultText.value = '识别中...';
        document.getElementById('topk-container').style.display = 'none';
        document.getElementById('debug-panel').style.display = 'none';
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: dataURL, is_canvas: isCanvas })
            });
            const data = await response.json();
            if(data.error) {
                resultText.value = '错误: ' + data.error;
            } else {
                resultText.value = data.text; 
                if(isCanvas && data.topk) {
                    const topkList = document.getElementById('topk-list');
                    topkList.innerHTML = '';
                    data.topk.forEach((item, index) => {
                        const btn = document.createElement('span');
                        btn.className = 'topk-btn';
                        if(index === 0) btn.style.borderColor = '#e67e22';
                        btn.innerHTML = `<img class="glyph" src="data:image/png;base64,${item.img}">`
                                      + `<span class="gch">${item.char}</span>`
                                      + `<span class="score">${item.prob}%</span>`;
                        btn.onclick = () => { resultText.value = item.char; };
                        topkList.appendChild(btn);
                    });
                    document.getElementById('topk-container').style.display = 'inline-block';
                }
                if(data.debug_image_base64) {
                    document.getElementById('debug-img').src = data.debug_image_base64;
                    document.getElementById('debug-panel').style.display = 'inline-block';
                }
            }
        } catch (error) {
            resultText.value = '网络请求失败';
        }
    }
    document.getElementById('btn-recognize').addEventListener('click', () => { sendToBackend(canvas.toDataURL('image/png'), true); });
    document.getElementById('btn-recognize-paste').addEventListener('click', () => { if (!currentImageBase64) { alert('请先粘贴截图'); return; } sendToBackend(currentImageBase64, false); });
</script>
</body>
</html>
"""

@app.route('/')
def index():
    return HTML_PAGE

def predict_canvas(img_np):
    """手写板单字识别：查询归一化与模板完全一致，双通道融合排序"""
    qasp = 1.0
    coords = cv2.findNonZero(img_np)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        qasp = float(w) / max(1, h)
        cropped = img_np[y:y+h, x:x+w]
        scale = 100.0 / max(w, h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        cropped = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
        new_canvas = np.zeros((128, 128), dtype=np.uint8)
        start_x, start_y = (128 - new_w) // 2, (128 - new_h) // 2
        new_canvas[start_y:start_y+new_h, start_x:start_x+new_w] = cropped
        img_np = new_canvas
    else:
        img_np = cv2.resize(img_np, (128, 128))

    img_float = img_np.astype(np.float32) / 255.0
    img_tensor = torch.tensor(img_float).unsqueeze(0).unsqueeze(0).to(device)

    vec, grid = forward_dual(img_tensor)
    s = score_templates(vec, grid, asp=torch.tensor([qasp], device=device))[0]
    cs = cos_of(vec, grid)[0]
    tk_i, metas = topk_by_char(s, cs, TEMPLATE_CHARS, styles=TEMPLATE_STYLES, k=5)
    topk_res = pack_candidates([TEMPLATE_CHARS[i] for i in tk_i],
                               [float(s[i]) for i in tk_i],
                               [float(cs[i]) for i in tk_i],
                               qimg=img_np, metas=metas)
    return topk_res[0]["char"], topk_res

def _runs(profile):
    """把一维墨迹投影变成 [(起, 止)] 的连续段"""
    out, start = [], None
    for i, v in enumerate(profile):
        if v > 0 and start is None: start = i
        elif v == 0 and start is not None: out.append((start, i - 1)); start = None
    if start is not None: out.append((start, len(profile) - 1))
    return out


def seg_projection(th):
    """极小字专用切分：行投影分行 -> 列投影切段 -> "字宽≈行高"的格子先验劈开粘连 -> 左右结构补洞。
    极小字里汉字互相搭桥、连通域会粘成一坨，连通域合并那套在这里反而帮倒忙。"""
    comps = _seg_components(th)
    hs = [c[3] for c in comps if c[3] >= 4]
    if not hs:
        return []
    row_prof = (th > 0).sum(1)
    out = []
    for y0, y1 in _runs(row_prof):
        band = th[y0:y1+1]
        if band.shape[0] < 4:
            continue
        Lb = float(y1 - y0 + 1)                  # 行高 ≈ 汉字字宽，当格子先验用
        col = (band > 0).sum(0)
        cells = []
        for a, b in _runs(col):
            w = b - a + 1
            if w < 2:
                continue
            k = max(1, int(round(w / Lb))) if w > 1.15 * Lb else 1
            cuts = [a]
            for j in range(1, k):
                exp = a + j * w / k
                lo, hi = max(a + 1, int(exp - 0.18 * Lb)), min(b, int(exp + 0.18 * Lb))
                cuts.append(int(exp) if hi <= lo else lo + int(np.argmin(col[lo:hi+1])))
            cuts.append(b + 1)
            for j in range(len(cuts) - 1):
                x0, x1 = cuts[j], cuts[j + 1]
                if x1 - x0 < 2:
                    continue
                co = cv2.findNonZero(band[:, x0:x1])
                if co is None:
                    continue
                x, y, w2, h2 = cv2.boundingRect(co)
                if w2 < 2 or h2 < 3:
                    continue
                cells.append((x0 + x, y0 + y, w2, h2))

        out.extend(_seg_merge_cells_scored(th, cells, Lb, y0))
    out.sort(key=lambda b: b[0])
    return out


def _seg_merge_cells_scored(ink, cells, Lb, y_off):
    """左右结构补洞：口+巴=吧、讠+人=认 —— 几何上像"半个字"，还要识别分同意才拼回去。
    光看几何会把 C+t、r+l 这种字母也粘起来，所以拿"拼起来之后的余弦"和"单独看"比。"""
    if len(cells) < 2:
        return cells
    cand = []
    for i in range(len(cells) - 1):
        p, c = cells[i], cells[i + 1]
        gap = c[0] - (p[0] + p[2])
        tot = c[0] + c[2] - p[0]
        tall = p[3] >= 0.68 * Lb and c[3] >= 0.68 * Lb
        half = (p[2] < 0.55 * Lb) or (c[2] < 0.55 * Lb)
        if tall and half and gap <= 0.35 * Lb and 0.55 * Lb <= tot <= 1.18 * Lb:
            cand.append(i)
    if not cand:
        return cells

    def mbox(a, b):
        return (a[0], min(a[1], b[1]), b[0] + b[2] - a[0],
                max(a[1] + a[3], b[1] + b[3]) - min(a[1], b[1]))

    imgs, slot = [], []
    for i in cand:
        for tag, b in (("m", mbox(cells[i], cells[i + 1])), ("p", cells[i]), ("c", cells[i + 1])):
            cv_ = photo_char_canvas(ink[b[1]:b[1] + b[3], b[0]:b[0] + b[2]])
            imgs.append(cv_ if cv_ is not None else np.zeros((128, 128), np.uint8))
            slot.append((i, tag))
    t = torch.tensor(np.stack(imgs).astype(np.float32) / 255.0)[:, None].to(device)
    v, g = forward_dual(t)
    best = cos_of(v, g).max(dim=1).values.cpu().numpy()
    ok_set = {}
    for k_, (i, tag) in enumerate(slot):
        ok_set.setdefault(i, {})[tag] = float(best[k_])
    approved = set()
    for i, d in ok_set.items():
        cm = d.get("m", 0.0)
        child = max(d.get("p", 0.0), d.get("c", 0.0))
        if cm >= 0.86 or cm >= child + 0.06:      # 拼起来明显更像一个字才拼
            approved.add(i)
    out, i = [], 0
    while i < len(cells):
        if i in approved:
            out.append(mbox(cells[i], cells[i + 1])); i += 2
        else:
            out.append(cells[i]); i += 1
    return out


def _latin_runs(boxes, L, gap_r=0.45):
    """标出字母串：连续几个窄框、彼此贴得近、且其中有明显矮框（小写 x-height）
    —— 只用于"大小写纠正"，不改变切分；汉字里的窄字（月/日/川）不会是连续整串。"""
    n = len(boxes)
    flags = [False] * n
    i = 0
    while i < n:
        j = i
        while j < n:
            w, h = boxes[j][2], max(1, boxes[j][3])
            if w >= 0.9 * h:                     # 不是窄框，串到此为止
                break
            if j + 1 < n:
                nb = boxes[j + 1]
                if nb[0] - (boxes[j][0] + w) > gap_r * L:
                    break
            j += 1
        if j - i >= 2:
            hs = [boxes[k][3] for k in range(i, j)]
            if min(hs) <= 0.85 * L:              # 出现矮框 → 基本是小写字母
                for k in range(i, j):
                    flags[k] = True
        i = max(j, i + 1)
    return flags


def _apply_case_prior(fused, indices, idx_list, flags, chars):
    """字母串里除串首之外，大写只在"和小写分得开"时才保留。
    CtrI 这种把 l 认成 I 的，就是大写先验在起作用（Ctrl 只有首字母该大写）。
    只在"前一个框已经判成小写字母"时才纠正，避免把串首的 C、V 也压成小写。"""
    decided = {}
    for k, i in enumerate(idx_list):
        cur = chars[indices[k, 0].item()]
        if cur in UPPER_SET and flags[i] and flags[i - 1]:
            prev_ch = decided.get(i - 1)
            if prev_ch is not None and prev_ch.isascii() and prev_ch.islower():
                low_idx = CHAR_IDX.get(cur.lower())
                if low_idx:
                    best_low = max(low_idx, key=lambda j: float(fused[k, j]))
                    gap = float(fused[k, indices[k, 0]]) - float(fused[k, best_low])
                    if gap <= 0.18:
                        indices[k, 0] = best_low
                        cur = chars[best_low]
        decided[i] = cur


def _estimate_char_h(th_bin):
    """用连通域高度的中位数估一行字的字高（碎点、横线都会被中位数压掉）"""
    cs = _seg_components(th_bin)
    hs = [c[3] for c in cs if c[3] >= 4]
    return float(np.median(hs)) if hs else 0.0


def _pre_upscale(img_np):
    """极小字截图：整张图先放大，切分和识别都按放大后的坐标走"""
    _, th = cv2.threshold(img_np, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h_est = _estimate_char_h(th)
    co = cv2.findNonZero(th)
    if co is not None:
        bw, bh = cv2.boundingRect(co)[2:]
        if max(bw, bh) <= TINY_PX:              # 单字小图：不放大，交给小字权重那条链路更好
            return img_np, 1.0, h_est
    if not h_est or h_est >= PREUP_MIN:
        return img_np, 1.0, h_est
    k = float(np.clip(PREUP_TARGET / h_est, 2.0, 8.0))
    while k > 2.0 and img_np.size * k * k > 40e6:          # 整屏截图放大后别把显存/内存吃满
        k -= 0.5
    interp = cv2.INTER_NEAREST if os.environ.get("OCR_PREUP_INTERP", "").lower() == "nearest" else cv2.INTER_LANCZOS4
    up = cv2.resize(img_np, None, fx=k, fy=k, interpolation=interp)
    print(f"🔍 极小字（字高≈{h_est:.0f}px）整体放大 {k:.1f}× -> {img_np.shape[1]}x{img_np.shape[0]} ⇒ {up.shape[1]}x{up.shape[0]}")
    return up, k, h_est


@app.route('/predict', methods=['POST'])
def predict():
    try:
        req_data = request.json
        img_data = req_data['image'].split(',')[1]
        is_canvas = req_data.get('is_canvas', False)
        
        img = Image.open(BytesIO(base64.b64decode(img_data)))
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            img = img.convert("RGBA")
            _bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(_bg, img)
        img = img.convert('L')
        img_np = np.array(img, dtype=np.uint8)
        
        if is_canvas:
            char, topk_res = predict_canvas(img_np)
            return jsonify({'text': char, 'topk': topk_res, 'debug_image_base64': None})

        # ================= 截图多字模式（同色相同度 + 锋利度重塑） =================
        # 1. 判断极性
        is_white_bg = np.mean(img_np) > 127
        if is_white_bg:
            img_np = 255 - img_np # 强制统一成黑底白字
        img_np, _up_k, _h0 = _pre_upscale(img_np)   # 极小字先整体放大

        # 2. 字级切分：连通域按字高先验合并（地=土+也 不会被拆），过宽再按墨迹谷切开
        _, thresh = cv2.threshold(img_np, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if _up_k > 1.0:
            boxes = seg_projection(thresh)          # 极小字：投影+格子先验，连通域在这会粘成一坨
        else:
            boxes = segment_chars(thresh)
        # 丢掉"碎屑框"（几个像素的小块），免得结尾多出一个 ` 之类的假字
        cs_all = _seg_components(thresh)
        if cs_all:
            L0 = float(np.percentile([c[3] for c in cs_all], 90))
            boxes = [b for b in boxes
                     if (thresh[b[1]:b[1] + b[3], b[0]:b[0] + b[2]] > 0).sum() >= 0.02 * L0 * L0]

        if not boxes:
            return jsonify({'text': '', 'debug_image_base64': None})

        # 单字截图：全图只有一个字框，或墨迹外框近似方形且框数很少 -> 整块当一字
        _c = cv2.findNonZero(thresh)
        if _c is not None:
            bx, by, bw, bh = cv2.boundingRect(_c)
            if len(boxes) == 1 or (bw <= bh * 1.5 and len(boxes) <= 3):
                cv_ = photo_char_canvas(img_np[by:by+bh, bx:bx+bw])
                if cv_ is not None:
                    tiny = max(bw, bh) <= TINY_PX and ensure_tiny()
                    if tiny:
                        mdl, (V, Pc, B, C) = _TINY['model'], (_TINY['vecs'], _TINY['pca'], _TINY['basis'], _TINY['chars'])
                        At = _TINY['aspect']
                    else:
                        mdl, (V, Pc, B, C) = model, (TEMPLATE_VECS, TEMPLATE_PCA, PCA_BASIS, TEMPLATE_CHARS)
                        At = TEMPLATE_ASPECT
                    t = torch.tensor(cv_.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
                    vec, grid = forward_dual(t, mdl)
                    qasp = torch.tensor([float(bw) / max(1, bh)], device=device)
                    s_all = score_templates(vec, grid, V, Pc, B, qasp, At)[0]
                    cs = cos_of(vec, grid, V, Pc, B)[0]
                    _st = None if tiny else TEMPLATE_STYLES
                    tk_i, metas = topk_by_char(s_all, cs, C, styles=_st, k=5)
                    res = pack_candidates([C[i] for i in tk_i],
                                          [float(s_all[i]) for i in tk_i],
                                          [float(cs[i]) for i in tk_i],
                                          qimg=cv_, metas=metas)
                    return jsonify({'text': res[0]["char"], 'topk': res, 'debug_image_base64': None})

        # 分行：以"行首框的纵向中心"为锚，容差按字高而不是按框高（碎小框不会把行切歪）
        boxes.sort(key=lambda b: b[1] + b[3] / 2)
        lines = []
        for box in boxes:
            if lines:
                anchor = lines[-1][0]
                tol = 0.55 * max(anchor[3], box[3], 8)
                if abs((box[1] + box[3] / 2) - (anchor[1] + anchor[3] / 2)) <= tol:
                    lines[-1].append(box); continue
            lines.append([box])

        sorted_boxes = []
        line_breaks = []
        for line in lines:
            line.sort(key=lambda b: b[0])
            sorted_boxes.extend(line)
            line_breaks.append(len(sorted_boxes) - 1)

        batch_tensors = []
        valid_boxes = []
        small_idx = []

        for (x, y, w, h) in sorted_boxes:
            # 从黑底白字图里切
            cropped = img_np[y:y+h, x:x+w]
            if cropped.size == 0: continue

            # 与微调训练同分布：小图超分 + Otsu + 轻模糊
            canvas_blurred = photo_char_canvas(cropped)
            if canvas_blurred is None: continue

            if max(w, h) <= TINY_PX: small_idx.append(len(batch_tensors))   # 极小字走专用链路
            img_float = canvas_blurred.astype(np.float32) / 255.0
            batch_tensors.append(torch.tensor(img_float).unsqueeze(0))
            valid_boxes.append((x, y, w, h))

        debug_img = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        chars_out = [""] * len(batch_tensors)
        cos_out = [0.0] * len(batch_tensors)

        def _run_group(idx_list, tiny):
            if not idx_list:
                return
            if tiny:
                mdl = _TINY['model']
                V, Pc, B, C = _TINY['vecs'], _TINY['pca'], _TINY['basis'], _TINY['chars']
                At = _TINY['aspect']
            else:
                mdl = model
                V, Pc, B, C = TEMPLATE_VECS, TEMPLATE_PCA, PCA_BASIS, TEMPLATE_CHARS
                At = TEMPLATE_ASPECT
            bi = torch.stack([batch_tensors[i] for i in idx_list]).to(device)
            vecs, grids = forward_dual(bi, mdl)
            qasp = torch.tensor([float(valid_boxes[i][2]) / max(1, valid_boxes[i][3]) for i in idx_list],
                                dtype=torch.float32, device=device)
            fused = score_templates(vecs, grids, V, Pc, B, qasp, At)
            _, indices = torch.topk(fused, 1, dim=1)
            if latin_flags is not None and CASE_PRIOR:
                _apply_case_prior(fused, indices, idx_list, latin_flags, C)
            cosv = cos_of(vecs, grids, V, Pc, B).gather(1, indices).squeeze(1)   # 真实余弦（显示用）
            for k, i in enumerate(idx_list):
                chars_out[i] = C[indices[k].item()]
                cos_out[i] = cosv[k].item()

        Lb = float(np.median([b[3] for b in valid_boxes])) if valid_boxes else 20.0
        latin_flags = _latin_runs(valid_boxes, Lb) if valid_boxes else None
        use_tiny = bool(small_idx) and ensure_tiny()
        if use_tiny:
            _run_group(small_idx, True)
            rest = [i for i in range(len(batch_tensors)) if i not in set(small_idx)]
            _run_group(rest, False)
        else:
            _run_group(list(range(len(batch_tensors))), False)

        recognized_text = ""
        for i, ch in enumerate(chars_out):
            x, y, w, h = valid_boxes[i]
            cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 0, 255), 1)
            cv2.putText(debug_img, f"{cos_out[i]*100:.0f}", (x, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1, cv2.LINE_AA)
            recognized_text += ch
            if i in line_breaks: recognized_text += "\n"

        # 逐字证据：每个字带「框 / 真实余弦 / 校准概率」，下游想画什么都能画
        char_detail = [{"char": chars_out[i], "box": [int(v) for v in valid_boxes[i]],
                        "cos": round(float(cos_out[i]), 3),
                        "prob": round(prob_of(float(cos_out[i])) * 100, 1)}
                       for i in range(len(chars_out))]

        _, buffer = cv2.imencode('.png', debug_img)
        debug_base64 = base64.b64encode(buffer).decode('utf-8')

        return jsonify({'text': recognized_text.strip(), 'chars': char_detail,
                        'debug_image_base64': f'data:image/png;base64,{debug_base64}'})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# ===== 工作台：给非技术使用者用的一个页面 + 两个接口 =====
@app.route('/workbench')
def workbench():
    p = os.path.join(CACHE_DIR, 'workbench.html')
    if not os.path.exists(p):
        return "缺少 workbench.html", 404
    return send_file(p, mimetype='text/html')


_LIB_STATE = {"busy": False, "ok": None, "rows": 0, "msg": "", "ts": 0.0}
_LIB_LOCK = threading.Lock()


_ORACLE_STATE = {"busy": False, "ok": None, "rows": 0, "msg": ""}
_ORACLE_FILE_IDX = None


def oracle_img(ch):
    """甲骨模式：取这类字在 oracle_lib 里的一张原图（白底黑字）"""
    global _ORACLE_FILE_IDX
    if _ORACLE_FILE_IDX is None:
        idx = {}
        if os.path.isdir(ORACLE_DIR):
            for fn in sorted(os.listdir(ORACLE_DIR)):
                if fn.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    idx.setdefault(fn.split("_")[0], os.path.join(ORACLE_DIR, fn))
        _ORACLE_FILE_IDX = idx
    p = _ORACLE_FILE_IDX.get(ch)
    if not p:
        return None
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    return im if im.mean() >= 127 else (255 - im)


def _reload_library(kind="font"):
    """模板变了就重建字库，重建期间旧字库继续对外服务。
    重建失败或两条通道行数不一致时，一律不换，保住可用状态。"""
    global TEMPLATE_VECS, TEMPLATE_PCA, PCA_BASIS, TEMPLATE_CHARS, TEMPLATE_ASPECT, CHAR_IDX, TEMPLATE_STYLES
    global _ORACLE_FILE_IDX
    lock = _LIB_LOCK if kind == "font" else _ORACLE_LOCK
    state = _LIB_STATE if kind == "font" else _ORACLE_STATE
    tag = "主" if kind == "font" else "甲骨"
    with lock:
        state.update({"busy": True, "ok": None, "msg": "正在重建字库"})
        try:
            for attempt in (1, 2):
                if kind == "font":
                    res = build_template_library(model, tag=tag)
                else:
                    res = build_template_library(model, tag=tag, fonts=False, pdir=ORACLE_DIR)
                if res is not None:
                    V, P, B, C, As = res
                    if len(C) == V.shape[0] == P.shape[0]:
                        if kind == "font":
                            TEMPLATE_VECS, TEMPLATE_PCA = V.to(device), P.to(device)
                            PCA_BASIS, TEMPLATE_ASPECT = B.to(device), As.to(device)
                            TEMPLATE_CHARS = C
                            TEMPLATE_STYLES = list(_LAST_STYLES)
                            CHAR_IDX = {}
                            for _i, _c in enumerate(C):
                                CHAR_IDX.setdefault(_c, []).append(_i)
                        else:
                            _ORACLE.update({'ready': True, 'vecs': V.to(device), 'pca': P.to(device),
                                            'basis': B.to(device), 'chars': C, 'aspect': As.to(device),
                                            'styles': list(_LAST_STYLES)})
                            _ORACLE_FILE_IDX = None
                        state.update({"busy": False, "ok": True, "rows": len(C),
                                      "msg": "字库已更新（%d 条）" % len(C)})
                        print("♻️ 字库已重建[%s]（%d 条模板）" % (kind, len(C)))
                        return True
                cpath = os.path.join(CACHE_DIR, "templates_cache_%s.pt" % tag)
                try:
                    if os.path.exists(cpath):
                        os.remove(cpath)
                        print("缓存不一致，已删除并重试一次")
                except Exception:
                    pass
            state.update({"busy": False, "ok": False, "msg": "重建失败，仍在使用原字库"})
            return False
        except Exception:
            traceback.print_exc()
            state.update({"busy": False, "ok": False, "msg": "重建失败，仍在使用原字库"})
            return False


@app.route('/api/library', methods=['GET'])
def api_library():
    """工作台轮询：字库是否重建完成、现在有多少条模板"""
    mode = request.args.get("mode", "font")
    st = _LIB_STATE if mode == "font" else _ORACLE_STATE
    if mode == "oracle" and request.args.get("warm") == "1" and not _ORACLE['ready'] and not st["busy"]:
        # 页面刚切到甲骨库：后台开始建索引，前端轮询拿进度
        st.update({"busy": True, "ok": None, "msg": "首次加载甲骨字库，正在建索引（只做一次）"})
        threading.Thread(target=_reload_library, args=("oracle",), daemon=True).start()
    rows = st["rows"]
    if mode == "font":
        rows = rows or (len(TEMPLATE_CHARS) if TEMPLATE_CHARS else 0)
    else:
        rows = rows or (len(_ORACLE['chars']) if _ORACLE['chars'] else 0)
    return jsonify({"busy": st["busy"], "ok": st["ok"], "rows": rows, "msg": st["msg"],
                    "ready": bool(_ORACLE['ready'])})


@app.route('/api/recognize', methods=['POST'])
def api_recognize():
    """工作台用：一张图（只含一个字形）-> Top-5（字 + 图库图 + 概率 + 特征提示）
    mode=font（现代字体库，默认）| mode=oracle（甲骨字形库）"""
    try:
        t0 = time.time()
        mode = (request.json.get("mode") or "font").lower()
        if mode == "oracle":
            if not oracle_available():
                return jsonify({'ok': False, 'error': '包里没有 oracle_lib 甲骨字形目录'})
            if not ensure_oracle():
                return jsonify({'ok': False, 'error': '甲骨字库还没来得及建好，稍等再试'})
        img_data = request.json['image'].split(',')[1]
        img = Image.open(BytesIO(base64.b64decode(img_data)))
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            img = img.convert("RGBA")
            _bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(_bg, img)
        img = img.convert('L')
        np_img = np.array(img, np.uint8)
        if float(np.mean(np_img)) > 127:
            np_img = 255 - np_img
        coords = cv2.findNonZero((np_img > 25).astype(np.uint8))
        if coords is None:
            return jsonify({'ok': False, 'error': '这张图里没找到笔画，换一张试试'})
        x, y, w, h = cv2.boundingRect(coords)
        crop = np_img[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
        cv_ = photo_char_canvas(crop)
        if cv_ is None:
            return jsonify({'ok': False, 'error': '字形太小或太淡，裁紧一点再试'})
        qasp = float(w) / max(1, h)
        t = torch.tensor(cv_.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
        vec, grid = forward_dual(t)
        if mode == "oracle":
            V, Pc, B, C, At = (_ORACLE['vecs'], _ORACLE['pca'], _ORACLE['basis'],
                               _ORACLE['chars'], _ORACLE['aspect'])
            imfn = oracle_img
        else:
            V, Pc, B, C, At = (TEMPLATE_VECS, TEMPLATE_PCA, PCA_BASIS,
                               TEMPLATE_CHARS, TEMPLATE_ASPECT)
            imfn = None
        s = score_templates(vec, grid, V, Pc, B,
                            asp=torch.tensor([qasp], dtype=torch.float32, device=device), asp_t=At)[0]
        cs = cos_of(vec, grid, V, Pc, B)[0]
        _sty = _ORACLE.get('styles') if mode == "oracle" else TEMPLATE_STYLES
        tk_i, metas = topk_by_char(s, cs, C, styles=_sty, k=5)
        res = pack_candidates([C[i] for i in tk_i],
                              [float(s[i]) for i in tk_i],
                              [float(cs[i]) for i in tk_i], qimg=cv_, img_fn=imfn, metas=metas)
        _, qb = cv2.imencode('.png', (255 - cv_).astype(np.uint8))
        return jsonify({'ok': True, 'text': res[0]['char'], 'topk': res, 'mode': mode,
                        'query_img': base64.b64encode(qb.tobytes()).decode(),
                        'ms': round((time.time() - t0) * 1000, 1)})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'ok': False, 'error': str(e)})


@app.route('/api/anchor', methods=['POST'])
def api_anchor():
    """工作台用：专家确认了字形归属 -> 存成模板（库内即时生效，不用重训）"""
    try:
        ch = (request.json.get('char') or '').strip()
        mode = (request.json.get("mode") or "font").lower()
        if len(ch) != 1:
            return jsonify({'ok': False, 'error': '请只填一个字'})
        img_data = request.json['image'].split(',')[1]
        img = Image.open(BytesIO(base64.b64decode(img_data)))
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            img = img.convert("RGBA")
            _bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(_bg, img)
        img = img.convert('L')
        np_img = np.array(img, np.uint8)
        if float(np.mean(np_img)) <= 127:
            np_img = 255 - np_img                       # 统一成白底黑字存盘
        coords = cv2.findNonZero((255 - np_img > 25).astype(np.uint8))
        if coords is None:
            return jsonify({'ok': False, 'error': '这张图里没找到笔画'})
        x, y, w, h = cv2.boundingRect(coords)
        sample = np_img[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
        pdir = ORACLE_DIR if mode == "oracle" else os.path.join(CACHE_DIR, 'personal_templates')
        os.makedirs(pdir, exist_ok=True)
        n = 1
        while os.path.exists(os.path.join(pdir, "%s_%d.png" % (ch, n))):
            n += 1
        path = os.path.join(pdir, "%s_%d.png" % (ch, n))
        cv2.imencode('.png', sample)[1].tofile(path)     # 中文路径用 tofile，别用 imwrite
        threading.Thread(target=_reload_library, args=(mode,), daemon=True).start()
        return jsonify({'ok': True, 'file': os.path.basename(path), 'mode': mode,
                        'msg': '字库正在后台重建，完成后这个字就参与检索了。'})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'ok': False, 'error': str(e)})


def open_browser():
    time.sleep(1.5)
    webbrowser.open('http://127.0.0.1:5000')

if __name__ == '__main__':
    threading.Thread(target=open_browser, daemon=True).start()
    print("🚀 纯净特征直查引擎已启动！请访问 http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
