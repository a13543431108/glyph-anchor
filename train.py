import os
import cv2
import random
import string
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Sampler
from PIL import Image, ImageDraw, ImageFont
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = 'model.pth'

# ===================== 🌟 消融实验开关 =====================
USE_BLUR = True # 设为 False 表示关闭边缘模糊，设为 True 表示开启（和之前一样）
# =========================================================

# ===================== 字符集 =====================
def get_chars(num=1000):
    chars, seen = [], set()
    for high in range(176, 248):
        for low in range(161, 255):
            try:
                c = bytes([high, low]).decode('gb2312')
                if c not in seen:
                    seen.add(c)
                    chars.append(c)
                if len(chars) >= num:
                    return chars
            except Exception:
                pass
    for c in string.ascii_lowercase:
        if c not in seen:
            seen.add(c)
            chars.append(c)
    return chars

CHARS = get_chars(1000)
FONT_PATHS = [
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "C:/Windows/Fonts/simkai.ttf",
    "C:/Windows/Fonts/arial.ttf",
]

# ===================== 图像处理 =====================
def edge_only_blur(img_float):
    img_uint8 = (img_float * 255).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(img_uint8, kernel, iterations=1)
    eroded = cv2.erode(img_uint8, kernel, iterations=1)
    edge_mask = cv2.subtract(dilated, eroded)
    k = random.choice([3, 5])
    blurred = cv2.GaussianBlur(img_uint8, (k, k), 0)
    mask_float = edge_mask.astype(np.float32) / 255.0
    return (img_uint8 * (1 - mask_float) + blurred * mask_float) / 255.0

def get_skeleton(img_float):
    img_uint8 = (img_float * 255).astype(np.uint8)
    _, thresh = cv2.threshold(img_uint8, 127, 255, cv2.THRESH_BINARY)
    try:
        skeleton = cv2.ximgproc.thinning(thresh)
    except AttributeError:
        kernel = np.ones((3, 3), np.uint8)
        skeleton = cv2.morphologyEx(thresh, cv2.MORPH_GRADIENT, kernel)
    return skeleton.astype(np.float32) / 255.0

def find_endpoints(thresh_uint8):
    binary = (thresh_uint8 > 0).astype(np.float32)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.float32)
    neighbor_count = cv2.filter2D(binary, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    end_mask = (binary > 0.5) & (neighbor_count >= 0.5) & (neighbor_count <= 1.5)
    return np.argwhere(end_mask)

# ===================== Dataset =====================
class ContrastiveDataset(Dataset):
    def __init__(self, char_list):
        self.char_list = char_list
        self.img_size = 128
        self.fonts = [
            ImageFont.truetype(p, int(self.img_size * 0.7))
            for p in FONT_PATHS if os.path.exists(p)
        ]

    def __len__(self):
        return len(self.char_list)

    def generate_pair(self, char):
        img = Image.new('L', (self.img_size, self.img_size), color=255)
        draw = ImageDraw.Draw(img)
        font = random.choice(self.fonts)
        bbox = draw.textbbox((0, 0), char, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if w <= 0 or h <= 0:
            w, h = 10, 10

        dx, dy = random.randint(-3, 3), random.randint(-3, 3)
        draw.text(
            ((self.img_size - w) / 2 - bbox[0] + dx,
             (self.img_size - h) / 2 - bbox[1] + dy),
            char, font=font, fill=0
        )

        img = img.rotate(random.uniform(-15, 15), resample=Image.BICUBIC, fillcolor=255)
        clear_np = 1.0 - (np.array(img, dtype=np.float32) / 255.0)

        # 🌟 根据开关决定是否模糊
        if USE_BLUR:
            base_np = edge_only_blur(clear_np)
        else:
            base_np = clear_np

        img_uint8 = (base_np * 255).astype(np.uint8)
        _, thresh = cv2.threshold(img_uint8, 127, 255, cv2.THRESH_BINARY)
        coords = find_endpoints(thresh)

        # 1. 断裂
        if random.random() > 0.6 and len(coords) > 0:
            y, x = random.choice(coords)
            r = random.randint(3, 6)
            cv2.circle(base_np, (int(x), int(y)), r, 0.0, -1)

        # 2. 连笔
        if random.random() > 0.4 and len(coords) > 1:
            for _ in range(random.randint(1, 2)):
                pt1 = random.choice(coords)
                candidates = []
                for pt2 in coords:
                    ddy = pt2[0] - pt1[0]
                    ddx = pt2[1] - pt1[1]
                    dist = np.sqrt(ddx**2 + ddy**2)
                    if 3 < dist < 15:
                        candidates.append(pt2)
                if candidates:
                    pt2 = random.choice(candidates)
                    x1, y1 = int(pt1[1]), int(pt1[0])
                    x2, y2 = int(pt2[1]), int(pt2[0])
                    
                    mid_x = (x1 + x2) // 2 + random.randint(-2, 2)
                    mid_y = (y1 + y2) // 2 + random.randint(-2, 2)
                    
                    # 用纯白和较粗的线，确保清晰可见
                    cv2.line(base_np, (x1, y1), (mid_x, mid_y), 1.0, thickness=2)
                    cv2.line(base_np, (mid_x, mid_y), (x2, y2), 1.0, thickness=2)

        skel_np = get_skeleton(base_np)
        return base_np, skel_np

    def __getitem__(self, idx):
        char = self.char_list[idx]
        img1_blur, skel1 = self.generate_pair(char)
        img2_blur, skel2 = self.generate_pair(char)
        return (
            torch.tensor(img1_blur).unsqueeze(0), torch.tensor(skel1).unsqueeze(0),
            torch.tensor(img2_blur).unsqueeze(0), torch.tensor(skel2).unsqueeze(0),
        )

class UniqueCharBatchSampler(Sampler):
    def __init__(self, num_chars, batch_size, num_batches):
        self.num_chars = num_chars
        self.batch_size = batch_size
        self.num_batches = num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            yield random.sample(range(self.num_chars), self.batch_size)

    def __len__(self):
        return self.num_batches

# ===================== 模型 =====================
# ===================== 核心模型升级 =====================
class GenerativeRetrievalOCR(nn.Module):
    def __init__(self):
        super().__init__()
        # 已移除 STN(localization)：实测它在训练后退化为常量仿射(weight L2=0.09,
        # theta 在 300 个字上标准差仅 2e-4)，对齐实际由外部 normalize_glyph 完成。
        # 直接省掉一次 128×128 的 grid_sample 重采样。
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True))
        self.layer2 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True))
        self.layer3 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True))
        self.layer4 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True))

        # 🌟 你的“全局注意力”：平均池化 + 最大池化双剑合璧
        self.grid_pool_avg = nn.AdaptiveAvgPool2d((8, 8))
        self.grid_pool_max = nn.AdaptiveMaxPool2d((8, 8))
        
        # 拼接后维度翻倍：256 * 8 * 8 * 2 = 32768
        self.embedding = nn.Linear(256 * 8 * 8 * 2, 512)
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(32, 1, 1))

    def forward(self, x):
        feat1 = self.layer1(x)
        feat2 = self.layer2(feat1)
        feat3 = self.layer3(feat2)
        feat4 = self.layer4(feat3)

        # 双通道特征提取
        grid_avg = self.grid_pool_avg(feat4)
        grid_max = self.grid_pool_max(feat4)
        
        # 物理拼接
        grid_concat = torch.cat([grid_avg, grid_max], dim=1) # shape: [B, 512, 4, 4]
        flat_feat = grid_concat.view(x.size(0), -1)
        
        vec = F.normalize(self.embedding(flat_feat), p=2, dim=1)
        reconstructed = self.decoder(feat4)
        return vec, reconstructed

# ===================== 损失与训练 =====================
def symmetric_contrastive_loss(vec1, vec2, temp=0.15):
    logits = vec1 @ vec2.T / temp
    labels = torch.arange(vec1.size(0), device=vec1.device)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    with torch.no_grad():
        acc = 0.5 * ((logits.argmax(1) == labels).float().mean() + (logits.T.argmax(1) == labels).float().mean())
    return loss, acc

def dice_loss(pred_logits, target, eps=1e-6):
    pred = torch.sigmoid(pred_logits)
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (union + eps)).mean()

if __name__ == '__main__':
    BATCH_SIZE = 256
    NUM_BATCHES = 391
    EPOCHS = 30
    TEMP = 0.15
    REC_WEIGHT = 0.5

    blur_status = "开启" if USE_BLUR else "关闭"
    print(f"====== 消融实验 | 模糊逻辑: {blur_status} | 设备:{device} ======")
    
    sampler = UniqueCharBatchSampler(len(CHARS), BATCH_SIZE, NUM_BATCHES)
    dataloader = DataLoader(ContrastiveDataset(CHARS), batch_sampler=sampler, num_workers=0, pin_memory=True)

    model = GenerativeRetrievalOCR().to(device)
    pos_weight = torch.tensor([20.0], device=device)
    criterion_bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler('cuda')

    for epoch in range(EPOCHS):
        model.train()
        sum_cont = sum_rec = sum_acc = 0.0
        n_batches = 0

        for batch_idx, (blur1, skel1, blur2, skel2) in enumerate(dataloader):
            blur1, skel1, blur2, skel2 = blur1.to(device), skel1.to(device), blur2.to(device), skel2.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                vec1, rec1 = model(blur1)
                vec2, rec2 = model(blur2)
                loss_cont, acc = symmetric_contrastive_loss(vec1, vec2, temp=TEMP)
                loss_rec_1 = criterion_bce(rec1, skel1) + dice_loss(rec1, skel1)
                loss_rec_2 = criterion_bce(rec2, skel2) + dice_loss(rec2, skel2)
                loss_rec = 0.5 * (loss_rec_1 + loss_rec_2)
                loss = loss_cont + REC_WEIGHT * loss_rec

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            sum_cont += loss_cont.item()
            sum_rec += loss_rec.item()
            sum_acc += acc.item()
            n_batches += 1

            if batch_idx % 50 == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx}/{NUM_BATCHES} | 对比:{loss_cont.item():.4f} | 重构:{loss_rec.item():.4f} | acc@1:{acc.item()*100:.1f}%")

        print(f"--- Epoch {epoch+1} 汇总 | 平均对比:{sum_cont/n_batches:.4f} | 平均acc@1:{sum_acc/n_batches*100:.1f}% ---")
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"✅ 已保存 {MODEL_PATH}")