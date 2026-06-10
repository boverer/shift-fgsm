import os
import cv2
import glob
import re
import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
import pandas as pd
import numpy as np
from skimage.metrics import structural_similarity as calculate_ssim
from tqdm import tqdm

# ================== 1. 基础配置区 ==================
DATASET_NAME = "HRSC"

# ⚠️ 务必确认路径
CLEAN_IMG_DIR =r"E:\projects\yolov9\datasets\HRSC2016\images\val"
LABEL_DIR = r"E:\projects\yolov9\datasets\HRSC2016\labels\val"
ADV_BASE_DIR = r"G:\FGSM\output\HRSC"
OUTPUT_DIR = r"G:\FGSM\output\HRSC"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, f"Stealthiness_Metrics_{DATASET_NAME}.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

METHODS = ['OnlyEff', 'OnlyYOLOv9', 'Half', 'MoreYOLOv9', 'MoreEff']
EPS_LIST = [4, 8, 12, 16, 26, 32, 51, 64]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================== 2. 核心函数与自定义 SAR-LPIPS ==================

# ⬇️ ⚠️ 填入你下载好的 SAR 预训练 ResNet-50 的 .pth 绝对路径
SAR_WEIGHTS_PATH = r"G:\FGSM\weight\rsp-resnet-50-ckpt.pth"


class SARPerceptualLoss(nn.Module):
    """自定义遥感预训练特征感知距离评价模型 (SAR-LPIPS)"""

    def __init__(self, weight_path=None, device='cuda'):
        super(SARPerceptualLoss, self).__init__()
        # 加载基础的 ResNet50 架构
        self.resnet = models.resnet50(weights=None)

        # 智能加载遥感预训练权重（处理分布式训练或 Backbone 的特定前缀）
        if weight_path and os.path.exists(weight_path):
            print(f"📦 正在加载遥感预训练 ResNet50 权重: {os.path.basename(weight_path)}")
            state_dict = torch.load(weight_path, map_location='cpu')
            if 'state_dict' in state_dict:  # 处理一些保存了 epoch 信息的 checkpoint
                state_dict = state_dict['state_dict']
            if 'model' in state_dict:
                state_dict = state_dict['model']

            clean_state_dict = {}
            for k, v in state_dict.items():
                k = k.replace('module.', '').replace('backbone.', '')

                # 【新增】：强行过滤掉全连接层(fc)或分类头，因为我们算 LPIPS 根本不需要它
                if k.startswith('fc.') or k.startswith('head.'):
                    continue

                clean_state_dict[k] = v

            # strict=False 会允许模型和权重有不匹配的地方（刚才过滤掉的 fc 层就会被自动忽略）
            self.resnet.load_state_dict(clean_state_dict, strict=False)
        else:
            print(f"⚠️ 未找到有效权重 {weight_path}，当前使用的是【随机初始化的 ResNet】！")

        self.resnet.to(device).eval()
        for param in self.resnet.parameters():
            param.requires_grad = False

    def forward_features(self, x):
        """提取 ResNet 前四个阶段的特征图"""
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        f1 = self.resnet.layer1(x)
        f2 = self.resnet.layer2(f1)
        f3 = self.resnet.layer3(f2)
        f4 = self.resnet.layer4(f3)
        return [f1, f2, f3, f4]

    def forward(self, img_clean, img_adv):
        feats_clean = self.forward_features(img_clean)
        feats_adv = self.forward_features(img_adv)

        loss = 0.0
        # 官方 LPIPS 往往会给第一、第二层（浅层纹理）赋予极高的权重
        # 我们这里手动定义权重：极度关注浅层，完全抛弃深层语义
        weights = [1.0, 0.5, 0.0, 0.0]

        for i, (fc, fa) in enumerate(zip(feats_clean, feats_adv)):
            if weights[i] == 0.0:
                continue  # 忽略深层语义特征

            fc_norm = F.normalize(fc, p=2, dim=1)
            fa_norm = F.normalize(fa, p=2, dim=1)
            diff = (fc_norm - fa_norm) ** 2

            spatial_mean = diff.mean(dim=[2, 3])
            channel_sum = spatial_mean.sum(dim=1)

            # 乘上对应的浅层放大权重
            loss += (channel_sum.mean() * weights[i])

        # 缩放系数可以保留，调整到一个你觉得好看的基准范围
        return loss/4


loss_fn_sar = SARPerceptualLoss(weight_path=SAR_WEIGHTS_PATH, device=device)


def load_image_for_resnet(img):
    """应用 ImageNet 标准化，适配大多数遥感大模型的预训练输入习惯"""
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0) / 255.0

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    img_tensor = (img_tensor.to(device) - mean) / std
    return img_tensor


def calculate_mse(clean_img, adv_img):
    diff = clean_img.astype(np.float32) - adv_img.astype(np.float32)
    return np.mean(np.square(diff))


def parse_yolo_label_640(label_path):
    """将 YOLO 相对坐标 [0, 1] 映射到被拉伸的 640x640 画布上"""
    boxes = []
    if not os.path.exists(label_path): return boxes
    with open(label_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                cx, cy, w, h = map(float, parts[1:5])
                x1 = int((cx - w / 2) * 640)
                y1 = int((cy - h / 2) * 640)
                x2 = int((cx + w / 2) * 640)
                y2 = int((cy + h / 2) * 640)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(640, x2), min(640, y2)
                boxes.append([x1, y1, x2, y2])
    return boxes


# ================== 3. 建立索引 ==================
valid_exts = ('*.jpg', '*.png', '*.jpeg', '*.bmp')
clean_images = []
for ext in valid_exts:
    clean_images.extend(glob.glob(os.path.join(CLEAN_IMG_DIR, ext)))

clean_img_dict = {}
for path in clean_images:
    base_name = os.path.splitext(os.path.basename(path))[0]
    clean_img_dict[base_name] = path

print(f"\n📂 成功将 {len(clean_img_dict)} 张原始测试图片载入索引。\n" + "=" * 50)

# ================== 4. 主循环计算 ==================
results = []

for eps in EPS_LIST:
    parent_folder = os.path.join(ADV_BASE_DIR, f"epsilon_{eps}_255_output_FGSM")

    for method in METHODS:
        adv_folder = os.path.join(parent_folder, method)
        if not os.path.exists(adv_folder): continue

        adv_images = glob.glob(os.path.join(adv_folder, "**", "*.*"), recursive=True)
        adv_images = [f for f in adv_images if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]
        if not adv_images: continue

        ssim_list, lpips_list, mse_list = [], [], []

        pbar_desc = f"🔍 EPS:{eps:<2} | {method:<12}"
        for adv_path in tqdm(adv_images, desc=pbar_desc, ncols=90, leave=False, colour='green'):

            adv_filename = os.path.basename(adv_path)
            numbers = re.findall(r'\d+', adv_filename)
            if not numbers: continue

            base_name = numbers[0]
            if base_name not in clean_img_dict:
                raw_name = os.path.splitext(adv_filename)[0]
                if raw_name in clean_img_dict:
                    base_name = raw_name
                else:
                    continue

            clean_path = clean_img_dict[base_name]
            label_path = os.path.join(LABEL_DIR, f"{base_name}.txt")

            img_clean_orig = cv2.imread(clean_path)
            img_adv = cv2.imread(adv_path)

            if img_clean_orig is None or img_adv is None: continue

            # === 对齐操作 ===
            img_clean_640 = cv2.resize(img_clean_orig, (640, 640))
            if img_clean_640.shape != img_adv.shape:
                img_adv = cv2.resize(img_adv, (640, 640))

            # === 全局感知计算 (SAR-LPIPS) ===
            tensor_clean_full = load_image_for_resnet(img_clean_640)
            tensor_adv_full = load_image_for_resnet(img_adv)
            with torch.no_grad():
                img_full_lpips = loss_fn_sar(tensor_clean_full, tensor_adv_full).item()

            # === 局部解析与计算 ===
            boxes = parse_yolo_label_640(label_path)
            if not boxes: continue

            img_roi_ssim, img_roi_mse = [], []

            for (x1, y1, x2, y2) in boxes:
                crop_w = x2 - x1
                crop_h = y2 - y1
                if crop_w < 3 or crop_h < 3: continue

                crop_clean = img_clean_640[y1:y2, x1:x2]
                crop_adv = img_adv[y1:y2, x1:x2]

                min_dim = min(crop_w, crop_h)
                win_size = min(7, min_dim)
                win_size = win_size - 1 if win_size % 2 == 0 else win_size
                if win_size < 3: continue

                crop_clean_gray = cv2.cvtColor(crop_clean, cv2.COLOR_BGR2GRAY)
                crop_adv_gray = cv2.cvtColor(crop_adv, cv2.COLOR_BGR2GRAY)

                score_ssim, _ = calculate_ssim(crop_clean_gray, crop_adv_gray, full=True, win_size=win_size,
                                               data_range=255)
                img_roi_ssim.append(score_ssim)

                score_mse = calculate_mse(crop_clean, crop_adv)
                img_roi_mse.append(score_mse)

            if img_roi_ssim:
                ssim_list.append(np.mean(img_roi_ssim))
                mse_list.append(np.mean(img_roi_mse))
                lpips_list.append(img_full_lpips)

        if len(ssim_list) > 0:
            tqdm.write(
                f"✅ EPS:{eps:<2} | {method:<12} -> 图片数: {len(ssim_list):<4} | SSIM: {np.mean(ssim_list):.4f} | MSE: {np.mean(mse_list):.2f} | SAR-LPIPS: {np.mean(lpips_list):.4f}")
            results.append({
                'Dataset': DATASET_NAME,
                'Method': method,
                'EPS': eps,
                'SSIM_ROI': np.mean(ssim_list),
                'MSE_ROI': np.mean(mse_list),
                'SAR_LPIPS_Global': np.mean(lpips_list),
                'Eval_Images': len(ssim_list)
            })

if results:
    print("=" * 50)
    df_results = pd.DataFrame(results)
    df_results.to_csv(OUTPUT_CSV, index=False)
    print(f"🎉 评估完成！结果已保存至: {OUTPUT_CSV}")