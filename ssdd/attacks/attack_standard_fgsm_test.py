import os
import sys
import logging
import importlib.util
import yaml
import glob
import shutil
import pandas as pd
import cv2
import math
from pathlib import Path

# --- 设置项目根目录为 PYTHONPATH ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'yolov9'))

from ssdd.utils.dataset import transform
from ssdd.utils.Efficientdet_model_load import load_partial_weights
from ssdd.utils.custom_dataset import CustomDataset
from ssdd.utils.heatmap_generator import generate_gradient_heatmap
from efficientdet.nets.efficientdet import EfficientDetBackbone

# --- 启动前清理残留显存和内存 ---
import gc
import torch
if torch.cuda.is_available():
    torch.cuda.empty_cache()
gc.collect()


def collate_fn(batch):
    return (
        torch.stack([b[0] for b in batch]),
        [b[1] for b in batch],
        [b[2] for b in batch]
    )

import torch.nn.functional as F
import torch
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from PIL import Image

YOLOV9_PATH = PROJECT_ROOT / 'yolov9'


def load_yolov9_model_class():
    spec = importlib.util.spec_from_file_location(
        "models.yolo",
        str(YOLOV9_PATH / 'models' / 'yolo.py')
    )
    yolo_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(yolo_module)
    return yolo_module.Model


DetectionModel = load_yolov9_model_class()


def load_yolov9_general_module():
    general_path = YOLOV9_PATH / 'utils' / 'general.py'
    spec = importlib.util.spec_from_file_location("utils.general", str(general_path))
    general_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(general_module)
    return general_module


YOLOV9GeneralModule = load_yolov9_general_module()
non_max_suppression = YOLOV9GeneralModule.non_max_suppression

# --- 配置信息 ---
CONFIG = {
    "image_dir": r"F:\FGSM\datasets\datasets_SSDD\images\val2017",
    "label_dir": r"F:\FGSM\datasets\datasets_SSDD\labels\val2017",
    "yolov9_weights": r"F:\FGSM\yolov9\runs\train\SSDD\weights\best.pt",
    "yolov9_cfg": str(YOLOV9_PATH / 'models/detect/yolov9-c.yaml'),
    "effdet_weights": r"D:\Official-SSDD-OPEN\Yet-Another-EfficientDet-Pytorch\logs\ssdd\efficientdet-d0_best.pth",
    "output_root": r"F:\FGSM\output\SRSDD_StdFGSM_test",
    "batch_size": 4,
    "epsilons": ['16/255'],
    "joint_boost": 1.15,
    "attacks": {
        # StdFGSM：标准单步 FGSM baseline
        # 只使用 YOLOv9 分类梯度方向：x_adv = x + eps * sign(grad_yolo)
        # 不引入 EfficientDet 噪声，不做双模型融合，不做 joint_boost。
        "StdFGSM": {"alpha": 1, "beta": 0, "noise_weight": 0}
    },
    "selected_attacks": ["StdFGSM"],
    "vis_samples_per_attack": 2,
    "warmup_iters": 3,
}


# ====================== FGSM 攻击函数（带过程量的诊断版） ======================


def compute_diagnostic_metrics(grad_yolo, grad_eff, combined_grad, yolo_w, eff_w, device):
    """
    计算梯度诊断指标，用于验证两模型梯度的互补性分析。
    返回 dict，包含：
        - grad_norm_yolo: YOLOv9 梯度 L2 范数
        - grad_norm_eff:  EfficientDet 梯度 L2 范数
        - norm_ratio: 两梯度模长比（yolo/eff）
        - cosine_sim_cls: 原始梯度的余弦相似度
        - cosine_sim_sign: sign() 后两梯度的余弦相似度
        - dir_angle_deg: sign() 后梯度方向夹角（度）
        - combined_sign_angle: combined_grad sign 与 g1 sign 的夹角（度）
        - g1_sign_norm: sign(g1) 的 L2 范数（衡量方向多样性）
    """
    metrics = {}

    g1 = grad_yolo.flatten(1)
    g2 = grad_eff.flatten(1)

    grad_norm_yolo = torch.norm(g1, p=2, dim=1).mean().item()
    grad_norm_eff = torch.norm(g2, p=2, dim=1).mean().item()
    metrics['grad_norm_yolo'] = grad_norm_yolo
    metrics['grad_norm_eff'] = grad_norm_eff
    metrics['norm_ratio'] = grad_norm_yolo / (grad_norm_eff + 1e-8)

    g1_unit = g1 / (torch.norm(g1, p=2, dim=1, keepdim=True) + 1e-8)
    g2_unit = g2 / (torch.norm(g2, p=2, dim=1, keepdim=True) + 1e-8)
    cos_sim = (g1_unit * g2_unit).sum(dim=1).mean().item()
    metrics['cosine_sim_cls'] = cos_sim

    g1_sign = torch.sign(g1)
    g2_sign = torch.sign(g2)
    g1_sign_unit = g1_sign / (torch.norm(g1_sign.float(), p=2, dim=1, keepdim=True).clamp_min(1e-8) + 1e-8)
    g2_sign_unit = g2_sign / (torch.norm(g2_sign.float(), p=2, dim=1, keepdim=True).clamp_min(1e-8) + 1e-8)
    cos_sim_sign = (g1_sign_unit * g2_sign_unit).sum(dim=1).float().mean().item()
    metrics['cosine_sim_sign'] = cos_sim_sign
    cos_clamped = max(-1.0, min(1.0, cos_sim_sign))
    metrics['dir_angle_deg'] = float(math.acos(cos_clamped) * 180 / 3.14159)

    if yolo_w > 0 and eff_w > 0:
        g_comb = combined_grad.flatten(1)
        g_comb_sign = torch.sign(g_comb)
        g1_sign_flat = g1_sign.flatten(1).float()
        dot = (g_comb_sign.float() * g1_sign_flat).sum(dim=1)
        g_comb_sign_norm = torch.norm(g_comb_sign.float(), p=2, dim=1).clamp_min(1e-8)
        g1_sign_norm = torch.norm(g1_sign_flat, p=2, dim=1).clamp_min(1e-8)
        cos_comb = (dot / (g_comb_sign_norm * g1_sign_norm)).clamp(-1, 1).mean().item()
        metrics['combined_sign_angle'] = float(math.acos(max(-1.0, min(1.0, cos_comb))) * 180 / 3.14159)
    else:
        metrics['combined_sign_angle'] = 0.0

    return metrics


def extract_yolo_cls_logits(node):
    res = []
    if isinstance(node, torch.Tensor):
        if node.dim() in [3, 4] and node.shape[1] > 4:
            res.append(node[..., -1].reshape(node.size(0), -1))
    elif isinstance(node, (list, tuple)):
        for child in node:
            res.extend(extract_yolo_cls_logits(child))
    return res


def attack_single_combination(model_yolo, model_eff, data, pixel_annos_list,
                              yolo_weight, eff_weight, epsilon,
                              save_heatmap_path=None,
                              joint_boost=1.0,
                              noise_weight=0.0):
    """
    为单个权重组合生成对抗样本。

    修正：每个攻击独立从原始图像 data 出发，
    loss 在原始图上计算（用于对比攻击前后的 loss 变化），
    避免攻击之间串行累积扰动。

    关键 Trick（Loss 设计）：
    - OnlyYOLOv9 (yolo_w=1, eff_w=0): YOLOv9 分类梯度
    - OnlyEff    (yolo_w=0, eff_w=1): EfficientDet 分类梯度
    - 联合攻击 (yolo_w>0 & eff_w>0):
        YOLOv9 分支: 分类 score 梯度
        EfficientDet 分支: 回归 bounding-box 梯度（特征空间不同 → 梯度方向更多样）
      + 对联合攻击整体施加 joint_boost 系数放大有效梯度

    噪声注入（Signal/Noise 分离）：
    - alpha/beta：控制主攻击方向（信号）
    - noise_weight：额外注入 EffDet 正交扰动（噪声），独立于 sign 操作之外
    - 例：OnlyYOLOv9 (alpha=1, beta=0, noise_weight=1.0)
        = sign(YOLOv9方向) + 1.0 × sign(EffDet正交方向)
        → 攻击方向由 YOLOv9 主导，同时用 EffDet 正交方向解释"弱化"

    参数：
        joint_boost: 联合攻击的梯度增强系数（>1 时放大扰动强度）
        noise_weight: EffDet 正交噪声注入强度（≥0，0=无噪声注入）
    返回：
        adv_images, loss_yolo, loss_eff, diagnostics
    """
    adv_images = data.clone().detach().to(data.device)

    # 解析 epsilon
    if isinstance(epsilon, str):
        if '/' in epsilon:
            num, den = epsilon.split('/')
            parsed_epsilon = float(num) / float(den)
        else:
            parsed_epsilon = float(epsilon)
    else:
        parsed_epsilon = float(epsilon)

    heatmap_drawn = False

    # ====== Step 1: 在原始图像上计算两路 loss（用于记录攻击前后的 loss 变化）======
    # 不带梯度的干净前向
    with torch.no_grad():
        clean_outputs_yolo = model_yolo(data)
        clean_yolo_logits = extract_yolo_cls_logits(clean_outputs_yolo)
        if clean_yolo_logits:
            clean_yolo_cls = torch.cat([l.flatten(1) for l in clean_yolo_logits], dim=1)
            k = max(1, clean_yolo_cls.numel() // 16)
            _, clean_topk_idx = clean_yolo_cls.topk(k, dim=1)
            clean_topk_scores = clean_yolo_cls.gather(1, clean_topk_idx)
            loss_yolo_on_clean = clean_topk_scores.mean()
        else:
            loss_yolo_on_clean = torch.tensor(0.0).to(data.device)

        clean_eff_outputs = model_eff(data)
        _, clean_reg, clean_cls, _ = clean_eff_outputs
        if yolo_weight > 0 and eff_weight > 0:
            clean_reg_abs = clean_reg.abs().flatten(1)
            loss_eff_on_clean = clean_reg_abs.mean()
        else:
            clean_cls_flat = clean_cls.flatten(1)
            k = max(1, clean_cls_flat.numel() // 16)
            _, clean_cls_idx = clean_cls_flat.topk(k, dim=1)
            clean_topk_scores_e = clean_cls_flat.gather(1, clean_cls_idx)
            loss_eff_on_clean = clean_topk_scores_e.mean()

    # ====== Step 2: 计算攻击梯度（从 adv_images = data 出发）======
    adv_images.requires_grad = True

    # YOLOv9 梯度（分类分支）
    model_yolo.zero_grad()
    outputs_yolo = model_yolo(adv_images)
    yolo_logits = extract_yolo_cls_logits(outputs_yolo)
    if yolo_logits:
        yolo_cls = torch.cat([l.flatten(1) for l in yolo_logits], dim=1)
        k = max(1, yolo_cls.numel() // 16)
        topk_scores, _ = yolo_cls.topk(k, dim=1)
        loss_yolo = topk_scores.mean()
    else:
        loss_yolo = torch.tensor(0.0).to(data.device)
    grad_yolo = torch.autograd.grad(loss_yolo, adv_images, allow_unused=True)[0]
    if grad_yolo is None:
        grad_yolo = torch.zeros_like(adv_images)

    # ====== 标准 FGSM baseline 分支 ======
    # 条件：yolo_weight=1, eff_weight=0, noise_weight=0
    # 仅使用 YOLOv9 分类梯度，不引入 EfficientDet 噪声，不做空间 L2 normalize，
    # 不做双模型融合，也不施加 joint_boost。
    # 更新公式：x_adv = x + eps * sign(grad_yolo)
    if yolo_weight == 1 and eff_weight == 0 and noise_weight == 0:
        grad_eff = torch.zeros_like(adv_images)
        update_dir = torch.sign(grad_yolo)
        adv_images = adv_images.detach() + parsed_epsilon * update_dir
        adv_images = torch.clamp(adv_images, 0, 1)

        diagnostics = compute_diagnostic_metrics(
            grad_yolo, grad_eff, grad_yolo,
            yolo_weight, eff_weight, data.device
        )
        return adv_images, loss_yolo_on_clean, loss_eff_on_clean, diagnostics

    # EfficientDet 梯度
    model_eff.zero_grad()
    eff_outputs = model_eff(adv_images)
    features, regression, classification, anchors = eff_outputs

    # EffDet 梯度来源：
    # - eff_weight > 0: 参与主方向（joint=回归分支, only=分类分支）
    # - noise_weight > 0: 作为噪声注入（EffDet 分类梯度，与 YOLOv9 正交）
    # - 否则：不计算
    needs_eff_grad = eff_weight > 0 or noise_weight > 0
    if needs_eff_grad:
        if eff_weight > 0 and yolo_weight > 0:
            reg_abs = regression.abs().flatten(1)
            loss_eff = reg_abs.mean()
        else:
            cls_flat = classification.flatten(1)
            k = max(1, cls_flat.numel() // 16)
            topk_scores, _ = cls_flat.topk(k, dim=1)
            loss_eff = topk_scores.mean()
    else:
        loss_eff = torch.tensor(0.0).to(data.device)

    grad_eff = torch.autograd.grad(loss_eff, adv_images, allow_unused=True)[0]
    if grad_eff is None:
        grad_eff = torch.zeros_like(adv_images)

    # 可选：保存热力图（仅路径存在）
    if not heatmap_drawn and save_heatmap_path is not None:
        with torch.no_grad():
            grad_yolo_np = torch.mean(torch.abs(grad_yolo), dim=1)[0].cpu().numpy()
            grad_eff_np = torch.mean(torch.abs(grad_eff), dim=1)[0].cpu().numpy()
            generate_gradient_heatmap(
                grad_yolo_np, grad_eff_np,
                save_heatmap_path,
                yolo_weight=yolo_weight, eff_weight=eff_weight
            )
            heatmap_drawn = True

    # L2-normalize per spatial location instead of globally flattening across all channels/positions.
    # Flattening the entire tensor (C×H×W dims) → single vector → L2 normalize spreads the epsilon budget
    # uniformly across ~786K dimensions, making each pixel change only ~epsilon/√(C×H×W) ≈ 0.00007.
    # Per-position L2 normalize: each spatial location gets its full epsilon budget (epsilon/√C per channel).

    def l2_normalize_spatial(g):
        # g: (B, C, H, W) → per-position normalize across channels
        norm = torch.norm(g, p=2, dim=1, keepdim=True) + 1e-8  # (B, 1, H, W)
        return g / norm

    g1_n = l2_normalize_spatial(grad_yolo) if yolo_weight > 0 else torch.zeros_like(grad_yolo)
    g2_n = l2_normalize_spatial(grad_eff) if (eff_weight > 0 or noise_weight > 0) else torch.zeros_like(grad_eff)

    # ====== 信号组合：alpha/beta 控制主攻击方向 ======
    # norm_ratio 补偿：使 alpha/beta 的比例真实反映 sign 后的有效贡献
    if eff_weight > 0 and yolo_weight > 0:
        g1_global_norm = torch.norm(g1_n, p=2, dim=(1, 2, 3), keepdim=True)
        g2_global_norm = torch.norm(g2_n, p=2, dim=(1, 2, 3), keepdim=True)
        eff_scale = (g1_global_norm / (g2_global_norm + 1e-8)).clamp(min=1.0, max=100.0)
        eff_contribution = eff_weight * eff_scale
        yolo_contribution = yolo_weight
        total = eff_contribution + yolo_contribution + 1e-8
        yolo_w_final = yolo_contribution / total
        eff_w_final = eff_contribution / total
        combined_grad = yolo_w_final * g1_n + eff_w_final * g2_n
    else:
        combined_grad = yolo_weight * g1_n + eff_weight * g2_n

    if yolo_weight > 0 and eff_weight > 0 and joint_boost > 1.0:
        combined_grad = combined_grad * joint_boost

    # ====== 信号与噪声分离 ======
    # 主方向（信号）：由 alpha/beta 融合的 sign 方向
    signal_dir = torch.sign(combined_grad)

    # 独立噪声：EffDet 正交方向，以 noise_weight 额外注入
    # noise_weight > 0 时，EffDet 不参与主方向但单独以 sign(g2_n) 注入扰动
    if noise_weight > 0 and eff_weight == 0:
        # OnlyYOLOv9 注入噪声：主方向=YOLOv9，噪声=EffDet sign 方向
        noise_dir = torch.sign(g2_n) if grad_eff.sum().abs() > 1e-8 else torch.zeros_like(g2_n)
    else:
        noise_dir = torch.zeros_like(combined_grad)

    # 信号与噪声叠加（各自独立 sign，不相互覆盖）
    update_dir = signal_dir + noise_weight * noise_dir
    update_dir = torch.sign(update_dir)  # 再次 sign 保证离散化

    # 用连续方向更新图像
    adv_images = adv_images.detach() + parsed_epsilon * update_dir
    adv_images = torch.clamp(adv_images, 0, 1)

    # 诊断指标
    diagnostics = compute_diagnostic_metrics(grad_yolo, grad_eff, combined_grad,
                                            yolo_weight, eff_weight, data.device)

    return adv_images, loss_yolo_on_clean, loss_eff_on_clean, diagnostics


# ====================== NMS 评估函数 ======================


def eval_nms_on_batch(yolo, clean_data, adv_images_dict, attack_names,
                      conf_thres=0.25, iou_thres=0.45, max_det=300):
    """
    对 clean 图像和所有攻击的对抗图像批量执行 NMS 检测。

    参数：
        yolo: YOLOv9 模型（inference 模式）
        clean_data: 原始图像 tensor (B, C, H, W)
        adv_images_dict: dict，key=攻击名称，value=对抗图像 tensor (B, C, H, W)
        attack_names: list of attack names，对应 adv_images_dict 的 key 顺序
        conf_thres, iou_thres, max_det: NMS 参数
    返回：
        clean_out: list of NMS 输出（每个 batch 一个元素）
        adv_outs_dict: dict，key=攻击名称，value=list of NMS 输出
    """
    yolo.eval()
    with torch.no_grad():
        clean_preds = yolo(clean_data)
        if isinstance(clean_preds, tuple):
            clean_preds = clean_preds[0]
        clean_out = non_max_suppression(clean_preds, conf_thres=conf_thres,
                                       iou_thres=iou_thres, multi_label=False, max_det=max_det)

        B, C, h, w = clean_data.shape
        n_attacks = len(attack_names)
        all_adv = torch.stack([adv_images_dict[name][0] for name in attack_names])
        all_adv_flat = all_adv.view(n_attacks * B, C, h, w)
        all_preds = yolo(all_adv_flat)
        if isinstance(all_preds, tuple):
            all_preds = all_preds[0]
        all_out = non_max_suppression(all_preds, conf_thres=conf_thres,
                                      iou_thres=iou_thres, multi_label=False, max_det=max_det)

        adv_outs_dict = {}
        for i, name in enumerate(attack_names):
            adv_outs_dict[name] = all_out[i * B:(i + 1) * B]

    return clean_out, adv_outs_dict


def compute_detection_stats(clean_out, adv_outs_dict, attack_names, batch_size):
    """
    从 NMS 输出中提取检测统计量（box 数、置信度等）。

    参数：
        clean_out: list of NMS 输出
        adv_outs_dict: dict，key=攻击名称，value=list of NMS 输出
        attack_names: list of attack names
        batch_size: batch 大小
    返回：
        dict，key=攻击名称，value=包含以下字段的 dict：
            clean_boxes, adv_boxes, clean_conf, adv_conf,
            conf_drop, suppression_rate
    """
    stats = {}
    for name in attack_names:
        adv_out = adv_outs_dict[name]
        c_boxes = sum(len(det) for det in (clean_out[i] for i in range(batch_size))
                      if det is not None)
        a_boxes = sum(len(det) for det in adv_out if det is not None)
        c_confs = [det[:, 4].max().item() for det in clean_out
                   if det is not None and len(det) > 0]
        a_confs = [det[:, 4].max().item() for det in adv_out
                   if det is not None and len(det) > 0]
        c_conf = sum(c_confs) / len(c_confs) if c_confs else 0.0
        a_conf = sum(a_confs) / len(a_confs) if a_confs else 0.0
        suppression = 1 - a_boxes / c_boxes if c_boxes > 0 else 0.0
        stats[name] = {
            'clean_boxes': c_boxes,
            'adv_boxes': a_boxes,
            'clean_conf': c_conf,
            'adv_conf': a_conf,
            'conf_drop': c_conf - a_conf,
            'suppression_rate': suppression,
        }
    return stats


# ====================== 可视化函数 ======================
def visualize_attack_results(clean_imgs, adv_imgs, img_names, save_dir,
                             epsilon_str, attack_name, max_samples=2, eps_scale=255):
    clean_np = np.clip(clean_imgs.detach().cpu().numpy(), 0, 1)
    adv_np = np.clip(adv_imgs.detach().cpu().numpy(), 0, 1)
    perturbation = adv_np - clean_np  # shape: (B, 3, H, W), range [-eps, +eps]

    n_samples = min(max_samples, clean_np.shape[0])
    fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4.5 * n_samples))

    if n_samples == 1:
        axes = axes.reshape(1, -1)

    pert_min = perturbation.min()
    pert_max = perturbation.max()
    pert_abs_max = max(abs(pert_min), abs(pert_max))

    for i in range(n_samples):
        # 原图
        axes[i, 0].imshow(clean_np[i].transpose(1, 2, 0))
        axes[i, 0].set_title(f"Original: {img_names[i]}", fontsize=10)
        axes[i, 0].axis("off")

        # 对抗样本
        axes[i, 1].imshow(adv_np[i].transpose(1, 2, 0))
        axes[i, 1].set_title(f"Adversarial: {attack_name}", fontsize=10)
        axes[i, 1].axis("off")

        # 扰动：居中发散色图（蓝=负，绿=0，红=正），全范围拉伸
        pert_i = perturbation[i].transpose(1, 2, 0)
        im = axes[i, 2].imshow(pert_i, cmap="seismic",
                               vmin=-pert_abs_max, vmax=pert_abs_max)
        axes[i, 2].set_title("Perturbation (seismic)", fontsize=10)
        axes[i, 2].axis("off")
        cbar = plt.colorbar(im, ax=axes[i, 2], fraction=0.046, pad=0.04)
        cbar.set_label("Δ pixel value", fontsize=8)

        # 扰动放大版本：×5 倍 + 绝对值（只看强度，不看方向）
        pert_magnified = np.abs(pert_i) * 5.0
        im2 = axes[i, 3].imshow(pert_magnified, cmap="hot",
                                vmin=0, vmax=pert_abs_max * 5)
        axes[i, 3].set_title("Perturbation ×5 (abs)", fontsize=10)
        axes[i, 3].axis("off")
        cbar2 = plt.colorbar(im2, ax=axes[i, 3], fraction=0.046, pad=0.04)
        cbar2.set_label("|Δ| × 5", fontsize=8)

    plt.suptitle(
        f"Attack: {attack_name} | Epsilon: {epsilon_str} "
        f"| pert_range=[{pert_min:.4f}, {pert_max:.4f}]",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()

    save_path = save_dir / f"vis_{attack_name}_{epsilon_str.replace('/', '_')}.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Visualize] Saved: {save_path.name}")


# ====================== 主函数 ======================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Generating Adversarial Examples. Device: {device}")

    # 加载模型
    yolo = DetectionModel(CONFIG["yolov9_cfg"], ch=3, nc=1).to(device)
    ckpt = torch.load(CONFIG["yolov9_weights"], map_location=device, weights_only=False)
    yolo.load_state_dict(ckpt['model'].float().state_dict() if 'model' in ckpt else ckpt, strict=False)
    yolo.eval()

    effdet = EfficientDetBackbone(num_classes=1, phi=0, pretrained=False).to(device)
    load_partial_weights(effdet, CONFIG["effdet_weights"])
    effdet.eval()

    dataset = CustomDataset(CONFIG["image_dir"], CONFIG["label_dir"], transform=transform)
    loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0,
                        collate_fn=collate_fn)

    # CONFIG
    output_root = CONFIG["output_root"]

    # 全局控制：只生成一次热力图
    global_heatmap_generated = False

    for eps in CONFIG["epsilons"]:
        results_dir = Path(output_root) / f"epsilon_{eps.replace('/', '_')}_output_FGSM"
        results_dir.mkdir(parents=True, exist_ok=True)
        log_file = results_dir / "attack_debug_log.txt"

        logger = logging.getLogger(f"attack_{eps}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        fh.setLevel(logging.INFO)
        logger.addHandler(fh)

        logger.info(f"Attack Debug Log - eps={eps} - method=FGSM\n" + "=" * 80 + "\n")

        try:
            # GPU warmup
            print(f"[Warmup] GPU warmup for {CONFIG.get('warmup_iters', 3)} iterations...")
            dummy_input = torch.randn(1, 3, 640, 640, device=device)
            for _ in range(CONFIG.get("warmup_iters", 3)):
                _ = yolo(dummy_input)
                _ = effdet(dummy_input)
            del dummy_input
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            print("[Warmup] Done.")

            # 预取第一个 batch
            print("[Data] Loading first batch...")
            first_data, first_pixel_annos, first_img_paths = next(iter(loader))
            first_data = first_data.to(device)
            FB = first_data.shape[0]
            first_pixel_annos = [ann.to(device) for ann in first_pixel_annos]

            # ====================== 对每个攻击独立生成对抗样本 ======================
            results = {}
            diagnostics_log = {}
            for attack_name in CONFIG["selected_attacks"]:
                yolo_w = CONFIG["attacks"][attack_name]["alpha"]
                eff_w = CONFIG["attacks"][attack_name]["beta"]
                nw = CONFIG["attacks"][attack_name].get("noise_weight", 0.0)

                is_joint = (yolo_w > 0 and eff_w > 0)
                boost = CONFIG.get("joint_boost", 1.0) if is_joint else 1.0

                # 决定是否生成热力图：只在第一个 batch 的第一个攻击且全局未生成时
                heatmap_path = None
                if (not global_heatmap_generated) and (attack_name == CONFIG["selected_attacks"][0]):
                    heatmap_path = str(Path(CONFIG["output_root"]) / f"gradient_orthogonal_superposition_real.png")
                    global_heatmap_generated = True

                adv_img, loss_y, loss_e, diag = attack_single_combination(
                    yolo, effdet, first_data, first_pixel_annos,
                    yolo_w, eff_w, epsilon=eps,
                    save_heatmap_path=heatmap_path,
                    joint_boost=boost,
                    noise_weight=nw
                )
                results[attack_name] = (adv_img, loss_y, loss_e)
                diagnostics_log[attack_name] = diag

                with torch.no_grad():
                    pixel_diff = (adv_img - first_data).abs().mean().item()
                logger.info(f"[{attack_name}] eps={eps} | YOLO_w={yolo_w:.1f} Eff_w={eff_w:.1f} "
                            f"| Loss_Y={loss_y:.4f} Loss_E={loss_e:.4f} | PixDiff={pixel_diff:.6f}")
                # 过程量记录
                logger.info(f"[{attack_name}] DIAG | grad_norm_y={diag['grad_norm_yolo']:.6f} "
                            f"| grad_norm_e={diag['grad_norm_eff']:.6f} | norm_ratio={diag['norm_ratio']:.4f} "
                            f"| cos_cls={diag['cosine_sim_cls']:.4f} | cos_sign={diag['cosine_sim_sign']:.4f} "
                            f"| dir_angle={diag['dir_angle_deg']:.2f}deg | comb_angle={diag['combined_sign_angle']:.2f}deg")

            # ====================== NMS 评估（第一个 batch） ======================
            print("[Eval] Running NMS on first batch...")
            clean_out, adv_outs_dict = eval_nms_on_batch(
                yolo, first_data, results,
                CONFIG["selected_attacks"]
            )
            stats = compute_detection_stats(clean_out, adv_outs_dict,
                                          CONFIG["selected_attacks"], FB)

            for attack_name in CONFIG["selected_attacks"]:
                adv_img = results[attack_name][0]
                yolo_w = CONFIG["attacks"][attack_name]["alpha"]
                eff_w = CONFIG["attacks"][attack_name]["beta"]
                s = stats[attack_name]

                if torch.cuda.is_available():
                    gpu_str = f" | GPU: {torch.cuda.memory_allocated(device)/1024**3:.1f}/{torch.cuda.memory_reserved(device)/1024**3:.1f}GB"
                else:
                    gpu_str = ""

                debug_str = (f"\n[{attack_name}] eps={eps} | YOLO_w={yolo_w:.1f} Eff_w={eff_w:.1f}{gpu_str}\n"
                             f"  [Effect] Detects: {s['clean_boxes']}->{s['adv_boxes']} | "
                             f"Conf_Drop: {s['conf_drop']:.4f} | Suppress_Rate: {s['suppression_rate']:.4f}\n"
                             f"  [Stealth] Pixel_Diff: {(adv_img - first_data).abs().mean():.6f}\n")
                logger.info(debug_str)
                print(debug_str)

                # 保存对抗样本图像
                save_subdir = results_dir / attack_name
                save_subdir.mkdir(exist_ok=True)
                for b_idx in range(FB):
                    out_np = adv_img[b_idx].detach().cpu().numpy().transpose(1, 2, 0)
                    plt.imsave(save_subdir / Path(first_img_paths[b_idx]).name, np.clip(out_np, 0, 1))

                # 可视化（原图、对抗样本、扰动）
                vis_dir = Path(CONFIG["output_root"]) / "visualizations"
                vis_dir.mkdir(exist_ok=True)
                visualize_attack_results(first_data, adv_img,
                                         [Path(p).name for p in first_img_paths],
                                         vis_dir, eps, attack_name,
                                         max_samples=CONFIG.get("vis_samples_per_attack", 2),
                                         eps_scale=255)

            # ====================== 剩余 batch 的处理（无热力图） ======================
            print("[Attack] Processing remaining batches...\n")
            with tqdm(loader, desc=f"Attacking (eps={eps})", initial=1, ncols=80) as pbar:
                for batch_idx, (data, pixel_annos_list, img_path_list) in enumerate(pbar):
                    # 跳过第一个 batch（已经处理过）
                    if batch_idx == 0:
                        continue
                    data = data.to(device)
                    B, C, h, w = data.shape
                    pixel_annos_list = [ann.to(device) for ann in pixel_annos_list]

                    # 对每个攻击独立生成
                    results = {}
                    for attack_name in CONFIG["selected_attacks"]:
                        yolo_w = CONFIG["attacks"][attack_name]["alpha"]
                        eff_w = CONFIG["attacks"][attack_name]["beta"]
                        nw = CONFIG["attacks"][attack_name].get("noise_weight", 0.0)

                        is_joint = (yolo_w > 0 and eff_w > 0)
                        boost = CONFIG.get("joint_boost", 1.0) if is_joint else 1.0

                        adv_img, loss_y, loss_e, _ = attack_single_combination(
                            yolo, effdet, data, pixel_annos_list,
                            yolo_w, eff_w, epsilon=eps,
                            save_heatmap_path=None,
                            joint_boost=boost,
                            noise_weight=nw
                        )
                        results[attack_name] = (adv_img, loss_y, loss_e)

                    # NMS 评估
                    clean_out, adv_outs_dict = eval_nms_on_batch(
                        yolo, data, results, CONFIG["selected_attacks"]
                    )
                    stats = compute_detection_stats(clean_out, adv_outs_dict,
                                                  CONFIG["selected_attacks"], B)

                    for attack_name in CONFIG["selected_attacks"]:
                        adv_img = results[attack_name][0]
                        s = stats[attack_name]

                        if torch.cuda.is_available():
                            gpu_str = f" | GPU: {torch.cuda.memory_allocated(device)/1024**3:.1f}/{torch.cuda.memory_reserved(device)/1024**3:.1f}GB"
                        else:
                            gpu_str = ""

                        debug_str = (f"\n[{attack_name}] eps={eps}{gpu_str}\n"
                                     f"  Detects: {s['clean_boxes']}->{s['adv_boxes']} | "
                                     f"Conf: {s['clean_conf']:.4f}->{s['adv_conf']:.4f} | "
                                     f"ConfDrop: {s['conf_drop']:.4f} | Suppress: {s['suppression_rate']:.4f}\n"
                                     f"  PixDiff: {(adv_img - data).abs().mean():.6f}\n")
                        logger.info(debug_str)

                        save_subdir = results_dir / attack_name
                        save_subdir.mkdir(exist_ok=True)
                        for b_idx in range(B):
                            out_np = adv_img[b_idx].detach().cpu().numpy().transpose(1, 2, 0)
                            plt.imsave(save_subdir / Path(img_path_list[b_idx]).name, np.clip(out_np, 0, 1))

        finally:
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)

    # 释放显存和内存
    del yolo, effdet
    del dataset, loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()
    print("\nGeneration completed! Memory released.")


if __name__ == "__main__":
    main()