import os
import sys
import logging
import importlib.util
import yaml
import glob
import shutil
import pandas as pd
import cv2
from pathlib import Path

# --- 设置项目根目录为 PYTHONPATH ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'yolov9'))

from ssdd.utils.dataset import transform
from ssdd.utils.Efficientdet_model_load import load_partial_weights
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
    "output_root": r"F:\FGSM\output",
    "attack_method": "FGSM",
    "batch_size": 4,
    "epsilons": ['16/255'],
    "num_iter": 10,
    "mi_decay": 1,
    "attacks": {
        "OnlyEff": {"alpha": 0, "beta": 1},
        "OnlyYOLOv9": {"alpha": 1, "beta": 0},
        "Half": {"alpha": 0.5, "beta": 0.5},
        "MoreYOLOv9": {"alpha": 0.7, "beta": 0.3},
        "MoreEff": {"alpha": 0.3, "beta": 0.7}
    },
    "selected_attacks": ["OnlyEff", "OnlyYOLOv9", "Half", "MoreYOLOv9", "MoreEff"],
    "vis_samples_per_attack": 2,
    "warmup_iters": 3,
}


class CustomDataset(Dataset):
    def __init__(self, img_dir, label_dir, transform=None):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transform = transform
        self.img_names = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_path = os.path.join(self.label_dir, os.path.splitext(img_name)[0] + ".txt")
        image = Image.open(img_path).convert("RGB")
        w, h = image.size
        if self.transform:
            image = self.transform(image)
            _, th, tw = image.shape
        else:
            tw, th = w, h
        annotations = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        xc, yc, bw, bh = map(float, parts[1:5])
                        x1 = (xc - bw / 2) * tw
                        y1 = (yc - bh / 2) * th
                        x2 = (xc + bw / 2) * tw
                        y2 = (yc + bh / 2) * th
                        annotations.append([x1, y1, x2, y2, cls])
        annotations = np.array(annotations, dtype=np.float32) if annotations else np.zeros((0, 5), dtype=np.float32)
        return image, torch.as_tensor(annotations, dtype=torch.float32), img_path


def extract_yolo_cls_logits(node):
    res = []
    if isinstance(node, torch.Tensor):
        if node.dim() in [3, 4] and node.shape[1] > 4:
            res.append(node[..., -1].reshape(node.size(0), -1))
    elif isinstance(node, (list, tuple)):
        for child in node:
            res.extend(extract_yolo_cls_logits(child))
    return res


# ====================== 修改点 1：独立攻击函数（每个权重组合单独迭代） ======================
def attack_single_combination(model_yolo, model_eff, data, pixel_annos_list,
                              yolo_weight, eff_weight, epsilon, num_iter, decay,
                              method="MI-FGSM", xi=1e-8, save_heatmap_path=None):
    """
    为单个权重组合生成对抗样本。
    参数：
        data: 原始图像 tensor，范围 [0,1]，shape (B, C, H, W)
        yolo_weight, eff_weight: 梯度组合权重
        epsilon: 扰动幅度，支持 '16/255' 或 float
        save_heatmap_path: 若非 None，则在第一次迭代时保存梯度热力图
    返回：
        adv_images, loss_yolo, loss_eff
    """
    adv_images = data.clone().detach().to(data.device)
    momentum = torch.zeros_like(data).to(data.device)
    iterations = 1 if method.upper() == "FGSM" else num_iter

    # 解析 epsilon
    if isinstance(epsilon, str):
        if '/' in epsilon:
            num, den = epsilon.split('/')
            parsed_epsilon = float(num) / float(den)
        else:
            parsed_epsilon = float(epsilon)
    else:
        parsed_epsilon = float(epsilon)
    alpha_step = parsed_epsilon / iterations

    heatmap_drawn = False

    for i in range(iterations):
        adv_images.requires_grad = True

        # YOLOv9 梯度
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

        # EfficientDet 梯度
        model_eff.zero_grad()
        eff_outputs = model_eff(adv_images)
        features, regression, classification, anchors = eff_outputs
        cls_flat = classification.flatten(1)
        k = max(1, cls_flat.numel() // 16)
        topk_scores, _ = cls_flat.topk(k, dim=1)
        loss_eff = topk_scores.mean()
        grad_eff = torch.autograd.grad(loss_eff, adv_images, allow_unused=True)[0]
        if grad_eff is None:
            grad_eff = torch.zeros_like(adv_images)

        # 可选：保存热力图（仅第一次迭代且路径存在）
        if not heatmap_drawn and save_heatmap_path is not None:
            # 生成热力图（复用原代码逻辑）
            with torch.no_grad():
                yolo_map = torch.mean(torch.abs(grad_yolo), dim=1)[0].cpu().numpy()
                eff_map = torch.mean(torch.abs(grad_eff), dim=1)[0].cpu().numpy()
                yolo_map = (yolo_map - yolo_map.min()) / (yolo_map.max() - yolo_map.min() + 1e-8)
                eff_map = (eff_map - eff_map.min()) / (eff_map.max() - eff_map.min() + 1e-8)
                combined_map = 0.5 * yolo_map + 0.5 * eff_map
                plot_size = (100, 100)
                y_smooth = cv2.GaussianBlur(cv2.resize(yolo_map, plot_size), (5, 5), 0)
                e_smooth = cv2.GaussianBlur(cv2.resize(eff_map, plot_size), (5, 5), 0)
                c_smooth = 0.5 * y_smooth + 0.5 * e_smooth
                x_grid = np.linspace(0, plot_size[0], plot_size[0])
                y_grid = np.linspace(0, plot_size[1], plot_size[1])
                X, Y = np.meshgrid(x_grid, y_grid)
                fig = plt.figure(figsize=(18, 10))
                for ax_idx, title, surf_data in [
                    (1, 'YOLOv9 Grad (Global Context)', yolo_map),
                    (2, 'EfficientDet Grad (Local Edges)', eff_map),
                    (3, r'Shift-FGSM Combined ($\alpha=0.5$, $\beta=0.5$)', combined_map),
                    (4, 'YOLOv9 3D Profile', y_smooth),
                    (5, 'EfficientDet 3D Profile', e_smooth),
                    (6, 'Orthogonal Superposition (Real Data)', c_smooth),
                ]:
                    ax = fig.add_subplot(2, 3, ax_idx, projection='3d' if ax_idx >= 4 else None)
                    if ax_idx >= 4:
                        ax.plot_surface(X, Y, surf_data, cmap='jet', edgecolor='none', alpha=0.9)
                        ax.set_zlim(0, 1)
                    else:
                        ax.imshow(surf_data, cmap='jet')
                        ax.axis('off')
                    ax.set_title(title, fontsize=14)
                plt.tight_layout()
                plt.savefig(save_heatmap_path, dpi=300, bbox_inches='tight')
                plt.close()
                heatmap_drawn = True

        # L2 归一化
        def l2_normalize(g):
            norm = torch.norm(g.view(g.shape[0], -1), p=2, dim=1).view(-1, 1, 1, 1) + xi
            return g / norm

        g1 = l2_normalize(grad_yolo)
        g2 = l2_normalize(grad_eff)
        combined_grad = yolo_weight * g1 + eff_weight * g2

        if method.upper() == "MI-FGSM":
            grad_norm = torch.mean(torch.abs(combined_grad), dim=(1, 2, 3), keepdim=True) + xi
            momentum = decay * momentum + combined_grad / grad_norm
            update_dir = momentum.sign()
        else:
            update_dir = combined_grad.sign()

        adv_images = adv_images.detach() + alpha_step * update_dir
        adv_images = torch.clamp(adv_images, 0, 1)

    return adv_images, loss_yolo.detach(), loss_eff.detach()


# ====================== 可视化函数 ======================
def visualize_attack_results(clean_imgs, adv_imgs, img_names, save_dir,
                             epsilon_str, attack_name, max_samples=2, eps_scale=255):
    clean_np = clean_imgs.detach().cpu().numpy()
    adv_np = adv_imgs.detach().cpu().numpy()
    perturbation = adv_np - clean_np

    n_samples = min(max_samples, clean_np.shape[0])
    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))

    if n_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(n_samples):
        axes[i, 0].imshow(clean_np[i].transpose(1, 2, 0))
        axes[i, 0].set_title(f"Original: {img_names[i]}", fontsize=10)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(adv_np[i].transpose(1, 2, 0))
        axes[i, 1].set_title(f"Adversarial: {attack_name}", fontsize=10)
        axes[i, 1].axis("off")

        pert_vis = (perturbation[i].transpose(1, 2, 0) * eps_scale).clip(0, 255).astype(np.uint8)
        axes[i, 2].imshow(pert_vis, cmap="gray")
        axes[i, 2].set_title("Perturbation", fontsize=10)
        axes[i, 2].axis("off")

    plt.suptitle(f"Attack: {attack_name} | Epsilon: {epsilon_str}", fontsize=12, fontweight="bold")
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

    attack_method = CONFIG.get("attack_method", "FGSM").upper()

    # 全局控制：只生成一次热力图
    global_heatmap_generated = False

    for eps in CONFIG["epsilons"]:
        results_dir = Path(CONFIG["output_root"]) / f"epsilon_{eps.replace('/', '_')}_output_{attack_method}"
        results_dir.mkdir(parents=True, exist_ok=True)
        log_file = results_dir / "attack_debug_log.txt"

        logger = logging.getLogger(f"attack_{eps}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        fh.setLevel(logging.INFO)
        logger.addHandler(fh)

        logger.info(f"Attack Debug Log - eps={eps} - method={attack_method}\n" + "=" * 80 + "\n")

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
            FB, FC, FH, FW = first_data.shape
            first_pixel_annos = [ann.to(device) for ann in first_pixel_annos]

            # ====================== 修改点 2：对每个攻击独立生成对抗样本 ======================
            results = {}
            for attack_name in CONFIG["selected_attacks"]:
                yolo_w = CONFIG["attacks"][attack_name]["alpha"]
                eff_w = CONFIG["attacks"][attack_name]["beta"]

                # 决定是否生成热力图：只在第一个 batch 的第一个攻击且全局未生成时
                heatmap_path = None
                if (not global_heatmap_generated) and (attack_name == CONFIG["selected_attacks"][0]):
                    heatmap_path = str(Path(CONFIG["output_root"]) / f"gradient_orthogonal_superposition_real.png")
                    global_heatmap_generated = True

                adv_img, loss_y, loss_e = attack_single_combination(
                    yolo, effdet, first_data, first_pixel_annos,
                    yolo_w, eff_w, epsilon=eps, num_iter=CONFIG["num_iter"],
                    decay=CONFIG["mi_decay"], method=attack_method,
                    save_heatmap_path=heatmap_path
                )
                results[attack_name] = (adv_img, loss_y, loss_e)

                # 可选：计算诊断指标（余弦相似度、梯度范数等）需要梯度的值，这里简化，只记录最终损失
                # 若需要，可以在攻击函数内部返回梯度统计量，但为了保持简洁，此处仅用损失作为参考
                with torch.no_grad():
                    pixel_diff = (adv_img - first_data).abs().mean().item()
                logger.info(f"[{attack_name}] eps={eps} | YOLO_w={yolo_w:.1f} Eff_w={eff_w:.1f} "
                            f"| Loss_Y={loss_y:.4f} Loss_E={loss_e:.4f} | PixDiff={pixel_diff:.6f}")

            # 评估 NMS 效果（仅用于第一个 batch）
            print("[Eval] Running NMS on first batch...")
            yolo.eval()
            with torch.no_grad():
                clean_preds = yolo(first_data)
                if isinstance(clean_preds, tuple):
                    clean_preds = clean_preds[0]
                clean_out = non_max_suppression(clean_preds, conf_thres=0.25, iou_thres=0.45,
                                                multi_label=False, max_det=300)

                # 批量处理所有攻击的对抗样本
                all_adv = torch.stack([results[name][0] for name in CONFIG["selected_attacks"]])
                all_adv_flat = all_adv.view(len(CONFIG["selected_attacks"]) * FB, FC, FH, FW)
                all_preds = yolo(all_adv_flat)
                if isinstance(all_preds, tuple):
                    all_preds = all_preds[0]
                all_out = non_max_suppression(all_preds, conf_thres=0.25, iou_thres=0.45,
                                              multi_label=False, max_det=300)
                adv_outs = [all_out[i * FB:(i + 1) * FB] for i in range(len(CONFIG["selected_attacks"]))]

            for idx, attack_name in enumerate(CONFIG["selected_attacks"]):
                adv_img = results[attack_name][0]
                yolo_w = CONFIG["attacks"][attack_name]["alpha"]
                eff_w = CONFIG["attacks"][attack_name]["beta"]

                c_boxes = sum(len(det) for det in (clean_out[i] for i in range(FB)) if det is not None)
                a_boxes = sum(len(det) for det in adv_outs[idx] if det is not None)
                c_confs = [det[:, 4].max().item() for det in clean_out if det is not None and len(det) > 0]
                a_confs = [det[:, 4].max().item() for det in adv_outs[idx] if det is not None and len(det) > 0]
                c_conf = sum(c_confs) / len(c_confs) if c_confs else 0.0
                a_conf = sum(a_confs) / len(a_confs) if a_confs else 0.0

                if torch.cuda.is_available():
                    gpu_str = f" | GPU: {torch.cuda.memory_allocated(device)/1024**3:.1f}/{torch.cuda.memory_reserved(device)/1024**3:.1f}GB"
                else:
                    gpu_str = ""

                debug_str = f"\n[{attack_name}] eps={eps} | YOLO_w={yolo_w:.1f} Eff_w={eff_w:.1f}{gpu_str}\n"
                debug_str += f"  [Effect] Detects: {c_boxes}->{a_boxes} | Conf_Drop: {c_conf - a_conf:.4f}\n"
                debug_str += f"  [Stealth] Pixel_Diff: {(adv_img - first_data).abs().mean():.6f}\n"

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

            # ====================== 剩余 batch 的处理（独立攻击，无热力图） ======================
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
                        adv_img, loss_y, loss_e = attack_single_combination(
                            yolo, effdet, data, pixel_annos_list,
                            yolo_w, eff_w, epsilon=eps, num_iter=CONFIG["num_iter"],
                            decay=CONFIG["mi_decay"], method=attack_method,
                            save_heatmap_path=None   # 不再生成热力图
                        )
                        results[attack_name] = (adv_img, loss_y, loss_e)

                    # 评估 NMS (批量)
                    yolo.eval()
                    with torch.no_grad():
                        clean_preds = yolo(data)
                        if isinstance(clean_preds, tuple):
                            clean_preds = clean_preds[0]
                        clean_out = non_max_suppression(clean_preds, conf_thres=0.25, iou_thres=0.45,
                                                        multi_label=False, max_det=300)

                        all_adv = torch.stack([results[name][0] for name in CONFIG["selected_attacks"]])
                        all_adv_flat = all_adv.view(len(CONFIG["selected_attacks"]) * B, C, h, w)
                        all_preds = yolo(all_adv_flat)
                        if isinstance(all_preds, tuple):
                            all_preds = all_preds[0]
                        all_out = non_max_suppression(all_preds, conf_thres=0.25, iou_thres=0.45,
                                                      multi_label=False, max_det=300)
                        adv_outs = [all_out[i * B:(i + 1) * B] for i in range(len(CONFIG["selected_attacks"]))]

                    for idx, attack_name in enumerate(CONFIG["selected_attacks"]):
                        adv_img = results[attack_name][0]
                        c_boxes = sum(len(det) for det in (clean_out[i] for i in range(B)) if det is not None)
                        a_boxes = sum(len(det) for det in adv_outs[idx] if det is not None)
                        c_confs = [det[:, 4].max().item() for det in clean_out if det is not None and len(det) > 0]
                        a_confs = [det[:, 4].max().item() for det in adv_outs[idx] if det is not None and len(det) > 0]
                        c_conf = sum(c_confs) / len(c_confs) if c_confs else 0.0
                        a_conf = sum(a_confs) / len(a_confs) if a_confs else 0.0

                        if torch.cuda.is_available():
                            gpu_str = f" | GPU: {torch.cuda.memory_allocated(device)/1024**3:.1f}/{torch.cuda.memory_reserved(device)/1024**3:.1f}GB"
                        else:
                            gpu_str = ""

                        debug_str = f"\n[{attack_name}] eps={eps}{gpu_str}\n"
                        debug_str += f"  Detects: {c_boxes}->{a_boxes} | Conf: {c_conf:.4f}->{a_conf:.4f}\n"
                        debug_str += f"  PixDiff: {(adv_img - data).abs().mean():.6f}\n"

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