"""
对抗样本攻击效果与隐蔽性验证脚本
"""
import os
import sys
import argparse
from pathlib import Path
import numpy as np
import torch
import cv2
import importlib.util
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'yolov9'))

from ssdd.utils.dataset import transform
from ssdd.utils.Efficientdet_model_load import load_partial_weights
from ssdd.utils.custom_dataset import CustomDataset
from efficientdet.nets.efficientdet import EfficientDetBackbone


def load_yolov9_model_class():
    YOLOV9_PATH = PROJECT_ROOT / 'yolov9'
    spec = importlib.util.spec_from_file_location(
        "models.yolo",
        str(YOLOV9_PATH / 'models' / 'yolo.py')
    )
    yolo_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(yolo_module)
    return yolo_module.Model


def load_yolov9_general_module():
    YOLOV9_PATH = PROJECT_ROOT / 'yolov9'
    general_path = YOLOV9_PATH / 'utils' / 'general.py'
    spec = importlib.util.spec_from_file_location("utils.general", str(general_path))
    general_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(general_module)
    return general_module


YOLOV9GeneralModule = load_yolov9_general_module()
non_max_suppression = YOLOV9GeneralModule.non_max_suppression


def compute_perturbation_metrics(clean_img, adv_img):
    """计算扰动的各种度量指标"""
    diff = adv_img - clean_img

    metrics = {
        'l_inf': np.max(np.abs(diff)),
        'l2': np.sqrt(np.sum(diff ** 2)),
        'l1': np.sum(np.abs(diff)),
        'l0': np.count_nonzero(diff),
        'mean': np.mean(np.abs(diff)),
        'std': np.std(diff),
    }
    return metrics


def compute_image_quality_metrics(clean_img, adv_img):
    """计算图像质量指标"""
    if isinstance(clean_img, torch.Tensor):
        clean_img = clean_img.cpu().numpy()
    if isinstance(adv_img, torch.Tensor):
        adv_img = adv_img.cpu().numpy()

    if clean_img.shape[0] == 3:
        clean_img = clean_img.transpose(1, 2, 0)
        adv_img = adv_img.transpose(1, 2, 0)

    clean_img = np.clip(clean_img, 0, 1)
    adv_img = np.clip(adv_img, 0, 1)

    mse = np.mean((clean_img - adv_img) ** 2)
    psnr = 10 * np.log10(1 / (mse + 1e-10))

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu1, mu2 = np.mean(clean_img), np.mean(adv_img)
    sigma1, sigma2 = np.std(clean_img), np.std(adv_img)
    sigma12 = np.mean((clean_img - mu1) * (adv_img - mu2))
    ssim = ((2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)) / \
           ((mu1**2 + mu2**2 + c1) * (sigma1**2 + sigma2**2 + c2))

    return {'mse': mse, 'psnr': psnr, 'ssim': ssim}


def detect_objects(model, images, conf_thres=0.25, iou_thres=0.45):
    """使用YOLOv9进行目标检测"""
    model.eval()
    with torch.no_grad():
        if isinstance(images, torch.Tensor):
            images = images.to(next(model.parameters()).device)

        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]

        results = non_max_suppression(
            outputs, conf_thres=conf_thres, iou_thres=iou_thres,
            multi_label=False, max_det=300
        )
    return results


def compute_iou(box1, box2):
    """计算两个边界框的IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area

    return inter_area / (union_area + 1e-6)


def compute_detection_metrics(clean_results, adv_results, iou_threshold=0.5):
    """计算检测相关的攻击效果指标"""
    metrics = {
        'clean_box_count': 0,
        'adv_box_count': 0,
        'clean_conf_mean': 0.0,
        'adv_conf_mean': 0.0,
        'clean_conf_max': 0.0,
        'adv_conf_max': 0.0,
        'suppression_rate': 0.0,
        'avg_conf_drop': 0.0,
    }

    clean_confs = []
    adv_confs = []

    for clean, adv in zip(clean_results, adv_results):
        if clean is not None and len(clean) > 0:
            metrics['clean_box_count'] += len(clean)
            clean_confs.extend(clean[:, 4].cpu().numpy())

        if adv is not None and len(adv) > 0:
            metrics['adv_box_count'] += len(adv)
            adv_confs.extend(adv[:, 4].cpu().numpy())

    if clean_confs:
        metrics['clean_conf_mean'] = np.mean(clean_confs)
        metrics['clean_conf_max'] = np.max(clean_confs)

    if adv_confs:
        metrics['adv_conf_mean'] = np.mean(adv_confs)
        metrics['adv_conf_max'] = np.max(adv_confs)

    if metrics['clean_box_count'] > 0:
        metrics['suppression_rate'] = 1 - metrics['adv_box_count'] / metrics['clean_box_count']

    if clean_confs and adv_confs:
        metrics['avg_conf_drop'] = metrics['clean_conf_mean'] - metrics['adv_conf_mean']

    return metrics


def visualize_comparison(clean_img, adv_img, clean_det, adv_det, save_path, img_name):
    """可视化对比图"""
    if isinstance(clean_img, torch.Tensor):
        clean_np = clean_img.cpu().numpy().transpose(1, 2, 0)
        adv_np = adv_img.cpu().numpy().transpose(1, 2, 0)
    else:
        clean_np = clean_img
        adv_np = adv_img

    clean_np = np.clip(clean_np, 0, 1)
    adv_np = np.clip(adv_np, 0, 1)

    diff = np.abs(adv_np - clean_np)
    diff_scaled = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(clean_np)
    axes[0].set_title(f'Original\n{len(clean_det) if clean_det is not None else 0} detections')
    axes[0].axis('off')

    axes[1].imshow(adv_np)
    axes[1].set_title(f'Adversarial\n{len(adv_det) if adv_det is not None else 0} detections')
    axes[1].axis('off')

    axes[2].imshow(diff_scaled)
    axes[2].set_title('Perturbation')
    axes[2].axis('off')

    diff_highlight = clean_np.copy()
    if diff_scaled.ndim == 2:
        diff_scaled_rgb = np.stack([diff_scaled] * 3, axis=-1)
    else:
        diff_scaled_rgb = diff_scaled
    mask = diff_scaled_rgb.max(axis=2) > 0.1
    diff_highlight[mask] = [1, 0, 0]
    axes[3].imshow(diff_highlight)
    axes[3].set_title('Perturbation Highlight')
    axes[3].axis('off')

    plt.suptitle(f'Attack Test: {img_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def evaluate_adversarial_samples(args):
    """评估对抗样本"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 加载模型
    print("Loading YOLOv9 model...")
    yolo = load_yolov9_model_class()(
        str(PROJECT_ROOT / 'yolov9' / 'models/detect/yolov9-c.yaml'),
        ch=3, nc=1
    ).to(device)

    if os.path.exists(args.yolov9_weights):
        ckpt = torch.load(args.yolov9_weights, map_location=device, weights_only=False)
        yolo.load_state_dict(
            ckpt['model'].float().state_dict() if 'model' in ckpt else ckpt,
            strict=False
        )
    yolo.eval()

    print("Loading EfficientDet model...")
    effdet = EfficientDetBackbone(num_classes=1, phi=0, pretrained=False).to(device)
    if os.path.exists(args.effdet_weights):
        load_partial_weights(effdet, args.effdet_weights)
    effdet.eval()

    # 准备数据
    if os.path.isdir(args.adv_dir):
        dataset = CustomDataset(args.adv_dir, args.adv_dir, transform=None)
    else:
        dataset = CustomDataset(os.path.dirname(args.adv_dir), os.path.dirname(args.adv_dir), transform=None)
        dataset.img_names = [os.path.basename(args.adv_dir)]

    results_list = []

    print(f"\nEvaluating {len(dataset)} samples...")

    for idx in tqdm(range(len(dataset)), desc="Evaluating"):
        img_name = dataset.img_names[idx]
        clean_path = os.path.join(args.clean_dir, img_name)
        adv_path = os.path.join(args.adv_dir, img_name)

        if not os.path.exists(clean_path) or not os.path.exists(adv_path):
            print(f"Skipping {img_name} - file not found")
            continue

        # 加载图像
        clean_img_pil = Image.open(clean_path).convert('RGB')
        adv_img_pil = Image.open(adv_path).convert('RGB')

        w, h = clean_img_pil.size
        target_size = 640
        clean_tensor = transform(clean_img_pil).unsqueeze(0).to(device)
        adv_tensor = transform(adv_img_pil).unsqueeze(0).to(device)

        # 检测
        clean_det = detect_objects(yolo, clean_tensor, args.conf_thres, args.iou_thres)[0]
        adv_det = detect_objects(yolo, adv_tensor, args.conf_thres, args.iou_thres)[0]

        # 计算指标
        perturb_metrics = compute_perturbation_metrics(
            clean_tensor[0].cpu().numpy(),
            adv_tensor[0].cpu().numpy()
        )
        quality_metrics = compute_image_quality_metrics(
            clean_tensor[0].cpu().numpy(),
            adv_tensor[0].cpu().numpy()
        )
        detection_metrics = compute_detection_metrics([clean_det], [adv_det])

        results = {
            'image': img_name,
            **perturb_metrics,
            **quality_metrics,
            **detection_metrics,
        }
        results_list.append(results)

        # 可视化
        if args.save_visualization:
            vis_dir = Path(args.output_dir) / 'visualizations'
            vis_dir.mkdir(parents=True, exist_ok=True)
            visualize_comparison(
                clean_tensor[0], adv_tensor[0],
                clean_det, adv_det,
                vis_dir / f'compare_{img_name}.png',
                img_name
            )

    # 保存结果
    if not results_list:
        print("\n" + "=" * 60)
        print("ERROR: No valid samples found!")
        print("=" * 60)
        print(f"Clean dir: {args.clean_dir}")
        print(f"Adv dir: {args.adv_dir}")
        print(f"Images found in dataset: {dataset.img_names}")
        print("\nPlease check that both directories contain the same images.")
        print("=" * 60)
        return None

    df = pd.DataFrame(results_list)
    summary_path = Path(args.output_dir) / 'evaluation_summary.csv'
    df.to_csv(summary_path, index=False)

    # 打印统计
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print("\n--- Stealthiness Metrics ---")
    print(f"L-inf:    {df['l_inf'].mean():.6f} ± {df['l_inf'].std():.6f}")
    print(f"L2:       {df['l2'].mean():.6f} ± {df['l2'].std():.6f}")
    print(f"PSNR:     {df['psnr'].mean():.2f} dB ± {df['psnr'].std():.2f}")
    print(f"SSIM:     {df['ssim'].mean():.4f} ± {df['ssim'].std():.4f}")

    print("\n--- Attack Effectiveness ---")
    print(f"Detection Suppression Rate: {df['suppression_rate'].mean()*100:.1f}% ± {df['suppression_rate'].std()*100:.1f}%")
    print(f"Avg Confidence Drop:        {df['avg_conf_drop'].mean():.4f} ± {df['avg_conf_drop'].std():.4f}")
    print(f"Clean Box Count:            {df['clean_box_count'].mean():.1f} ± {df['clean_box_count'].std():.1f}")
    print(f"Adv Box Count:              {df['adv_box_count'].mean():.1f} ± {df['adv_box_count'].std():.1f}")

    print(f"\nResults saved to: {summary_path}")
    print("=" * 60)

    return df


def evaluate_all_attacks(args):
    """评估所有攻击类型并汇总"""
    attack_types = ['OnlyEff', 'OnlyYOLOv9', 'Half', 'MoreYOLOv9', 'MoreEff']
    base_adv_dir = Path(args.adv_dir) / 'epsilon_16_255_output_FGSM'
    all_results = []

    for attack_type in attack_types:
        adv_dir = base_adv_dir / attack_type
        if not adv_dir.exists():
            print(f"[WARNING] Directory not found: {adv_dir}")
            continue

        print(f"\n{'='*60}")
        print(f"Evaluating: {attack_type}")
        print('='*60)

        output_dir = Path(args.output_dir) / attack_type
        modified_args = argparse.Namespace(
            clean_dir=args.clean_dir,
            adv_dir=str(adv_dir),
            output_dir=str(output_dir),
            yolov9_weights=args.yolov9_weights,
            effdet_weights=args.effdet_weights,
            conf_thres=args.conf_thres,
            iou_thres=args.iou_thres,
            save_visualization=args.save_visualization
        )

        result_df = evaluate_adversarial_samples(modified_args)
        if result_df is not None:
            result_df['attack_type'] = attack_type
            all_results.append(result_df)

    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)
        combined_path = Path(args.output_dir) / 'combined_summary.csv'
        combined_df.to_csv(combined_path, index=False)

        summary_rows = []
        for attack_type in attack_types:
            attack_df = combined_df[combined_df['attack_type'] == attack_type]
            if len(attack_df) > 0:
                summary_rows.append({
                    'Attack': attack_type,
                    'L-inf': f"{attack_df['l_inf'].mean():.6f} ± {attack_df['l_inf'].std():.6f}",
                    'L2': f"{attack_df['l2'].mean():.6f} ± {attack_df['l2'].std():.6f}",
                    'PSNR (dB)': f"{attack_df['psnr'].mean():.2f} ± {attack_df['psnr'].std():.2f}",
                    'SSIM': f"{attack_df['ssim'].mean():.4f} ± {attack_df['ssim'].std():.4f}",
                    'Suppress Rate (%)': f"{attack_df['suppression_rate'].mean()*100:.1f} ± {attack_df['suppression_rate'].std()*100:.1f}",
                    'Conf Drop': f"{attack_df['avg_conf_drop'].mean():.4f} ± {attack_df['avg_conf_drop'].std():.4f}",
                    'Clean Boxes': f"{attack_df['clean_box_count'].mean():.1f}",
                    'Adv Boxes': f"{attack_df['adv_box_count'].mean():.1f}",
                })

        summary_df = pd.DataFrame(summary_rows)
        summary_table_path = Path(args.output_dir) / 'attack_comparison_table.csv'
        summary_df.to_csv(summary_table_path, index=False)

        print("\n" + "="*100)
        print(" " * 30 + "COMBINED EVALUATION SUMMARY - ALL ATTACKS")
        print("="*100)
        print(f"\n{'Attack':<15} {'L-inf':<18} {'L2':<18} {'PSNR (dB)':<15} {'SSIM':<12} {'Suppress %':<15} {'Conf Drop':<12}")
        print("-" * 100)
        for _, row in summary_df.iterrows():
            print(f"{row['Attack']:<15} {row['L-inf']:<18} {row['L2']:<18} {row['PSNR (dB)']:<15} {row['SSIM']:<12} {row['Suppress Rate (%)']:<15} {row['Conf Drop']:<12}")
        print("="*100)

        print(f"\nAll results saved to:")
        print(f"  - Detailed CSV: {combined_path}")
        print(f"  - Summary Table: {summary_table_path}")
        print("="*100)

    return combined_df if all_results else None


def main():
    parser = argparse.ArgumentParser(description='评估对抗样本的攻击性和隐蔽性')
    parser.add_argument('--clean_dir', type=str, required=True,
                        help='原始图像目录')
    parser.add_argument('--adv_dir', type=str, required=True,
                        help='对抗样本目录')
    parser.add_argument('--output_dir', type=str, default='./eval_results',
                        help='结果输出目录')
    parser.add_argument('--yolov9_weights', type=str,
                        default=str(PROJECT_ROOT / 'yolov9/runs/train/SSDD/weights/best.pt'),
                        help='YOLOv9权重路径')
    parser.add_argument('--effdet_weights', type=str,
                        default=r'D:\Official-SSDD-OPEN\Yet-Another-EfficientDet-Pytorch\logs\ssdd\efficientdet-d0_best.pth',
                        help='EfficientDet权重路径')
    parser.add_argument('--conf_thres', type=float, default=0.25,
                        help='置信度阈值')
    parser.add_argument('--iou_thres', type=float, default=0.45,
                        help='NMS IoU阈值')
    parser.add_argument('--save_visualization', action='store_true',
                        help='保存可视化对比图')
    parser.add_argument('--all_attacks', action='store_true',
                        help='评估所有攻击类型(OnlyEff, OnlyYOLOv9, Half, MoreYOLOv9, MoreEff)')

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.all_attacks:
        evaluate_all_attacks(args)
    else:
        evaluate_adversarial_samples(args)

    print("\nEvaluation completed!")


if __name__ == '__main__':
    main()
