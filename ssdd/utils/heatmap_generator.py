import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def generate_gradient_heatmap(grad_yolo, grad_eff, save_path, yolo_weight=0.5, eff_weight=0.5):
    """
    生成梯度热力图可视化。

    参数：
        grad_yolo: YOLOv9 模型的梯度，shape (H, W)
        grad_eff: EfficientDet 模型的梯度，shape (H, W)
        save_path: 热力图保存路径
        yolo_weight: YOLOv9 梯度权重 (默认 0.5)
        eff_weight: EfficientDet 梯度权重 (默认 0.5)
    """
    yolo_map = grad_yolo.astype(np.float64)
    eff_map = grad_eff.astype(np.float64)

    yolo_min, yolo_max = yolo_map.min(), yolo_map.max()
    yolo_map = (yolo_map - yolo_min) / (yolo_max - yolo_min + 1e-8)

    eff_min, eff_max = eff_map.min(), eff_map.max()
    eff_map = (eff_map - eff_min) / (eff_max - eff_min + 1e-8)

    combined_map = yolo_weight * yolo_map + eff_weight * eff_map

    plot_size = (100, 100)
    y_smooth = cv2.GaussianBlur(cv2.resize(yolo_map, plot_size), (5, 5), 0)
    e_smooth = cv2.GaussianBlur(cv2.resize(eff_map, plot_size), (5, 5), 0)
    c_smooth = yolo_weight * y_smooth + eff_weight * e_smooth

    x_grid = np.linspace(0, plot_size[0], plot_size[0])
    y_grid = np.linspace(0, plot_size[1], plot_size[1])
    X, Y = np.meshgrid(x_grid, y_grid)

    fig = plt.figure(figsize=(18, 10))
    for ax_idx, title, surf_data in [
        (1, 'YOLOv9 Grad (Global Context)', yolo_map),
        (2, 'EfficientDet Grad (Local Edges)', eff_map),
        (3, rf'Shift-FGSM Combined ($\alpha={yolo_weight}$, $\beta={eff_weight}$)', combined_map),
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
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_heatmap_from_gradients(grad_yolo, grad_eff, save_path):
    """
    简化版热力图生成函数。

    参数：
        grad_yolo: YOLOv9 梯度 numpy array 或 tensor
        grad_eff: EfficientDet 梯度 numpy array 或 tensor
        save_path: 保存路径
    """
    if hasattr(grad_yolo, 'numpy'):
        grad_yolo = grad_yolo.detach().cpu().numpy()
    if hasattr(grad_eff, 'numpy'):
        grad_eff = grad_eff.detach().cpu().numpy()

    yolo_map = np.mean(np.abs(grad_yolo), axis=1)
    eff_map = np.mean(np.abs(grad_eff), axis=1)

    if len(yolo_map.shape) > 2:
        yolo_map = yolo_map[0]
    if len(eff_map.shape) > 2:
        eff_map = eff_map[0]

    yolo_map = yolo_map.astype(np.float64)
    eff_map = eff_map.astype(np.float64)

    yolo_norm = (yolo_map - yolo_map.min()) / (yolo_map.max() - yolo_map.min() + 1e-8)
    eff_norm = (eff_map - eff_map.min()) / (eff_map.max() - eff_map.min() + 1e-8)
    combined = 0.5 * yolo_norm + 0.5 * eff_norm

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, data, title in zip(axes, [yolo_norm, eff_norm, combined],
                                ['YOLOv9', 'EfficientDet', 'Combined']):
        ax.imshow(data, cmap='jet')
        ax.set_title(title)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
