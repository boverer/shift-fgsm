import os
import sys

# Add the project root to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from ssdd.utils.dataset import transform
from ssdd.utils.Efficientdet_model_load import load_partial_weights
from efficientdet.nets.efficientdet import EfficientDetBackbone
from efficientdet.nets.efficientdet_training import FocalLoss


# ------------------------------ Dataset ---------------------------------------------------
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

        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(self.label_dir, label_name)

        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        if self.transform:
            image = self.transform(image)

        annotations = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        xc, yc, bw, bh = map(float, parts[1:5])
                        x1 = (xc - bw/2) * w
                        y1 = (yc - bh/2) * h
                        x2 = (xc + bw/2) * w
                        y2 = (yc + bh/2) * h
                        annotations.append([x1, y1, x2, y2, cls])

        if len(annotations) == 0:
            annotations = np.zeros((0, 5), dtype=np.float32)
        else:
            annotations = np.array(annotations, dtype=np.float32)

        annotations = torch.tensor(annotations, dtype=torch.float32)

        return image, annotations, img_path


# ------------------------------ 配置区 ---------------------------------------------------
CONFIG = {
    "image_dir": r"C:\Users\Administrator\Desktop\FGSM\data\coco\images\val2017",
    "label_dir": r"C:\Users\Administrator\Desktop\FGSM\data\coco\labels\val2017",
    "yolo_weights": r"C:\Users\Administrator\Desktop\FGSM\runs\detect\train12\weights\best.pt",
    "effdet_weights": r"D:\Yet-Another-EfficientDet-Pytorch\logs\data0\efficientdet-d2_19_4500.pth",
    "output_root": r"D:\Official-SSDD-OPEN\AdversialExample",
    "batch_size": 1,
    "epsilons": [0.4],
    "seed": 42,
    "attacks": {
        "OnlyEff": {"alpha": 0, "beta": 1},
        "OnlyYolo": {"alpha": 1, "beta": 0},
        "Half": {"alpha": 0.5, "beta": 0.5},
        "MoreYolo": {"alpha": 0.7, "beta": 0.3},
        "MoreEff": {"alpha": 0.3, "beta": 0.7}
    },
    "selected_attacks": ["OnlyEff", "OnlyYolo", "Half", "MoreYolo", "MoreEff"],  # Select attacks to run
}
# ----------------------------------------------------------------------------------------
def get_majority_cls(annotations: torch.Tensor):
    if annotations.ndim == 3:
        ann = annotations[0]
    elif annotations.ndim == 2:
        ann = annotations
    else:
        return None
    if ann.shape[0] == 0:
        return None
    cls = ann[:, -1].detach().cpu().numpy().astype(int)
    values, counts = np.unique(cls, return_counts=True)
    return int(values[np.argmax(counts)])


# FGSM攻击
def fgsm_attack_dual_networks(image, epsilon, data_grad1, data_grad2, alpha=1.0, beta=0.0):
    epsilon = float(epsilon)

    def safe_norm(g):
        n = g.norm(p=2)
        return g / (n + 1e-12)

    g1 = safe_norm(data_grad1)
    g2 = safe_norm(data_grad2)
    combined_grad = alpha * g1 + beta * g2
    perturb = epsilon * combined_grad.sign()
    perturbed_image = torch.clamp(image + perturb, 0, 1)
    return perturbed_image


def model2out(model, data):
    prev_mode = model.model.training
    model.model.train()
    try:
        with torch.enable_grad():
            raw_outputs = model.model(data)
            scalar_loss = raw_outputs[0].mean()
    finally:
        model.model.train(prev_mode)

    results = model(data)[0]
    if results.probs is not None and len(results.probs) > 0:
        pred = results.probs.argmax().item()
    elif results.boxes is not None and len(results.boxes) > 0:
        cls = results.boxes.cls.detach().cpu().numpy().astype(int)
        values, counts = np.unique(cls, return_counts=True)
        pred = int(values[np.argmax(counts)])
    else:
        pred = None
    return scalar_loss, pred


# EfficientDet 输出 + focal loss
focal_loss_fn = FocalLoss()

def Effdet2out(model, data, annotations=None):
    features, regression, classification, anchors = model(data)

    if annotations is not None and annotations.shape[0] > 0:
        loss_tuple = focal_loss_fn(classification, regression, anchors, annotations)
        if isinstance(loss_tuple, (tuple, list)):
            scalar_loss = sum(loss_tuple)
        else:
            scalar_loss = loss_tuple
    else:
        scalar_loss = classification.sigmoid().mean()

    per_class_scores = classification.sigmoid().max(dim=1).values
    pred = per_class_scores.argmax(dim=-1)
    return scalar_loss, pred.squeeze()



def model_grad(model1, model2, data, annotations):
    data.grad = None
    model1.zero_grad()
    model2.zero_grad()

    # YOLO 梯度
    loss1_scalar, _ = model2out(model1, data)
    loss1_scalar.backward(retain_graph=True)
    data_grad1 = data.grad.data.clone()
    data.grad.zero_()

    # EfficientDet 梯度
    loss2_scalar, _ = Effdet2out(model2, data, annotations)
    loss2_scalar.backward()
    data_grad2 = data.grad.data.clone()
    data.grad.zero_()

    return data_grad1, data_grad2


def test(Yolov11, Efficient, device, test_loader, epsilon):
    adv_examples = []
    eps_dir = os.path.join(CONFIG["output_root"], f"epsilon_{epsilon}_output")
    os.makedirs(eps_dir, exist_ok=True)
    
    # Initialize counters for warnings
    no_annotation_count = 0
    yolo_no_pred_count = 0
    yolo_failed_count = 0
    effdet_failed_count = 0
    grad_failed_count = 0
    
    # Disable YOLO verbose logging
    original_verbose = getattr(Yolov11.model, 'verbose', None)
    Yolov11.model.verbose = False

    with tqdm(test_loader, desc=f"Epsilon {epsilon}", unit="img") as pbar:
        for idx, (data, annotations, img_path) in enumerate(pbar):
            # Handle batch size > 1 case
            if isinstance(img_path, (list, tuple)):
                img_path = img_path[0]

            data = data.to(device)
            annotations = annotations.to(device)
            data.requires_grad = True
            
            # Get base filename for logging
            base_name = os.path.basename(img_path)
            
            # Handle missing annotations
            if (annotations.ndim == 2 and annotations.shape[0] == 0) or \
               (annotations.ndim == 3 and annotations.shape[1] == 0):
                no_annotation_count += 1
                annotations = torch.zeros((0, 5), dtype=torch.float32).to(device)

            # YOLO initial prediction
            try:
                with torch.no_grad():
                    results1 = Yolov11(data)[0]
                if results1.probs is not None and len(results1.probs) > 0:
                    init_pred1 = results1.probs.argmax().item()
                elif results1.boxes is not None and len(results1.boxes) > 0:
                    cls = results1.boxes.cls.detach().cpu().numpy().astype(int)
                    values, counts = np.unique(cls, return_counts=True)
                    init_pred1 = int(values[np.argmax(counts)])
                else:
                    yolo_no_pred_count += 1
                    init_pred1 = None
            except Exception as e:
                yolo_failed_count += 1
                init_pred1 = None

            # EfficientDet initial prediction
            try:
                with torch.no_grad():
                    _, init_pred2_tensor = Effdet2out(Efficient, data, annotations)
                init_pred2 = int(init_pred2_tensor.item())
            except Exception as e:
                effdet_failed_count += 1
                init_pred2 = None

            # Calculate gradients
            try:
                data_grad_yolov11, data_grad_Efficient = model_grad(Yolov11, Efficient, data, annotations)
            except Exception as e:
                grad_failed_count += 1
                data_grad_yolov11 = torch.randn_like(data)
                data_grad_Efficient = torch.randn_like(data)

            # Generate selected adversarial examples
            saved_paths = []
            for attack_name in CONFIG["selected_attacks"]:
                attack_params = CONFIG["attacks"][attack_name]
                alpha = attack_params["alpha"]
                beta = attack_params["beta"]

                subdir = os.path.join(eps_dir, attack_name)
                os.makedirs(subdir, exist_ok=True)

                perturbed_data = fgsm_attack_dual_networks(
                    data, epsilon, data_grad_yolov11, data_grad_Efficient, alpha=alpha, beta=beta
                )

                adv_ex = perturbed_data.squeeze().detach().cpu().numpy()
                adv_examples.append((epsilon, alpha, beta, adv_ex))

                # Save the adversarial example
                save_name = os.path.basename(img_path)
                save_path = os.path.join(subdir, save_name)
                try:
                    # Ensure image data is in a valid format for saving (e.g., float 0-1 or uint8 0-255)
                    img_to_save = np.transpose(adv_ex, (1, 2, 0))
                    # Clip values to be safe, although clamp in attack function should handle this
                    img_to_save = np.clip(img_to_save, 0, 1)
                    plt.imsave(save_path, img_to_save)
                    saved_paths.append(save_path)
                except Exception as e:
                    tqdm.write(f"\n[ERROR] Failed to save image {save_path}")
                    tqdm.write(f"  - Reason: {e}")
            
            # Update progress bar with current status
            pbar.set_postfix({
                'YOLO_errors': f'{yolo_failed_count+yolo_no_pred_count}',
                'EffDet_errors': f'{effdet_failed_count}',
                'Grad_errors': f'{grad_failed_count}'
            })
    
    # Print summary of warnings
    if no_annotation_count > 0:
        tqdm.write(f"Warning: {no_annotation_count} images had no annotations")
    if yolo_no_pred_count > 0:
        tqdm.write(f"Warning: YOLO made no predictions for {yolo_no_pred_count} images")
    if yolo_failed_count > 0:
        tqdm.write(f"Warning: YOLO inference failed for {yolo_failed_count} images")
    if effdet_failed_count > 0:
        tqdm.write(f"Warning: EfficientDet inference failed for {effdet_failed_count} images")
    if grad_failed_count > 0:
        tqdm.write(f"Warning: Gradient calculation failed for {grad_failed_count} images")
    
    # Restore original YOLO verbosity
    if original_verbose is not None:
        Yolov11.model.verbose = original_verbose
        
    tqdm.write(f"Generated {len(adv_examples)} adversarial examples for epsilon={epsilon}")
    tqdm.write(f"Saved to: {eps_dir}")

    return adv_examples




def Dataload(image_dir, label_dir, batch_size=1, shuffle=False):
    dataset = CustomDataset(img_dir=image_dir, label_dir=label_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
    return loader


# ------------------------------ 主程序 ---------------------------------------------------
if __name__ == '__main__':
    use_cuda = True
    device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")

    # 数据加载
    test_loader = Dataload(CONFIG["image_dir"], CONFIG["label_dir"], batch_size=CONFIG["batch_size"])

    # 加载 YOLOv11
    from ultralytics import YOLO
    Yolov11 = YOLO(CONFIG["yolo_weights"]).to(device)
    Yolov11.model.verbose = False
    Yolov11.eval()

    # 加载 EfficientDet
    Efficient = EfficientDetBackbone(num_classes=1, phi=0, pretrained=False).to(device)
    load_partial_weights(Efficient, CONFIG["effdet_weights"])
    Efficient.eval()

    # 固定随机种子
    torch.manual_seed(CONFIG["seed"])

    # FGSM 攻击实验
    examples = []
    for eps in CONFIG["epsilons"]:
        ex = test(Yolov11, Efficient, device, test_loader, eps)
        examples.append(ex)

    print("攻击完成，生成的对抗样本数量：", sum(len(e) for e in examples))
