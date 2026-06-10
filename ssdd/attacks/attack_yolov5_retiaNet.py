import os
import sys
import importlib.util

# Add the project root to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

# --- Dynamically import Model from local yolov5 --- #
yolov5_path = os.path.abspath(os.path.join(project_root, 'yolov5'))
spec = importlib.util.spec_from_file_location("models.yolo", os.path.join(yolov5_path, 'models', 'yolo.py'))
yolo_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(yolo_module)
Model = yolo_module.Model
# --- End dynamic import --- #

import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision.models.detection import retinanet_resnet50_fpn, RetinaNet_ResNet50_FPN_Weights
from torchvision.models.detection.retinanet import RetinaNetClassificationHead

from ssdd.utils.dataset import transform

# ------------------------------ Helper for RetinaNet -----------------------------------
def replace_retinanet_head(model, num_classes):
    ch = model.head.classification_head
    in_features = None
    for m in ch.modules():
        if isinstance(m, torch.nn.Conv2d):
            in_features = m.in_channels
            break
    if in_features is None:
        raise RuntimeError('Cannot detect in_channels')
    num_anchors = ch.num_anchors
    model.head.classification_head = RetinaNetClassificationHead(in_channels=in_features,
                                                                 num_anchors=num_anchors,
                                                                 num_classes=num_classes)
    return model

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

        # NOTE: transform 会把图 resize 到固定大小(例如 512x512)
        # GT框也必须做同样的尺度变换，否则ROI会发生偏移
        if self.transform:
            image = self.transform(image)
            _, th, tw = image.shape  # transformed H,W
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
                        # YOLO label (xc,yc,bw,bh) is normalized to ORIGINAL image size.
                        # But we attack in transformed tensor space (after Resize), so map boxes to transformed size.
                        x1 = (xc - bw / 2) * tw
                        y1 = (yc - bh / 2) * th
                        x2 = (xc + bw / 2) * tw
                        y2 = (yc + bh / 2) * th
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
    "yolo_weights": r"D:\Official-SSDD-OPEN\SSD_yolov5s.pt",
    "yolo_cfg": os.path.join(yolov5_path, 'models/yolov5s.yaml'),
    "retinanet_weights": r"D:\Official-SSDD-OPEN\retinanet_final.pth",
    "output_root": r"D:\Official-SSDD-OPEN\AdversialExample",
    "batch_size": 1,
    "epsilons": [0.3],
    "seed": 42,
    "attacks": {
        "OnlyRetinaNet": {"alpha": 0, "beta": 1},
        "OnlyYolo": {"alpha": 1, "beta": 0},
        "Half": {"alpha": 0.5, "beta": 0.5},
        "MoreYolo": {"alpha": 0.7, "beta": 0.3},
        "MoreRetinaNet": {"alpha": 0.3, "beta": 0.7}
    },
    "selected_attacks": ["OnlyRetinaNet", "OnlyYolo", "Half", "MoreYolo", "MoreRetinaNet"],  # Select attacks to run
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


# ------------------------------ ROI mask utils -----------------------------------------

def build_roi_mask_from_annotations(annotations: torch.Tensor, h: int, w: int, device=None, expand: int = 0) -> torch.Tensor:
    """Build a binary ROI mask from GT boxes.

    Args:
        annotations: Tensor with shape (N, 5) or (B, N, 5), format [x1,y1,x2,y2,cls]
        h, w: image height/width (tensor space, after transform)

    Returns:
        mask: Tensor of shape (1, 1, h, w) with {0,1}
    """
    if device is None:
        device = annotations.device

    if annotations.ndim == 3:
        ann = annotations[0]
    elif annotations.ndim == 2:
        ann = annotations
    else:
        # no annotation
        return torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)

    if ann.numel() == 0 or ann.shape[0] == 0:
        return torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)

    mask = torch.zeros((h, w), device=device, dtype=torch.float32)

    # Clamp boxes into image bounds (optionally expanded)
    expand = int(max(0, expand))
    x1 = (ann[:, 0] - expand).clamp(0, w - 1).long()
    y1 = (ann[:, 1] - expand).clamp(0, h - 1).long()
    x2 = (ann[:, 2] + expand).clamp(0, w).long()
    y2 = (ann[:, 3] + expand).clamp(0, h).long()

    for i in range(ann.shape[0]):
        # ensure proper ordering and at least 1px area
        xa, xb = int(min(x1[i], x2[i])), int(max(x1[i], x2[i]))
        ya, yb = int(min(y1[i], y2[i])), int(max(y1[i], y2[i]))
        if xb <= xa or yb <= ya:
            continue
        mask[ya:yb, xa:xb] = 1.0

    return mask.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)


# FGSM攻击（支持只在ROI区域加扰动）
from typing import Optional


def fgsm_attack_dual_networks(image, epsilon, data_grad1, data_grad2, alpha=1.0, beta=0.0, roi_mask: Optional[torch.Tensor] = None):
    """FGSM with weighted gradient fusion.

    If roi_mask is provided (shape (1,1,H,W) or (B,1,H,W)), perturbation is applied only inside ROI.
    """
    epsilon = float(epsilon)

    def safe_norm(g):
        n = g.norm(p=2)
        return g / (n + 1e-12)

    g1 = safe_norm(data_grad1)
    g2 = safe_norm(data_grad2)
    combined_grad = alpha * g1 + beta * g2
    perturb = epsilon * combined_grad.sign()

    if roi_mask is not None:
        if roi_mask.ndim == 2:
            roi_mask = roi_mask.unsqueeze(0).unsqueeze(0)
        elif roi_mask.ndim == 3:
            roi_mask = roi_mask.unsqueeze(1)
        roi_mask = roi_mask.to(image.device, dtype=image.dtype)
        if roi_mask.shape[0] != image.shape[0]:
            # assume batch_size=1 case
            roi_mask = roi_mask[:1]
        perturb = perturb * roi_mask

    perturbed_image = torch.clamp(image + perturb, 0, 1)
    return perturbed_image


def model2out(model, data):
    prev_mode = model.training
    model.train()
    try:
        with torch.enable_grad():
            raw_outputs, _ = model(data)
            scalar_loss = raw_outputs[..., 4].mean()
    finally:
        model.train(prev_mode)

    model.eval()
    with torch.no_grad():
        results = model(data)[0]
    model.train(prev_mode)
    
    pred = None
    if results is not None and len(results) > 0 and results.shape[0] > 0:
        cls = results[:, -1].detach().cpu().numpy().astype(int)
        values, counts = np.unique(cls, return_counts=True)
        pred = int(values[np.argmax(counts)])

    return scalar_loss, pred


def RetinaNet2out(model, data, annotations=None):
    prev_mode = model.training
    model.train()
    try:
        with torch.enable_grad():
            if annotations is not None and annotations.shape[1] > 0:
                targets = []
                for ann in annotations:
                    target = {}
                    target['boxes'] = ann[:, :4]
                    target['labels'] = ann[:, 4].long() + 1
                    targets.append(target)
                loss_dict = model(data, targets)
                scalar_loss = sum(loss for loss in loss_dict.values())
            else:
                images, _ = model.transform(data, None)
                features = model.backbone(images.tensors)
                head_outputs = model.head(features)
                scalar_loss = head_outputs['cls_logits'].sigmoid().mean()
    finally:
        model.train(prev_mode)

    model.eval()
    with torch.no_grad():
        predictions = model(data)
    
    pred = None
    if predictions and len(predictions) > 0 and 'labels' in predictions[0] and len(predictions[0]['labels']) > 0:
        labels = predictions[0]['labels'].cpu().numpy()
        values, counts = np.unique(labels, return_counts=True)
        pred = int(values[np.argmax(counts)])

    return scalar_loss, pred


def model_grad(model1, model2, data, annotations):
    data.grad = None
    model1.zero_grad()
    model2.zero_grad()

    loss1_scalar, _ = model2out(model1, data)
    loss1_scalar.backward(retain_graph=True)
    data_grad1 = data.grad.data.clone()
    data.grad.zero_()

    loss2_scalar, _ = RetinaNet2out(model2, data, annotations)
    loss2_scalar.backward()
    data_grad2 = data.grad.data.clone()
    data.grad.zero_()

    return data_grad1, data_grad2


def test(Yolov5, RetinaNet, device, test_loader, epsilon):
    adv_examples = []
    eps_dir = os.path.join(CONFIG["output_root"], f"epsilon_{epsilon}_output")
    os.makedirs(eps_dir, exist_ok=True)

    no_annotation_count = 0
    yolo_no_pred_count = 0
    yolo_failed_count = 0
    retinanet_failed_count = 0
    grad_failed_count = 0

    with tqdm(test_loader, desc=f"Epsilon {epsilon}", unit="img") as pbar:
        for idx, (data, annotations, img_path) in enumerate(pbar):
            if isinstance(img_path, (list, tuple)):
                img_path = img_path[0]

            data = data.to(device)
            annotations = annotations.to(device)
            data.requires_grad = True

            base_name = os.path.basename(img_path)

            if (annotations.ndim == 2 and annotations.shape[0] == 0) or \
                    (annotations.ndim == 3 and annotations.shape[1] == 0):
                no_annotation_count += 1

            try:
                with torch.no_grad():
                    _, init_pred1 = model2out(Yolov5, data)
            except Exception as e:
                yolo_failed_count += 1
                init_pred1 = None

            try:
                with torch.no_grad():
                    _, init_pred2 = RetinaNet2out(RetinaNet, data, annotations)
            except Exception as e:
                retinanet_failed_count += 1
                init_pred2 = None

            try:
                data_grad_yolo, data_grad_retinanet = model_grad(Yolov5, RetinaNet, data, annotations)
            except Exception as e:
                grad_failed_count += 1
                data_grad_yolo = torch.randn_like(data)
                data_grad_retinanet = torch.randn_like(data)

            # Build ROI mask from GT boxes (only perturb inside these regions)
            _, _, H, W = data.shape
            # expand: enlarge each GT box by N pixels (set 0 to disable)
            roi_mask = build_roi_mask_from_annotations(annotations, h=H, w=W, device=data.device, expand=10)

            saved_paths = []
            for attack_name in CONFIG["selected_attacks"]:
                attack_params = CONFIG["attacks"][attack_name]
                alpha = attack_params["alpha"]
                beta = attack_params["beta"]

                subdir = os.path.join(eps_dir, attack_name)
                os.makedirs(subdir, exist_ok=True)

                perturbed_data = fgsm_attack_dual_networks(
                    data, epsilon, data_grad_yolo, data_grad_retinanet, alpha=alpha, beta=beta, roi_mask=roi_mask
                )

                adv_ex = perturbed_data.squeeze().detach().cpu().numpy()
                adv_examples.append((epsilon, alpha, beta, adv_ex))

                save_name = os.path.basename(img_path)
                save_path = os.path.join(subdir, save_name)
                try:
                    img_to_save = np.transpose(adv_ex, (1, 2, 0))
                    img_to_save = np.clip(img_to_save, 0, 1)
                    plt.imsave(save_path, img_to_save)
                    saved_paths.append(save_path)
                except Exception as e:
                    tqdm.write(f"\n[ERROR] Failed to save image {save_path}")
                    tqdm.write(f"  - Reason: {e}")

            pbar.set_postfix({
                'YOLO_errors': f'{yolo_failed_count + yolo_no_pred_count}',
                'Retina_errors': f'{retinanet_failed_count}',
                'Grad_errors': f'{grad_failed_count}'
            })

    if no_annotation_count > 0:
        tqdm.write(f"Warning: {no_annotation_count} images had no annotations")
    if yolo_no_pred_count > 0:
        tqdm.write(f"Warning: YOLO made no predictions for {yolo_no_pred_count} images")
    if yolo_failed_count > 0:
        tqdm.write(f"Warning: YOLO inference failed for {yolo_failed_count} images")
    if retinanet_failed_count > 0:
        tqdm.write(f"Warning: RetinaNet inference failed for {retinanet_failed_count} images")
    if grad_failed_count > 0:
        tqdm.write(f"Warning: Gradient calculation failed for {grad_failed_count} images")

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

    test_loader = Dataload(CONFIG["image_dir"], CONFIG["label_dir"], batch_size=CONFIG["batch_size"])

    # 加载本地 YOLOv5
    ckpt = torch.load(CONFIG["yolo_weights"], map_location=device)
    Yolov5 = Model(cfg=CONFIG['yolo_cfg'], ch=3, nc=1).to(device)
    state_dict = ckpt['model'].float().state_dict()
    Yolov5.load_state_dict(state_dict, strict=False)
    Yolov5.eval()

    # 加载 RetinaNet
    num_classes = 2
    weights = RetinaNet_ResNet50_FPN_Weights.COCO_V1
    RetinaNet = retinanet_resnet50_fpn(weights=weights)
    RetinaNet = replace_retinanet_head(RetinaNet, num_classes)
    RetinaNet.load_state_dict(torch.load(CONFIG["retinanet_weights"], map_location=device))
    RetinaNet.to(device)
    RetinaNet.eval()

    torch.manual_seed(CONFIG["seed"])

    examples = []
    for eps in CONFIG["epsilons"]:
        ex = test(Yolov5, RetinaNet, device, test_loader, eps)
        examples.append(ex)

    print("攻击完成，生成的对抗样本数量：", sum(len(e) for e in examples))
