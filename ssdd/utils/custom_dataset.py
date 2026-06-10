import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class CustomDataset(Dataset):
    def __init__(self, img_dir, label_dir, transform=None):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transform = transform
        self.img_names = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]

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
