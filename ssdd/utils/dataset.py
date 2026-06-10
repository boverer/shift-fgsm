import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

# 定义变换
transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),  # 自动缩放到 [0,1]
])

# 自定义数据集
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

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

        # 标签文件
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(self.label_dir, label_name)

        # 读图
        image = Image.open(img_path).convert("RGB")
        w, h = image.size  # 原图尺寸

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
                        # 转换为绝对坐标
                        x1 = (xc - bw/2) * w
                        y1 = (yc - bh/2) * h
                        x2 = (xc + bw/2) * w
                        y2 = (yc + bh/2) * h
                        annotations.append([x1, y1, x2, y2, cls])

        if len(annotations) == 0:
            # 没有目标时，返回一个空的 [-1] 占位
            annotations = np.zeros((0, 5), dtype=np.float32)
        else:
            annotations = np.array(annotations, dtype=np.float32)

        annotations = torch.tensor(annotations, dtype=torch.float32)

        return image, annotations, img_path


