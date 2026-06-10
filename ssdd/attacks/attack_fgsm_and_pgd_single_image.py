import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms


# 加载本地的YOLOv5模型
model = torch.hub.load('ultralytics/yolov5', 'custom', path=r'D:\Official-SSDD-OPEN\yolov5s.pt')
model.train()
target_label = torch.tensor([0], dtype=torch.long).expand(1, 3, 80, 80)  # 定义目标标签

# 定义图像变换
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((640, 640)),  # YOLOv5的输入尺寸
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def apply_gaussian_filter(image):
    return cv2.GaussianBlur(image, (5, 5), 0)

def fgsm_attack(model, image, epsilon, target_label):
    with torch.enable_grad():
        image = preprocess(image).unsqueeze(0)
        image.requires_grad_(True)

        for param in model.parameters():
            param.requires_grad = True

        output = model(image)

        num_anchors = output.shape[1]
        grid_size = output.shape[2]
        num_classes = output.shape[4] - 5

        target_label = target_label.expand(output.shape[0], num_anchors, grid_size, grid_size).long()
        loss = F.cross_entropy(output.view(-1, output.shape[-1]), target_label.view(-1))
        model.zero_grad()
        loss.backward(retain_graph=True)  # 使用 retain_graph=True
        gradient = image.grad.data
        signed_grad = gradient.sign()

        adversarial_image = image + epsilon * signed_grad
        adversarial_image = adversarial_image.squeeze().detach().numpy()

        return adversarial_image

def pgd_attack(model, image, epsilon, alpha, num_iter, target):
    image = preprocess(image).unsqueeze(0).clone().detach().requires_grad_(True)
    original_image = image.clone()
    image.requires_grad = True

    for _ in range(num_iter):
        output = model(image)
        loss = F.cross_entropy(output.view(-1, output.shape[-1]), target.view(-1))
        loss.requires_grad_(True)
        model.zero_grad()
        loss.backward()
        print(image.grad)
        gradient = image.grad.data
        image = image + alpha * gradient.sign()

        perturbation = torch.clamp(image - original_image, min=-epsilon, max=epsilon)
        image = torch.clamp(original_image + perturbation, min=0, max=1).detach()
        image.requires_grad = True

    adversarial_image = image.squeeze().detach().numpy()
    return adversarial_image

# 示例使用
image = cv2.imread(r'D:\Official-SSDD-OPEN\000002.jpg')
filtered_image = apply_gaussian_filter(image)

# 生成对抗性扰动图像（使用FGSM）
epsilon = 0.01
dversarial_image_fgsm = fgsm_attack(model, filtered_image, epsilon, target_label)

# 生成对抗性扰动图像（使用PGD）
alpha = 0.001
num_iter = 40
adversarial_image_pgd = pgd_attack(model, filtered_image, epsilon, alpha, num_iter, target_label)

# 显示对抗性扰动图像
cv2.imshow('Adversarial Image FGSM', dversarial_image_fgsm)
cv2.imshow('Adversarial Image PGD', adversarial_image_pgd)
cv2.waitKey(0)
cv2.destroyAllWindows()
