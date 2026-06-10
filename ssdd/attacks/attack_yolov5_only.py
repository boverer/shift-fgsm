import torch.nn as nn
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from yolov5.models.yolo import Model
import torch.nn.functional as F
from ssdd.utils.dataset import CustomDataset, transform
import os
import matplotlib.pyplot as plt
from tqdm import tqdm

loss_fn = nn.CrossEntropyLoss()


# FGSM攻击代码
def fgsm_attack(image, epsilon, data_grad):
    epsilon = float(epsilon)
    print(data_grad)
    sign_data_grad = data_grad.sign()
    perturbed_image = image + epsilon * sign_data_grad
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    return perturbed_image


# 恢复张量到原始尺度
def denorm(batch, mean=[0.1307], std=[0.3081]):
    if isinstance(mean, list):
        mean = torch.tensor(mean).to(device)
    if isinstance(std, list):
        std = torch.tensor(std).to(device)

    return batch * std.view(1, -1, 1, 1) + mean.view(1, -1, 1, 1)


def model2out(output):
    output = output[0]
    class_probs = output[..., -1]
    print(class_probs)
    log_softmax_output = F.log_softmax(class_probs, dim=-1)
    log_softmax_output = log_softmax_output.mean()
    result_tensor = log_softmax_output.unsqueeze(0).unsqueeze(0)
    output = result_tensor
    return output


# def test2017(model, device, test_loader, epsilon):
#     correct = 0
#     adv_examples = []
#     saved_images = []  # 用于保存处理后的图片
#
#     output_dir = f"./ship_out/epsilon_{epsilon}_output"
#     os.makedirs(output_dir, exist_ok=True)
#     a=0
#
#     for idx, (data, target,img_path) in enumerate(tqdm(test_loader, desc=f"Testing with epsilon {epsilon}")):
#
#         data, target = data.to(device), target.to(device)
#         data.requires_grad = True
#         output = model2out(model(data))
#         init_pred = output.max(1, keepdim=True)[1]
#         if init_pred.item() != target.item():
#             continue
#
#         loss = F.nll_loss(output, target)
#         model.zero_grad()
#         loss.backward()
#         data_grad = data.grad.data
#         data_denorm = denorm(data)
#         perturbed_data = fgsm_attack(data_denorm, epsilon, data_grad)
#         perturbed_data_normalized = transforms.Normalize((0.1307,), (0.3081,))(perturbed_data)
#         output = model2out(model(perturbed_data_normalized))
#         final_pred = output.max(1, keepdim=True)[1]
#
#         if final_pred.item() == target.item():
#             correct += 1
#             if epsilon == 0 and len(adv_examples) < 5:
#                 adv_ex = perturbed_data.squeeze().detach().cpu().numpy()
#                 adv_examples.append((init_pred.item(), final_pred.item(), adv_ex))
#         else:
#             if len(adv_examples) < 5:
#                 adv_ex = perturbed_data.squeeze().detach().cpu().numpy()
#                 adv_examples.append((init_pred.item(), final_pred.item(), adv_ex))
#
#         # 保存处理后的图片
#         orig_image = data.squeeze().detach().cpu().numpy()
#         pert_image = perturbed_data.squeeze().detach().cpu().numpy()
#         saved_images.append((orig_image, pert_image))
#
#         fig, ax = plt.subplots(figsize=(5, 5))  # 创建一个单独的子图
#         if orig_image.ndim == 2:  # 如果是二维灰度图像
#             ax.imshow(pert_image, cmap='gray')
#         elif orig_image.ndim == 3 and orig_image.shape[0] == 1:  # 如果是三维灰度图像
#             ax.imshow(pert_image[0], cmap='gray')
#         elif orig_image.ndim == 3 and orig_image.shape[0] == 3:  # 如果是三维RGB图像
#             pert_image = np.transpose(pert_image, (1, 2, 0))  # 调整维度顺序
#             pert_image = (pert_image - pert_image.min()) / (pert_image.max() - pert_image.min())  # 归一化到 [0, 1] 范围
#             ax.imshow(pert_image)
#         ax.axis('off')
#
#         plt.tight_layout()
#         plt.savefig(f'{output_dir}/perturbed_image_{a}.png')
#         a=a+1
#         plt.close()
#
#     final_acc = correct / float(len(test_loader))
#     print(f"Epsilon: {epsilon}\tTest Accuracy = {correct} / {len(test_loader)} = {final_acc}")
#
#     return final_acc, adv_examples

def test(model, device, test_loader, epsilon):
    correct = 0
    adv_examples = []
    saved_images = []
    output_dir = f"./ship_out/epsilon_{epsilon}_output"
    os.makedirs(output_dir, exist_ok=True)
    for idx, (data, target, img_path) in enumerate(tqdm(test_loader, desc=f"Testing with epsilon {epsilon}")):
        data, target = data.to(device), target.to(device)
        data.requires_grad = True
        output = model2out(model(data))
        init_pred = output.max(1, keepdim=True)[1]
        if init_pred.item() != target.item():
            continue
        loss = F.nll_loss(output, target)
        model.zero_grad()
        loss.backward()
        data_grad = data.grad.data
        data_denorm = denorm(data)
        perturbed_data = fgsm_attack(data_denorm, epsilon, data_grad)
        perturbed_data_normalized = transforms.Normalize((0.1307,), (0.3081,))(perturbed_data)
        output = model2out(model(perturbed_data_normalized))

        final_pred = output.max(1, keepdim=True)[1]

        if final_pred.item() == target.item():
            correct += 1
            if epsilon == 0 and len(adv_examples) < 5:
                adv_ex = perturbed_data.squeeze().detach().cpu().numpy()
                adv_examples.append((init_pred.item(), final_pred.item(), adv_ex))
        else:
            if len(adv_examples) < 5:
                adv_ex = perturbed_data.squeeze().detach().cpu().numpy()
                adv_examples.append((init_pred.item(), final_pred.item(), adv_ex))
        # 保存处理后的图片
        orig_image = data.squeeze().detach().cpu().numpy()
        pert_image = perturbed_data.squeeze().detach().cpu().numpy()
        saved_images.append((orig_image, pert_image))
        fig, ax = plt.subplots(figsize=(5, 5))  # 创建一个单独的子图
        if orig_image.ndim == 2:  # 如果是二维灰度图像
            ax.imshow(pert_image, cmap='gray')
        elif orig_image.ndim == 3 and orig_image.shape[0] == 1:  # 如果是三维灰度图像
            ax.imshow(pert_image[0], cmap='gray')
        elif orig_image.ndim == 3 and orig_image.shape[0] == 3:  # 如果是三维RGB图像
            pert_image = np.transpose(pert_image, (1, 2, 0))  # 调整维度顺序
            pert_image = (pert_image - pert_image.min()) / (pert_image.max() - pert_image.min())  # 归一化到 [0, 1] 范围
            ax.imshow(pert_image)
        ax.axis('off')
        plt.tight_layout()
        img_filename = os.path.basename(img_path[0])  # 保留原文件名
        plt.savefig(f'{output_dir}/{img_filename}')
        plt.close()
    final_acc = correct / float(len(test_loader))
    print(f"Epsilon: {epsilon}\tTest Accuracy = {correct} / {len(test_loader)} = {final_acc}")
    return final_acc, adv_examples


def Dataload(image_dir, label_dir):
    test_dataset = CustomDataset(img_dir=image_dir,
                                 label_dir=label_dir, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=True)
    return test_loader


# ------------------------------分界线---------------------------------------------------

if __name__ == '__main__':
    use_cuda = True
    print("CUDA Available: ", torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")

    # image_dir = r'D:\Official-SSDD-OPEN\BBox_SSDD\coco_style\images\train_a0'
    # label_dir = r'D:\Official-SSDD-OPEN\BBox_SSDD\coco_style\out_yolov'

    image_dir = r'D:\Official-SSDD-OPEN\ex\ex_img'
    label_dir = r'D:\Official-SSDD-OPEN\ex\ex_label'

    # 1、载入数据集
    test_loader = Dataload(image_dir, label_dir)

    # 2、载入模型
    model_cfg = 'D:\\Official-SSDD-OPEN\\yolov5\\models\\SSD.yaml'
    pretrained_model = 'D:\\Official-SSDD-OPEN\\SSD_yolov5s.pt'
    model = Model(model_cfg).to(device)
    model.load_state_dict(torch.load(pretrained_model, map_location=device), strict=False)
    model.eval()

    # 3、损失度计算
    epsilons = [ .1,.4]  # 扰动度
    torch.manual_seed(42)

    # 4、测试样本扰动
    accuracies = []
    examples = []

    for eps in epsilons:
        acc, ex = test(model, device, test_loader, eps)
        accuracies.append(acc)
        examples.append(ex)

    # 6、展示局部处理后的图像
    cnt = 0
    plt.figure(figsize=(8, 10))
    for i in range(len(epsilons)):
        for j in range(len(examples[i])):
            cnt += 1
            plt.subplot(len(epsilons), len(examples[0]), cnt)
            plt.xticks([], [])
            plt.yticks([], [])
            if j == 0:
                plt.ylabel(f"Eps: {epsilons[i]}", fontsize=14)
            orig, adv, ex = examples[i][j]
            plt.title(f"{orig} -> {adv}")
            # 调整维度顺序以适应imshow
            ex = np.transpose(ex, (1, 2, 0))
            plt.imshow(ex, cmap="gray" if ex.shape[2] == 1 else None)
    plt.tight_layout()
    plt.show()
