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
from ssdd.utils.Efficientdet_model_load import load_partial_weights
from efficientdet.nets.efficientdet import EfficientDetBackbone


# FGSM攻击代码
def fgsm_attack_dual_networks(image, epsilon, data_grad1, data_grad2, alpha=0, beta=1):
    # 确保epsilon是浮点数
    epsilon = float(epsilon)
    # 对 data_grad1 和 data_grad2 进行归一化
    data_grad1 = data_grad1 / data_grad1.norm(p=2)
    data_grad2 = data_grad2 / data_grad2.norm(p=2)
    combined_data_grad = alpha * data_grad1 + beta * data_grad2
    # 使用符号函数得到扰动方向
    sign_combined_data_grad = combined_data_grad.sign()
    # 生成扰动，并添加到原始图像
    perturbed_image = image + epsilon * sign_combined_data_grad
    # 确保扰动后的图像仍在合法范围内
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    return perturbed_image


# 恢复张量到原始尺度
def denorm(batch, mean=[0.1307], std=[0.3081]):
    if isinstance(mean, list):
        mean = torch.tensor(mean).to(device)
    if isinstance(std, list):
        std = torch.tensor(std).to(device)

    return batch * std.view(1, -1, 1, 1) + mean.view(1, -1, 1, 1)


# 用于处理yolov5的输出
def model2out(output):
    # 获取第一个输出结果
    output = output[0]
    # 获取分类概率
    class_probs = output[..., -1]
    # 算分类概率的对数softmax
    log_softmax_output = F.log_softmax(class_probs, dim=-1)
    # 计算log softmax的平均值
    log_softmax_output = log_softmax_output.mean()
    # 将结果扩展为2维张量
    result_tensor = log_softmax_output.unsqueeze(0).unsqueeze(0)
    # 更新输出
    output = result_tensor
    return output


def Effdet2out(output):
    features, regression, classification, anchors = output
    # 计算分类概率的对数softmax
    # 对张量的每个值进行对数变换
    class_probs = classification.squeeze(-1)
    log_softmax_output = F.log_softmax(class_probs, dim=-1)
    log_softmax_output = log_softmax_output.mean()
    # 调整张量的维度
    result_tensor = log_softmax_output.unsqueeze(0).unsqueeze(0)
    # 更新输出
    output = result_tensor
    return output



def model_load1(model_cfg, pretrained_model):
    model = Model(model_cfg).to(device)
    model.load_state_dict(torch.load(pretrained_model, map_location=device), strict=False)
    model.eval()
    return model


def model_grad(model1, model2, data, target):
    model1.zero_grad()
    model2.zero_grad()

    print("输出两种方法的热力图")
    # 计算第一个模型的梯度
    output1 = model2out(model1(data))
    loss1 = F.nll_loss(output1, target)
    loss1.backward()
    data_grad1 = data.grad.data.clone()  # 保存第一个模型的梯度副本
    visualize_gradients(data_grad1, title="YOLOv5 Gradient Heatmap")


    # 计算第二个模型的梯度
    output2 = Effdet2out(model2(data))
    loss2 = F.nll_loss(output2, target)
    loss2.backward()
    data_grad2 = data.grad.data.clone()  # 保存第二个模型的梯度副本
    visualize_gradients2(data_grad2, title="EfficientDet Gradient Heatmap")

    return data_grad1, data_grad2

def visualize_gradients(data_grad, title="Gradient Heatmap"):
    plt.figure(figsize=(6, 6))
    grad_numpy = data_grad.squeeze().detach().cpu().numpy()

    # 如果梯度是三通道，将其转换为灰度
    if grad_numpy.ndim == 3:
        grad_numpy = np.mean(grad_numpy, axis=0)

    # 归一化梯度以增强可视化效果
    grad_min, grad_max = grad_numpy.min(), grad_numpy.max()
    grad_numpy = (grad_numpy - grad_min) / (grad_max - grad_min + 1e-8)

    plt.imshow(grad_numpy, cmap="jet")  # 使用热力图
    plt.colorbar()
    plt.title(title)
    plt.axis("off")
    plt.show()
    plt.savefig('gradient_heatmap.png')

def visualize_gradients2(data_grad, title="Gradient Heatmap"):
    plt.figure(figsize=(6, 6))
    grad_numpy = data_grad.squeeze().detach().cpu().numpy()

    # 如果梯度是三通道，将其转换为灰度
    if grad_numpy.ndim == 3:
        grad_numpy = np.mean(grad_numpy, axis=0)

    # 归一化梯度以增强可视化效果
    grad_min, grad_max = grad_numpy.min(), grad_numpy.max()
    grad_numpy = (grad_numpy - grad_min) / (grad_max - grad_min + 1e-8)

    plt.imshow(grad_numpy, cmap="jet")  # 使用热力图
    plt.colorbar()
    plt.title(title)
    plt.axis("off")
    plt.show()
    plt.savefig('gradient_heatmap2.png')


def test(yolov5, Efficient, device, test_loader, epsilon):
    correct = 0
    adv_examples = []
    saved_images = []
    output_dir = f"./ex/ex_out/epsilon_{epsilon}_output"
    os.makedirs(output_dir, exist_ok=True)
    for idx, (data, target, img_path) in enumerate(tqdm(test_loader, desc=f"Testing with epsilon {epsilon}")):
        # 读取数据集中的数据，并设置梯度可计算
        data, target = data.to(device), target.to(device)
        data.requires_grad = True

        # 利用模型输出进行预测判断是否需要继续攻击
        init_pred1 = model2out(yolov5(data)).max(1, keepdim=True)[1]
        init_pred2 = Effdet2out(Efficient(data)).max(1, keepdim=True)[1]
        # 如果两个模型中有一个的初始预测与目标标签不符，继续攻击
        if init_pred1.item() != target.item() or init_pred2.item() != target.item():
            continue
        # 计算两个模型下的数据梯度值
        data_grad_yolov5,data_grad_Efficient = model_grad(yolov5,Efficient,data, target)

        # 计算完成后恢复数据的原始大小
        data_denorm = denorm(data)
        # 进行FGSM攻击
        perturbed_data = fgsm_attack_dual_networks(data_denorm, epsilon, data_grad_yolov5, data_grad_Efficient)
        # 对扰动后的数据进行归一化处理
        perturbed_data_normalized = transforms.Normalize((0.1307,), (0.3081,))(perturbed_data)

        # 获取两个模型的输出
        output1 = model2out(yolov5(perturbed_data_normalized))
        output2 = Effdet2out(Efficient(perturbed_data_normalized))

        # 获取两个模型的最终预测
        final_pred1 = output1.max(1, keepdim=True)[1]
        final_pred2 = output2.max(1, keepdim=True)[1]

        # 检查两个模型的预测结果
        if final_pred1.item() == target.item() and final_pred2.item() == target.item():
            correct += 1
            if epsilon == 0 and len(adv_examples) < 5:
                adv_ex = perturbed_data.squeeze().detach().cpu().numpy()
                adv_examples.append(
                    (init_pred1.item(), init_pred2.item(), final_pred1.item(), final_pred2.item(), adv_ex))
        else:
            if len(adv_examples) < 5:
                adv_ex = perturbed_data.squeeze().detach().cpu().numpy()
                adv_examples.append((init_pred1.item(), init_pred2.item(), final_pred1.item(), adv_ex))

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
    #
    image_dir = r'D:\Official-SSDD-OPEN\ex\ex_img'
    label_dir = r'D:\Official-SSDD-OPEN\ex\ex_label'

    # 1、载入数据集
    test_loader = Dataload(image_dir, label_dir)

    # 2、载入模型
    # yolov5
    model_cfg = 'D:\\Official-SSDD-OPEN\\yolov5\\models\\SSD.yaml'
    pretrained_model = 'D:\\Official-SSDD-OPEN\\SSD_yolov5s.pt'
    Yolov5 = model_load1(model_cfg, pretrained_model)
    Yolov5.eval()

    # EfficientNet
    # 预训练模型路径
    pretrained_model_path = r"D:\Official-SSDD-OPEN\best_epoch_weights.pth"
    Efficiedet = EfficientDetBackbone(num_classes=1, phi=0, pretrained=False).to(device)
    load_partial_weights(Efficiedet, pretrained_model_path)
    # 设置模型为评估模式
    Efficiedet.eval()

    # 3、损失度计算
    epsilons = [.1, .2, .25, .3, .35, .4, .5]  # 扰动度
    torch.manual_seed(42)

    # 4、测试样本扰动
    accuracies = []
    examples = []

    for eps in epsilons:
        acc, ex = test(Yolov5, Efficiedet, device, test_loader, eps)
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
