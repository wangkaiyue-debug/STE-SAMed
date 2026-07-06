import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom
import torch.nn as nn
import SimpleITK as sitk
import torch.nn.functional as F
import imageio
from einops import repeat
from icecream import ic
from torch.nn.functional import threshold, normalize


class Focal_loss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, num_classes=2, size_average=True):#初始化参数
        super(Focal_loss, self).__init__()
        self.size_average = size_average
        if isinstance(alpha, list):
            assert len(alpha) == num_classes
            print(f'Focal loss alpha={alpha}, will assign alpha values for each class')
            self.alpha = torch.Tensor(alpha)
        else:
            assert alpha < 1
            print(f'Focal loss alpha={alpha}, will shrink the impact in background')
            self.alpha = torch.zeros(num_classes)
            self.alpha[0] = alpha
            self.alpha[1:] = 1 - alpha
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, preds, labels):#计算焦点损失
        """
        Calc focal loss
        :param preds: size: [B, N, C] or [B, C], corresponds to detection and classification tasks  [B, C, H, W]: segmentation
        :param labels: size: [B, N] or [B]  [B, H, W]: segmentation
        :return:
        """
        self.alpha = self.alpha.to(preds.device)
        preds = preds.permute(0, 2, 3, 1).contiguous()
        preds = preds.view(-1, preds.size(-1))
        #preds = preds.view(-1, self.num_classes)
        B, H, W = labels.shape
        assert B * H * W == preds.shape[0]
        assert preds.shape[-1] == self.num_classes
        preds_logsoft = F.log_softmax(preds, dim=1)  # log softmax
        preds_softmax = torch.exp(preds_logsoft)  # softmax

        preds_softmax = preds_softmax.gather(1, labels.view(-1, 1))
        preds_logsoft = preds_logsoft.gather(1, labels.view(-1, 1))
        alpha = self.alpha.gather(0, labels.view(-1))
        loss = -torch.mul(torch.pow((1 - preds_softmax), self.gamma),
                          preds_logsoft)  # torch.low(1 - preds_softmax) == (1 - pt) ** r

        loss = torch.mul(alpha, loss.t())
        if self.size_average:
            loss = loss.mean()
        else:
            loss = loss.sum()
        return loss


class DiceLoss(nn.Module):
    def __init__(self, n_classes):
    # def __init__(self, num_classes=2):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(),
                                                                                                  target.size())
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes



def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    else:
        return 1, 0


    # elif pred.sum() > 0 and gt.sum() == 0:
    #     return 1, 0
    # else:
    #     return 0, 0



#存储切片形式的代码实现
def save_slices_as_images(image, label, prediction, save_path, case_name):
    """
    将 3D 图像的每个切片存储为单独的图像文件
    :param image: 原始图像 (3D NumPy 数组)
    :param label: 真实标签 (3D NumPy 数组)
    :param prediction: 预测结果 (3D NumPy 数组)
    :param save_path: 保存路径
    :param case_name: 当前案例名称
    """
    # 创建子文件夹
    image_path = os.path.join(save_path, f"{case_name}_image_slices")
    label_path = os.path.join(save_path, f"{case_name}_label_slices")
    pred_path = os.path.join(save_path, f"{case_name}_pred_slices")
    os.makedirs(image_path, exist_ok=True)
    os.makedirs(label_path, exist_ok=True)
    os.makedirs(pred_path, exist_ok=True)


    # 遍历每一层切片
    num_slices = image.shape[0]  # 假设第 0 维是切片数
    for i in range(num_slices):
        # 获取当前切片
        # img_slice = image[:, :, i]
        # label_slice = label[:, :, i]
        # pred_slice = prediction[:, :, i]
        img_slice = image[i, :, :]
        label_slice = label[i, :, :]
        pred_slice = prediction[i, :, :]

        if img_slice.max() != img_slice.min():
            img_slice = (img_slice - img_slice.min()) / (img_slice.max() - img_slice.min() + 1e-5) * 255
        else:
            img_slice = np.zeros_like(img_slice)  # 如果最大值等于最小值，则赋值为零图像

        # 转换为 uint8 类型
        img_slice = img_slice.astype(np.uint8)
        label_slice=label_slice.astype(np.uint8)*255
        pred_slice = pred_slice.astype(np.uint8)*255

        # 保存切片图像
        cv2.imwrite(os.path.join(image_path, f"slice_{i:03d}.png"), img_slice)
        cv2.imwrite(os.path.join(label_path, f"slice_{i:03d}.png"), label_slice.astype(np.uint8) )
        cv2.imwrite(os.path.join(pred_path, f"slice_{i:03d}.png"), pred_slice.astype(np.uint8) )
    print(f"Slices saved to {save_path}")


# batch_size = 1     该函数对单个体积的图像进行测试，该函数会对图像进行预处理并调用模型进行预测，这个函数会在处理每一个图像切片时被执行，最终得到整个图像的预测结果。
# def test_single_volume(image, label, net, classes=1, multimask_output=False, patch_size=[256, 256], input_size=[224, 224],
#                        test_save_path=None, case=None, z_spacing=1):
#     # label = np.transpose(label, (2, 0, 1))
#     # image = np.transpose(image, (2, 0, 1))
#     # gy数据预处理
#     image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
#     # print("1111",image.shape)
#     # print("2222", label.shape)
#     # image = image / image.max() * 255
#
#     # image = image[:,:,14]
#     # label = label[:, :, 14]
#     # image = image /image.max()*255
#     # cv2.imshow('a', np.hstack([image.astype(np.uint8),label.astype(np.uint8)]))
#     # # cv2.imshow('a',image.astype(np.uint8))
#     # cv2.waitKey(0)
#     # gy处理不同维度的图像
#     if len(image.shape) == 3:#处理三维图像（如多切片的医学图像），调整每个切片大小以适应模型的输入要求
#         # label = np.transpose(label,(2,0,1))
#         prediction = np.zeros_like(label)
#         # prediction = np.transpose(prediction, (2, 0, 1))
#         # print(prediction.shape)
#         # 1
#         for ind in range(image.shape[2]):#遍历每一层切片，分别处理每个切片
#             slice = image[:, :, ind]
#             # slice = slice /slice.max()*255
#             # cv2.imshow('a',slice.astype(np.uint8))
#             # cv2.waitKey(0)
#             x, y = slice.shape[0], slice.shape[1]
#             if x != input_size[0] or y != input_size[1]:
#                 # slice = zoom(slice.astype(np.float32), (input_size[0] / x, input_size[1] / y), order=3)  # previous using 0
#                 slice = zoom(slice, (input_size[0] / x, input_size[1] / y), order=3)  # previous using 0
#             new_x, new_y = slice.shape[0], slice.shape[1]  # [input_size[0], input_size[1]]
#             if new_x != patch_size[0] or new_y != patch_size[1]:
#                 slice = zoom(slice, (patch_size[0] / new_x, patch_size[1] / new_y), order=3)  # previous using 0, patch_size[0], patch_size[1]
#             #gy模型预测
#             inputs = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
#             inputs = repeat(inputs, 'b c h w -> b (repeat c) h w', repeat=3)#将切片数据扩展为三通道以满足网络输入格式
#             net.eval()
#             with torch.no_grad():
#                 inputs = (inputs - inputs.min())/(inputs.max() - inputs.min())
#                 # print(inputs.min(), inputs.max(), inputs.shape)
#                 outputs = net(inputs, multimask_output, patch_size[0])
#                 # print(inputs.shape, patch_size[0])
#
#                 output_masks = outputs['masks'] #masks  low_res_logits
#                 # img = torch.argmax(output_masks,dim=1)
#                 # img = img.cpu().numpy()[0]
#                 # cv2.imshow('a',img.astype(np.uint8)*255)
#                 # cv2.waitKey(0)
#
#                 # 计算每个像素的最大概率类别
#                 # predicted = torch.argmax(output_masks, dim=1).squeeze(0).cpu().detach().numpy()
#                 # plt.imshow(predicted, cmap='gray')  # 显示预测结果
#                 # plt.title("Predicted Class")
#                 # plt.colorbar()
#                 # plt.show()
#
#                 # print("key",outputs.keys()
#
#                 probs = torch.softmax(output_masks,dim=1)
#                 # print(output_masks.shape,probs.shape)
#                 # print('probs',probs.max(dim=1))
#                 out = torch.argmax(probs, dim=1)[0]
#                 # print(out.shape)
#                 # out = torch.argmax(probs, dim=1).squeeze(0)
#                 # out = torch.argmax(output_masks, dim=1).squeeze(0)
#                 # out = (probs>=0.9).long()[0][0]
#                 # print(out.unique())
#
#                 # output_masks = output_masks.cpu().detach().numpy()
#                 # cv2.imshow('a', output_masks.astype(np.uint8) * 255)
#                 # cv2.waitKey(0)
#                 # out = output_masks.squeeze(0)
#                 # print(output_masks.mean(), output_masks.min(), output_masks.max())
#                 # print(out.unique(), out.min(), out.max())
#                 # out = torch.argmax(output_masks, dim=1).squeeze(0)
#                 # out = torch.argmax(output_masks, dim=1).squeeze(0).long()
#                 # out = (torch.sum(output_masks, dim=1).squeeze(0)>0.).long()
#
#                 # out = torch.argmax(torch.softmax(output_masks, dim=1), dim=1).squeeze(0)
#                 # out = torch.argmax(torch.softmax(output_masks, dim=1), dim=1).squeeze(0).long()
#                 # out = (torch.argmax(torch.softmax(output_masks, dim=1), dim=1).squeeze(0)>0.).long()
#                 out = out.cpu().detach().numpy()
#                 # cv2.imshow('a', out.astype(np.uint8) * 255)
#                 # cv2.waitKey(0)
#                 # print("output_masks.shape:", output_masks.shape)
#                 # print("out.shape after sigmoid and squeeze:", out.shape)
#
#                 out_h, out_w = out.shape
#                 if x != out_h or y != out_w:
#                     pred = zoom(out, (x / out_h, y / out_w), order=0)
#                 else:
#                     pred = out
#                 # prediction[ind] = pred
#
#                 prediction[:, :, ind] = pred
#                 # cv2.imshow('pred', pred.astype(np.uint8))
#                 # cv2.waitKey(0)
#     else:#处理二维图像，调整图像大小适应模型的输入要求
#         x, y = image.shape[-2:]
#         if x != patch_size[0] or y != patch_size[1]:
#             image = zoom(image, (patch_size[0] / x, patch_size[1] / y), order=3)
#         inputs = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().cuda()
#         inputs = repeat(inputs, 'b c h w -> b (repeat c) h w', repeat=3)
#         net.eval()
#         with torch.no_grad():
#             #调用模型net对输入的inputs进行预测，inputs是经过预处理后的图像数据
#             outputs = net(inputs, multimask_output, patch_size[0])
#             output_masks = outputs['masks']
#             out = torch.argmax(torch.softmax(output_masks, dim=1), dim=1).squeeze(0)
#             prediction = out.cpu().detach().numpy()
#             #调整预测结果的大小
#             if x != patch_size[0] or y != patch_size[1]:
#                 prediction = zoom(prediction, (x / patch_size[0], y / patch_size[1]), order=0)
#     # metric_list = []
#     # for i in range(0, classes):
#     #     metric_list.append(calculate_metric_percase(prediction == i, label == i))
#     #计算评估指标
#     metric_list = []
#     dice_list = []
#     hd95_list = []
#     for ind in range(prediction.shape[2]):  # 遍历切片
#         pred_slice = prediction[:, :, ind] >0
#         label_slice = label[:, :, ind] >0
#         dice, hd95 = calculate_metric_percase(pred_slice, label_slice)
#         # print(dice,hd95)
#         dice_list.append(dice)
#         hd95_list.append(hd95)
#     # 计算每类的平均指标
#     mean_dice = np.mean(dice_list)
#     mean_hd95 = np.mean(hd95_list)
#     metric_list.append((mean_dice, mean_hd95))
#     #保存结果
#     if test_save_path is not None:
#         save_slices_as_images(image, label, prediction, test_save_path, case)
#     return metric_list





#  batch_size = 8  之前的做法
# def test_single_volume(image, label, net, classes=1, multimask_output=False, patch_size=[256, 256], input_size=[224, 224],
#                        test_save_path=None, case=None, z_spacing=1):
#     # 将输入数据转换为 NumPy 数组
#     image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
#
#     if len(image.shape) == 3:  # 处理三维图像
#         prediction = np.zeros_like(label)  # 初始化预测结果
#         num_slices = image.shape[2]  # 获取切片数量
#
#         # 按批次处理切片（每次处理8张切片）
#         batch_size = 8
#         for start_idx in range(0, num_slices, batch_size):
#             end_idx = min(start_idx + batch_size, num_slices)  # 计算当前批次的结束位置
#             batch_slices = []
#
#             # 预处理每个切片并添加到批次中
#             for ind in range(start_idx, end_idx):
#                 slice = image[:, :, ind]
#                 x, y = slice.shape[0], slice.shape[1]
#
#                 # 调整切片大小到 input_size
#                 if x != input_size[0] or y != input_size[1]:
#                     slice = zoom(slice, (input_size[0] / x, input_size[1] / y), order=3)
#
#                 # 调整切片大小到 patch_size
#                 new_x, new_y = slice.shape[0], slice.shape[1]
#                 if new_x != patch_size[0] or new_y != patch_size[1]:
#                     slice = zoom(slice, (patch_size[0] / new_x, patch_size[1] / new_y), order=3)
#
#                 batch_slices.append(slice)
#
#             # 将批次数据转换为模型输入格式
#             # frames = torch.stack([self.preprocess(x) for x in batched_input], dim=0)
#             batch_slices = np.stack(batch_slices, axis=0)  # [batch_size, height, width]
#             batch_slices = torch.from_numpy(batch_slices).unsqueeze(1).float().cuda()  # [batch_size, 1, height, width]
#             batch_slices = repeat(batch_slices, 'b c h w -> b (repeat c) h w', repeat=3)  # 扩展为三通道
#
#             # 模型推理
#             net.eval()
#             with torch.no_grad():
#                 batch_slices = (batch_slices - batch_slices.min()) / (batch_slices.max() - batch_slices.min())
#                 outputs = net(batch_slices, multimask_output, patch_size[0])
#                 output_masks = outputs['masks']  # 获取输出掩码
#
#                 # 计算每个像素的最大概率类别
#                 probs = torch.softmax(output_masks, dim=1)
#                 out = torch.argmax(probs, dim=1).cpu().detach().numpy()  # [batch_size, height, width]
#
#                 # 将预测结果调整回原始大小并保存
#                 for i, ind in enumerate(range(start_idx, end_idx)):
#                     pred = out[i]
#                     x, y = image[:, :, ind].shape[0], image[:, :, ind].shape[1]
#                     if pred.shape[0] != x or pred.shape[1] != y:
#                         pred = zoom(pred, (x / pred.shape[0], y / pred.shape[1]), order=0)
#                     prediction[:, :, ind] = pred
#
#     else:  # 处理二维图像
#         x, y = image.shape[-2:]
#         if x != patch_size[0] or y != patch_size[1]:
#             image = zoom(image, (patch_size[0] / x, patch_size[1] / y), order=3)
#         inputs = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().cuda()
#         inputs = repeat(inputs, 'b c h w -> b (repeat c) h w', repeat=3)
#         net.eval()
#         with torch.no_grad():
#             outputs = net(inputs, multimask_output, patch_size[0])
#             output_masks = outputs['masks']
#             out = torch.argmax(torch.softmax(output_masks, dim=1), dim=1).squeeze(0)
#             prediction = out.cpu().detach().numpy()
#             if x != patch_size[0] or y != patch_size[1]:
#                 prediction = zoom(prediction, (x / patch_size[0], y / patch_size[1]), order=0)
#
#     # 计算评估指标
#     metric_list = []
#     dice_list = []
#     hd95_list = []
#     for ind in range(prediction.shape[2]):  # 遍历切片
#         pred_slice = prediction[:, :, ind] > 0
#         label_slice = label[:, :, ind] > 0
#         dice, hd95 = calculate_metric_percase(pred_slice, label_slice)
#         dice_list.append(dice)
#         hd95_list.append(hd95)
#
#     # 计算每类的平均指标
#     mean_dice = np.mean(dice_list)
#     mean_hd95 = np.mean(hd95_list)
#     metric_list.append((mean_dice, mean_hd95))
#
#     # 保存结果
#     if test_save_path is not None:
#         save_slices_as_images(image, label, prediction, test_save_path, case)
#
#     return metric_list


#    batch_size = 8  现在的做法，可能有点问题，可以换用上边的代码
def test_single_volume(image, label, net, classes=1, multimask_output=False, patch_size=[256, 256], input_size=[224, 224],
                       test_save_path=None, case=None, z_spacing=1):
    # 将输入数据转换为 NumPy 数组
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    # print('1',image.shape) #(8,112,112)
    # img = image[0,:,:]
    # img = (img /img.max()*255).astype(np.uint8)
    # label = label[0,:,:]
    # label = (label>0).astype(np.uint8)*255
    # cv2.imshow('a', np.hstack([img.astype(np.uint8),label.astype(np.uint8)]))
    # # cv2.imshow('a',img)
    # cv2.waitKey(0)

    if len(image.shape) == 3:  # 处理三维图像
        prediction = np.zeros_like(label)  # 初始化预测结果
        num_slices = image.shape[0]  # 获取切片数量
        # print(image.shape)

        # 按批次处理切片（每次处理8张切片）
        batch_size = 8
        for start_idx in range(0, num_slices, batch_size):
            end_idx = min(start_idx + batch_size, num_slices)  # 计算当前批次的结束位置
            batch_slices = []

            # 预处理每个切片并添加到批次中
            for ind in range(start_idx, end_idx):
                slice = image[ind, :, :]
                # slice = image[ind, :, :]
                # print(slice.shape)
                x, y = slice.shape[0], slice.shape[1]

                # 调整切片大小到 input_size
                if x != input_size[0] or y != input_size[1]:
                    slice = zoom(slice, (input_size[0] / x, input_size[1] / y), order=3)

                # 调整切片大小到 patch_size
                new_x, new_y = slice.shape[0], slice.shape[1]
                if new_x != patch_size[0] or new_y != patch_size[1]:
                    slice = zoom(slice, (patch_size[0] / new_x, patch_size[1] / new_y), order=3)

                batch_slices.append(slice)

            # 将批次数据转换为模型输入格式
            batch_slices = np.stack(batch_slices, axis=0)  # [batch_size, height, width]
            # print(batch_slices.shape)
            batch_slices = torch.from_numpy(batch_slices).unsqueeze(1).float().cuda()  # [batch_size, 1, height, width]

            # 归一化和填充
            batch_slices = (batch_slices - batch_slices.min()) / (batch_slices.max() - batch_slices.min())  # 归一化
            batch_slices = repeat(batch_slices, 'b c h w -> b (repeat c) h w', repeat=3)  # 扩展为三通道

            # 填充为正方形
            h, w = batch_slices.shape[-2], batch_slices.shape[-1]
            padh = patch_size[0] - h
            padw = patch_size[1] - w
            batch_slices = F.pad(batch_slices, (0, padw, 0, padh))  # 填充

            # 模型推理
            net.eval()
            with torch.no_grad():
                outputs = net(batch_slices, multimask_output, patch_size[0])
                output_masks = outputs['masks']  # 获取输出掩码
                # print(output_masks.shape)
                # 计算每个像素的最大概率类别
                probs = torch.softmax(output_masks, dim=1)
                out = torch.argmax(probs, dim=1).cpu().detach().numpy()  # [batch_size, height, width]
                # print(image.shape)

                # 将预测结果调整回原始大小并保存
                for i, ind in enumerate(range(start_idx, end_idx)):
                    pred = out[i]
                    # print(image.shape)
                    # x, y = image[ind, :, :].shape[0], image[ind, :, :].shape[1]
                    x, y = image[ind].shape
                    # print("111",x,y)
                    if pred.shape[0] != x or pred.shape[1] != y:
                        pred = zoom(pred, (x / pred.shape[0], y / pred.shape[1]), order=0)
                        # print(pred.shape)
                    # cv2.imshow('pred',(pred*255).astype(np.uint8))
                    # prediction[:, ind, :] = pred
                    prediction[ind] = pred
                    # print('2',prediction.shape)

    else:  # 处理二维图像
        x, y = image.shape[-2:]
        if x != patch_size[0] or y != patch_size[1]:
            image = zoom(image, (patch_size[0] / x, patch_size[1] / y), order=3)
        inputs = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().cuda()
        inputs = repeat(inputs, 'b c h w -> b (repeat c) h w', repeat=3)
        net.eval()
        with torch.no_grad():
            outputs = net(inputs, multimask_output, patch_size[0])
            output_masks = outputs['masks']
            out = torch.argmax(torch.softmax(output_masks, dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
            if x != patch_size[0] or y != patch_size[1]:
                prediction = zoom(prediction, (x / patch_size[0], y / patch_size[1]), order=0)

    # 计算评估指标
    metric_list = []
    dice_list = []
    hd95_list = []
    # print(prediction.shape,'3')
    for ind in range(prediction.shape[0]):  # 遍历切片
        if(ind == 0 or ind == 7 ):
            pred_slice = prediction[ind, :, :] > 0
            label_slice = label[ind, :, :] > 0

            # pred_la = pred_slice.astype(np.uint8) * 255
            # label_la = label_slice.astype(np.uint8)*255
            # cv2.imshow('a', np.hstack([pred_la.astype(np.uint8),label_la.astype(np.uint8)]))
            # # cv2.imshow('a',img)
            # cv2.waitKey(0)
            print(case, ind, "pred_sum=", pred_slice.sum(), "gt_sum=", label_slice.sum())
            dice, hd95 = calculate_metric_percase(pred_slice, label_slice)
            dice_list.append(dice)
            hd95_list.append(hd95)

    # 计算每类的平均指标
    mean_dice = np.mean(dice_list)
    std_dice = np.std(dice_list)
    mean_hd95 = np.mean(hd95_list)
    std_hd95 = np.std(hd95_list)
    # metric_list.append((mean_dice, mean_hd95))
    # metric_list.append({
    #     "Dice_mean": mean_dice,
    #     "Dice_std": std_dice,
    #     "HD95_mean": mean_hd95,
    #     "HD95_std": std_hd95
    # })

    # 保存结果
    if test_save_path is not None:
        save_slices_as_images(image, label, prediction, test_save_path, case)

    return {
        "Dice_mean": mean_dice,
        "Dice_std": std_dice,
        "HD95_mean": mean_hd95,
        "HD95_std": std_hd95
    }