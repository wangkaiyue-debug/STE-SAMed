import argparse
import logging
import os
import random
import sys
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
from utils import DiceLoss, Focal_loss
from torchvision import transforms
import cv2
from icecream import ic

def calc_loss(outputs, low_res_label_batch, ce_loss, dice_loss, dice_weight:float=0.8):
    low_res_logits = outputs['low_res_logits']
    # for idx in range(8):
    #     img = torch.argmax(low_res_logits,dim=1)
    #     img = img.cpu().numpy()[idx]
    #     cv2.imshow('a',img.astype(np.uint8)*255)
    #     cv2.waitKey(0)
    #     print(idx)
    loss_ce = ce_loss(low_res_logits, low_res_label_batch.long())
    # loss_ce = ce_loss(low_res_logits, low_res_label_batch[:].long())
    loss_dice = dice_loss(low_res_logits, low_res_label_batch, softmax=True)
    loss = (1 - dice_weight) * loss_ce + dice_weight * loss_dice
    return loss, loss_ce, loss_dice
# def calc_loss(outputs, low_res_label_batch, ce_loss, dice_loss, dice_weight: float = 0.8):
#     low_res_logits = outputs['low_res_logits']  # shape: [B, C, H, W]
#
#     # 仅选择第0张和最后一张图像（索引为0和-1）
#     selected_logits = torch.cat([low_res_logits[0:1], low_res_logits[-1:]], dim=0)  # [2, C, H, W]
#     selected_labels = torch.cat([low_res_label_batch[0:1], low_res_label_batch[-1:]], dim=0)  # [2, H, W]
#
#     # 分别计算损失
#     loss_ce = ce_loss(selected_logits, selected_labels.long())
#     loss_dice = dice_loss(selected_logits, selected_labels, softmax=True)
#
#     # 混合损失
#     loss = (1 - dice_weight) * loss_ce + dice_weight * loss_dice
#
#     return loss, loss_ce, loss_dice



def trainer_synapse(args, model, snapshot_path, multimask_output, low_res):
    from datasets.dataset_synapse import Synapse_dataset, RandomGenerator #导入数据集
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,    #配置日志輸出
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr  #获取超参数
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
    def collate_fn(batch):
        batch = [item for item in batch if item is not None]
        if len(batch) ==0:
            return {'image': torch.empty(0), 'label': torch.empty(0), 'low_res_label': torch.empty(0)}
        if len(batch) <8:
            return None
        return torch.utils.data.dataloader.default_collate(batch)
    # max_iterations = args.max_iterations
    # db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train", #並构建训练数据集
    #                            transform=transforms.Compose(
    #                                [RandomGenerator(output_size=[args.img_size, args.img_size], low_res=[low_res, low_res])]))
    db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train",  # 並构建训练数据集
                               transform=transforms.Compose(
                                   [RandomGenerator(output_size=[args.img_size, args.img_size],
                                                    low_res=[low_res, low_res])]))
    print("The length of train set is: {}".format(len(db_train)))

    def worker_init_fn(worker_id): #定义每个dataloader工作进程的随即种子
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True,
                             worker_init_fn=worker_init_fn,collate_fn=collate_fn)  #创建训练数据加载器
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    ce_loss = CrossEntropyLoss()  #初始化交叉商和Dice损失函数
    dice_loss = DiceLoss(num_classes + 1)
    if args.warmup: #如果warmup启用，设置初始学习率较低，否则使用基础学习率
        b_lr = base_lr / args.warmup_period
    else:
        b_lr = base_lr
    if args.AdamW: #选择adamw或SGD优化器
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=b_lr, betas=(0.9, 0.999), weight_decay=0.1)
    else:
        optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=b_lr, momentum=0.9, weight_decay=0.0001)  # Even pass the model.parameters(), the `requires_grad=False` layers will not update

    writer = SummaryWriter(snapshot_path + '/log')
    iter_num = 0
    max_epoch = args.max_epochs
    stop_epoch = args.stop_epoch
    max_iterations = args.max_epochs * len(trainloader)  # max_epoch = max_iterations // len(trainloader) + 1
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    best_performance = 0.0

    iterator = tqdm(range(max_epoch), ncols=70) #使用tqdm显示训练进度，开始每个epoch的训练
    for epoch_num in iterator: #依次处理每个epoch和batch的数据  iterator自动更新进度条，显示训练进度
        for i_batch, sampled_batch in enumerate(trainloader):  #i_batch是batch的编号, sampled_batch是当前批次的数据，

            if sampled_batch is None:
                continue
            #  sampled_batch是一个字典，包含image label
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']  # [b, c, h, w], [b, h, w]
            # print(image_batch.min(), image_batch.max(), image_batch.shape)
            # hzd
            # img = image_batch.cpu().numpy()[0,0]
            image_batch = image_batch/image_batch.max() * 3
            # label = label_batch.cpu().numpy()[0]
            # cv2.imshow('a', np.hstack([img.astype(np.uint8),label.astype(np.uint8)]))
            # cv2.imshow('a',label.astype(np.uint8))
            # cv2.waitKey(0)
            if 'low_res_label' not in sampled_batch:
                logging.error(f"Missing 'low_res_label' in baaaaaaaatch aat iteration{iter_num}")
                continue
            low_res_label_batch = sampled_batch['low_res_label'] #low_res_label_batch是另一个标签数据，低分辨率的标签图
            # print(low_res_label_batch.max())
            # print(low_res_label_batch.min())
            # label = low_res_label_batch.cpu().numpy()[0]
            # # cv2.imshow('a', np.hstack([img.astype(np.uint8),label.astype(np.uint8)]))
            # cv2.imshow('a', label.astype(np.uint8))
            # cv2.waitKey(0)

            # low_res_label_batch = (low_res_label_batch-low_res_label_batch.min())/(low_res_label_batch.max() - low_res_label_batch.min())
            #
            low_res_label_batch = torch.clamp(low_res_label_batch,min=0,max=1).long()
            # label = 255*(low_res_label_batch.cpu().numpy()[0])
            # # cv2.imshow('a', np.hstack([img.astype(np.uint8),label.astype(np.uint8)]))
            # cv2.imshow('a', label.astype(np.uint8))
            # cv2.waitKey(0)

            image_batch, label_batch = image_batch.cuda(), label_batch.cuda() #转移到GPU上加速训练
            low_res_label_batch = low_res_label_batch.cuda()
            assert image_batch.max() <= 3, f'image_batch max: {image_batch.max()}'

            #前向传播并计算损失
            outputs = model(image_batch, multimask_output, args.img_size)
            # print(outputs['masks'].min(),outputs['masks'].max())
            # print(image_batch.shape, args.img_size)
            # hzd
            loss, loss_ce, loss_dice = calc_loss(outputs, low_res_label_batch, ce_loss, dice_loss, args.dice_param)

            optimizer.zero_grad()#反向传播并更新参数
            loss.backward()
            optimizer.step()

            if args.warmup and iter_num < args.warmup_period: #若使用warmup，动态调整学习率
                lr_ = base_lr * ((iter_num + 1) / args.warmup_period)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr_
            else:
                if args.warmup:
                    shift_iter = iter_num - args.warmup_period
                    assert shift_iter >= 0, f'Shift iter is {shift_iter}, smaller than zero'
                else:
                    shift_iter = iter_num
                lr_ = base_lr * (1.0 - shift_iter / max_iterations) ** 0.9  # learning rate adjustment depends on the max iterations
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr_

            iter_num = iter_num + 1   #更新迭代并记录到TensorBoard
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)
            writer.add_scalar('info/loss_dice', loss_dice, iter_num)

            logging.info('iteration %d : loss : %f, loss_ce: %f, loss_dice: %f' % (iter_num, loss.item(), loss_ce.item(), loss_dice.item()))

            if iter_num % 20 == 0:  #每20次迭代保存图像和预测结果到TensorBoard
                image = image_batch[1, 0:1, :, :]
                image = (image - image.min()) / (image.max() - image.min())
                writer.add_image('train/Image', image, iter_num)
                output_masks = outputs['masks']
                # print(output_masks.shape)
                # img = torch.argmax(output_masks,dim=1)
                # img = img.cpu().numpy()[0]
                # cv2.imshow('a',img.astype(np.uint8)*255)
                # cv2.waitKey(0)
                # 获取 softmax 后的类别预测
                # print(output_masks.min(),output_masks.max())
                output_masks = torch.argmax(torch.softmax(output_masks, dim=1), dim=1)  # shape: [2, 512, 512]
                # foregggground = (output_masks>0).float().mean()
                # print('foreground',foregggground.item())

                # 将结果移到 CPU，并分离梯度，再转换为 NumPy 数组
                output_masks_np = output_masks.detach().cpu().numpy()  # shape: [2, 512, 512]

                # *提取第一个样本的预测结果
                preds = (output_masks_np[0]*255).astype(np.uint8)  # shape: [512, 512]
                preds = np.expand_dims(preds, axis=0)  # 添加通道维度，shape: [1, 512, 512]

                # 将 NumPy 数组转换为张量
                preds_tensor = torch.from_numpy(preds)

                # 保存第一个样本的预测结果到 TensorBoard
                writer.add_image('train/Prediction', preds_tensor, iter_num)

                # 处理真实标签并写入
                labs = label_batch[1, ...].unsqueeze(0) * 50  # 假设 label_batch 的形状为 [2, 512, 512]
                writer.add_image('train/GroundTruth', labs, iter_num)
                #*
        save_interval = 20 # int(max_epoch/6) #每隔20论保存模型快照
        # epoch_num = epoch_num + 160
        if (epoch_num + 1) % save_interval == 0:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            try:
                model.save_lora_parameters(save_mode_path)
            except:
                model.module.save_lora_parameters(save_mode_path)
            logging.info("save model to {}".format(save_mode_path))

        if epoch_num >= max_epoch - 1 or epoch_num >= stop_epoch - 1:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            try:
                model.save_lora_parameters(save_mode_path)
            except:
                model.module.save_lora_parameters(save_mode_path)
            logging.info("save model to {}".format(save_mode_path))
            iterator.close()
            break

    writer.close()
    return "Training Finished!"
