import os
import time
import sys
from tqdm import tqdm
import logging
import numpy as np
import argparse
import random
import torch
import torch.nn as nn
from thop import profile
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
from utils import test_single_volume
from importlib import import_module
from segment_anything import sam_model_registry
from datasets.dataset_synapse import Synapse_dataset
import segmentation_models_pytorch as smp
import cv2
from icecream import ic

# class_to_name = {1: 'spleen', 2: 'right kidney', 3: 'left kidney', 4: 'gallbladder', 5: 'liver', 6: 'stomach', 7: 'aorta', 8: 'pancreas'}
class_to_name = {1: 'prostate'}


#在测试过程中，准备测试集并进行预处理
def inference(args, multimask_output, db_config, model, test_save_path=None):
    db_test = db_config['Dataset'](base_dir=args.volume_path, list_dir=args.list_dir, split='test_vol')
    #从指定目录加载测试数据集，然后使用DataLoader创建测试数据加载器，并将模型设置为评估模式。
    testloader = DataLoader(db_test, batch_size=1, shuffle=True, num_workers=1)
    logging.info(f'{len(testloader)} test iterations per epoch')
    model.eval()
    metric_list = []
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        # print(sampled_batch['image'].shape)#torch.Size([1, 238, 251, 24])
        # print(sampled_batch['label'].shape)
        # image, label, case_name = sampled_batch['image'].permute(0,3,1,2), sampled_batch['label'].permute(0,3,1,2), sampled_batch['case_name'][0]
        image, label, case_name = sampled_batch['image'], sampled_batch['label'], sampled_batch['case_name'][0]
        # image = image / image.max() * 255
        # print(image.shape)  #[1,8,112,112]


        # img = image.cpu().numpy()[0,0,:,:]
        # img = (img /img.max()*255).astype(np.uint8)
        # label = label.cpu().numpy()[0,0,:,:]
        # cv2.imshow('a', np.hstack([img.astype(np.uint8),label.astype(np.uint8)]))
        # # cv2.imshow('a',img)
        # cv2.waitKey(0)

        # 调试输出 metric_i，确认其返回格式
        #调用test_single_volume函数对单个体积的图像进行测试，该函数会对图像进行预处理并调用模型进行预测
        metric_i = test_single_volume(image, label, model, classes=args.num_classes, multimask_output=args.multimask_output,
                                      patch_size=[args.img_size, args.img_size],
                                      input_size=[args.input_size, args.input_size],
                                      test_save_path=test_save_path, case=case_name, z_spacing=db_config['z_spacing'])
        # ic(metric_i)  # 调试用

        # 修改：检查 metric_i 是否为空，并正确解包
        # if not metric_i or not isinstance(metric_i[0], tuple):
        #     logging.warning(f"Metric for case {case_name} is invalid: {metric_i}. Skipping.")
        #     continue
        if (not isinstance(metric_i, dict) or
            "Dice_mean" not in metric_i or
            "HD95_mean" not in metric_i):
            logging.warning(f"Metric for case {case_name} is invalid: {metric_i}. Skipping.")
            continue

        # 提取 mean_dice 和 mean_hd95
        # mean_dice, mean_hd95 = metric_i[0]
        # logging.info('idx %d case %s mean_dice %f mean_hd95 %f' % (
        #     i_batch, case_name, mean_dice, mean_hd95
        # ))

        mean_dice = metric_i["Dice_mean"]
        std_dice = metric_i["Dice_std"]
        mean_hd95 = metric_i["HD95_mean"]
        std_hd95 = metric_i["HD95_std"]

        logging.info(
            f'idx{i_batch} case {case_name}  '
            f'mDice {mean_dice:.4f} ± {std_dice:.4f}  '
            f'mHD95 {mean_hd95:.4f} ± {std_hd95:.4f}'
        )


        # 添加到 metric_list
        metric_list.append([mean_dice, std_dice, mean_hd95, std_hd95])

    if len(metric_list) == 0:
        logging.error("No valid metrics collected during inference.")
        return 0

    metric_array = np.array(metric_list)  # 转换为 NumPy 数组
    # metric_mean = np.mean(metric_array, axis=0)  # 按列计算均值

    dice_mean = np.mean(metric_array[:, 0])
    dice_std = np.std(metric_array[:, 0], ddof=1)
    hd95_mean = np.mean(metric_array[:, 2])
    hd95_std = np.std(metric_array[:, 2], ddof=1)

    # Logging mean results
    # for i in range(1, args.num_classes + 1):
    #     try:
    #         logging.info('Mean class %d name %s mean_dice %f mean_hd95 %f' % (
    #             i, class_to_name[i], metric_mean[0], metric_mean[1]))
    #     except KeyError:
    #         logging.info('Mean class %d mean_dice %f mean_hd95 %f' % (i, metric_mean[0], metric_mean[1]))

    logging.info(f'Final Result: mDice {dice_mean:.4f} ± {dice_std:.4f}')
    logging.info(f'mHD95 {hd95_mean:.4f} ± {hd95_std:.4f}')

    # performance = np.mean(metric_list, axis=0)[0]
    # mean_hd95 = np.mean(metric_list, axis=0)[1]


    # logging.info('Testing performance in best val model: mean_dice : %f mean_hd95 : %f' % (performance, mean_hd95))
    logging.info("Testing Finished!")
    return 1


def config_to_dict(config):
    items_dict = {}
    with open(config, 'r') as f:
        items = f.readlines()
    for i in range(len(items)):
        key, value = items[i].strip().split(': ')
        items_dict[key] = value
    return items_dict



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=None, help='The config file provided by the trained model')
    parser.add_argument('--volume_path', type=str, default=
    './datasets/EcoNet_Dynamic/test_vol_h5')
    parser.add_argument('--dataset', type=str, default='Synapse', help='Experiment name')
    parser.add_argument('--num_classes', type=int, default=1)
    parser.add_argument('--list_dir', type=str, default='lists/lists_Synapse/', help='list_dir')
    parser.add_argument('--output_dir', type=str, default='yourpath/test_output50')
    parser.add_argument('--img_size', type=int, default=512, help='Input image size of the network')
    parser.add_argument('--input_size', type=int, default=224, help='The input size for training SAM model')
    parser.add_argument('--seed', type=int,
                        default=1234, help='random seed')
    parser.add_argument('--is_savenii', type=str, default=True, help='Whether to save results during inference')
    parser.add_argument('--multimask_output', type=str, default=False, help='Whether to save results during inference')
    parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
    parser.add_argument('--ckpt', type=str, default='checkpoints/sam_vit_b_01ec64.pth',
                        help='Pretrained checkpoint')
    parser.add_argument('--lora_ckpt', type=str, default=
    'EchoNet_Dynamic/output/Synapse_512_pretrain_vit_b_epo300_bs8_lr0.005/epoch_299.pth',
                        help='The checkpoint from LoRA')
    parser.add_argument('--vit_name', type=str, default='vit_b', help='Select one vit model')
    parser.add_argument('--rank', type=int, default=4, help='Rank for LoRA adaptation')
    parser.add_argument('--module', type=str, default='sam_lora_image_encoder')

    args = parser.parse_args()

    if args.config is not None:
        # overwtite default configurations with config file\
        config_dict = config_to_dict(args.config)
        for key in config_dict:
            setattr(args, key, config_dict[key])

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    dataset_name = args.dataset
    dataset_config = {
        'Synapse': {
            'Dataset': Synapse_dataset,
            'volume_path': args.volume_path,
            'list_dir': args.list_dir,
            'num_classes': args.num_classes,
            'z_spacing': 1
        }
    }
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # register model
    sam, img_embedding_size = sam_model_registry[args.vit_name](image_size=args.img_size,
                                                                num_classes=args.num_classes,
                                                                checkpoint=args.ckpt, pixel_mean=[0, 0, 0],
                                                                pixel_std=[1, 1, 1])

    pkg = import_module(args.module)
    net = pkg.LoRA_Sam(sam, args.rank).cuda()

    assert args.lora_ckpt is not None
    net.load_lora_parameters(args.lora_ckpt)



    # ==============================
    # 只跑一个样本，计算 FLOPs / Params / FPS
    # ==============================

    def try_profile(net, input_size=(1,3,224,224), device='cuda',multimask_output=False, image_size=224):
        x = torch.randn(input_size).to(device)

        class _Wrapper(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
            def forward(self, inp):
                try:
                    return self.m(inp, multimask_output, image_size)
                except Exception as e:
                    print(f"[Warning] Forward call failed: {e}")
                    raise e

        wrapper = _Wrapper(net).to(device).eval()
        params_M = sum(p.numel() for p in net.parameters()) / 1e6
        trainparams_M = sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6

        try:
            from fvcore.nn import FlopCountAnalysis
            flops_fv = FlopCountAnalysis(wrapper, torch.randn(input_size))
            flops_G = flops_fv.total() / 1e9
            print(f"[fvcore] FLOPs: {flops_G:.2f} G")
        except Exception as e_fv:
            print(f"[Warning] fvcore profiling failed: {e_fv}")
            flops_G = 0
        #   若fvcore失败，尝试thop
        if flops_G == 0:
            try:
                from thop import profile
                flops, thop_params = profile(wrapper.cpu(), inputs=(torch.randn(input_size),), verbose=False)
                flops_G = flops / 1e9
                print(f"[thop] Params: {thop_params / 1e6:.2f} M | FLOPs: {flops_G:.2f} G")
            except Exception as e_thop:
                print(f"[Warning] thop profiling failed: {e_thop}")
                flops_G = None

        with torch.no_grad():
            x_dev = torch.randn(input_size).to(device)
            wrapper.to(device)
            for _ in range(10): _ = wrapper(x_dev)
            torch.cuda.synchronize()
            start = time.time()
            N = 30
            for _ in range(N): _ = wrapper(x_dev)
            torch.cuda.synchronize()
            end = time.time()
            avg_ms = (end - start) / N * 1000
            fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

        print("\n======== Model Profile Summary ========")
        print(f"Params (counted): {params_M:.2f} M")
        print(f"TrainParams (counted): {trainparams_M:.2f} M")
        print(f"FLOPs (G): {flops_G:.2f}")
        print(f"Speed: {avg_ms:.2f} ms/frame  ({fps:.2f} FPS)")
        print("======================================\n")

    # 调用：只测一个输入（不跑整个数据集）
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    try_profile(net,
                input_size=(1, 3, args.img_size, args.img_size),
                device=device,
                multimask_output=args.multimask_output,
                image_size=args.img_size)

    # 如果只想测指标而不跑测试集，加上 exit()
    exit()


    # print(net.state_dict())
    # 1
    #############


    # if args.num_classes > 1:
    #     multimask_output = True
    # else:
    #     multimask_output = False
    #
    # # initialize log
    # log_folder = os.path.join(args.output_dir, 'test_log')
    # os.makedirs(log_folder, exist_ok=True)
    # logging.basicConfig(filename=log_folder + '/' + 'log.txt', level=logging.INFO,
    #                     format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    # logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    # logging.info(str(args))
    #
    # if args.is_savenii:
    #     test_save_path = os.path.join(args.output_dir, 'predictions')
    #     os.makedirs(test_save_path, exist_ok=True)
    # else:
    #     test_save_path = None
    #
    inference(args, multimask_output, dataset_config[dataset_name], net, test_save_path)
