import os
import cv2
import numpy as np
import h5py
import matplotlib.pyplot as plt
from tqdm import tqdm
from collections import defaultdict

# 输入和输出路径
input_dcm_folder = "./datasets/CAMUS/1"  # DCM 数据集路径
h5_output_folder = "./datasets/CAMUS/test_vol_h5"  # h5 输出路径

# 确保输出文件夹存在
os.makedirs(h5_output_folder, exist_ok=True)

# 图像预处理参数
a_min, a_max = -125, 275  # 图像裁剪范围
b_min, b_max = 0.0, 1.0  # 图像归一化范围
pixel_threshold = 0      #Mask文件中像素值为1的最小数量

# 定义调整形状的函数
def adjust_to_shape(slice_data, target_shape):
    """
    调整切片到目标形状：如果小于目标形状，则填充；如果大于目标形状，则裁剪。
    """
    height, width = slice_data.shape
    target_height, target_width = target_shape

    # 如果切片过大，裁剪到目标大小
    if height > target_height or width > target_width:
        start_h = (height - target_height) // 2
        start_w = (width - target_width) // 2
        slice_data = slice_data[start_h:start_h + target_height, start_w:start_w + target_width]

    # 如果切片过小，填充到目标大小
    height, width = slice_data.shape
    pad_height = target_height - height
    pad_width = target_width - width

    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top
    pad_left = pad_width // 2
    pad_right = pad_width - pad_left

    slice_data = np.pad(slice_data,
                        ((pad_top, pad_bottom), (pad_left, pad_right)),
                        mode='constant', constant_values=0)
    return slice_data

# 处理 DCM 数据并生成 H5 文件
case_number = 1
for subfolder_name in tqdm(sorted(os.listdir(input_dcm_folder)), desc="Processing DCM folders"):
    subfolder_path = os.path.join(input_dcm_folder, subfolder_name)

    if not os.path.isdir(subfolder_path):
        continue

    us_folder_path = subfolder_path
    # us_folder_path = os.path.join(subfolder_path, 'US_FULL01')
    # if not os.path.exists(us_folder_path):
    #     print(f"Warning: No US_FULL01 folder in {subfolder_name}. Skipping.")
    #     continue

    dcm_folder = os.path.join(us_folder_path, 'image')
    mask_folder = os.path.join(us_folder_path, 'label')

    if not (os.path.exists(dcm_folder) and os.path.exists(mask_folder)):
        print(f"Warning: Missing DCM or US_Mask in {us_folder_path}. Skipping.")
        continue

    dcm_files = [f for f in os.listdir(dcm_folder) if f.endswith(('.png'))]
    dcm_files = sorted([f for f in os.listdir(dcm_folder) if f.endswith(('.png'))])
    mask_files = sorted([f for f in os.listdir(mask_folder) if f.endswith('.png')])

    image_slices = []
    label_slices = []
    reference_shape = None

    #筛选符合要求的mask文件名

    for dcm_file, mask_file in zip(dcm_files, mask_files):
        dcm_path = os.path.join(dcm_folder, dcm_file)
        mask_path = os.path.join(mask_folder, mask_file)
        print(mask_path)

        # 读取图像和标签
        image = cv2.imread(dcm_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        label = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # ---------------------------------------------------------------
        # label = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        # 映射为正确的类别索引
        label_mapped = np.zeros_like(label, dtype=np.uint8)
        label_mapped[label > 0] = 1 #所有非零值都设为1
        label = label_mapped
        # ---------------------------------------------------------------


        # 筛选条件：mask 存在且像素值为 1 的像素点数量不少于 50
        # if label is not None :
        # if label is not None and np.sum(label)>pixel_threshold:
        #     # # 确保标签为二值图像：像素值仅为 0 或 1
        #     # unique_values = np.unique(label)
        #     # if not np.array_equal(unique_values, [0, 1]) and not np.array_equal(unique_values, [0]):
        #     #     print(f"Skipping {mask_path}: not a binary image (unique values: {unique_values})")
        #     #     continue
        #
        #     # 筛选条件：像素值为 1 的点总数不少于 50
        #
        #         # 图像裁剪和归一化
        # #if np.sum(label>0)>=pixel_threshold:
        #     # 判断是不是全黑图，如果是全黑图就跳过
        #     if np.sum(label)==0:
        #         print(f"Skipping {mask_path}:mask is completely black.")
        #         continue

        image = np.clip(image, a_min, a_max)
        if a_max != a_min:
                image = (image - a_min) / (a_max - a_min)

            # 设置参考形状
        if reference_shape is None:
            reference_shape = image.shape
            print(f"Reference shape for {subfolder_name}: {reference_shape}")

            # 调整切片形状
        if image.shape != reference_shape:
            image = adjust_to_shape(image, reference_shape)
        if label.shape != reference_shape:
            label = adjust_to_shape(label, reference_shape)

            # 收集切片数据
        image_slices.append(image)
        label_slices.append(label)

            # print(f"Skipping {mask_path}")

        # 如果当前案例有有效切片，保存为 H5 文件SSS
    if image_slices and label_slices:
        image_3d = np.stack(image_slices, axis=-1)
        label_3d = np.stack(label_slices, axis=-1)

        # output_file = os.path.join(h5_output_folder, f"case{case_number:04d}.npy.h5")
        output_file = os.path.join(h5_output_folder, f"{subfolder_name}.npy.h5")
        with h5py.File(output_file, "w") as h5f:
            h5f.create_dataset("image", data=image_3d)
            h5f.create_dataset("label", data=label_3d)
            print(h5f["image"].shape)
            print(h5f["label"].shape)

        print(f"Saved {output_file}")
    else:
        print(f"No valid slices found for {subfolder_name}.")

    case_number += 1

    print("Processing completed.")
