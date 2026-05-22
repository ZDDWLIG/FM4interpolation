import os
import numpy as np
import torch
import torch.utils.data as data
from torch.nn import functional as F
import random

# 随机裁剪
def randomCrop(data, size=(128, 128)):
    shape = np.array(data.shape)
    lim = shape - size
    h = random.randint(0, lim[0])
    w = random.randint(0, lim[1])
    return data[h:h + size[0], w:w + size[1]]


# 随机翻转
def RandomHorizontalFlipCoord(seismic, p=0.5):
    if random.random() < p:
        return torch.flip(seismic, dims=[2])  # 水平翻转 (C,H,W)
    return seismic

def RandomVerticalFlipCoord(seismic, p=0.5):
    if random.random() < p:
        return torch.flip(seismic, dims=[1])  # 垂直翻转
    return seismic

def RandomRotateCoord(seismic, p=0.5):
    if random.random() < p:
        return torch.rot90(seismic, k=1, dims=(1, 2))
    return seismic

# class seis_dataset(data.Dataset):
#     """
#     去噪任务数据集：
#     输入：包含 noisy 和 clean 数据文件路径的列表。
#     输出：插值到指定尺寸的 noisy 和 clean 数据。
#     """
#     def __init__(self, noisy_files, clean_files, data_shape):

#         self.noisy_files = noisy_files
#         self.clean_files = clean_files
#         self.data_shape = data_shape

#         assert len(self.noisy_files) == len(self.clean_files), "Noisy 和 Clean 样本数量不一致！"

#     def __len__(self):
#         return len(self.noisy_files)

#     def __getitem__(self, idx):
#         # 直接使用提供的文件路径加载数据
#         noisy = np.load(self.noisy_files[idx])
#         clean = np.load(self.clean_files[idx])

#         noisy = torch.from_numpy(noisy).float().unsqueeze(0)
#         clean = torch.from_numpy(clean).float().unsqueeze(0)

            
#         return noisy, clean

import torch
from torch.utils import data
import numpy as np
import random

# class seis_dataset(data.Dataset):
#     """
#     插值任务数据集（GPU 版掩码生成 + GPU归一化）：
#     - 只输入 clean_files
#     - masked 输入在 GPU 上动态随机生成整列缺失
#     - masked 和 clean 按 masked 的最大值归一化
#     """
#     def __init__(self, clean_files, data_shape, mask_ratio=0.2, device="cuda"):
#         """
#         clean_files: list of clean npy file paths
#         data_shape: (C,H,W)
#         mask_ratio: 缺失列比例
#         device: "cuda" 或 "cpu"
#         """
#         self.clean_files = clean_files
#         self.data_shape = data_shape
#         self.mask_ratio = mask_ratio
#         self.device = torch.device(device)

#     def __len__(self):
#         return len(self.clean_files)

#     def __getitem__(self, idx):
#         # ---- 1. 加载 clean 数据（CPU） ----
#         clean_np = np.load(self.clean_files[idx]).T   # (H, W)

#         # ---- 2. 转换为 GPU Tensor ----
#         clean = torch.from_numpy(clean_np).float().unsqueeze(0).to(self.device)  # (1, H, W)

#         # ---- 3. 复制生成 masked 输入（GPU）----
#         masked = clean.clone()

#         _, H, W = masked.shape
#         num_mask = int(W * self.mask_ratio)

#         # ---- 4. 在 GPU 上生成随机缺失列 ----
#         mask_cols = torch.randperm(W, device=self.device)[:num_mask]

#         # ---- 5. GPU 上执行整列置零 ----
#         masked[:, :, mask_cols] = 0

#         # ====================================================
#         # ⚡ 6. 按 masked 的最大值归一化 (GPU 上操作)
#         # ====================================================
#         max_val = masked.abs().max() + 1e-8  # 防止除 0
#         masked = masked / max_val
#         clean = clean / max_val
#         # ====================================================

#         return masked, clean


import numpy as np
import torch
from torch.utils import data

# class seis_dataset(data.Dataset):
#     """
#     插值任务数据集（CPU 安全版本 + 随机缺失 + 按 masked 最大值归一化）：

#     - clean_files: npy 文件路径列表
#     - data_shape: (C,H,W)
#     - mask_ratio_range: (min_ratio, max_ratio)，例如 (0.1, 0.4)
#     - 每次 __getitem__ 都会随机生成一个缺失比例
#     """
#     def __init__(self, clean_files, data_shape, mask_ratio_range=(0.3, 0.7)):
#         self.clean_files = clean_files
#         self.data_shape = data_shape
#         self.mask_ratio_range = mask_ratio_range

#     def __len__(self):
#         return len(self.clean_files)

#     def normalize_with_stats(self, data, data_min, data_max):
#         """使用给定的最大/最小值进行归一化到 [-1, 1]"""
#         # 加上一个极小值避免分母为零
#         _range = data_max - data_min
#         norm = (data - data_min) / (_range + 1e-8)
#         return 2 * norm - 1

#     def __getitem__(self, idx):
#         # ---- 1. 加载 clean 数据（CPU） ----
#         clean_np = np.load(self.clean_files[idx]).T  # (H, W)

#         # ---- 2. 转换为 CPU Tensor ----
#         clean = torch.from_numpy(clean_np).float().unsqueeze(0)  # (1, H, W)

#         # ---- 3. clone 出 masked ----
#         masked = clean.clone()
#         _, H, W = masked.shape

#         # ==============================================
#         # ⭐ 4. 随机选择缺失比例
#         # ==============================================
#         min_r, max_r = self.mask_ratio_range
#         mask_ratio = np.random.uniform(min_r, max_r)
#         num_mask = int(W * mask_ratio)

#         # ---- 5. CPU 上随机生成缺失列 ----
#         mask_cols = np.random.choice(W, num_mask, replace=False)
#         masked[:, :, mask_cols] = 0

#         # ==============================================
#         # ⚡ 6. CPU 上按 masked 最大值归一化
#         # ==============================================
#         clean_min = torch.min(clean)
#         clean_max = torch.max(clean)

#         # # 3. 使用【含噪数据】的统计值，【同时】归一化含噪数据和干净数据
#         masked_norm = self.normalize_with_stats(masked, clean_min, clean_max)
#         clean_norm = self.normalize_with_stats(clean, clean_min, clean_max)

#         # max_val = clean.abs().max().item() + 1e-8
#         # masked = masked / max_val
#         # clean = clean / max_val
#         # return masked, clean

#         return masked_norm, clean_norm
class seis_dataset(data.Dataset):
    """
    插值任务数据集（先 clean 归一化，再 mask）：

    - clean_files: npy 文件路径列表
    - data_shape: (C,H,W)
    - mask_ratio_range: (min_ratio, max_ratio)
    - mask_mode: 'random' | 'uniform' | 'block'
    """
    def __init__(self, clean_files, data_shape, mask_ratio_range=(0.3, 0.7),
                 mask_mode='random'):
        self.clean_files = clean_files
        self.data_shape = data_shape
        self.mask_ratio_range = mask_ratio_range
        self.mask_mode = mask_mode

    def __len__(self):
        return len(self.clean_files)

    def _get_mask_cols(self, W, num_mask):
        if self.mask_mode == 'random':
            return np.random.choice(W, num_mask, replace=False)

        elif self.mask_mode == 'uniform':
            # 均匀间隔 mask，从随机偏移开始
            if num_mask <= 1:
                return np.random.choice(W, num_mask, replace=False)
            step = W / num_mask
            offset = np.random.uniform(0, step)
            cols = (np.arange(num_mask) * step + offset).astype(int)
            cols = np.clip(cols, 0, W - 1)
            return np.unique(cols)

        elif self.mask_mode == 'block':
            # 连续多道缺失
            if num_mask >= W:
                return np.arange(W)
            start = np.random.randint(0, W - num_mask + 1)
            return np.arange(start, start + num_mask)

        else:
            raise ValueError(f"Unknown mask_mode: {self.mask_mode}")

    def __getitem__(self, idx):
        # ---- 1. load clean ----
        clean_np = np.load(self.clean_files[idx])  # (H, W)
        clean = torch.from_numpy(clean_np).float().unsqueeze(0)  # (1,H,W)

        # ---- 2. 归一化 ----
        max_val = torch.max(clean.abs())
        clean_norm = clean / max_val

        # ---- 3. masked = clean_norm 的副本 ----
        masked_norm = clean_norm.clone()
        _, _, W = masked_norm.shape

        # ---- 4. mask ----
        min_r, max_r = self.mask_ratio_range
        mask_ratio = np.random.uniform(min_r, max_r)
        num_mask = int(W * mask_ratio)

        mask_cols = self._get_mask_cols(W, num_mask)
        masked_norm[:, :, mask_cols] = 0

        return masked_norm, clean_norm
