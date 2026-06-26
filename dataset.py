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
    - mask_mode: 'random' | 'uniform' | 'block' | 'large_gap' | 'mixed'
    - blind_interpolation: 盲插值开关。
    - large_gap_prob: 'mixed' 模式下选择大间距缺失的概率 (default 0.5)
    """
    def __init__(self, clean_files, data_shape, mask_ratio_range=(0.3, 0.7),
                 mask_mode='random', blind_interpolation=False,
                 large_gap_prob=0.5):
        self.clean_files = clean_files
        self.data_shape = data_shape
        self.mask_ratio_range = mask_ratio_range
        self.mask_mode = mask_mode
        self.blind_interpolation = blind_interpolation
        self.large_gap_prob = large_gap_prob

    def __len__(self):
        return len(self.clean_files)

    def _get_mask_cols_large_gap(self, candidate_cols, num_mask):
        """大间距缺失：将 mask 拆成 2~4 个连续大缺口，分散在候选列中。"""
        n_candidates = len(candidate_cols)
        if num_mask >= n_candidates:
            return candidate_cols.copy()

        num_gaps = np.random.randint(2, 5)  # 2~4 个大缺口
        num_gaps = min(num_gaps, num_mask)   # 不能比 mask 总数还多

        # 把 num_mask 均分到各个 gap
        gap_sizes = np.ones(num_gaps, dtype=int) * (num_mask // num_gaps)
        gap_sizes[:num_mask % num_gaps] += 1  # 余数分配到前面的 gap

        # 随机打乱 gap 顺序
        np.random.shuffle(gap_sizes)

        # 计算可用区间：n_candidates 个候选列，减去要 mask 的总数，剩下的是"间隔空间"
        total_gap_space = n_candidates - num_mask

        # 在每个 gap 前后留出至少 min_sep 的间隔
        min_sep = max(1, total_gap_space // (num_gaps + 1))
        # 随机分配间隔
        if num_gaps > 1:
            separators = np.random.dirichlet(np.ones(num_gaps + 1)) * total_gap_space
            separators = np.maximum(separators.astype(int), min_sep)
            # 调整使总和正确
            diff = total_gap_space - separators.sum()
            separators[-1] += diff
        else:
            separators = np.array([total_gap_space // 2, total_gap_space - total_gap_space // 2])

        # 放置 gap
        mask_cols = []
        pos = 0
        for gi in range(num_gaps):
            pos += separators[gi]
            end = pos + gap_sizes[gi]
            mask_cols.extend(candidate_cols[pos:end].tolist())
            pos = end
        # 最后一个 separator 是末尾的空白

        return np.array(mask_cols, dtype=int)

    def _get_mask_cols(self, candidate_cols, num_mask):
        """从候选列 candidate_cols 中选取 num_mask 列进行掩码。"""
        n_candidates = len(candidate_cols)
        if num_mask >= n_candidates:
            return candidate_cols.copy()

        mode = self.mask_mode
        # 'mixed' 模式：每个样本随机选择 random 或 large_gap
        if mode == 'mixed':
            mode = 'large_gap' if np.random.random() < self.large_gap_prob else 'random'

        if mode == 'random':
            return np.random.choice(candidate_cols, num_mask, replace=False)

        elif mode == 'large_gap':
            return self._get_mask_cols_large_gap(candidate_cols, num_mask)

        elif mode == 'uniform':
            if num_mask <= 1:
                return np.random.choice(candidate_cols, num_mask, replace=False)
            step = n_candidates / num_mask
            offset = np.random.uniform(0, step)
            idxs = (np.arange(num_mask) * step + offset).astype(int)
            idxs = np.clip(idxs, 0, n_candidates - 1)
            idxs = np.unique(idxs)
            return candidate_cols[idxs]

        elif mode == 'block':
            if num_mask >= n_candidates:
                return candidate_cols.copy()
            start = np.random.randint(0, n_candidates - num_mask + 1)
            return candidate_cols[start:start + num_mask]

        else:
            raise ValueError(f"Unknown mask_mode: {self.mask_mode}")

    def __getitem__(self, idx):
        # ---- 1. load clean ----
        clean_np = np.load(self.clean_files[idx])  # (H, W)
        clean = torch.from_numpy(clean_np).float().unsqueeze(0)  # (1,H,W)

        _, H, W = clean.shape

        # ---- 2. 计算有效列掩码（盲插值用） ----
        # 有效列：clean 中非全零的列（即原本没有缺失的道）
        col_valid = np.abs(clean_np).max(axis=0) > 1e-6  # (W,)
        valid_cols = np.where(col_valid)[0]

        # ---- 3. 归一化 ----
        max_val = torch.max(clean.abs())
        clean_norm = clean / max_val

        # ---- 4. masked = clean_norm 的副本 ----
        masked_norm = clean_norm.clone()

        # ---- 5. 选择掩码列 ----
        min_r, max_r = self.mask_ratio_range
        mask_ratio = np.random.uniform(min_r, max_r)

        if self.blind_interpolation and len(valid_cols) > 0:
            # 盲插值模式：只在有效列（非缺失道）上添加掩码
            # mask_ratio 是相对于全部道数 W 的比例，但只作用于有效列
            num_mask = int(len(valid_cols) * mask_ratio)
            num_mask = max(1, min(num_mask, len(valid_cols)))
            mask_cols = self._get_mask_cols(valid_cols, num_mask)
        else:
            num_mask = int(W * mask_ratio)
            num_mask = max(1, min(num_mask, W))
            mask_cols = self._get_mask_cols(np.arange(W), num_mask)

        masked_norm[:, :, mask_cols] = 0

        # ---- 6. 构造 loss_mask ----
        # 盲插值策略：只在有效列上选 mask，loss 也只算有效列
        # 自然缺失列 label=0，如果算 loss 会迫使模型输出 0，反而学不到插值
        # 模型通过有效列的信号学习数据流形，推理时自然会"脑补"缺失列
        if self.blind_interpolation and len(valid_cols) > 0:
            loss_mask = torch.zeros(1, H, W, dtype=torch.float32)
            loss_mask[:, :, valid_cols] = 1.0
        else:
            loss_mask = torch.ones(1, H, W, dtype=torch.float32)

        return masked_norm, clean_norm, loss_mask
