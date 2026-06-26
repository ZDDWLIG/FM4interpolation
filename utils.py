import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.colors import ListedColormap


def seismic(iop=1):
    """
    Seismic colormap for Python
    
    Parameters:
        iop: int
            1 = min brown, zero white, max black
            2 = min red, zero white, max black
            3 = min blue, zero white, max red
            4 = custom (less used)
    
    Returns:
        M: ListedColormap
            Matplotlib colormap object
    """
    N = 40
    L = 40
    size_total = 128

    if iop == 1:
        u1 = np.concatenate([0.5*np.ones(N), np.linspace(0.5,1,size_total-N), 
                             np.linspace(1,0,size_total-N), np.zeros(N)])
        u2 = np.concatenate([0.25*np.ones(N), np.linspace(0.25,1,size_total-N),
                             np.linspace(1,0,size_total-N), np.zeros(N)])
        u3 = np.concatenate([np.zeros(N), np.linspace(0,1,size_total-N),
                             np.linspace(1,0,size_total-N), np.zeros(N)])
    elif iop == 2:
        u1 = np.concatenate([np.ones(N), np.linspace(1,1,size_total-N),
                             np.linspace(1,0,size_total-N), np.zeros(N)])
        u2 = np.concatenate([np.zeros(N), np.linspace(0,1,size_total-N),
                             np.linspace(1,0,size_total-N), np.zeros(N)])
        u3 = np.concatenate([np.zeros(N), np.linspace(0,1,size_total-N),
                             np.linspace(1,0,size_total-N), np.zeros(N)])
    elif iop == 3:
        u1 = np.concatenate([np.zeros(N), np.linspace(0,1,size_total-N-L//2), 
                             np.ones(L), np.linspace(1,0.5,size_total-L//2)])
        u2 = np.concatenate([np.zeros(N), np.linspace(0,1,size_total-N-L//2),
                             np.ones(L), np.linspace(1,0,size_total-N-L//2), np.zeros(N)])
        u3 = np.concatenate([np.linspace(0.5,1,size_total-L//2), np.ones(L),
                             np.linspace(1,0,size_total-N-L//2), np.zeros(N)])
    elif iop == 4:
        u1 = np.concatenate([np.linspace(1,1,128), np.linspace(1,0,128)])
        u2 = np.concatenate([np.linspace(0,1,128), np.linspace(1,0,128)])
        u3 = np.concatenate([np.linspace(0,1,128), np.linspace(1,1,128)])
    else:
        raise ValueError("iop must be 1,2,3 or 4")

    # 合并为 (128,3) 数组
    M = np.vstack([u1, u2, u3]).T

    return ListedColormap(M)

def denoise_sample(model, x_cond, steps=100, device='cpu', save_velocity=True, save_dir='./velocity_fields'):
    model.eval()
    
    # 初始化
    x_t = x_cond.clone()
    time_steps = torch.linspace(1, 0, steps + 1, device=device)
    velocity_list = []

    os.makedirs(save_dir, exist_ok=True)

    with torch.no_grad():
        for i in tqdm(range(steps), desc="Denoising"):
            t_now = time_steps[i]
            t_next = time_steps[i+1]
            t_model = t_now.expand(x_t.shape[0])
            
            # 预测速度场
            v_pred = model(x_t, t_model, x_cond)

            sigma_now = sigma_t(t_now.view(-1, 1, 1, 1))
            sigma_next = sigma_t(t_next.view(-1, 1, 1, 1))

            x0_pred = x_t + sigma_now * v_pred
            direction_from_x0 = x_t - x0_pred
            x_t = x0_pred + direction_from_x0 * (sigma_next / sigma_now)
            
            # 记录速度场
            if save_velocity:
                velocity_list.append(v_pred.cpu().numpy())

    if save_velocity:
        velocity_array = np.stack(velocity_list, axis=0)  # shape: [steps, B, C, H, W]
        np.save(os.path.join(save_dir, 'velocity_fields.npy'), velocity_array)
        print(f"✅ 已保存速度场序列到 {save_dir}/velocity_fields.npy")

    return x_t


import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from model import *
from dataset import *
import math
import os
import glob

import os

def split_dataset(data_path, train_ratio=0.9):
    """
    适配只有一个文件夹，里面全是 clean patch 文件的情况。
    返回训练集 clean 路径列表和验证集 clean 路径列表。
    """
    # 获取所有 patch 文件
    all_files = sorted([f for f in os.listdir(data_path) if f.endswith(".npy")])
    num_total = len(all_files)

    if num_total == 0:
        raise ValueError(f"No .npy files found in {data_path}")

    num_train = int(num_total * train_ratio)

    # 划分
    train_files = all_files[:num_train]
    val_files = all_files[num_train:]

    # 构建完整路径
    train_clean_paths = [os.path.join(data_path, f) for f in train_files]
    val_clean_paths = [os.path.join(data_path, f) for f in val_files]

    # 返回格式仍保持 (train_clean_paths, val_clean_paths)
    return train_clean_paths, val_clean_paths

import numpy as np
import matplotlib.pyplot as plt

def plot_npys(arrays, titles=None, figsize=(12, 4), cmap=seismic(2)):
    """
    可视化多个 npy 数组，每个数组一个子图。

    参数：
        arrays: list[np.ndarray]  直接传入 numpy 数组
        titles: list[str]         每个子图的标题（可选）
        figsize: tuple            整个画布大小
        cmap: str                 颜色图
    """

    num = len(arrays)


    plt.figure(figsize=figsize)

    for i, arr in enumerate(arrays):
        std = np.std(arr)
        vmin, vmax = -2 * std, 2 * std

        plt.subplot(1, num, i + 1)
        # plt.title(titles[i])
        plt.imshow(arr, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
        plt.colorbar()

    plt.tight_layout()
    plt.show()


def save_sample_images(noisy, pred, clean, epoch, save_dir="./checkpoints/samples"):
    """保存含噪 / 预测 / 干净数据对比图"""
    os.makedirs(save_dir, exist_ok=True)

    noisy_img = noisy.squeeze().cpu().numpy()
    pred_img = pred.squeeze().cpu().numpy()
    clean_img = clean.squeeze().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(noisy_img, cmap='gray')
    axes[0].set_title("Noisy Input")
    axes[0].axis("off")

    axes[1].imshow(pred_img, cmap='gray')
    axes[1].set_title(f"Prediction (Epoch {epoch})")
    axes[1].axis("off")

    axes[2].imshow(clean_img, cmap='gray')
    axes[2].set_title("Ground Truth (Clean)")
    axes[2].axis("off")

    save_path = os.path.join(save_dir, f"epoch_{epoch}_sample.png")
    plt.savefig(save_path)
    plt.close(fig)
    print(f"  -> 样本图像已保存至 {save_path}")

def normalization(data):
    min_val = np.min(data)
    max_val = np.max(data)
    if max_val == min_val:
        return np.zeros_like(data, dtype=np.float32)
    scaled_data = 2 * ((data - min_val) / (max_val - min_val)) - 1
    return scaled_data.astype(np.float32), (min_val, max_val)


def denormalization(scaled_data, min_max):
    min_val, max_val = min_max
    if max_val == min_val:
        return np.full_like(scaled_data, min_val, dtype=np.float32)
    original_data = (scaled_data + 1) / 2 * (max_val - min_val) + min_val
    return original_data.astype(np.float32)

def align_range(source, target):
    s_mean, s_std = source.mean(), source.std()
    t_mean, t_std = target.mean(), target.std()

    aligned = (source - s_mean) / (s_std + 1e-8) * t_std + t_mean
    return aligned


@torch.no_grad()
def sample_ddim(model, diffusion_helper, shape, device, cond, ddim_timesteps=50):
    times = torch.linspace(-1, diffusion_helper.timesteps - 1, steps=ddim_timesteps + 1)
    times = list(reversed(times.int().tolist()))
    time_pairs = list(zip(times[:-1], times[1:]))
    img = torch.randn(shape, device=device)

    for time, time_next in tqdm(time_pairs, desc="DDIM Sampling"):
        time_cond = torch.full((shape[0],), time, device=device, dtype=torch.long)
        pred_noise = model(img, time_cond, cond)

        alpha_t = diffusion_helper.alphas_cumprod[time]
        sqrt_one_minus_alpha_t = diffusion_helper.sqrt_one_minus_alphas_cumprod[time]
        sqrt_alpha_t = diffusion_helper.sqrt_alphas_cumprod[time]

        alpha_t_next = diffusion_helper.alphas_cumprod[time_next] if time_next >= 0 else torch.tensor(1.0).to(device)

        pred_x0 = (img - sqrt_one_minus_alpha_t * pred_noise) / sqrt_alpha_t
        pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

        dir_xt = torch.sqrt(1. - alpha_t_next) * pred_noise
        x_prev = torch.sqrt(alpha_t_next) * pred_x0 + dir_xt
        img = x_prev

    return img

@torch.no_grad()
def sample_ddim_blind(model, diffusion_helper, shape, device, cond, ddim_timesteps=50):
    """
    盲插值 DDIM 采样 + RePaint 风格 Resampling：
    每个 DDIM 步把已知道（cond ≠ 0）强制保持在前向扩散轨迹上，
    只让模型处理缺失道。

    前向路径: x_t = sqrt(alpha_cumprod[t]) * clean + sqrt(1-alpha_cumprod[t]) * noise
    """
    # DDIM 时间序列（从 T 到 0 的等间距跳跃）
    times = torch.linspace(-1, diffusion_helper.timesteps - 1, steps=ddim_timesteps + 1)
    times = list(reversed(times.int().tolist()))
    time_pairs = list(zip(times[:-1], times[1:]))

    img = torch.randn(shape, device=device)

    # 已知道掩码（整列）：cond 非零的列为已知
    known_col = (cond.abs().max(dim=2, keepdim=True)[0] > 1e-6).float()  # (B, C, 1, W)

    for time, time_next in tqdm(time_pairs, desc="DDIM Blind Sampling"):
        # ---- 1. 标准 DDIM 步 ----
        time_cond = torch.full((shape[0],), time, device=device, dtype=torch.long)
        pred_noise = model(img, time_cond, cond)

        alpha_t = diffusion_helper.alphas_cumprod[time]
        sqrt_one_minus_alpha_t = diffusion_helper.sqrt_one_minus_alphas_cumprod[time]
        sqrt_alpha_t = diffusion_helper.sqrt_alphas_cumprod[time]

        alpha_t_next = (diffusion_helper.alphas_cumprod[time_next]
                        if time_next >= 0 else torch.tensor(1.0).to(device))

        # 估计 x_0
        pred_x0 = (img - sqrt_one_minus_alpha_t * pred_noise) / sqrt_alpha_t
        pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

        # DDIM 递推
        dir_xt = torch.sqrt(1. - alpha_t_next) * pred_noise
        x_prev = torch.sqrt(alpha_t_next) * pred_x0 + dir_xt

        # ---- 2. RePaint Resampling：已知道回到前向轨迹 ----
        # x_t_next_known = sqrt(alpha_next) * cond + sqrt(1-alpha_next) * eps
        eps_new = torch.randn_like(x_prev)
        x_prev_known = torch.sqrt(alpha_t_next) * cond + torch.sqrt(1. - alpha_t_next) * eps_new
        x_prev = x_prev * (1 - known_col) + x_prev_known * known_col

        img = x_prev

    return img


@torch.no_grad()
def sample_ode_euler(model, shape, device, cond, steps=50):
    """
    使用 Euler 方法解 ODE: dx = v(x, t) dt
    从 t=0 (噪声) 积分到 t=1 (数据)
    """
    # 1. 初始化噪声 x0 ~ N(0, I)
    x = torch.randn(shape, device=device)

    # 2. 生成时间步长，从 0 到 1
    times = torch.linspace(0, 1, steps + 1, device=device)
    dt = 1.0 / steps

    for i in tqdm(range(steps), desc="Flow Matching Euler Sampling"):
        t_curr = times[i]

        # 构造 batch 时间输入
        t_input = torch.full((shape[0],), t_curr, device=device)

        # 为了兼容 SinusoidalPositionEmbeddings (它通常处理较大数值)，
        # 我们在这里把 t [0,1] 放大到 [0, 1000] 传入网络，
        # 只要和训练时保持一致即可。
        t_model_input = t_input * 999

        # 3. 预测速度场 v
        v_pred = model(x, t_model_input, cond)

        # 4. Euler 更新: x_{t+dt} = x_t + v * dt
        x = x + v_pred * dt

    return x


@torch.no_grad()
def sample_ode_euler_blind(model, shape, device, cond, steps=50):
    """
    盲插值 ODE 采样 + Resampling：
    每个积分步把已知道（cond ≠ 0）强制拉回 ground truth 线性轨迹，
    只让模型处理缺失道，确保已知信息不被积分误差破坏。

    线性路径: x_t = (1-t) * noise + t * cond   (已知道)
    缺失道则由模型速度场自由演化。
    """
    x = torch.randn(shape, device=device)
    noise_init = x.clone()  # 保存初始噪声用于 resampling

    times = torch.linspace(0, 1, steps + 1, device=device)
    dt = 1.0 / steps

    # 已知道掩码：(B, 1, H, W) — cond 非零的道
    known_mask = (cond.abs() > 1e-6).float()  # (B, C, H, W)
    # 处理 H 维度上的变化：只要该列有任意非零样本，整列就标记为已知
    # cond 的缺失是整列的，所以按列做 reduce
    known_col = (cond.abs().max(dim=2, keepdim=True)[0] > 1e-6).float()  # (B, C, 1, W)

    for i in tqdm(range(steps), desc="Flow Matching Blind Sampling"):
        t_curr = times[i]
        t_input = torch.full((shape[0],), t_curr, device=device)
        t_model_input = t_input * 999

        # 1. 模型预测速度场
        v_pred = model(x, t_model_input, cond)

        # 2. Euler 更新全图: x 从 t_curr 变到 t_next = t_curr + dt
        x = x + v_pred * dt
        t_next = t_curr + dt

        # 3. Resampling：已知列强制回到 t_next 时刻的 ground truth 轨迹
        x_t_known = (1 - t_next) * noise_init + t_next * cond
        x = x * (1 - known_col) + x_t_known * known_col

    return x

def save_fig(data, path, vmin, vmax):
    plt.figure(figsize=(8, 6))  # 你可以改成想要的长宽
    plt.imshow(data, cmap=seismic(2), vmin=vmin, vmax=vmax, aspect='auto')
    plt.savefig(path, dpi=100)
    plt.close()