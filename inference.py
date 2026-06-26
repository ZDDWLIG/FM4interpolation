import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
import time
import warnings
from model import * # 确保包含 UNet 定义
from utils import * # 确保包含 DiffusionHelper, sample_ddim, save_fig
import torch.nn.functional as F
warnings.filterwarnings("ignore")

# --- 数据加载辅助函数 ---
def _read_sgy_fallback(file_path):
    """内置 SEG-Y 读取器，不依赖第三方库。

    读取标准 SEG-Y rev1 格式，返回 (n_traces, n_samples) 的 2D numpy 数组。
    支持 IBM float32 (format=1) 和 IEEE float32 (format=5) 两种样本格式。
    """
    import struct

    with open(file_path, 'rb') as f:
        # 跳过 3200B 文本头 + 400B 二进制头
        f.seek(3600)
        bh = f.read(400)

        # 从二进制头解析：format (byte 25-26), samples (byte 21-22)
        data_format = struct.unpack_from('>h', bh, 24)[0]
        n_samples = struct.unpack_from('>h', bh, 20)[0]
        sample_interval = struct.unpack_from('>h', bh, 16)[0]

        if n_samples <= 0:
            raise ValueError(f"SEG-Y binary header reports n_samples={n_samples}")

        # 读取所有道
        traces = []
        trace_header_size = 240
        sample_size = 4  # SEG-Y samples are always 4 bytes

        while True:
            th = f.read(trace_header_size)
            if len(th) < trace_header_size:
                break

            raw = f.read(n_samples * sample_size)
            if len(raw) < n_samples * sample_size:
                break

            if data_format == 1:  # IBM float32
                fmt = f'>{n_samples}I'
                ibm_words = struct.unpack(fmt, raw)
                arr = _ibm_to_float_batch(ibm_words)
            elif data_format == 5:  # IEEE float32
                arr = np.frombuffer(raw, dtype='>f4').astype(np.float64)
            else:
                raise ValueError(f"Unsupported SEG-Y format code: {data_format}")

            traces.append(arr)

    if not traces:
        raise ValueError(f"No traces found in {file_path}")

    data = np.stack(traces, axis=0)  # (n_traces, n_samples)
    print(f"SEG-Y: {data.shape[0]} traces × {data.shape[1]} samples, "
          f"dt={sample_interval}us, format={data_format}")
    return data


def _ibm_to_float_batch(words):
    """将 IBM 单精度浮点数批量转为 IEEE float64。"""
    result = np.empty(len(words), dtype=np.float64)
    for i, w in enumerate(words):
        sign = -1.0 if (w >> 31) else 1.0
        exponent = ((w >> 24) & 0x7F) - 64
        mantissa = (w & 0x00FFFFFF) / 16777216.0
        result[i] = sign * (16.0 ** exponent) * mantissa
    return result


def load_input_data(file_path):
    """根据文件扩展名自动选择加载方式，支持 .npy 和 .sgy/.segy。"""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == '.npy':
        return np.load(file_path)

    if ext in ('.sgy', '.segy'):
        try:
            import segyio
            with segyio.open(file_path, 'r', strict=False) as src:
                data = np.stack([src.trace[i] for i in range(src.tracecount)], axis=0)
                if src.samples is not None:
                    dt = segyio.tools.dt(src) / 1000
                    print(f"SEG-Y (segyio): {data.shape[0]} traces x {data.shape[1]} samples, dt={dt:.0f}us")
                return data.T
        except ImportError:
            print("segyio not installed, using built-in SEG-Y reader...")
            return _read_sgy_fallback(file_path)

    raise ValueError(f"Unsupported file format: '{ext}'. Supported: .npy, .sgy, .segy")


def apply_mask(clean, mask_mode, mask_ratio=0.5, gap_width=40, gap_start=-1):
    """对完整数据应用道缺失，返回 masked 数组和 mask 向量。

    Args:
        clean: (H, W) numpy array，完整数据
        mask_mode: 'random' | 'regular' | 'gap'
        mask_ratio: float，缺失比例，用于 random/regular 模式
        gap_width: int，连续缺失道数，用于 gap 模式
        gap_start: int，gap 起始道索引，-1 表示随机

    Returns:
        masked: (H, W) numpy array，缺失道置零
        mask: (W,) bool array，True = 被 mask（缺失）
    """
    H, W = clean.shape
    mask = np.zeros(W, dtype=bool)

    if mask_mode == 'random':
        num_mask = max(1, int(W * mask_ratio))
        mask_cols = np.random.choice(W, num_mask, replace=False)
        mask[mask_cols] = True

    elif mask_mode == 'regular':
        keep_ratio = 1.0 - mask_ratio
        step = max(2, int(1.0 / keep_ratio))
        # 保留索引 0, step, 2*step, ... 的道，其余 mask
        keep_cols = set(range(0, W, step))
        for c in range(W):
            if c not in keep_cols:
                mask[c] = True

    elif mask_mode == 'gap':
        if gap_width >= W:
            raise ValueError(f"gap_width ({gap_width}) must be smaller than W ({W})")
        if gap_start < 0:
            gap_start = np.random.randint(0, W - gap_width)
        mask[gap_start:gap_start + gap_width] = True

    else:
        raise ValueError(f"Unknown mask_mode: '{mask_mode}'. Choose from: random, regular, gap")

    masked = clean.copy()
    masked[:, mask] = 0.0

    print(f"Mask mode: {mask_mode}, "
          f"masked {mask.sum()}/{W} traces ({mask.sum() / W:.1%})"
          + (f", gap_start={gap_start}" if mask_mode == 'gap' else ''))

    return masked, mask


# --- 原有辅助函数 ---
def pad_to_multiple_of_8(tensor):
    """Pad (B, C, H, W) to multiples of 8."""
    B, C, H, W = tensor.shape
    pad_h = (8 - H % 8) % 8
    pad_w = (8 - W % 8) % 8
    
    # pad = (left, right, top, bottom)
    tensor_padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode='reflect')
    return tensor_padded, (H, W)

def crop_to_original(tensor, orig_size):
    """Crop (B, C, H, W) back to orig (H0, W0)."""
    H0, W0 = orig_size
    return tensor[:, :, :H0, :W0]

def save_fig_local(data, save_path, vmin=None, vmax=None):
    if vmin is None or vmax is None:
        std = np.std(data)
        vmin, vmax = -2 * std, 2 * std
    
    plt.figure(figsize=(8, 8)) 
    plt.imshow(data, cmap='seismic', vmin=vmin, vmax=vmax, aspect='auto') # 修正: seismic(2) -> 'seismic'
    plt.colorbar()
    plt.title(os.path.basename(save_path))
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()

def load_model_weights(model, checkpoint_path, device):
    print(f"Loading weights from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            name = k[7:]
        else:
            name = k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict)
    model.eval()
    return model


@torch.no_grad()
def blind_inference_patchwise(model, masked_data, patch_size, stride,
                               device, sampler, steps, diffusion_helper=None,
                               verbose=True):
    """
    盲插值推理：滑动窗口逐 patch 推理 + 拼接。

    Args:
        model:             UNet 模型
        masked_data:       (H, W) numpy array，带天然缺失的输入数据
        patch_size:        (ph, pw) 训练时的 patch 尺寸
        stride:            (sh, sw) 滑动窗口步长
        device:            torch device
        sampler:           'fm' | 'ddim'
        steps:             采样步数
        diffusion_helper:  DDIM 采样时需要

    Returns:
        pred: (H, W) numpy array，重建后的完整数据
    """
    H, W = masked_data.shape
    ph, pw = patch_size
    sh, sw = stride

    # 用输入数据自身做归一化（盲插值场景下没有 clean 参考）
    max_val = np.max(np.abs(masked_data))
    if max_val < 1e-8:
        max_val = 1.0
    data_norm = masked_data / max_val
    if verbose:
        print(f"Normalization max_val (from input): {max_val:.4f}")

    # 累加器（用于拼接时取平均）
    pred_accum = np.zeros((H, W), dtype=np.float64)
    count_accum = np.zeros((H, W), dtype=np.float64)

    # 计算所有 patch 的位置
    i_starts = list(range(0, H - ph + 1, sh))
    if not i_starts or i_starts[-1] + ph < H:
        i_starts.append(max(0, H - ph))
    j_starts = list(range(0, W - pw + 1, sw))
    if not j_starts or j_starts[-1] + pw < W:
        j_starts.append(max(0, W - pw))

    total_patches = len(i_starts) * len(j_starts)
    patch_idx = 0

    for i in i_starts:
        for j in j_starts:
            patch_norm = data_norm[i:i+ph, j:j+pw]
            cond = torch.from_numpy(patch_norm).float().unsqueeze(0).unsqueeze(0).to(device)

            # pad 到 8 的倍数
            cond_padded, (oh, ow) = pad_to_multiple_of_8(cond)
            shape = (1, 1, cond_padded.shape[2], cond_padded.shape[3])

            if sampler == 'fm':
                samples = sample_ode_euler(model, shape, device, cond=cond_padded, steps=steps)
            elif sampler == 'ddim':
                samples = sample_ddim(model, diffusion_helper, shape, device, cond=cond_padded, ddim_timesteps=steps)
            else:
                raise ValueError(f"Unknown sampler: {sampler}")

            samples = crop_to_original(samples, (oh, ow))
            pred_patch = samples[0, 0].cpu().numpy()  # (ph, pw)

            pred_accum[i:i+ph, j:j+pw] += pred_patch
            count_accum[i:i+ph, j:j+pw] += 1

            patch_idx += 1
            if verbose and patch_idx % 500 == 0:
                print(f"  {patch_idx}/{total_patches} patches done")

    # 重叠区域取平均
    count_accum[count_accum == 0] = 1.0
    pred_norm = pred_accum / count_accum

    # 反归一化
    pred = pred_norm * max_val
    if verbose:
        print(f"  All {total_patches} patches completed, stitching done.")

    return pred.astype(np.float32)

def main():
    args = parse_args()
    
    # 1. 设置设备
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. 准备输出目录
    out_png_dir = os.path.join(args.output_dir, "png")
    out_npy_dir = os.path.join(args.output_dir, "npy")
    os.makedirs(out_png_dir, exist_ok=True)
    os.makedirs(out_npy_dir, exist_ok=True)

    # 3. 初始化模型
    print("Initializing model...")
    model = UNet(dim=args.dim, image_size=args.img_size).to(device)
    model = torch.compile(model, backend='inductor') # 根据环境可选注释
    
    # 加载权重
    model = load_model_weights(model, args.checkpoint_path, device)
    
    # 初始化 Helper (仅在 DDIM 模式下需要)
    diffusion_helper = None
    if args.sampler == 'ddim':
        print("Initializing DiffusionHelper for DDIM...")
        diffusion_helper = DiffusionHelper(args.timesteps, device=device)

    # 4. 读取数据
    use_blind_mode = args.blind_input is not None
    use_new_mode = args.data_path is not None

    if not use_blind_mode and not use_new_mode and not args.test_data_path:
        raise ValueError("Either --blind_input (blind mode), --data_path (new mode), "
                         "or --test_data_path (legacy mode) must be provided.")

    if use_blind_mode:
        # ============================================================
        # 盲插值推理模式：整图推理 + padding
        # 输入带天然缺失的 SGY，padding 到 8 的倍数后直接推理
        # ============================================================
        print(f"Blind interpolation mode: reading masked data from {args.blind_input}")
        if not os.path.exists(args.blind_input):
            raise FileNotFoundError(f"Blind input file not found: {args.blind_input}")

        deg_npy = load_input_data(args.blind_input)  # (samples, traces)
        print(f"  Input shape: {deg_npy.shape}")

        gt_npy = None
        if args.blind_label and os.path.exists(args.blind_label):
            gt_npy = load_input_data(args.blind_label)
            print(f"  Label shape: {gt_npy.shape}")
            max_val = np.max(np.abs(gt_npy))
            print(f"  Normalization max_val (from label): {max_val:.4f}")
        else:
            max_val = np.max(np.abs(deg_npy))
            print(f"  Normalization max_val (from input): {max_val:.4f}")

        # ---- 选择推理模式 ----
        if args.patchwise:
            # ============ Patch 拼接模式 ============
            print(f"  Patchwise mode: size={args.blind_patch_size}, stride={args.blind_patch_stride}")
            start_time = time.time()
            pred = blind_inference_patchwise(
                model, deg_npy,
                patch_size=args.blind_patch_size,
                stride=args.blind_patch_stride,
                device=device,
                sampler=args.sampler,
                steps=args.steps,
                diffusion_helper=diffusion_helper,
            )
            elapsed = time.time() - start_time
            print(f"  Inference time: {elapsed:.1f}s ({elapsed/60:.1f}min)")
        else:
            # ============ 整图推理 + Resampling ============
            masked_norm = deg_npy / max_val
            cond_tensor = torch.from_numpy(masked_norm).float().unsqueeze(0).unsqueeze(0).to(device)
            cond_tensor, orig_hw = pad_to_multiple_of_8(cond_tensor)
            print(f"  Padded from {orig_hw} → {tuple(cond_tensor.shape[2:])}")

            start_time = time.time()
            with torch.no_grad():
                shape = (1, 1, cond_tensor.shape[2], cond_tensor.shape[3])
                if args.sampler == 'ddim':
                    if args.no_resample:
                        samples = sample_ddim(model, diffusion_helper, shape, device,
                                              cond=cond_tensor, ddim_timesteps=args.steps)
                    else:
                        samples = sample_ddim_blind(model, diffusion_helper, shape, device,
                                                    cond=cond_tensor, ddim_timesteps=args.steps)
                elif args.sampler == 'fm':
                    if args.no_resample:
                        samples = sample_ode_euler(model, shape, device,
                                                   cond=cond_tensor, steps=args.steps)
                    else:
                        samples = sample_ode_euler_blind(model, shape, device,
                                                         cond=cond_tensor, steps=args.steps)
            elapsed = time.time() - start_time
            print(f"  Inference time: {elapsed:.1f}s")

            samples = crop_to_original(samples, orig_hw)
            pred_gr = samples[0].cpu().numpy().squeeze() * max_val
            # 盲插值 Resampling 下已知列精确等于输入，无需去均值
            # 去均值反而会污染已知列的正确重建结果
            pred = pred_gr

        degraded = deg_npy
        name_suffix = f"blind_{args.sampler}_{args.steps}"

        # ---- 保存 ----
        np.save(os.path.join(out_npy_dir, f"inference_pred_{name_suffix}.npy"), pred)
        np.save(os.path.join(out_npy_dir, f"inference_input_{name_suffix}.npy"), degraded)

        if gt_npy is not None:
            residual = gt_npy - pred
            mse = np.mean(residual ** 2)
            print(f"  Inference MSE: {mse:.6e}")
            np.save(os.path.join(out_npy_dir, f"inference_gt_{name_suffix}.npy"), gt_npy)
            np.save(os.path.join(out_npy_dir, f"inference_residual_{name_suffix}.npy"), residual)

            std_val = np.std(gt_npy)
            vmin, vmax = -1, 1
            titles = ['Input (degraded)', 'Label (GT)', 'Prediction', 'Residual']
            imgs = [degraded, gt_npy, pred, residual * 0.5]
            fig, axes = plt.subplots(1, 4, figsize=(25, 8))
            for ax, data, title in zip(axes, imgs, titles):
                ax.imshow(data, cmap='seismic', vmin=vmin, vmax=vmax, aspect='auto')
                ax.set_title(title)
            plt.suptitle(f'Blind Interp  MSE={mse:.6e}  {args.sampler} steps={args.steps}', fontsize=12)
            plt.tight_layout()
            plt.savefig(os.path.join(out_png_dir, f"inference_{name_suffix}.png"), dpi=120)
            plt.close()
        else:
            pred_diff = pred - degraded
            std_val = np.std(degraded)
            vmin, vmax = -2 * std_val, 2 * std_val
            titles = ['Input (degraded)', 'Prediction', 'Pred - Input']
            imgs = [degraded, pred, pred_diff]
            fig, axes = plt.subplots(1, 3, figsize=(21, 6))
            for ax, data, title in zip(axes, imgs, titles):
                ax.imshow(data, cmap='seismic', vmin=vmin, vmax=vmax, aspect='auto')
                ax.set_title(title)
            plt.tight_layout()
            plt.savefig(os.path.join(out_png_dir, f"inference_{name_suffix}.png"), dpi=120)
            plt.close()

        print(f"All results saved to {args.output_dir}")

        # ---- 可选输出 SGY ----
        if args.blind_output_sgy:
            print(f"Writing output SGY to {args.blind_output_sgy}...")
            try:
                import segyio
                try:
                    with segyio.open(args.blind_input, 'r', strict=False) as src:
                        spec = segyio.spec()
                        spec.samples = src.samples      # 复制采样时间轴
                        spec.tracecount = pred.shape[1]
                        spec.format = src.format
                        spec.sorting = src.sorting
                        # 复制二进制道头（含采样间隔 dt）
                        spec.bin = src.bin
                        with segyio.create(args.blind_output_sgy, spec) as dst:
                            for ti in range(pred.shape[1]):
                                dst.trace[ti] = pred[:, ti].astype(np.float32)
                                dst.header[ti] = src.header[ti]
                    print("  SGY output written (headers + bin copied from input).")
                except Exception as e:
                    print(f"  Cannot copy headers from input ({e}), using minimal headers.")
                    spec = segyio.spec()
                    spec.samples = range(pred.shape[0])
                    spec.tracecount = pred.shape[1]
                    spec.format = 5
                    spec.sorting = 2
                    with segyio.create(args.blind_output_sgy, spec) as dst:
                        for ti in range(pred.shape[1]):
                            dst.trace[ti] = pred[:, ti].astype(np.float32)
                            dst.header[ti] = {segyio.TraceField.TraceNumber: ti + 1}
                    print("  SGY output written (minimal headers).")
            except ImportError:
                print("  segyio not available, falling back to npy.")
                np.save(args.blind_output_sgy.replace('.sgy', '.npy') if args.blind_output_sgy.endswith('.sgy')
                        else args.blind_output_sgy + '.npy', pred)
                np.save(args.blind_output_sgy.replace('.sgy', '.npy'), pred)

        return

    if use_new_mode:
        # ---- 新模式：传入完整数据，自动 mask ----
        print(f"Reading complete data from {args.data_path}")
        if not os.path.exists(args.data_path):
            raise FileNotFoundError(f"Data file not found: {args.data_path}")

        clean_npy = load_input_data(args.data_path)  # (H, W)
        gt_npy = clean_npy.copy()
        max_val = np.max(np.abs(clean_npy))

        # 归一化 → mask
        clean_norm = clean_npy / max_val
        masked_norm, mask_vec = apply_mask(clean_norm,
                                           mask_mode=args.mask_mode,
                                           mask_ratio=args.mask_ratio,
                                           gap_width=args.gap_width,
                                           gap_start=args.gap_start)
        deg_npy = masked_norm * max_val  # 反归一化后的退化数据（用于保存和可视化）

        print(f"Using complete data max for normalization: {max_val:.4f}")

    else:
        # ---- 旧模式：直接传入缺失数据和（可选）标签 ----
        print(f"Reading degraded data from {args.test_data_path}")
        if not os.path.exists(args.test_data_path):
            raise FileNotFoundError(f"Input file not found: {args.test_data_path}")

        deg_npy = load_input_data(args.test_data_path)

        if args.test_label_path and os.path.exists(args.test_label_path):
            gt_npy = load_input_data(args.test_label_path)
            if args.test_label_path.endswith('.npy'):
                gt_npy = gt_npy.T
            max_val = np.max(np.abs(gt_npy))
            print("Using GT for normalization.")
        else:
            print("Warning: Label file not found. Using input max for normalization.")
            gt_npy = None
            max_val = np.max(np.abs(deg_npy))

        masked_norm = deg_npy / max_val
        mask_vec = None

    # 5. 预处理
    cond_tensor = torch.from_numpy(masked_norm).float().unsqueeze(0).unsqueeze(0).to(device)

    # ---- padding 到 8 的倍数 ----
    cond_tensor, orig_hw = pad_to_multiple_of_8(cond_tensor)
    print(f"Padded input from {orig_hw} → {tuple(cond_tensor.shape[2:])}")
    print(f"Input shape: {cond_tensor.shape}, Max val used: {max_val:.4f}")

    # 6. 执行采样 (推理)
    print(f"Starting sampling with {args.steps} steps using [{args.sampler}] sampler...")
    start_time = time.time()
    
    with torch.no_grad():
        shape = (1, 1, cond_tensor.shape[2], cond_tensor.shape[3])
        
        if args.sampler == 'ddim':
            # --- DDIM 采样 ---
            samples = sample_ddim(model, diffusion_helper, shape, device, cond=cond_tensor, ddim_timesteps=args.steps)
        elif args.sampler == 'fm':
            # --- Flow Matching Euler 采样 ---
            # 如果是 DDP 保存的模型权重，model 已经是 Unwrap 过的 (load_model_weights 处理了)，直接传 model
            samples = sample_ode_euler(model, shape, device, cond=cond_tensor, steps=args.steps)
        else:
            raise ValueError(f"Unknown sampler: {args.sampler}")

    end_time = time.time()
    print(f"Inference time: {end_time - start_time:.4f} seconds")

    # 7. 后处理
    # --- 裁剪到原始大小 ---
    samples = crop_to_original(samples, orig_hw)

    pred_gr = samples[0].cpu().numpy().squeeze()
    pred_gr = pred_gr * max_val  # 反归一化

    degraded = deg_npy
    pred = pred_gr-np.mean(pred_gr)

    # ---- 构建文件名后缀 ----
    if use_new_mode:
        name_suffix = f"{args.mask_mode}_r{args.mask_ratio}_{args.sampler}_{args.steps}" if args.mask_mode != 'gap' else \
                      f"{args.mask_mode}_w{args.gap_width}_{args.sampler}_{args.steps}"
    else:
        name_suffix = f"{args.sampler}_{args.steps}"

    # ---- npy 保存 ----
    np.save(os.path.join(out_npy_dir, f"inference_pred_{name_suffix}.npy"), pred)
    np.save(os.path.join(out_npy_dir, f"inference_input_{name_suffix}.npy"), degraded)
    if mask_vec is not None:
        np.save(os.path.join(out_npy_dir, f"inference_mask_{name_suffix}.npy"), mask_vec)

    if gt_npy is not None:
        residual = gt_npy - pred
        np.save(os.path.join(out_npy_dir, f"inference_gt_{name_suffix}.npy"), gt_npy)
        np.save(os.path.join(out_npy_dir, f"inference_residual_{name_suffix}.npy"), residual)
        mse = np.mean(residual ** 2)
        print(f"Inference MSE: {mse:.6e}")

        # ---- 合并图：输入 | 标签 | 推理结果 | 残差 ----
        std = np.std(gt_npy)
        vmin, vmax = -1, 1
        titles = ['Input (degraded)', 'Label (GT)', 'Prediction', 'Residual (GT-Pred)']
        imgs = [degraded, gt_npy, pred, residual*0.5]

        fig, axes = plt.subplots(1, 4, figsize=(25, 8))
        for ax, data, title in zip(axes, imgs, titles):
            im = ax.imshow(data, cmap='seismic', vmin=vmin, vmax=vmax, aspect='auto')
            ax.set_title(title)
        plt.suptitle(f'MSE={mse:.6e}  {args.mask_mode} r={args.mask_ratio}' if use_new_mode else f'MSE={mse:.6e}', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(out_png_dir, f"inference_{name_suffix}.png"), dpi=120)
        plt.close()
    else:
        # 没有 GT：输入 | 推理结果 | Pred-Input
        std = np.std(degraded)
        vmin, vmax = -2 * std, 2 * std
        pred_masked = pred - degraded
        titles = ['Input (degraded)', 'Prediction', 'Pred - Input']
        imgs = [degraded, pred, pred_masked]

        fig, axes = plt.subplots(1, 3, figsize=(21, 6))
        for ax, data, title in zip(axes, imgs, titles):
            im = ax.imshow(data, cmap='seismic', vmin=vmin, vmax=vmax, aspect='auto')
            ax.set_title(title)
        plt.tight_layout()
        plt.savefig(os.path.join(out_png_dir, f"inference_{name_suffix}.png"), dpi=120)
        plt.close()

    print(f"All results saved to {args.output_dir}")

def parse_args():
    parser = argparse.ArgumentParser(description="Inference for Conditional Flow Matching")

    # 模型参数 (必须与训练时一致)
    parser.add_argument('--dim', type=int, default=64, help='Base dimensionality of the UNet model')
    parser.add_argument('--img_size', type=int, nargs=2, default=[384, 192], help='Input image size (H W)')
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--steps', type=int, default=50, help='Sampling steps (DDIM or Euler)')    
    parser.add_argument('--sampler', type=str, default='ddim', choices=['ddim', 'fm'], 
                        help="Sampler type: 'ddim' for Diffusion, 'fm' for Flow Matching")
    # 路径参数
    # parser.add_argument('--checkpoint_path', type=str, default="FM_results/260522/checkpoints/checkpoint_epoch_220.pth",
    parser.add_argument('--checkpoint_path', type=str, default="diff_results/251128/checkpoints/checkpoint_epoch_160.pth",
                        help='Path to model checkpoint')
    parser.add_argument('--data_path', type=str, default='test_data/A002-train-part1_normalized_214.sgy',
                        help='Path to complete data file (.npy or .sgy). If provided, auto-masking is applied '
                             '(new mode, ignores --test_data_path and --test_label_path).')
    parser.add_argument('--test_data_path', type=str, default=None,
                        help='Path to already-degraded test data (.npy or .sgy). '
                             'Only used if --data_path is not set (legacy mode).')
    parser.add_argument('--test_label_path', type=str, default=None,
                        help='Path to test label (.npy or .sgy). Only used in legacy mode.')

    # Mask 参数（仅 --data_path 新模式使用）
    parser.add_argument('--mask_mode', type=str, default='gap',
                        choices=['random', 'regular', 'gap'],
                        help="Mask mode: 'random' (random traces), 'regular' (evenly spaced), "
                             "'gap' (contiguous block). Default: random")
    parser.add_argument('--mask_ratio', type=float, default=0.1,
                        help='Mask ratio for random/regular modes. Default: 0.5')
    parser.add_argument('--gap_width', type=int, default=20,
                        help='Number of continuous missing traces for gap mode. Default: 40')
    parser.add_argument('--gap_start', type=int, default=-1,
                        help='Start trace index for gap. -1 = random. Default: -1')
    
    parser.add_argument('--output_dir', type=str, default="test_results_shots", help="Root output directory")

    # ---- 盲插值推理参数 ----
    parser.add_argument('--blind_input', type=str, default=None,
                        help='Path to pre-masked SGY/npy for blind interpolation inference. '
                             'Full-image inference with padding to multiples of 8.')
    parser.add_argument('--blind_label', type=str, default=None,
                        help='(Optional) Path to clean SGY/npy label for MSE comparison '
                             'and improved normalization.')
    parser.add_argument('--blind_output_sgy', type=str, default=None,
                        help='(Optional) Path to save reconstructed data as SGY.')
    parser.add_argument('--no_resample', action='store_true', default=False,
                        help='Disable resampling in blind mode. All traces (including known) '
                             'are generated purely by the model, no copying from input.')
    parser.add_argument('--patchwise', action='store_true', default=False,
                        help='Use patch-based sliding window inference + stitching '
                             '(for large SGY files). Default: full-image inference.')
    parser.add_argument('--blind_patch_size', type=int, nargs=2, default=[512, 256],
                        help='Patch size (H W) for patchwise mode. Default: 512 256')
    parser.add_argument('--blind_patch_stride', type=int, nargs=2, default=[256, 128],
                        help='Stride (H W) for patchwise mode. Default: 256 128')

    parser.add_argument('--gpu', type=int, default=2, help='GPU id to use')

    return parser.parse_args()

if __name__ == "__main__":
    main()