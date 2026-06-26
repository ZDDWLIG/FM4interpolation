import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from model import *
from dataset import *
from utils import *
import math
import os
import argparse
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import warnings
import time
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning)

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

DATE="260625_diff"

def Args():
    parser = argparse.ArgumentParser(description="Train Conditional Diffusion (DDP)")

    parser.add_argument('--data_path', type=str, default="/home/ShareData/gtx/5Ddagang/label_384_192")
    parser.add_argument('--dim', type=int, default=64, help='Base dimensionality of the UNet model')
    parser.add_argument('--img_size', type=int, nargs=2, default=[384, 192])
    parser.add_argument('--timesteps', type=int, default=1000)

    parser.add_argument('--batch_size', type=int, default=24) # 单卡 batch size
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--mask_ratio_range', type=float, nargs=2, default=(0.4, 0.7))
    parser.add_argument('--mask_mode', type=str, default='random',
                        choices=['random', 'uniform', 'block', 'large_gap', 'mixed'],
                        help="Mask mode. 'mixed' randomly picks between 'random' and 'large_gap' each sample.")
    parser.add_argument('--blind_interpolation', action='store_true', default=False,
                        help='Enable blind interpolation: only mask non-zero traces and compute loss on valid traces only')
    parser.add_argument('--large_gap_prob', type=float, default=0.5,
                        help='Probability of choosing large_gap in mixed mode. Default: 0.5')

    parser.add_argument('--output_dir_png', type=str, default=f"./diff_results/{DATE}/generated_pngs")
    parser.add_argument('--output_dir_npy', type=str, default=f"./diff_results/{DATE}/generated_npys")
    parser.add_argument('--model_path', type=str, default=f"./diff_results/{DATE}/checkpoints/")

    parser.add_argument('--resume', type=str, default=None, help="Path to resume checkpoint")

    parser.add_argument('--rank', default=-1, type=int)
    parser.add_argument('--world_size', default=-1, type=int)
    parser.add_argument('--dist_url', default='env://', type=str)
    parser.add_argument('--dist_backend', default='nccl', type=str)
    parser.add_argument('--gpu', default=None, type=int)

    return parser.parse_args()

def setup(rank, world_size, args):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12356'
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    dist.init_process_group(backend=args.dist_backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

def train(rank, world_size, args):
    setup(rank, world_size, args)
    try:
        device = torch.device(f"cuda:{rank}")

        if rank == 0:
            os.makedirs(args.output_dir_png, exist_ok=True)
            os.makedirs(args.output_dir_npy, exist_ok=True)
            os.makedirs(args.model_path, exist_ok=True)
            log_path = os.path.join(args.model_path, "training.log")
            log_file = open(log_path, "a")
        else:
            log_file = None

        train_clean_paths, val_clean_paths = split_dataset(args.data_path,train_ratio=0.9)

        train_dataset = seis_dataset(clean_files=train_clean_paths, data_shape=args.img_size,
                                     mask_ratio_range=args.mask_ratio_range, mask_mode=args.mask_mode,
                                     blind_interpolation=args.blind_interpolation,
                                     large_gap_prob=args.large_gap_prob)
        val_dataset   = seis_dataset(clean_files=val_clean_paths,   data_shape=args.img_size,
                                     mask_ratio_range=args.mask_ratio_range, mask_mode=args.mask_mode,
                                     blind_interpolation=args.blind_interpolation,
                                     large_gap_prob=args.large_gap_prob)

        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=train_sampler,
            num_workers=8,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
            pin_memory_device='cuda'
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            sampler=val_sampler,
            num_workers=8,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
            pin_memory_device='cuda'
        )

        model = UNet(dim=args.dim, image_size=args.img_size).to(device)
        model = torch.compile(model, backend='inductor') 
        model = DDP(model, device_ids=[rank], output_device=rank)

        diffusion_helper = DiffusionHelper(args.timesteps, device=device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

        start_epoch = 0
        if args.resume and os.path.isfile(args.resume) and rank == 0:
            checkpoint = torch.load(args.resume, map_location=device)
            model.module.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1

        start_epoch_tensor = torch.tensor(start_epoch, device=device)
        dist.broadcast(start_epoch_tensor, src=0)
        start_epoch = start_epoch_tensor.item()

        max_grad_norm = 1.0  # 梯度裁剪阈值

        for epoch in range(start_epoch, args.epochs):
            train_sampler.set_epoch(epoch)
            model.train()
            total_loss = 0
            train_loop = tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{args.epochs}") if rank == 0 else train_loader

            for masked, original, loss_mask in train_loop:
                optimizer.zero_grad()
                masked, original, loss_mask = masked.to(device), original.to(device), loss_mask.to(device)
                t = torch.randint(0, args.timesteps, (original.shape[0],), device=device).long()
                noise = torch.randn_like(original)
                x_noisy = diffusion_helper.q_sample(x_start=original, t=t, noise=noise)

                # ====== 普通 FP32 前向 ======
                predicted_noise = model(x_noisy, t, masked)
                loss_per_pixel = (noise - predicted_noise) ** 2
                loss = (loss_per_pixel * loss_mask).sum() / (loss_mask.sum() + 1e-8)

                loss.backward()

                # ====== 梯度裁剪 ======
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

                optimizer.step()
                total_loss += loss.item()

            scheduler.step()
            dist.reduce(torch.tensor(total_loss).to(device), dst=0, op=dist.ReduceOp.SUM)
            avg_train_loss = total_loss / len(train_loader) / world_size

            if rank == 0:
                current_lr = scheduler.get_last_lr()[0]
                print(f"[Epoch {epoch+1}] Train Loss: {avg_train_loss:.6f} | LR: {current_lr:.6e}")

            model.eval()
            with torch.no_grad():
                val_loss = 0
                val_loop = tqdm(val_loader, desc=f"Val Epoch {epoch+1}/{args.epochs}") if rank == 0 else val_loader
                for masked, original, loss_mask in val_loop:
                    masked, original, loss_mask = masked.to(device), original.to(device), loss_mask.to(device)
                    t = torch.randint(0, args.timesteps, (original.shape[0],), device=device).long()
                    noise = torch.randn_like(original)
                    x_noisy = diffusion_helper.q_sample(original, t, noise)

                    predicted_noise = model(x_noisy, t, masked)
                    loss_per_pixel = (noise - predicted_noise) ** 2
                    loss = (loss_per_pixel * loss_mask).sum() / (loss_mask.sum() + 1e-8)

                    val_loss += loss.item()

                dist.reduce(torch.tensor(val_loss).to(device), dst=0, op=dist.ReduceOp.SUM)
                avg_val_loss = val_loss / len(val_loader) / world_size

                if rank == 0:
                    print(f"[Epoch {epoch+1}] Val Loss: {avg_val_loss:.6f}")

            if rank == 0:
                log_file.write(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | LR: {current_lr:.6e}\n")
                log_file.flush()

            if rank == 0 and (epoch + 1) % 10 == 0:
                checkpoint_path = os.path.join(args.model_path, f"checkpoint_epoch_{epoch+1}.pth")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                }, checkpoint_path)
                # 从验证集中取一个样本进行可视化
                val_iter = iter(val_loader)
                masked_val, clean_val, _ = next(val_iter)
                masked_val = masked_val[0:1].to(device)
                clean_val = clean_val[0:1].to(device)

                print("Starting sampling...")
                start_time = time.time()
                if args.blind_interpolation:
                    samples = sample_ddim_blind(model.module, diffusion_helper,
                                                (1, 1, masked_val.shape[2], masked_val.shape[3]),
                                                device, cond=masked_val, ddim_timesteps=50)
                else:
                    samples = sample_ddim(model.module, diffusion_helper,
                                          (1, 1, masked_val.shape[2], masked_val.shape[3]),
                                          device, cond=masked_val, ddim_timesteps=50)
                end_time = time.time()
                print(f"Sampling time for one sample: {end_time - start_time:.4f} seconds")

                pred = samples[0].cpu().numpy().squeeze()
                masked_np = masked_val[0].cpu().numpy().squeeze()
                clean_np = clean_val[0].cpu().numpy().squeeze()
                residual = clean_np - pred

                os.makedirs(args.output_dir_png, exist_ok=True)
                os.makedirs(args.output_dir_npy, exist_ok=True)

                std = np.std(clean_np)
                vmin, vmax = -2 * std, 2 * std

                save_fig(pred, os.path.join(args.output_dir_png, f"epoch{epoch+1}_result_pred.png"), vmin, vmax)
                np.save(os.path.join(args.output_dir_npy, f"epoch{epoch+1}_result_pred.npy"), pred)

                save_fig(clean_np, os.path.join(args.output_dir_png, f"epoch{epoch+1}_result_gt.png"), vmin, vmax)
                np.save(os.path.join(args.output_dir_npy, f"epoch{epoch+1}_result_gt.npy"), clean_np)

                save_fig(masked_np, os.path.join(args.output_dir_png, f"epoch{epoch+1}_result_input.png"), vmin, vmax)
                np.save(os.path.join(args.output_dir_npy, f"epoch{epoch+1}_result_input.npy"), masked_np)

                save_fig(residual, os.path.join(args.output_dir_png, f"epoch{epoch+1}_result_residual.png"), vmin, vmax)
                np.save(os.path.join(args.output_dir_npy, f"epoch{epoch+1}_result_residual.npy"), residual)

                print(f"Epoch {epoch+1}: Test results saved to {args.output_dir_png}")

        if rank == 0:
            torch.save(model.module.state_dict(), f"{args.model_path}/cddim_model_final.pth")
            log_file.write("Training finished.\n")
            log_file.close()
            print("Training finished.")
    finally:
        cleanup()

if __name__ == "__main__":
    args = Args()
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        ngpus_per_node = len(os.environ["CUDA_VISIBLE_DEVICES"].split(','))
    else:
        ngpus_per_node = torch.cuda.device_count()

    print(f"Found {ngpus_per_node} GPUs.")
    args.world_size = ngpus_per_node

    mp.spawn(train,
             args=(args.world_size, args),
             nprocs=args.world_size,
             join=True)
