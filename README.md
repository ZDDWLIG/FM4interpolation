# FM4interpolation

Seismic trace interpolation via Conditional Diffusion and Flow Matching.

## Overview

Given a 2D seismic gather with missing traces, the model reconstructs the complete wavefield. Two generative frameworks are implemented:

| Method | Training Script | Key Idea |
|--------|----------------|----------|
| **Conditional Diffusion (DDPM)** | `train_diff_DDP_woAMP.py` | Learn to denoise; DDIM sampling at inference |
| **Flow Matching (FM)** | `train_FM_DDP_woAMP.py` | Learn velocity field from noise to data; ODE sampling |

Both use a conditional U-Net that takes the masked/degraded gather as side input (concatenated along channel dimension).

## Requirements

```
torch >= 2.0
numpy
matplotlib
tqdm
segyio          # optional, for .sgy input support
```

## Project Structure

```
├── model.py                     # UNet, DiffusionHelper, FlowMatchingHelper, positional embeddings
├── dataset.py                   # seis_dataset — on-the-fly random/regular/block trace masking
├── utils.py                     # DDIM/ODE samplers, data splitting, visualization helpers
├── train_diff_DDP_woAMP.py      # DDP training for Conditional Diffusion
├── train_FM_DDP_woAMP.py        # DDP training for Flow Matching
├── inference.py                 # Inference with auto-masking or pre-masked input
└── data_process.ipynb           # Data preprocessing notebook
```

## Training

Both scripts use Distributed Data Parallel (DDP) across multiple GPUs.

### Diffusion
```bash
python train_diff_DDP_woAMP.py \
    --data_path /path/to/clean_patches \
    --batch_size 24 --epochs 200 \
    --mask_mode random --mask_ratio_range 0.4 0.7
```

### Flow Matching
```bash
python train_FM_DDP_woAMP.py \
    --data_path /path/to/clean_patches \
    --batch_size 24 --epochs 300 \
    --mask_mode random --mask_ratio_range 0.3 0.7
```

### Key parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--data_path` | Directory of clean `.npy` patches (H, W) | — |
| `--dim` | UNet base channel dimension | 64 |
| `--img_size` | Input shape `H W` | 384 192 |
| `--batch_size` | Per-GPU batch size | 24 |
| `--mask_mode` | `random` / `uniform` / `block` | random |
| `--mask_ratio_range` | (min_ratio, max_ratio) for trace masking | (0.4, 0.7) |
| `--epochs` | Training epochs | 200 |
| `--lr` | Learning rate | 1e-4 |
| `--resume` | Resume from checkpoint | None |

### Mask modes

- **random** — Randomly select `W × ratio` traces to zero out. Ratio sampled uniformly from `mask_ratio_range` per sample.
- **uniform** — Evenly spaced masking with random offset. Same ratio range.
- **block** — A contiguous block of `W × ratio` traces zeroed. Start position randomized per sample.

## Inference

```bash
# New mode: provide clean data, auto-mask, compare with original
python inference.py \
    --data_path /path/to/clean_gather.npy \
    --checkpoint_path checkpoints/checkpoint_epoch_220.pth \
    --mask_mode random --mask_ratio 0.5 \
    --sampler fm --steps 50

# Also supports .sgy files
python inference.py \
    --data_path gather.sgy \
    --mask_mode block --gap_width 40 \
    --sampler ddim --steps 50
```

Output: a combined PNG (Input | GT | Prediction | Residual) and per-array `.npy` files.

### Inference arguments

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--data_path` | Complete data (.npy/.sgy) for auto-masking | — |
| `--test_data_path` | Pre-masked data (legacy mode) | — |
| `--test_label_path` | GT label (legacy mode) | — |
| `--checkpoint_path` | Model weights `.pth` | — |
| `--sampler` | `ddim` or `fm` | fm |
| `--steps` | Sampling steps | 50 |
| `--mask_mode` | `random` / `regular` / `gap` | random |
| `--mask_ratio` | Trace missing ratio | 0.5 |

## Data Format

Training data: directory of `.npy` files, each shape `(H, W)` — time samples × traces.

Inference supports `.npy` and `.sgy`/`.segy` (SEG-Y rev1, IBM float32 and IEEE float32).

## Checkpoints

Saved every 10 epochs under `diff_results/{DATE}/checkpoints/` or `FM_results/{DATE}/checkpoints/`, containing model/optimizer/scheduler state dicts for resuming.
