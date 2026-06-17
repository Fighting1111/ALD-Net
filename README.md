# ALD-Net: Architecture-Loss Decoupling for Underwater Image Enhancement

This repository contains the official implementation of the paper:

**"Architecture-Loss Decoupling with Physics-Inspired Multi-Loss Optimization for Underwater Image Enhancement"**

*Yancheng Liu, School of Information Engineering, Zhejiang Ocean University*

---

## Overview

ALD-Net introduces an **Architecture-Loss Decoupling** paradigm: physical constraints of the Jaffe-McGlamery underwater image formation model are relocated from the network architecture to the loss function layer. Auxiliary heads (depth head and physics head) provide physical regularization during training and are discarded at inference, yielding a pure CNN backbone free of any physics modules.

### Key Results (UIEB Benchmark)

| Metric | Value |
|--------|-------|
| PSNR | **23.62 dB** |
| SSIM | **0.902** |
| Ucolor (reproduced) | 21.88 dB |
| vs. architecture-embedded baseline | **+1.74 dB** |
| Inference time | **8.1 ms** |
| Memory | **0.38 GB** |
| Parameters | 4.4M |
| Physics computation at inference | **Zero** |

### Key Contributions

1. **ALD Paradigm**: Physics in loss function layer, not in architecture — zero inference overhead
2. **UDCP Depth Supervision**: Resolved the depth head collapse problem (σ: 0.000 → 0.194)
3. **Fine-Grain Ablation**: 13 configurations with individually decomposed Fine loss group
4. **Unified Protocol Baseline**: Ucolor reproduced under identical training protocol

---

## Project Structure

```
├── train_naf.py              # Main training script (NAFNet + ALD 11-loss)
├── models/
│   ├── nafnet.py             # NAFNet backbone + depth head + physics head
│   ├── naf_trainer.py        # 11-loss trainer (L1/Edge/Freq/Physics/Depth/...)
│   └── unet_ald.py           # Cross-backbone UNet + ALD heads
├── baselines/
│   ├── train_ucolor.py       # Ucolor reproduction training
│   ├── train_watermamba.py   # WaterMamba training
│   └── eval_all.py           # Unified baseline evaluation
├── server_experiments/       # Server-side orchestration scripts
│   ├── run_all.py            # Master experiment runner
│   ├── train_ablation_600.py # Ablation training (600-epoch protocol)
│   ├── eval_all_final.py     # Final evaluation with all metrics
│   └── make_comparison.py    # Generate comparison figures
├── precompute_depth.py       # UDCP pseudo-depth generation
├── split_dataset.py          # Train/val/test split creation
├── compute_nr_metrics.py     # UCIQE / NIQE no-reference metrics
├── compute_statistics.py     # Bootstrap CI + Wilcoxon test
├── test_cross_dataset.py     # Zero-shot EUVP/LSUI evaluation
├── config/                   # Configuration files
├── utils/                    # Image I/O and utilities
└── paper/
    └── TMM_LaTeX_EN.tex      # English LaTeX submission
```

---

## Requirements

- Python 3.9+
- PyTorch 2.0+
- CUDA 12.x (recommended)

```
pip install torch torchvision numpy opencv-python scipy scikit-image tqdm
```

---

## Training

### 1. Prepare Dataset

Download [UIEB dataset](https://li-chongyi.github.io/proj_benchmark.html) and place images under `data/UIEB/raw-890/` (degraded) and `data/UIEB/reference-890/` (clean).

### 2. Create Data Split

```bash
python split_dataset.py --mode v2 --seeds 3
```

### 3. Precompute UDCP Depth Maps

```bash
python precompute_depth.py
```

### 4. Train ALD-Net

```bash
python train_naf.py \
  --degraded-dir data/UIEB/split_v2_s42/train/degraded \
  --clean-dir data/UIEB/split_v2_s42/train/clean \
  --depth-dir data/UIEB/depth_udcp \
  --checkpoint-dir checkpoints/ald_net \
  --size 256 --epochs 600 --batch-size 8 --lr 5e-4 \
  --model nafnet
```

### 5. Train L1-Only Baseline

```bash
python train_naf.py \
  --degraded-dir data/UIEB/split_v2_s42/train/degraded \
  --clean-dir data/UIEB/split_v2_s42/train/clean \
  --depth-dir data/UIEB/depth_udcp \
  --checkpoint-dir checkpoints/l1_only \
  --size 256 --epochs 600 --batch-size 8 --lr 5e-4 \
  --lambda-edge 0 --lambda-freq 0 --lambda-color 0 \
  --lambda-contrast 0 --lambda-perceptual 0 --lambda-ssim 0 \
  --lambda-phys 0 --lambda-depth 0 --lambda-sharp 0 --lambda-highlight 0
```

---

## Ablation Training

Run full ablation with v9 weights (13 configurations):

```bash
python server_experiments/train_ablation_600.py --gpu 0
```

---

## Evaluation

```bash
# Full evaluation (all models)
python server_experiments/eval_all_final.py --gpu 0

# Unified baseline comparison (ALD-Net + Ucolor + traditional)
python server_experiments/eval_all_baselines.py --gpu 0

# No-reference metrics (UCIQE / NIQE)
python compute_nr_metrics.py
```

---

## Citation

```bibtex
@article{liu2026ald,
  title={Architecture-Loss Decoupling with Physics-Inspired Multi-Loss Optimization for Underwater Image Enhancement},
  author={Liu, Yancheng},
  journal={IEEE Transactions on Multimedia},
  year={2026},
  note={Submitted}
}
```

---

## License

This project is released for academic research purposes.
