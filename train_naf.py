"""NAFNet 水下增强训练."""
import sys, os, argparse, json, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import cv2
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from utils.image_io import read_image

from models.nafnet import NAFNetEnhance
from models.naf_trainer import NAFEnhanceTrainer
from models.unet_ald import UNetEnhance


def _hard_augment(d):
    """难例强增强: 大范围色彩扰动 + 噪声 + 伽马 + 模糊."""
    d = np.clip(d * np.random.uniform(0.65, 1.35), 0, 1)
    d = np.clip(d + np.random.uniform(-0.08, 0.08), 0, 1)
    # gamma
    if np.random.rand() < 0.4:
        g = np.random.uniform(0.7, 1.5)
        d = np.power(d.clip(0, 1), g)
    # gaussian noise
    if np.random.rand() < 0.3:
        noise = np.random.randn(*d.shape).astype(np.float32) * 0.02
        d = np.clip(d + noise, 0, 1)
    # slight blur
    if np.random.rand() < 0.3:
        d = cv2.GaussianBlur(d, (3, 3), 0)
    return d


class UWIDataset(Dataset):
    """水下图像数据集: (degraded, clean) RGB, 训练时数据增强.

    Args:
        hard_list: 难例文件名列表 (用于过采样+强增强)
        hard_boost: 难例在索引中重复次数
        depth_dir: UDCP 预计算深度图目录 (.npy 文件), None=不使用深度监督
    """
    def __init__(self, degraded_dir, clean_dir, size=256, augment=True,
                 hard_list=None, hard_boost=3, depth_dir=None):
        refs = {p.name: p for p in Path(clean_dir).iterdir() if p.suffix in (".png", ".jpg")}
        degs = sorted(p for p in Path(degraded_dir).iterdir() if p.suffix in (".png", ".jpg"))
        self.pairs = [(str(p), str(refs[p.name])) for p in degs if p.name in refs]
        self.size = size
        self.augment = augment
        self.hard_set = set(hard_list) if hard_list else set()
        self.depth_dir = Path(depth_dir) if depth_dir else None
        # 加权索引: 难例重复 hard_boost 次
        self.index = []
        for i, (dp, _cp) in enumerate(self.pairs):
            w = hard_boost if Path(dp).name in self.hard_set else 1
            for _ in range(w):
                self.index.append(i)
        if self.depth_dir and self.depth_dir.exists():
            print(f"  深度监督: UDCP ({self.depth_dir})")
        print(f"  {len(self.pairs)} pairs (hard={len(self.hard_set)}, boost={hard_boost}, total_idx={len(self.index)})")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        real_idx = self.index[idx]
        dp, cp = self.pairs[real_idx]
        is_hard = Path(dp).name in self.hard_set
        d = cv2.resize(read_image(dp), (self.size, self.size)).astype(np.float32) / 255.0
        c = cv2.resize(read_image(cp), (self.size, self.size)).astype(np.float32) / 255.0

        # 加载 UDCP 深度图
        depth_gt = None
        if self.depth_dir:
            depth_path = self.depth_dir / f"{Path(dp).stem}.npy"
            if depth_path.exists():
                depth_gt = np.load(str(depth_path))
                depth_gt = cv2.resize(depth_gt, (self.size, self.size))
                depth_gt = depth_gt.astype(np.float32)

        if self.augment:
            if np.random.rand() < 0.5:
                d, c = np.fliplr(d).copy(), np.fliplr(c).copy()
                if depth_gt is not None:
                    depth_gt = np.fliplr(depth_gt).copy()
            if np.random.rand() < 0.5:
                d, c = np.flipud(d).copy(), np.flipud(c).copy()
                if depth_gt is not None:
                    depth_gt = np.flipud(depth_gt).copy()
            if np.random.rand() < 0.3:
                k = np.random.choice([1, 3])
                d, c = np.rot90(d, k).copy(), np.rot90(c, k).copy()
                if depth_gt is not None:
                    depth_gt = np.rot90(depth_gt, k).copy()
            if is_hard:
                d = _hard_augment(d)
            else:
                d = np.clip(d * np.random.uniform(0.85, 1.15), 0, 1)
                d = np.clip(d + np.random.uniform(-0.05, 0.05), 0, 1)

        result = (torch.from_numpy(d.copy()).permute(2, 0, 1),
                  torch.from_numpy(c.copy()).permute(2, 0, 1))
        if depth_gt is not None:
            result += (torch.from_numpy(depth_gt).unsqueeze(0),)
        return result


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")

    # 加载难例列表
    hard_list = None
    if args.hard_list:
        with open(args.hard_list) as f:
            data = json.load(f)
        hard_list = data["hard"]
        print(f"  难例: {len(hard_list)} 张 (boost={args.hard_boost})")
    ds = UWIDataset(args.degraded_dir, args.clean_dir, args.size,
                    augment=args.augment, hard_list=hard_list, hard_boost=args.hard_boost,
                    depth_dir=args.depth_dir)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=4, pin_memory=True, drop_last=True)

    if args.model == "unet":
        model = UNetEnhance(in_ch=3, out_ch=3, base_ch=args.width).to(device)
    else:
        model = NAFNetEnhance(in_ch=3, out_ch=3, width=args.width, middle_blk=4,
                              enc_blk=(1, 1, 1, 4), dec_blk=(1, 1, 1, 1)).to(device)
    trainer = NAFEnhanceTrainer(model, args.size)

    start_epoch = 1
    best_loss = float("inf")

    # Resume: 加载模型权重，用新 LR 继续训练
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_loss = ckpt.get("loss", float("inf"))
        args.lr = args.resume_lr
        print(f"  Resumed from {args.resume} (epoch {ckpt.get('epoch', '?')}), "
              f"new LR={args.lr}, start epoch={start_epoch}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Warmup: 前 3 epoch 从 min(1e-6, args.lr*0.01) 线性升到 args.lr
    warmup_start = min(1e-6, args.lr * 0.01)
    total_epochs = args.epochs - start_epoch + 1
    warmup_epochs = 0 if args.resume else 3  # resume 时跳过 warmup
    if warmup_epochs > 0:
        warmup_scheduler = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=warmup_start / args.lr, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, total_epochs - warmup_epochs)
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
        )
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, total_epochs)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    loss_weights = {
        "lambda_edge": args.lambda_edge, "lambda_freq": args.lambda_freq,
        "lambda_phys": args.lambda_phys, "lambda_depth": args.lambda_depth,
        "lambda_param": args.lambda_param, "lambda_color": args.lambda_color,
        "lambda_contrast": args.lambda_contrast, "lambda_perceptual": args.lambda_perceptual,
        "lambda_ssim": args.lambda_ssim, "lambda_sharp": args.lambda_sharp,
        "lambda_highlight": args.lambda_highlight,
    }

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(dl, desc=f"Epoch {epoch}/{args.epochs}")
        nan_count = 0
        valid_count = 0
        for batch in pbar:
            if len(batch) == 3:
                degraded, clean, depth_gt = batch
                depth_gt = depth_gt.to(device)
            else:
                degraded, clean = batch
                depth_gt = None
            degraded, clean = degraded.to(device), clean.to(device)
            optimizer.zero_grad()
            loss, bd = trainer(degraded, clean, depth_gt=depth_gt, **loss_weights)
            if torch.isnan(loss) or torch.isinf(loss):
                nan_count += 1
                pbar.set_postfix(loss="NaN(skip)", l1="nan", percep="nan")
                continue
            loss.backward()

            # 梯度 NaN/Inf 检测 — 定位是哪个参数的梯度先出问题
            bad_grad_params = []
            for name, p in model.named_parameters():
                if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                    bad_grad_params.append(name)
            if bad_grad_params:
                nan_count += 1
                print(f"  ⚡ Gradient NaN/Inf in: {bad_grad_params[:5]}{'...' if len(bad_grad_params) > 5 else ''}")
                optimizer.zero_grad()
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # 参数值 NaN/Inf 检测 — optimizer 是否污染了参数
            bad_params = []
            for name, p in model.named_parameters():
                if torch.isnan(p).any() or torch.isinf(p).any():
                    bad_params.append(name)
            if bad_params:
                print(f"  ☠  Parameters became NaN after optimizer.step(): {bad_params[:5]}{'...' if len(bad_params) > 5 else ''}")
                print(f"  ☠  This batch's loss was: {loss.item():.4f}. Try --lr 1e-5. Aborting.")
                import sys; sys.exit(1)
            epoch_loss += loss.item()
            valid_count += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}",
                             l1=f"{bd['l1']:.3f}", percep=f"{bd['percep']:.3f}",
                             d_var=f"{bd.get('depth_var', 0):.3f}")
        if nan_count > 0:
            print(f"  ⚠ Epoch {epoch}: {nan_count}/{len(dl)} batches had NaN, skipped")
        if valid_count == 0:
            print(f"  ❌ Epoch {epoch}: ALL batches NaN, aborting. Try --lr 1e-4 or 5e-5.")
            break
        scheduler.step()
        avg = epoch_loss / valid_count
        print(f"  Epoch {epoch}: avg_loss={avg:.4f}")
        if avg < best_loss:
            best_loss = avg
            torch.save({"model_state": model.state_dict(), "loss": avg,
                        "epoch": epoch, "loss_weights": loss_weights},
                       str(ckpt_dir / "best.pt"))
        if epoch % 20 == 0:
            torch.save({"model_state": model.state_dict(), "epoch": epoch},
                       str(ckpt_dir / f"epoch_{epoch:04d}.pt"))

    print(f"Best loss: {best_loss:.4f}, saved to {ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--degraded-dir", default="data/UIEB/raw-890")
    ap.add_argument("--clean-dir", default="data/UIEB/reference-890")
    ap.add_argument("--checkpoint-dir", default="checkpoints/naf_v1")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--resume", type=str, default=None, help="从 checkpoint 恢复训练 (如 checkpoints/naf_v2/best.pt)")
    ap.add_argument("--resume-lr", type=float, default=2e-4, help="恢复训练时的新学习率")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--model", type=str, default="nafnet", choices=["nafnet", "unet"],
                    help="backbone architecture")
    ap.add_argument("--augment", action="store_true", default=True)
    ap.add_argument("--hard-list", type=str, default=None, help="难例 JSON (find_hard.py 生成)")
    ap.add_argument("--hard-boost", type=int, default=3, help="难例过采样倍数")
    ap.add_argument("--depth-dir", type=str, default=None,
                    help="UDCP 预计算深度图目录 (precompute_depth.py 生成)")
    # Loss weights (V9 defaults)
    ap.add_argument("--lambda-edge", type=float, default=0.5)
    ap.add_argument("--lambda-freq", type=float, default=0.1)
    ap.add_argument("--lambda-phys", type=float, default=0.05)
    ap.add_argument("--lambda-depth", type=float, default=0.1)
    ap.add_argument("--lambda-param", type=float, default=0.01)
    ap.add_argument("--lambda-color", type=float, default=0.1)
    ap.add_argument("--lambda-contrast", type=float, default=0.1)
    ap.add_argument("--lambda-perceptual", type=float, default=0.2)
    ap.add_argument("--lambda-ssim", type=float, default=0.5)
    ap.add_argument("--lambda-sharp", type=float, default=0.3)
    ap.add_argument("--lambda-highlight", type=float, default=0.2)
    train(ap.parse_args())
