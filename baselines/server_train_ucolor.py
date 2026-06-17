"""服务器端 Ucolor 重训 — 物理嵌入架构基线.

用法:
  python baselines/server_train_ucolor.py --gpu 0
"""
import sys, argparse, torch, torch.nn as nn, torch.optim as optim
import numpy as np, cv2, random, os
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ═══════════════════ 尝试导入官方 Ucolor ═══════════════════

_UC_OFFICIAL = False
try:
    sys.path.insert(0, str(ROOT / "baselines/ucolor"))
    from model import Ucolor as UcolorOfficial
    _UC_OFFICIAL = True
    print("[OK] 使用官方 Ucolor 模型")
except ImportError:
    try:
        from models.ucolor import Ucolor as UcolorOfficial
        _UC_OFFICIAL = True
        print("[OK] 使用官方 Ucolor 模型 (models/)")
    except ImportError:
        print("[WARN] 未找到官方 Ucolor, 使用简约重实现")


# ═══════════════════ 简约 Ucolor (回退) ═══════════════════

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.conv(x)


class TGA(nn.Module):
    """Transmission-Guided Attention."""
    def __init__(self, ch):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(ch + 1, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch), nn.Sigmoid())
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, ch // 4, bias=False), nn.ReLU(inplace=True),
            nn.Linear(ch // 4, ch, bias=False), nn.Sigmoid())

    def forward(self, x, t):
        t_r = nn.functional.interpolate(t, size=x.shape[2:], mode='bilinear',
                                         align_corners=False)
        sa = self.spatial(torch.cat([x, t_r], dim=1))
        ca = self.fc(self.gap(x).squeeze(-1).squeeze(-1)).unsqueeze(-1).unsqueeze(-1)
        return x * sa * ca


class UcolorNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, base_ch=32):
        super().__init__()
        self.enc = nn.ModuleList([
            ConvBlock(in_ch, base_ch, s=2),          # /2, 32
            ConvBlock(base_ch, base_ch * 2, s=2),    # /4, 64
            ConvBlock(base_ch * 2, base_ch * 4, s=2),# /8, 128
            ConvBlock(base_ch * 4, base_ch * 8, s=2),# /16,256
        ])
        self.t_est = nn.Sequential(
            nn.Conv2d(base_ch * 8, base_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, 1, 3, padding=1), nn.Sigmoid())
        self.tgas = nn.ModuleList([
            TGA(base_ch * 8), TGA(base_ch * 4), TGA(base_ch * 2), TGA(base_ch)])
        self.ups = nn.ModuleList([
            nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2),
            nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2),
            nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)])
        self.decs = nn.ModuleList([
            nn.Sequential(ConvBlock(base_ch * 8, base_ch * 4), ConvBlock(base_ch * 4, base_ch * 4)),
            nn.Sequential(ConvBlock(base_ch * 4, base_ch * 2), ConvBlock(base_ch * 2, base_ch * 2)),
            nn.Sequential(ConvBlock(base_ch * 2, base_ch), ConvBlock(base_ch, base_ch))])
        self.final_up = nn.ConvTranspose2d(base_ch, base_ch // 2, 2, stride=2)
        self.out = nn.Sequential(
            ConvBlock(base_ch // 2, base_ch // 2),
            nn.Conv2d(base_ch // 2, out_ch, 3, padding=1), nn.Tanh())

    def forward(self, x):
        skips = []; f = x
        for enc in self.enc: f = enc(f); skips.append(f)
        t = self.t_est(skips[-1])
        d = self.tgas[0](skips[-1], t)
        for up, dec, tga, skip in zip(self.ups, self.decs, self.tgas[1:], skips[-2::-1]):
            d = up(d); d = torch.cat([d, skip], dim=1); d = dec(d); d = tga(d, t)
        d = self.final_up(d)
        return x + self.out(d), t


# ═══════════════════ 数据集 ═══════════════════

def read_image(p):
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None: raise FileNotFoundError(str(p))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class UWIDataset(Dataset):
    def __init__(self, degraded_dir, clean_dir, size=256, augment=True):
        refs = {p.name: p for p in Path(clean_dir).iterdir() if p.suffix in (".png", ".jpg")}
        degs = sorted(p for p in Path(degraded_dir).iterdir()
                      if p.suffix in (".png", ".jpg") and p.name in refs)
        self.pairs = [(str(p), str(refs[p.name])) for p in degs]
        self.size = size; self.augment = augment

    def __len__(self): return len(self.pairs)

    def __getitem__(self, idx):
        dp, cp = self.pairs[idx]
        d = cv2.resize(read_image(dp), (self.size, self.size)).astype(np.float32) / 255.0
        c = cv2.resize(read_image(cp), (self.size, self.size)).astype(np.float32) / 255.0
        if self.augment:
            if np.random.rand() < 0.5: d, c = np.fliplr(d).copy(), np.fliplr(c).copy()
            if np.random.rand() < 0.5: d, c = np.flipud(d).copy(), np.flipud(c).copy()
            if np.random.rand() < 0.3:
                k = np.random.choice([1, 3]); d, c = np.rot90(d, k).copy(), np.rot90(c, k).copy()
            d = np.clip(d * np.random.uniform(0.85, 1.15), 0, 1)
            d = np.clip(d + np.random.uniform(-0.05, 0.05), 0, 1)
        return (torch.from_numpy(d.copy()).permute(2, 0, 1),
                torch.from_numpy(c.copy()).permute(2, 0, 1))


# ═══════════════════ 训练 ═══════════════════

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    # 优先使用官方模型
    if _UC_OFFICIAL:
        model = UcolorOfficial().to(device)
    else:
        model = UcolorNet(base_ch=args.width).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Ucolor: {n_params/1e6:.2f}M params")

    ds = UWIDataset(args.degraded_dir, args.clean_dir, args.size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=4, pin_memory=True, drop_last=True)

    l1 = nn.L1Loss()

    def tv_loss(t):
        return (torch.abs(t[:,:,1:,:]-t[:,:,:-1,:]).mean() +
                torch.abs(t[:,:,:,1:]-t[:,:,:,:-1]).mean())

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    ckpt_dir = Path(args.checkpoint_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train(); epoch_loss = 0.0
        pbar = tqdm(dl, desc=f"Ucolor E{epoch}/{args.epochs}")
        for degraded, clean in pbar:
            degraded, clean = degraded.to(device), clean.to(device)
            optimizer.zero_grad()
            enhanced, t = model(degraded)
            loss = l1(enhanced, clean) + 0.01 * tv_loss(t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        scheduler.step()
        avg = epoch_loss / len(dl)
        if avg < best_loss:
            best_loss = avg
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "loss": avg},
                       str(ckpt_dir / "best.pt"))
        if epoch % 50 == 0:
            torch.save({"model_state": model.state_dict(), "epoch": epoch},
                       str(ckpt_dir / f"epoch_{epoch:04d}.pt"))
    print(f"Best: {best_loss:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--degraded-dir", default=str(ROOT / "data/UIEB/split_v2_s42/train/degraded"))
    ap.add_argument("--clean-dir", default=str(ROOT / "data/UIEB/split_v2_s42/train/clean"))
    ap.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints/baselines/ucolor"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--gpu", type=str, default=None)
    args = ap.parse_args()
    if args.gpu: os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    train(args)
