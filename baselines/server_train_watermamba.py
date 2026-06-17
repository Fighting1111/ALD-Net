"""服务器端 WaterMamba 重训 — SSM/Mamba 主干基线.

前置条件:
  1. GitHub 代码位于 /data/lyc/baselines/watermamba/
  2. 安装: pip install mamba-ssm causal-conv1d
  3. 若不可用, 自动回退到简约 SS2D 实现

用法:
  python baselines/server_train_watermamba.py --gpu 0
"""
import sys, argparse, os, torch, torch.nn as nn, torch.optim as optim
import numpy as np, cv2, random
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines/watermamba"))

# ═══════════════ 尝试导入官方 WaterMamba ═══════════════

_USE_OFFICIAL = False
_WM = None
for mod_name in ["models.watermamba", "model", "net"]:
    try:
        mod = __import__(mod_name, fromlist=["WaterMamba"])
        _WM = mod.WaterMamba
        _USE_OFFICIAL = True
        print(f"[OK] 使用官方 WaterMamba ({mod_name})")
        break
    except (ImportError, AttributeError):
        continue

if not _USE_OFFICIAL:
    print("[WARN] 未找到官方 WaterMamba, 使用简约 SS2D 回退")


# ═══════════════ 简约 WaterMamba (回退, 无 mamba-ssm 依赖) ═══════════════

class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SimpleSS2D(nn.Module):
    """2D 选择性扫描简化版 — 双向扫描 + 门控 ≈ SSM."""
    def __init__(self, ch):
        super().__init__()
        self.norm = LayerNorm2d(ch)
        self.h_scan = nn.Conv2d(ch, ch, (1, 7), padding=(0, 3), groups=ch)
        self.v_scan = nn.Conv2d(ch, ch, (7, 1), padding=(3, 0), groups=ch)
        self.gate = nn.Sequential(nn.Conv2d(ch, ch, 1), nn.SiLU())
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        r = self.norm(x)
        out = (self.h_scan(r) + self.h_scan(r.flip(-1)).flip(-1) +
               self.v_scan(r) + self.v_scan(r.flip(-2)).flip(-2))
        return x + self.proj(out * self.gate(r))


class WMBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.ss2d = SimpleSS2D(ch)
        hidden = int(ch * 2.66)
        self.ffn = nn.Sequential(
            LayerNorm2d(ch), nn.Conv2d(ch, hidden, 1), nn.SiLU(inplace=True),
            nn.Conv2d(hidden, ch, 1))

    def forward(self, x):
        return x + self.ffn(self.ss2d(x))


class WaterMambaSimple(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, base_ch=32, depths=(1, 1, 1, 4)):
        super().__init__()
        self.intro = nn.Conv2d(in_ch, base_ch, 3, padding=1)
        self.enc_stages = [base_ch] + [base_ch * (2**(i+1)) for i in range(len(depths)-1)]
        ch = base_ch
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i, nb in enumerate(depths):
            self.encoders.append(nn.Sequential(*[WMBlock(ch) for _ in range(nb)]))
            if i < len(depths) - 1:
                self.downs.append(nn.Conv2d(ch, self.enc_stages[i+1], 2, stride=2))
                ch = self.enc_stages[i+1]
        self.bottleneck = nn.Sequential(*[WMBlock(ch) for _ in range(4)])
        dec_chs = list(reversed(self.enc_stages[:-1]))
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for oc in dec_chs:
            self.ups.append(nn.Sequential(nn.Conv2d(ch, oc*4, 1), nn.PixelShuffle(2)))
            self.decoders.append(nn.Sequential(WMBlock(oc*2), nn.Conv2d(oc*2, oc, 1)))
            ch = oc
        self.out_proj = nn.Conv2d(ch, out_ch, 3, padding=1)

    def forward(self, x):
        x = self.intro(x); skips = []
        for i, enc in enumerate(self.encoders):
            x = enc(x)
            if i < len(self.encoders) - 1: skips.append(x)
            if i < len(self.downs): x = self.downs[i](x)
        x = self.bottleneck(x)
        for up, dec in zip(self.ups, self.decoders):
            x = up(x); s = skips.pop()
            if x.shape[2:] != s.shape[2:]:
                x = nn.functional.interpolate(x, size=s.shape[2:], mode='bilinear', align_corners=False)
            x = dec(torch.cat([x, s], dim=1))
        return self.out_proj(x)


# ═══════════════ 数据集 ═══════════════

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


# ═══════════════ 训练 ═══════════════

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    if _USE_OFFICIAL and _WM is not None:
        model = _WM(in_channels=3, out_channels=3, dim=args.width).to(device)
    else:
        model = WaterMambaSimple(base_ch=args.width).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"WaterMamba: {n_params/1e6:.2f}M params")

    ds = UWIDataset(args.degraded_dir, args.clean_dir, args.size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=4, pin_memory=True, drop_last=True)

    l1 = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    ckpt_dir = Path(args.checkpoint_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train(); epoch_loss = 0.0
        pbar = tqdm(dl, desc=f"WaterMamba E{epoch}/{args.epochs}")
        for degraded, clean in pbar:
            degraded, clean = degraded.to(device), clean.to(device)
            optimizer.zero_grad()
            enhanced = model(degraded)
            loss = l1(enhanced, clean)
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
    ap.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints/baselines/watermamba"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--gpu", type=str, default=None)
    args = ap.parse_args()
    if args.gpu: os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    train(args)
