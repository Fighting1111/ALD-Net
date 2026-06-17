"""LSUI 数据集零样本评估 — ALD-Net UIEB→LSUI 泛化测试."""
import sys, argparse, os
from pathlib import Path

# GPU 选择必须在 import torch 之前!
ap = argparse.ArgumentParser()
ap.add_argument("--lsui-dir", default="/data/lyc/TEST/data/LSUI")
ap.add_argument("--n-test", type=int, default=200)
ap.add_argument("--gpu", type=str, default=None)
_args, _ = ap.parse_known_args()
if _args.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = _args.gpu

import torch, numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models.nafnet import NAFNetEnhance
from utils.image_io import read_image

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoints/naf_v7/best.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def psnr(pred, target):
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * np.log10(1.0) - 10 * np.log10(mse)


def _conv2d(x, kernel):
    _, _, h, w = x.shape
    _, _, kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode='reflect')
    out = np.zeros((1, 1, h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += xp[:, :, i:i + h, j:j + w] * kernel[0, 0, i, j]
    return out


def ssim_numpy(pred, target, data_range=1.0, win=11):
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    sigma = win / 6.0
    xs = np.arange(win) - (win - 1) / 2.0
    g = np.exp(-0.5 * (xs / sigma) ** 2)
    g /= g.sum()
    g = g[:, None] * g[None, :]
    g = g[None, None, :, :]

    def _ssim_channel(p, t):
        mu_x = _conv2d(p, g)
        mu_y = _conv2d(t, g)
        sigma_x = _conv2d(p * p, g) - mu_x ** 2
        sigma_y = _conv2d(t * t, g) - mu_y ** 2
        sigma_xy = _conv2d(p * t, g) - mu_x * mu_y
        num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
        den = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
        return num / (den + 1e-8)

    vals = [float(_ssim_channel(pred[:,:,c].astype(np.float64)[None,None,:,:],
                                target[:,:,c].astype(np.float64)[None,None,:,:]).mean())
            for c in range(3)]
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lsui-dir", default="/data/lyc/TEST/data/LSUI",
                    help="LSUI 数据集根目录 (含 degraded/ 和 reference/ 子目录)")
    ap.add_argument("--n-test", type=int, default=200,
                    help="随机采样评估数量")
    ap.add_argument("--gpu", type=str, default=None,
                    help="指定 GPU ID (如 0, 1)")
    args = ap.parse_args()

    lsui = Path(args.lsui_dir)
    # 尝试多种常见目录结构
    candidates = [
        (lsui / "degraded", lsui / "reference"),
        (lsui / "input", lsui / "GT"),
        (lsui / "input", lsui / "gt"),
        (lsui / "A", lsui / "B"),
        (lsui / "trainA", lsui / "trainB"),
        (lsui / "testA", lsui / "testB"),
        (lsui, lsui),  # 根目录混合
    ]

    deg_dir = ref_dir = None
    for d, r in candidates:
        if d.exists() and r.exists():
            deg_dir = d
            ref_dir = r
            break

    if deg_dir is None:
        print(f"未找到 LSUI 数据集. 请确认路径: {args.lsui_dir}")
        print(f"预期结构: {args.lsui_dir}/degraded/ 和 {args.lsui_dir}/reference/")
        return

    print(f"Device: {DEVICE}")
    print(f"LSUI degraded:  {deg_dir}")
    print(f"LSUI reference: {ref_dir}")

    model = NAFNetEnhance(in_ch=3, out_ch=3, width=32, middle_blk=4,
                          enc_blk=(1, 1, 1, 4), dec_blk=(1, 1, 1, 1)).to(DEVICE)
    ckpt = torch.load(str(CKPT), map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    refs = {p.name: p for p in ref_dir.iterdir() if p.suffix in (".png", ".jpg")}
    degs = sorted(p for p in deg_dir.iterdir() if p.suffix in (".png", ".jpg") and p.name in refs)
    n_test = min(args.n_test, len(degs))
    np.random.seed(42)
    selected = np.random.choice(degs, n_test, replace=False)

    psnrs, ssims = [], []
    for dp in tqdm(selected, desc="LSUI eval"):
        img = read_image(str(dp))
        h, w = img.shape[:2]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        inp = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        inp_t = torch.from_numpy(inp.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out, _, _ = model(inp_t)
        enhanced = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:h, :w]
        ref = read_image(str(refs[dp.name])).astype(np.float32) / 255.0
        psnrs.append(psnr(enhanced, ref))
        ssims.append(ssim_numpy(enhanced, ref))

    psnrs = np.array(psnrs)
    ssims = np.array(ssims)
    print(f"\n{'='*55}")
    print(f"LSUI 零样本泛化 (UIEB→LSUI, N={n_test})")
    print(f"{'='*55}")
    print(f"PSNR:  {psnrs.mean():.2f} ± {psnrs.std():.2f} dB")
    print(f"SSIM:  {ssims.mean():.4f} ± {ssims.std():.3f}")
    print(f"PSNR range: [{psnrs.min():.2f}, {psnrs.max():.2f}]")


if __name__ == "__main__":
    main()
