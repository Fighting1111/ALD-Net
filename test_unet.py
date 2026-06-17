"""UNet+ALD 跨backbone验证 - 测试脚本."""
import sys, torch, numpy as np
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.unet_ald import UNetEnhance
from utils.image_io import read_image

import argparse

ROOT = Path(__file__).resolve().parent
DEG_DIR = ROOT / "data/UIEB/split/test/degraded"
REF_DIR = ROOT / "data/UIEB/split/test/clean"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def psnr(pred, target):
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * np.log10(1.0) - 10 * np.log10(mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/unet_ald/best.pt")
    args = ap.parse_args()
    ckpt_path = ROOT / args.checkpoint

    print(f"Device: {DEV}")
    print(f"Checkpoint: {ckpt_path}\n")

    model = UNetEnhance(in_ch=3, out_ch=3, base_ch=32).to(DEV)
    ckpt = torch.load(str(ckpt_path), map_location=DEV, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded epoch: {ckpt.get('epoch', '?')}")

    refs = {p.name: p for p in REF_DIR.iterdir() if p.suffix in (".png", ".jpg")}
    degs = sorted(p for p in DEG_DIR.iterdir()
                  if p.suffix in (".png", ".jpg") and p.name in refs)

    print(f"Test set: {len(degs)} pairs\n")

    psnrs = []
    for dp in tqdm(degs):
        img = read_image(str(dp))
        h, w = img.shape[:2]
        ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
        inp = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        inp_t = torch.from_numpy(inp.astype(np.float32) / 255.0) \
                     .permute(2, 0, 1).unsqueeze(0).to(DEV)
        with torch.no_grad():
            out, _, _ = model(inp_t)
        enhanced = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:h, :w]
        ref = read_image(str(refs[dp.name])).astype(np.float32) / 255.0
        psnrs.append(psnr(enhanced, ref))

    psnrs = np.array(psnrs)
    print(f"\n{'='*50}")
    print(f"UNet + ALD (11-loss)  测试集 ({len(degs)} 张)")
    print(f"{'='*50}")
    print(f"PSNR:  {psnrs.mean():.2f} +/- {psnrs.std():.2f} dB")
    print(f"Best:  {psnrs.max():.2f}   Worst:  {psnrs.min():.2f}")


if __name__ == "__main__":
    main()
