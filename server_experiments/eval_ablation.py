"""评估所有消融模型, 生成消融对比表."""
import sys, os, torch, numpy as np, json, time
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ═══════════════ 指标 ═══════════════

def psnr(pred, target):
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(20 * np.log10(1.0) - 10 * np.log10(mse))

def _conv2d(x, kernel):
    _, _, h, w = x.shape; _, _, kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    xp = np.pad(x, ((0,0),(0,0),(ph,ph),(pw,pw)), mode='reflect')
    out = np.zeros((1,1,h,w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw): out += xp[:,:,i:i+h,j:j+w] * kernel[0,0,i,j]
    return out

def ssim_numpy(pred, target, data_range=1.0, win=11):
    c1=(0.01*data_range)**2; c2=(0.03*data_range)**2
    sigma=win/6.0; xs=np.arange(win)-(win-1)/2.0
    g=np.exp(-0.5*(xs/sigma)**2); g/=g.sum(); g=g[:,None]*g[None,:]; g=g[None,None,:,:]
    def _ssim_channel(p,t):
        mu_x=_conv2d(p,g); mu_y=_conv2d(t,g)
        sigma_x=np.maximum(_conv2d(p*p,g)-mu_x**2,0)
        sigma_y=np.maximum(_conv2d(t*t,g)-mu_y**2,0)
        sigma_xy=_conv2d(p*t,g)-mu_x*mu_y
        return (2*mu_x*mu_y+c1)*(2*sigma_xy+c2)/(mu_x**2+mu_y**2+c1)/(sigma_x+sigma_y+c2+1e-8)
    return float(np.mean([float(_ssim_channel(pred[:,:,c].astype(np.float64)[None,None,:,:],
        target[:,:,c].astype(np.float64)[None,None,:,:]).mean()) for c in range(3)]))

# ═══════════════ 评估 ═══════════════

import cv2
def read_image(p):
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def evaluate_ckpt(ckpt_path, test_degraded, test_clean, device):
    from models.nafnet import NAFNetEnhance
    model = NAFNetEnhance(in_ch=3, out_ch=3, width=32, middle_blk=4,
                          enc_blk=(1,1,1,4), dec_blk=(1,1,1,1)).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    refs = {p.name: p for p in Path(test_clean).iterdir()
            if p.suffix.lower() in (".png",".jpg",".jpeg")}
    degs = sorted(p for p in Path(test_degraded).iterdir()
                  if p.suffix.lower() in (".png",".jpg",".jpeg") and p.name in refs)

    psnrs, ssims = [], []
    for dp in tqdm(degs, desc=ckpt_path.parent.name, leave=False):
        img = read_image(str(dp)).astype(np.float32) / 255.0
        h, w = img.shape[:2]
        ph, pw = (8-h%8)%8, (8-w%8)%8
        inp = np.pad(img, ((0,ph),(0,pw),(0,0)), mode='reflect')
        inp_t = torch.from_numpy(inp).permute(2,0,1).unsqueeze(0).to(device)
        with torch.no_grad():
            out, _, _ = model(inp_t)
        enhanced = out.squeeze(0).permute(1,2,0).clamp(0,1).cpu().numpy()[:h,:w]
        ref = read_image(str(refs[dp.name])).astype(np.float32) / 255.0
        psnrs.append(psnr(enhanced, ref))
        ssims.append(ssim_numpy(enhanced, ref))
    return np.array(psnrs), np.array(ssims)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="0")
    ap.add_argument("--test-degraded", default=str(ROOT / "data/UIEB/split/test/degraded"))
    ap.add_argument("--test-clean", default=str(ROOT / "data/UIEB/split/test/clean"))
    ap.add_argument("--ablation-dir", default=str(ROOT / "checkpoints/experiments/ablation"))
    args = ap.parse_args()

    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Device: {device}")

    ablation_dir = Path(args.ablation_dir)
    configs = sorted(d for d in ablation_dir.iterdir() if d.is_dir())

    # 名称映射
    name_map = {
        "00_full_11loss":     "ALD-Net (11-loss)",
        "01_minus_edge":      "- Edge",
        "02_minus_freq":      "- Frequency",
        "03_minus_color":     "- Color",
        "04_minus_contrast":  "- Contrast",
        "05_minus_sharp":     "- Sharpness",
        "06_minus_highlight": "- Highlight",
        "07_minus_percep":    "- Perceptual",
        "08_minus_ssim":      "- SSIM",
        "09_minus_phys":      "- Physics",
        "10_minus_depth":     "- Depth",
        "11_l1_only":         "L1-only baseline",
        "12_fine_group":      "- Fine group (4-in-1)",
    }

    results = {}
    full_psnrs = None
    for cfg_dir in configs:
        best_pt = cfg_dir / "best.pt"
        if not best_pt.exists():
            print(f"  [SKIP] {cfg_dir.name}: no best.pt")
            continue

        psnrs, ssims = evaluate_ckpt(best_pt, args.test_degraded, args.test_clean, device)
        if cfg_dir.name == "00_full_11loss":
            full_psnrs = psnrs

        results[cfg_dir.name] = {
            "name": name_map.get(cfg_dir.name, cfg_dir.name),
            "psnr_mean": float(np.mean(psnrs)),
            "psnr_std": float(np.std(psnrs)),
            "ssim_mean": float(np.mean(ssims)),
            "ssim_std": float(np.std(ssims)),
            "delta": None,  # 稍后计算
        }

    # 计算 Δ (相对 Full)
    full_mean = results.get("00_full_11loss", {}).get("psnr_mean", None)
    if full_mean:
        for k, r in results.items():
            r["delta"] = round(r["psnr_mean"] - full_mean, 2)

    # 按 PSNR 排序
    sorted_results = sorted(results.items(), key=lambda x: x[1]["psnr_mean"], reverse=True)

    # 打印论文格式表格
    print(f"\n{'='*70}")
    print("消融实验结果 (UIEB 90-image test set)")
    print(f"{'='*70}")
    print(f"{'Configuration':<28} {'PSNR':>8} {'SSIM':>7} {'Δ':>7}")
    print("-" * 70)
    for k, r in sorted_results:
        print(f"{r['name']:<28} {r['psnr_mean']:>6.2f}±{r['psnr_std']:.1f} "
              f"{r['ssim_mean']:>5.3f} {r.get('delta', 0):>+6.2f}")

    # 保存
    out_path = ROOT / "results/ablation_results.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"full_psnr": full_mean, "results": {k: v for k, v in results.items()}}, f, indent=2)
    print(f"\n结果已保存: {out_path}")

    # 检查深度头是否塌缩
    if "00_full_11loss" in results:
        print(f"\n深度头塌缩检查:")
        ckpt = torch.load(str(ablation_dir / "00_full_11loss" / "best.pt"), map_location=device, weights_only=False)
        print(f"  UDCP 深度监督已启用, 需在训练日志中确认 depth_var > 0")


if __name__ == "__main__":
    main()
