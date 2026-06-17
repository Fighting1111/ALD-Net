"""统一评估全部模型 — 论文最终数据."""
import sys, os, torch, numpy as np, cv2, argparse, json
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def read_image(p):
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def psnr(pred, target):
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(20 * np.log10(1.0) - 10 * np.log10(mse))


def ssim_numpy(pred, target):
    from skimage.metrics import structural_similarity
    return float(np.mean([structural_similarity(
        pred[:,:,c], target[:,:,c], data_range=1.0, win_size=7, channel_axis=None)
        for c in range(3)]))


def evaluate(ckpt_path, test_d, test_c, device):
    from models.nafnet import NAFNetEnhance
    model = NAFNetEnhance(in_ch=3, out_ch=3, width=32, middle_blk=4,
                          enc_blk=(1,1,1,4), dec_blk=(1,1,1,1)).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    refs = {p.name: p for p in Path(test_c).iterdir()
            if p.suffix.lower() in (".png",".jpg",".jpeg")}
    degs = sorted(p for p in Path(test_d).iterdir()
                  if p.suffix.lower() in (".png",".jpg",".jpeg") and p.name in refs)

    psnrs, ssims, depth_stds = [], [], []
    for dp in tqdm(degs, desc=ckpt_path.parent.name, leave=False):
        img = read_image(str(dp)).astype(np.float32) / 255.0
        h, w = img.shape[:2]
        ph, pw = (8-h%8)%8, (8-w%8)%8
        inp = np.pad(img, ((0,ph),(0,pw),(0,0)), mode="reflect")
        inp_t = torch.from_numpy(inp).permute(2,0,1).unsqueeze(0).to(device)
        with torch.no_grad():
            out, depth, _ = model(inp_t)
        enhanced = out.squeeze(0).permute(1,2,0).clamp(0,1).cpu().numpy()[:h,:w]
        ref = read_image(str(refs[dp.name])).astype(np.float32) / 255.0
        psnrs.append(psnr(enhanced, ref))
        ssims.append(ssim_numpy(enhanced, ref))
        depth_stds.append(float(depth.std()))

    psnrs = np.array(psnrs)
    return {
        "psnr_mean": float(np.mean(psnrs)), "psnr_std": float(np.std(psnrs)),
        "ssim_mean": float(np.mean(ssims)),
        "depth_std": float(np.mean(depth_stds)),
        "psnr_list": psnrs.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="0")
    args = ap.parse_args()

    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Device: {device}\n")

    test_d = ROOT / "data/UIEB/split/test/degraded"
    test_c = ROOT / "data/UIEB/split/test/clean"

    NAME = {
        "00_full_v9": "ALD-Net (11-loss, 600ep)",
        "01_minus_edge": "- Edge",
        "02_minus_freq": "- Frequency",
        "03_minus_color": "- Color (Fine①)",
        "04_minus_contrast": "- Contrast (Fine②)",
        "05_minus_sharp": "- Sharpness (Fine③)",
        "06_minus_highlight": "- Highlight (Fine④)",
        "07_minus_percep": "- Perceptual",
        "08_minus_ssim": "- SSIM",
        "09_minus_phys": "- Physics (核心)",
        "10_minus_depth": "- Depth (UDCP)",
        "12_fine_group": "- Fine group (4-in-1)",
    }

    # 1. v9 Full 和 L1-only
    entries = {
        "full": ROOT / "checkpoints/naf_v9_full/best.pt",
        "l1only": ROOT / "checkpoints/naf_v9_l1only/best.pt",
    }
    # 2. 消融 (ablation_v9 或 fallback experiments/ablation)
    for tag in NAME:
        for base in [ROOT / "checkpoints/ablation_v9", ROOT / "checkpoints/experiments/ablation"]:
            pt = base / tag / "best.pt"
            if pt.exists():
                entries[tag] = pt
                break

    results = {}
    full_psnr = None
    for tag, pt in entries.items():
        if not pt.exists():
            print(f"  [SKIP] {tag} — 不存在")
            continue
        print(f"  [{NAME.get(tag, tag)}] {pt}")
        r = evaluate(pt, test_d, test_c, device)
        results[tag] = r
        d = r["depth_std"]
        print(f"    PSNR={r['psnr_mean']:.2f}±{r['psnr_std']:.2f}  SSIM={r['ssim_mean']:.4f}  "
              f"depth_σ={d:.4f}{' ✓' if d > 0.02 else ' ⚠'}")

        if tag == "full":
            full_psnr = r["psnr_mean"]

    # 打印论文表格
    print(f"\n{'='*70}")
    print("消融实验结果 (256×256, 600ep, UDCP深度, v9权重)")
    print(f"{'='*70}")
    print(f"{'Configuration':<30} {'PSNR(dB)':>10} {'SSIM':>7} {'Δ':>7} {'深度σ':>8}")
    print("-" * 70)

    full_r = results.get("full")
    if full_r:
        print(f"{NAME.get('full','Full'):<30} {full_r['psnr_mean']:>8.2f}±{full_r['psnr_std']:.1f} "
              f"{full_r['ssim_mean']:>6.4f} {'—':>7} {full_r['depth_std']:>7.4f}")

    for tag in sorted(results.keys()):
        if tag in ("full", "l1only"):
            continue
        r = results[tag]
        delta = r["psnr_mean"] - full_psnr if full_psnr else 0
        print(f"{NAME.get(tag,tag):<30} {r['psnr_mean']:>8.2f}±{r['psnr_std']:.1f} "
              f"{r['ssim_mean']:>6.4f} {delta:>+6.2f} {r['depth_std']:>7.4f}")

    if "l1only" in results:
        r = results["l1only"]
        delta = r["psnr_mean"] - full_psnr if full_psnr else 0
        print(f"{'L1-only baseline':<30} {r['psnr_mean']:>8.2f}±{r['psnr_std']:.1f} "
              f"{r['ssim_mean']:>6.4f} {delta:>+6.2f} {r['depth_std']:>7.4f}")

    # 保存
    out = ROOT / "results/final_all.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out, "w"), indent=2)
    print(f"\n结果: {out}")


if __name__ == "__main__":
    main()
