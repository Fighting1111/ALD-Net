"""最终评估 — v9 Full + L1-only + 深度头验证."""
import sys, os, torch, numpy as np, cv2, argparse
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


def evaluate(ckpt_path, test_degraded, test_clean, device):
    from models.nafnet import NAFNetEnhance
    model = NAFNetEnhance(in_ch=3, out_ch=3, width=32, middle_blk=4,
                          enc_blk=(1, 1, 1, 4), dec_blk=(1, 1, 1, 1)).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    epoch = ckpt.get("epoch", "?")

    refs = {p.name: p for p in Path(test_clean).iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    degs = sorted(p for p in Path(test_degraded).iterdir()
                  if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.name in refs)

    psnrs, depth_stds = [], []
    for dp in tqdm(degs, desc=ckpt_path.parent.name):
        img = read_image(str(dp)).astype(np.float32) / 255.0
        h, w = img.shape[:2]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        inp = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        inp_t = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            out, depth, _ = model(inp_t)
        enhanced = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:h, :w]
        ref = read_image(str(refs[dp.name])).astype(np.float32) / 255.0
        psnrs.append(psnr(enhanced, ref))
        depth_stds.append(float(depth.std()))

    psnrs = np.array(psnrs)
    return {
        "epoch": epoch,
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_std": float(np.std(psnrs)),
        "psnr_best": float(np.max(psnrs)),
        "psnr_worst": float(np.min(psnrs)),
        "depth_std": float(np.mean(depth_stds)),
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

    test_degraded = ROOT / "data/UIEB/split/test/degraded"
    test_clean = ROOT / "data/UIEB/split/test/clean"

    models = [
        ("ALD-Net v9 (256, 调整权重, UDCP)", ROOT / "checkpoints/naf_v9_full/best.pt"),
        ("L1-only (256, UDCP深度)", ROOT / "checkpoints/naf_v9_l1only/best.pt"),
    ]

    full_r = None
    for name, pt in models:
        if not pt.exists():
            print(f"[SKIP] {name}: 不存在\n")
            continue
        print(f"{'='*55}")
        print(f"  {name}")
        print(f"{'='*55}")
        r = evaluate(pt, test_degraded, test_clean, device)
        print(f"  Epoch:    {r['epoch']}")
        print(f"  PSNR:     {r['psnr_mean']:.2f} ± {r['psnr_std']:.2f} dB")
        print(f"  Best:     {r['psnr_best']:.2f}   Worst: {r['psnr_worst']:.2f}")
        print(f"  Depth σ:  {r['depth_std']:.4f} {'✓' if r['depth_std'] > 0.02 else '⚠ 塌缩!'}")
        print()

        if "v9" in name:
            full_r = r

    # 汇总
    if full_r:
        print(f"{'='*55}")
        print("论文用汇总")
        print(f"{'='*55}")
        print(f"  ALD-Net:  {full_r['psnr_mean']:.2f} dB, 深度σ={full_r['depth_std']:.3f}")


if __name__ == "__main__":
    main()
