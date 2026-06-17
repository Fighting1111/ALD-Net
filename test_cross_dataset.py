"""跨数据集泛化测试 — UIEB 训练的 V7 模型在 EUVP 上评估."""
import sys, torch, numpy as np, random
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.nafnet import NAFNetEnhance
from utils.image_io import read_image

import argparse

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoints/naf_v7/best.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_subsets(euvp_root):
    """返回 EUVP 三个配对子集 (A=退化/水下, B=清晰/参考)."""
    euvp = Path(euvp_root)
    return {
        "Dark":     (euvp / "underwater_dark/trainA", euvp / "underwater_dark/trainB"),
        "Imagenet": (euvp / "underwater_imagenet/trainA", euvp / "underwater_imagenet/trainB"),
        "Scenes":   (euvp / "underwater_scenes(true)/trainA", euvp / "underwater_scenes(true)/trainB"),
    }
N_TEST = 200  # 每子集采样数量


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


def evaluate(model, deg_dir, ref_dir, n_samples, desc):
    """测试单个子集，返回 (psnr_mean, psnr_std, ssim_mean, ssim_std)."""
    degs = sorted(p for p in deg_dir.iterdir() if p.suffix in (".png", ".jpg"))
    random.seed(42)
    selected = random.sample(degs, min(n_samples, len(degs)))

    psnrs, ssims = [], []
    for dp in tqdm(selected, desc=desc, leave=False):
        img = read_image(str(dp))
        h, w = img.shape[:2]
        # 寻找同名参考图 (可能在不同后缀)
        ref_candidates = list(ref_dir.glob(dp.stem + ".*"))
        if not ref_candidates:
            continue
        ref_path = ref_candidates[0]

        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        inp = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        inp_t = torch.from_numpy(inp.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out, _, _ = model(inp_t)
        enhanced = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:h, :w]
        ref = read_image(str(ref_path)).astype(np.float32) / 255.0
        psnrs.append(psnr(enhanced, ref))
        ssims.append(ssim_numpy(enhanced, ref))

    psnrs = np.array(psnrs)
    ssims = np.array(ssims)
    return psnrs.mean(), psnrs.std(), ssims.mean(), ssims.std()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--euvp", default="/data/lyc/EUVP/EUVP_Paired",
                    help="EUVP 配对数据集根目录路径")
    ap.add_argument("--subset", type=str, default=None,
                    help="仅测试指定子集，逗号分隔。可选: Dark,Imagenet,Scenes。默认全部。")
    ap.add_argument("--gpu", type=str, default=None,
                    help="指定 GPU ID (如 0, 1)")
    args = ap.parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        global DEVICE
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    subsets = get_subsets(args.euvp)
    if args.subset:
        names = [n.strip() for n in args.subset.split(",")]
        subsets = {n: s for n, s in subsets.items() if n in names}

    # 验证路径存在
    for name, (a_path, _) in subsets.items():
        if not a_path.exists():
            print(f"[错误] {name} 退化图目录不存在: {a_path}")
            print(f"请用 --euvp 指定正确的 EUVP 根目录")
            return

    print(f"Device: {DEVICE}  (CUDA_VISIBLE_DEVICES={args.gpu})")
    print(f"Checkpoint: {CKPT}")
    print(f"EUVP path: {args.euvp}\n")

    model = NAFNetEnhance(in_ch=3, out_ch=3, width=32, middle_blk=4,
                          enc_blk=(1, 1, 1, 4), dec_blk=(1, 1, 1, 1)).to(DEVICE)
    ckpt = torch.load(str(CKPT), map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # 先测 UIEB 基线 (仅在全部测试时)
    uieb_psnr_m = uieb_ssim_m = 0
    if not args.subset:
        print("[1/4] UIEB (源域，90张测试集)")
        deg_dir = ROOT / "data/UIEB/split/test/degraded"
        ref_dir = ROOT / "data/UIEB/split/test/clean"
        uieb_psnr_m, uieb_psnr_s, uieb_ssim_m, uieb_ssim_s = evaluate(model, deg_dir, ref_dir, 999, "UIEB")
        print(f"  UIEB:  PSNR={uieb_psnr_m:.2f}±{uieb_psnr_s:.2f}  SSIM={uieb_ssim_m:.4f}±{uieb_ssim_s:.3f}\n")

    results = {}
    for name, (deg_dir, ref_dir) in subsets.items():
        tag = f"EUVP-{name}"
        print(f"[{name}] {tag}")
        m, s, sm, ss = evaluate(model, deg_dir, ref_dir, N_TEST, tag)
        results[name] = (m, s, sm, ss)
        print(f"  {tag}:  PSNR={m:.2f}±{s:.2f}  SSIM={sm:.4f}±{ss:.3f}")

    # 汇总
    if not args.subset and len(results) == 3:
        e_dark = results["Dark"]
        e_img = results["Imagenet"]
        e_scn = results["Scenes"]
        all_p = [e_dark[0], e_img[0], e_scn[0]]
        all_s = [e_dark[2], e_img[2], e_scn[2]]
        euvp_psnr = np.mean(all_p)
        euvp_ssim = np.mean(all_s)

        print(f"\n{'='*65}")
        print(f"泛化测试汇总 (UIEB训练 → EUVP交叉数据集)")
        print(f"{'='*65}")
        print(f"{'数据集':<25} {'PSNR':>10} {'SSIM':>10} {'Δ PSNR':>10}")
        print(f"{'-'*55}")
        print(f"{'UIEB (源域)':<25} {uieb_psnr_m:>8.2f}  {uieb_ssim_m:>8.4f}  {'---':>10}")
        print(f"{'EUVP-Dark':<25} {e_dark[0]:>8.2f}  {e_dark[2]:>8.4f}  {uieb_psnr_m-e_dark[0]:>8.2f}")
        print(f"{'EUVP-Imagenet':<25} {e_img[0]:>8.2f}  {e_img[2]:>8.4f}  {uieb_psnr_m-e_img[0]:>8.2f}")
        print(f"{'EUVP-Scenes':<25} {e_scn[0]:>8.2f}  {e_scn[2]:>8.4f}  {uieb_psnr_m-e_scn[0]:>8.2f}")
        print(f"{'EUVP (3子集平均)':<25} {euvp_psnr:>8.2f}  {euvp_ssim:>8.4f}  {uieb_psnr_m-euvp_psnr:>8.2f}")
        print(f"{'='*65}")
        print(f"泛化衰减: {uieb_psnr_m - euvp_psnr:.2f} dB PSNR")
        print(f"泛化保持率: {euvp_psnr / uieb_psnr_m * 100:.1f}%")
    else:
        print(f"\n结果已保存。与其他 GPU 的结果合并即可得到完整汇总。")
    print(f"泛化保持率: {euvp_psnr / uieb_psnr_m * 100:.1f}%")


if __name__ == "__main__":
    main()
