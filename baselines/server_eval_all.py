"""服务器端统一评估 — 同协议对比 ALD-Net + Ucolor + WaterMamba.

用法:
  python baselines/server_eval_all.py --gpu 0
"""
import sys, argparse, os, torch, numpy as np, json, time
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.nafnet import NAFNetEnhance


# ═══════════════ 评估指标 ═══════════════

def psnr(pred, target):
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(20 * np.log10(1.0) - 10 * np.log10(mse))


def _conv2d(x, kernel):
    _, _, h, w = x.shape
    _, _, kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode='reflect')
    out = np.zeros((1, 1, h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += xp[:, :, i:i+h, j:j+w] * kernel[0, 0, i, j]
    return out


def ssim_numpy(pred, target, data_range=1.0, win=11):
    c1 = (0.01 * data_range) ** 2; c2 = (0.03 * data_range) ** 2
    sigma = win / 6.0
    xs = np.arange(win) - (win - 1) / 2.0
    g = np.exp(-0.5 * (xs / sigma) ** 2); g /= g.sum()
    g = g[:, None] * g[None, :]; g = g[None, None, :, :]
    def _ssim_channel(p, t):
        mu_x = _conv2d(p, g); mu_y = _conv2d(t, g)
        sigma_x = np.maximum(_conv2d(p*p, g) - mu_x**2, 0)
        sigma_y = np.maximum(_conv2d(t*t, g) - mu_y**2, 0)
        sigma_xy = _conv2d(p*t, g) - mu_x * mu_y
        num = (2*mu_x*mu_y + c1) * (2*sigma_xy + c2)
        den = (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
        return num / (den + 1e-8)
    vals = [float(_ssim_channel(pred[:,:,c].astype(np.float64)[None,None,:,:],
                                target[:,:,c].astype(np.float64)[None,None,:,:]).mean())
            for c in range(3)]
    return float(np.mean(vals))


def read_image(p):
    import cv2
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ═══════════════ 评估函数 ═══════════════

def evaluate(model, test_dir, ref_dir, device, pad_to=8, model_name="Model"):
    refs = {p.name: p for p in Path(ref_dir).iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    degs = sorted(p for p in Path(test_dir).iterdir()
                  if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.name in refs)

    model.eval()
    psnrs, ssims, times = [], [], []

    for dp in tqdm(degs, desc=model_name, leave=False):
        img = read_image(str(dp)).astype(np.float32) / 255.0
        h, w = img.shape[:2]
        ph, pw = (pad_to - h % pad_to) % pad_to, (pad_to - w % pad_to) % pad_to
        inp = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        inp_t = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            t0 = time.perf_counter()
            out = model(inp_t)
            if device.type == "cuda": torch.cuda.synchronize()
            t1 = time.perf_counter()

        if isinstance(out, (tuple, list)):
            enhanced = out[0]
        else:
            enhanced = out

        enhanced = enhanced.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:h, :w]
        ref = read_image(str(refs[dp.name])).astype(np.float32) / 255.0
        psnrs.append(psnr(enhanced, ref))
        ssims.append(ssim_numpy(enhanced, ref))
        times.append((t1 - t0) * 1000)

    return np.array(psnrs), np.array(ssims), np.array(times)


def benchmark_speed(model, device, resolution=384, warmup=10, repeat=100):
    """推理速度基准测试."""
    inp = torch.randn(1, 3, resolution, resolution).to(device)
    model.eval()
    for _ in range(warmup):
        with torch.no_grad(): _ = model(inp)
    if device.type == "cuda": torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        with torch.no_grad(): _ = model(inp)
        if device.type == "cuda": torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    return np.mean(times), np.std(times)


def load_model(tag, ckpt_path, device):
    """加载各方法模型."""
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)

    if tag == "ald":
        model = NAFNetEnhance(in_ch=3, out_ch=3, width=32, middle_blk=4,
                              enc_blk=(1, 1, 1, 4), dec_blk=(1, 1, 1, 1)).to(device)
        model.load_state_dict(ckpt["model_state"])
        return model, 8  # pad_to

    elif tag == "ucolor":
        try:
            sys.path.insert(0, str(ROOT / "baselines/ucolor"))
            from baselines.server_train_ucolor import UcolorNet
        except ImportError:
            from baselines.server_train_ucolor import UcolorNet
        model = UcolorNet(base_ch=32).to(device)
        model.load_state_dict(ckpt["model_state"])
        return model, 16  # pad_to (4 downsamples)

    elif tag == "watermamba":
        try:
            sys.path.insert(0, str(ROOT / "baselines/watermamba"))
            from baselines.server_train_watermamba import WaterMambaSimple
        except ImportError:
            from baselines.server_train_watermamba import WaterMambaSimple
        model = WaterMambaSimple(base_ch=32).to(device)
        model.load_state_dict(ckpt["model_state"])
        return model, 8


# ═══════════════ 主函数 ═══════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-degraded", default=str(ROOT / "data/UIEB/split/test/degraded"))
    ap.add_argument("--test-clean", default=str(ROOT / "data/UIEB/split/test/clean"))
    ap.add_argument("--gpu", type=str, default=None)
    ap.add_argument("--output", default=str(ROOT / "results/baselines_comparison.json"))
    ap.add_argument("--ald-checkpoint", type=str, default=None,
                    help="ALD-Net checkpoint 路径")
    ap.add_argument("--checkpoint-dir", type=str, default=None,
                    help="基线 checkpoint 目录")
    args = ap.parse_args()

    if args.gpu: os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Device: {device}")
    if device.type == "cuda": print(f"GPU: {torch.cuda.get_device_name(0)}")

    ald_pt = Path(args.ald_checkpoint) if args.ald_checkpoint else \
             (ROOT / "checkpoints/experiments/ablation/00_full_11loss/best.pt")
    base_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else \
               (ROOT / "checkpoints/baselines")

    models = [
        ("ald", ald_pt,
         "ALD-Net (ours)", "loss-layer (decoupled)"),
        ("ucolor", base_dir / "ucolor/best.pt",
         "Ucolor (复现)", "architecture-embedded"),
        ("watermamba", base_dir / "watermamba/best.pt",
         "WaterMamba (复现)", "architecture-embedded (SSM)"),
    ]

    results = {}
    for tag, ckpt_path, name, phys_loc in models:
        if not ckpt_path.exists():
            print(f"\n[SKIP] {name}: checkpoint 不存在 ({ckpt_path})")
            continue

        print(f"\n{'='*55}")
        print(f"  {name}")
        print(f"  Checkpoint: {ckpt_path}")
        print(f"{'='*55}")

        model, pad_to = load_model(tag, ckpt_path, device)
        n_params = sum(p.numel() for p in model.parameters())

        psnrs, ssims, times = evaluate(model, args.test_degraded, args.test_clean,
                                        device, pad_to, name)
        inf_time, inf_std = benchmark_speed(model, device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            dummy = torch.randn(1, 3, 384, 384).to(device)
            with torch.no_grad(): _ = model(dummy)
            mem = torch.cuda.max_memory_allocated() / 1e9
        else:
            mem = 0.0

        r = {
            "psnr_mean": float(np.mean(psnrs)), "psnr_std": float(np.std(psnrs)),
            "ssim_mean": float(np.mean(ssims)), "ssim_std": float(np.std(ssims)),
            "params_M": round(n_params / 1e6, 2),
            "inference_ms": round(float(inf_time), 1),
            "memory_GB": round(mem, 2),
            "physical_location": phys_loc,
        }
        results[tag] = r

        print(f"  PSNR:  {r['psnr_mean']:.2f} ± {r['psnr_std']:.2f} dB")
        print(f"  SSIM:  {r['ssim_mean']:.4f} ± {r['ssim_std']:.3f}")
        print(f"  Time:  {r['inference_ms']:.1f} ms @ 384×384")
        print(f"  Mem:   {r['memory_GB']:.2f} GB")
        print(f"  Params: {r['params_M']}M")

    # 输出对比表
    print(f"\n{'='*80}")
    print("统一协议对比表 (论文 Table)")
    print(f"{'='*80}")
    header = f"{'Method':<22} {'PSNR':>10} {'SSIM':>8} {'Params':>8} {'Time':>10} {'Mem':>8} {'物理位置':>16}"
    print(header)
    print("-" * 80)
    name_map = {"ald": "ALD-Net (ours)", "ucolor": "Ucolor (复现)", "watermamba": "WaterMamba (复现)"}
    for tag, r in results.items():
        print(f"{name_map[tag]:<22} {r['psnr_mean']:>6.2f}±{r['psnr_std']:.1f} "
              f"{r['ssim_mean']:>6.3f} {r['params_M']:>7.1f}M "
              f"{r['inference_ms']:>8.1f} {r['memory_GB']:>6.2f} {r['physical_location']:>16}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n结果已保存: {args.output}")


if __name__ == "__main__":
    main()
