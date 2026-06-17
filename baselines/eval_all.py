"""统一基线评估 — 同协议下对比 ALD-Net + Ucolor + WaterMamba.

在同一数据划分、同一评估函数、同一GPU条件下测试所有方法,
生成可直接放入论文的对比表。

用法:
  python baselines/eval_all.py                    # 测试所有已训练模型
  python baselines/eval_all.py --gpu 0 --output results/baselines_comparison.json
"""
import sys, argparse, torch, numpy as np, json, time
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.image_io import read_image
from models.nafnet import NAFNetEnhance
from baselines.train_ucolor import UcolorNet
from baselines.train_watermamba import create_watermamba


# ═══════════════════ 统一评估指标 ═══════════════════

def psnr(pred, target):
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(20 * np.log10(1.0) - 10 * np.log10(mse))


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
        sigma_x = np.maximum(_conv2d(p * p, g) - mu_x ** 2, 0)
        sigma_y = np.maximum(_conv2d(t * t, g) - mu_y ** 2, 0)
        sigma_xy = _conv2d(p * t, g) - mu_x * mu_y
        num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
        den = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
        return num / (den + 1e-8)

    vals = [float(_ssim_channel(pred[:, :, c].astype(np.float64)[None, None, :, :],
                                target[:, :, c].astype(np.float64)[None, None, :, :]).mean())
            for c in range(3)]
    return float(np.mean(vals))


# ═══════════════════ 评估函数 ═══════════════════

def evaluate_model(model, test_dir, ref_dir, device, pad_to=8,
                   model_name="Model", use_residual=True):
    """统一评估: 返回 PSNR/SSIM per-image 列表 + 推理时间."""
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
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

        # 处理不同输出格式
        if isinstance(out, (tuple, list)):
            enhanced = out[0]
        else:
            enhanced = out
            use_residual = False  # WaterMamba 直接输出

        enhanced = enhanced.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:h, :w]
        ref = read_image(str(refs[dp.name])).astype(np.float32) / 255.0

        psnrs.append(psnr(enhanced, ref))
        ssims.append(ssim_numpy(enhanced, ref))
        times.append((t1 - t0) * 1000)

    return np.array(psnrs), np.array(ssims), np.array(times)


def evaluate_at_resolution(model, test_dir, ref_dir, device, resolution, pad_to=8):
    """在指定分辨率下测试推理速度."""
    refs = {p.name: p for p in Path(ref_dir).iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    degs = sorted(p for p in Path(test_dir).iterdir()
                  if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.name in refs)

    h, w = resolution, resolution
    inp = torch.randn(1, 3, h, w).to(device)
    model.eval()

    # Warmup
    for _ in range(10):
        with torch.no_grad():
            _ = model(inp)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Benchmark
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(inp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    return np.mean(times), np.std(times)


# ═══════════════════ 主函数 ═══════════════════

def main():
    ap = argparse.ArgumentParser(description="统一基线评估")
    ap.add_argument("--checkpoint-dir", type=str,
                    default=str(ROOT / "checkpoints/baselines"),
                    help="基线 checkpoint 根目录")
    ap.add_argument("--ald-checkpoint", type=str,
                    default=str(ROOT / "checkpoints/naf_v7/best.pt"),
                    help="ALD-Net checkpoint")
    ap.add_argument("--test-degraded", type=str,
                    default=str(ROOT / "data/UIEB/split/test/degraded"))
    ap.add_argument("--test-clean", type=str,
                    default=str(ROOT / "data/UIEB/split/test/clean"))
    ap.add_argument("--gpu", type=str, default=None)
    ap.add_argument("--output", type=str,
                    default=str(ROOT / "results/baselines_comparison.json"))
    args = ap.parse_args()

    if args.gpu:
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    test_degraded = Path(args.test_degraded)
    test_clean = Path(args.test_clean)
    if not test_degraded.exists():
        print(f"[错误] 测试集不存在: {test_degraded}")
        return

    # 需要评估的模型列表
    models_to_eval = []

    # 1. ALD-Net (our method)
    ald_pt = Path(args.ald_checkpoint)
    if ald_pt.exists():
        models_to_eval.append(("ALD-Net (ours)", "ald", ald_pt))
    else:
        print(f"[WARN] ALD-Net checkpoint 未找到: {ald_pt}")

    # 2. Ucolor
    ucolor_pt = Path(args.checkpoint_dir) / "ucolor/best.pt"
    if ucolor_pt.exists():
        models_to_eval.append(("Ucolor (复现)", "ucolor", ucolor_pt))
    else:
        print(f"[WARN] Ucolor checkpoint 未找到: {ucolor_pt}")

    # 3. WaterMamba
    wm_pt = Path(args.checkpoint_dir) / "watermamba/best.pt"
    if wm_pt.exists():
        models_to_eval.append(("WaterMamba (复现)", "watermamba", wm_pt))
    else:
        print(f"[WARN] WaterMamba checkpoint 未找到: {wm_pt}")

    if not models_to_eval:
        print("没有可评估的模型!")
        return

    print(f"\n评估 {len(models_to_eval)} 个模型...\n")
    results = {}

    for name, tag, ckpt_path in models_to_eval:
        print(f"\n{'='*55}")
        print(f"  {name}")
        print(f"  Checkpoint: {ckpt_path}")
        print(f"{'='*55}")

        # 加载模型
        if tag == "ald":
            model = NAFNetEnhance(in_ch=3, out_ch=3, width=32, middle_blk=4,
                                  enc_blk=(1, 1, 1, 4), dec_blk=(1, 1, 1, 1)).to(device)
            ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
        elif tag == "ucolor":
            model = UcolorNet(in_ch=3, out_ch=3, base_ch=32).to(device)
            ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
        elif tag == "watermamba":
            model = create_watermamba(device, width=32)
            ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])

        n_params = sum(p.numel() for p in model.parameters())

        # 质量评估
        psnrs, ssims, times = evaluate_model(model, test_degraded, test_clean,
                                              device, pad_to=16 if tag == "ucolor" else 8,
                                              model_name=name, use_residual=(tag != "watermamba"))

        # 推理速度 (384×384)
        inf_time, inf_std = evaluate_at_resolution(model, test_degraded, test_clean,
                                                    device, 384, pad_to=8)

        # GPU 显存
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            dummy = torch.randn(1, 3, 384, 384).to(device)
            with torch.no_grad():
                _ = model(dummy)
            mem = torch.cuda.max_memory_allocated() / 1e9
        else:
            mem = 0.0

        r = {
            "psnr_mean": float(np.mean(psnrs)),
            "psnr_std": float(np.std(psnrs)),
            "ssim_mean": float(np.mean(ssims)),
            "ssim_std": float(np.std(ssims)),
            "psnr_per_image": psnrs.tolist(),
            "params": n_params,
            "params_M": round(n_params / 1e6, 2),
            "inference_time_ms": round(float(inf_time), 1),
            "inference_time_std_ms": round(float(inf_std), 1),
            "memory_GB": round(mem, 2),
            "physical_constraint_location": (
                "loss-layer (decoupled)" if tag == "ald" else "architecture-embedded"
            ),
        }
        results[tag] = r

        print(f"  PSNR:  {r['psnr_mean']:.2f} ± {r['psnr_std']:.2f} dB")
        print(f"  SSIM:  {r['ssim_mean']:.4f} ± {r['ssim_std']:.3f}")
        print(f"  Time:  {r['inference_time_ms']:.1f} ms @ 384×384")
        print(f"  Mem:   {r['memory_GB']:.2f} GB")
        print(f"  Params: {r['params_M']}M")

    # 输出对比表
    print(f"\n{'='*80}")
    print("统一协议下基线对比表 (可直接放入论文 TMM_LaTeX_EN.tex)")
    print(f"{'='*80}")
    print(f"{'Method':<22} {'PSNR':>8} {'SSIM':>8} {'Params':>8} {'Time(ms)':>10} {'Mem(GB)':>8} {'物理位置':>16}")
    print("-" * 80)
    for tag, r in results.items():
        name_map = {"ald": "ALD-Net (ours)", "ucolor": "Ucolor (复现)",
                    "watermamba": "WaterMamba (复现)"}
        name = name_map.get(tag, tag)
        print(f"{name:<22} {r['psnr_mean']:>6.2f}±{r['psnr_std']:.1f} "
              f"{r['ssim_mean']:>6.3f} {r['params_M']:>7.1f}M "
              f"{r['inference_time_ms']:>8.1f} {r['memory_GB']:>6.2f} "
              f"{r['physical_constraint_location']:>16}")

    # 保存结果
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n结果已保存: {args.output}")


if __name__ == "__main__":
    main()
