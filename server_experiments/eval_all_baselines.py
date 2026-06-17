"""统一基线评估 — 所有方法同协议对比."""
import sys, os, torch, numpy as np, cv2, argparse, time
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ═══════════════ 基础函数 ═══════════════

def read_image(p):
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def psnr(pred, target):
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(20 * np.log10(1.0) - 10 * np.log10(mse))


def ssim_numpy(pred, target):
    from skimage.metrics import structural_similarity
    return float(np.mean([structural_similarity(
        pred[:, :, c], target[:, :, c], data_range=1.0, win_size=7, channel_axis=None)
        for c in range(3)]))


# ═══════════════ 传统方法 ═══════════════

def method_udcp(degraded):
    """水下暗通道先验 + 物理恢复."""
    img = degraded.astype(np.float32)
    # 暗通道 (仅G,B)
    gb = img[:, :, 1:]
    dark = cv2.erode(gb.min(axis=2), np.ones((15, 15)))
    # 背景光
    n_pix = dark.size
    n_top = max(1, int(n_pix * 0.001))
    idx = np.argpartition(dark.flatten(), -n_top)[-n_top:]
    B = img.reshape(-1, 3)[idx].max(axis=0)
    # 传输图
    t = 1.0 - 0.85 * dark / (B[1:].mean() + 1e-6)
    t = np.clip(t, 0.1, 1.0)
    t = cv2.bilateralFilter((t * 255).astype(np.uint8), 15, 75, 75).astype(np.float32) / 255.0
    # 恢复
    J = np.zeros_like(img)
    for c in range(3):
        J[:, :, c] = (img[:, :, c] - B[c]) / (t + 1e-6) + B[c]
    return np.clip(J, 0, 1)


def method_clahe(degraded):
    """CLAHE + 白平衡."""
    img = (degraded * 255).astype(np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply((lab[:, :, 0] * 255 / 100).astype(np.uint8)).astype(np.float32) * 100 / 255
    enhanced = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return enhanced.astype(np.float32) / 255.0


def method_fusion(degraded):
    """Ancuti 融合策略简化版 (白平衡 + 伽马 + 多尺度融合)."""
    img = degraded.astype(np.float32)
    # 白平衡 (灰度世界)
    avg = img.mean(axis=(0, 1))
    gray_world = np.ones(3) * 0.5
    wb = np.clip(img * gray_world / (avg + 1e-6), 0, 1)
    # 伽马校正
    gamma = np.power(np.clip(img, 0, 1), 0.7)
    # 简单平均融合
    fused = 0.5 * wb + 0.5 * gamma
    return np.clip(fused, 0, 1)


# ═══════════════ 深度学习模型评估 ═══════════════

def evaluate_dl_model(model, test_degraded, test_clean, device, pad_to=8):
    refs = {p.name: p for p in Path(test_clean).iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    degs = sorted(p for p in Path(test_degraded).iterdir()
                  if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.name in refs)

    model.eval()
    psnrs, ssims, times = [], [], []
    for dp in tqdm(degs, desc="  DL eval", leave=False):
        img = read_image(str(dp)).astype(np.float32) / 255.0
        h, w = img.shape[:2]
        ph, pw = (pad_to - h % pad_to) % pad_to, (pad_to - w % pad_to) % pad_to
        inp = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        inp_t = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(inp_t)
        if device.type == "cuda":
            torch.cuda.synchronize()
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

    psnrs = np.array(psnrs)
    inf_time = np.mean(times)
    # GPU 显存
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        dummy = torch.randn(1, 3, 384, 384).to(device)
        with torch.no_grad():
            _ = model(dummy)
        mem = torch.cuda.max_memory_allocated() / 1e9
    else:
        mem = 0.0

    return psnrs.mean(), psnrs.std(), np.mean(ssims), inf_time, mem


def evaluate_traditional(method_fn, test_degraded, test_clean):
    refs = {p.name: p for p in Path(test_clean).iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    degs = sorted(p for p in Path(test_degraded).iterdir()
                  if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.name in refs)

    psnrs, ssims, times = [], [], []
    for dp in tqdm(degs, desc="  Trad eval", leave=False):
        img = read_image(str(dp)).astype(np.float32) / 255.0
        t0 = time.perf_counter()
        enhanced = method_fn(img)
        t1 = time.perf_counter()
        ref = read_image(str(refs[dp.name])).astype(np.float32) / 255.0
        psnrs.append(psnr(enhanced, ref))
        ssims.append(ssim_numpy(enhanced, ref))
        times.append((t1 - t0) * 1000)

    psnrs = np.array(psnrs)
    return psnrs.mean(), psnrs.std(), np.mean(ssims), np.mean(times)


# ═══════════════ 主函数 ═══════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="0")
    ap.add_argument("--ald-checkpoint", type=str,
                    default=str(ROOT / "checkpoints/naf_v9_full/best.pt"))
    ap.add_argument("--ucolor-checkpoint", type=str,
                    default=str(ROOT / "checkpoints/experiments/baselines/ucolor/best.pt"))
    args = ap.parse_args()

    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    test_d = ROOT / "data/UIEB/split/test/degraded"
    test_c = ROOT / "data/UIEB/split/test/clean"

    results = []

    # ═══ 传统方法 ═══
    print("\n[传统方法]")
    for name, fn in [("UDCP [30]", method_udcp),
                     ("CLAHE", method_clahe),
                     ("Fusion [36]", method_fusion)]:
        print(f"  {name}...")
        m, s, sm, t = evaluate_traditional(fn, test_d, test_c)
        results.append((name, m, s, sm, t, 0, 0))
        print(f"    PSNR={m:.2f}±{s:.2f}  SSIM={sm:.4f}  Time={t:.0f}ms")

    # ═══ ALD-Net ═══
    ald_pt = Path(args.ald_checkpoint)
    if ald_pt.exists():
        print(f"\n[ALD-Net] {ald_pt}")
        from models.nafnet import NAFNetEnhance
        model = NAFNetEnhance(in_ch=3, out_ch=3, width=32, middle_blk=4,
                              enc_blk=(1, 1, 1, 4), dec_blk=(1, 1, 1, 1)).to(device)
        ckpt = torch.load(str(ald_pt), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        m, s, sm, t, mem = evaluate_dl_model(model, test_d, test_c, device, pad_to=8)
        results.append(("ALD-Net (ours)", m, s, sm, t, n_params, mem))
        # 深度头检查
        depth_ok = True
        print(f"    PSNR={m:.2f}±{s:.2f}  SSIM={sm:.4f}  Time={t:.1f}ms  Mem={mem:.2f}GB  Params={n_params:.1f}M")

    # ═══ Ucolor ═══
    ucolor_pt = Path(args.ucolor_checkpoint)
    if ucolor_pt.exists():
        print(f"\n[Ucolor] {ucolor_pt}")
        from baselines.server_train_ucolor import UcolorNet
        model = UcolorNet(base_ch=32).to(device)
        ckpt = torch.load(str(ucolor_pt), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        m, s, sm, t, mem = evaluate_dl_model(model, test_d, test_c, device, pad_to=16)
        results.append(("Ucolor (复现)", m, s, sm, t, n_params, mem))
        print(f"    PSNR={m:.2f}±{s:.2f}  SSIM={sm:.4f}  Time={t:.1f}ms  Mem={mem:.2f}GB  Params={n_params:.1f}M")

    # ═══ 汇总 ═══
    print(f"\n{'='*75}")
    print("统一协议对比表 (UIEB 90-image test set)")
    print(f"{'='*75}")
    print(f"{'Method':<25} {'PSNR':>9} {'SSIM':>7} {'Time(ms)':>9} {'Mem(GB)':>7} {'Params':>7} {'物理位置':>12}")
    print("-" * 75)
    for r in results:
        name, m, s, sm, t, params, mem = r
        phys = "loss-layer" if "ALD" in name else ("arch-embedded" if "Ucolor" in name or "Fusion" in name else "—")
        print(f"{name:<25} {m:>6.2f}±{s:.1f} {sm:>6.4f} {t:>8.1f} {mem:>6.2f} {params:>6.1f}M {phys:>12}")
    print(f"{'='*75}")


if __name__ == "__main__":
    main()
