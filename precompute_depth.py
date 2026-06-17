"""预计算伪深度图 — 用水下暗通道先验(UDCP)替代红通道衰减比.

问题: d_est = 1 - R/max(G,B) 在水下 RGB 中恒≈1.0, 深度头塌缩.
方案: 使用 UDCP (Underwater Dark Channel Prior) 估计传输图 t,
      然后 d = -ln(t) / β_mean, 生成有空间变化的深度图.

原理:
  1. 水下暗通道: 只对 G,B 通道取局部最小值 (R 在深水完全吸收)
  2. 估计背景光 B: 暗通道中最亮的 0.1% 像素
  3. 传输图: t(x) = 1 - ω * I_dark(x) / B
  4. 伪深度: d(x) = -ln(max(t, ε)) / β_mean, 归一化到 [0,1]

参考文献:
  - Drews et al., "Transmission Estimation in Underwater Single Images", ICCVW 2013
  - He et al., "Single Image Haze Removal Using Dark Channel Prior", TPAMI 2011

用法:
  python precompute_depth.py                          # 处理全部 UIEB 890 张
  python precompute_depth.py --split train            # 仅训练集
  python precompute_depth.py --visualize              # 可视对比红通道法 vs UDCP
"""
import sys, argparse, numpy as np, cv2
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent


def estimate_background_light_udcp(img, top_percent=0.001):
    """从暗通道估计背景光 (仅使用 G,B 通道).

    Args:
        img: (H,W,3) float32 RGB [0,1]
    Returns:
        B: (3,) RGB 背景光
    """
    # 暗通道: min over G,B channels (skip R), then min over patch
    gb = img[:, :, 1:]  # (H,W,2) G,B
    dark_ch = gb.min(axis=2)  # (H,W)

    # 取暗通道中最亮的像素作为大气/背景光
    n_pixels = dark_ch.size
    n_candidates = max(1, int(n_pixels * top_percent))
    flat_idx = np.argpartition(dark_ch.flatten(), -n_candidates)[-n_candidates:]
    candidates = img.reshape(-1, 3)[flat_idx]

    # 选原始图像中亮度最高的像素 (避免选到噪声)
    brightness = candidates.max(axis=1)
    best_idx = np.argmax(brightness)
    return candidates[best_idx].astype(np.float32)


def estimate_transmission_udcp(img, patch_size=15, omega=0.85):
    """UDCP 传输图估计.

    Args:
        img: (H,W,3) float32 RGB [0,1]
        patch_size: 局部块大小
        omega: 保留系数 (0<ω≤1, 保留少量雾以避免失真)

    Returns:
        t: (H,W) float32 传输图 [0,1]
    """
    h, w = img.shape[:2]

    # 1. 水下暗通道: min over {G,B} channels, then min over patch
    gb = img[:, :, 1:]  # G,B only (skip unreliable R)
    dark_ch = gb.min(axis=2)

    # 局部最小值滤波
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_ch_patch = cv2.erode(dark_ch, kernel)

    # 2. 背景光估计 (仅用 G,B 通道)
    B = estimate_background_light_udcp(img)

    # 3. 归一化暗通道 (对每个通道分别归一化)
    dark_norm = dark_ch_patch / (B[1:].mean() + 1e-6)  # 用 G,B 的平均背景光

    # 4. 传输图
    t = 1.0 - omega * np.clip(dark_norm, 0, 1)
    t = np.clip(t, 0.1, 1.0)  # 保留下界

    # 5. 边缘保持平滑 (引导滤波 > 双边滤波 fallback)
    try:
        t_smooth = cv2.ximgproc.guidedFilter(
            img.astype(np.float32), t.astype(np.float32), radius=30, eps=1e-4)
    except AttributeError:
        # opencv-contrib-python 未安装, 使用双边滤波
        t_smooth = cv2.bilateralFilter(
            (t * 255).astype(np.uint8), 15, 75, 75).astype(np.float32) / 255.0
    return np.clip(t_smooth, 0.05, 1.0)


def transmission_to_depth(t, beta_mean=0.15):
    """传输图转深度图 + 归一化.

    d = -ln(t) / β_mean

    Args:
        t: (H,W) 传输图 [0,1]
        beta_mean: 平均衰减系数 (典型沿海水域 β≈0.1-0.2)

    Returns:
        d_norm: (H,W) 归一化深度 [0,1]
    """
    t_clipped = np.clip(t, 0.05, 1.0)
    d = -np.log(t_clipped) / beta_mean
    # 归一化到 [0,1], 保留相对深度关系
    d_min, d_max = d.min(), d.max()
    if d_max - d_min > 1e-6:
        d_norm = (d - d_min) / (d_max - d_min)
    else:
        d_norm = np.zeros_like(d)
    return d_norm.astype(np.float32)


def old_pseudo_depth(img):
    """旧版伪深度 (红通道衰减比) — 用于对比."""
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]
    d_est = 1.0 - np.maximum(r, 1e-6) / np.maximum(np.maximum(g, b), 1e-6)
    return d_est.astype(np.float32)


def process_image(img_path, patch_size=15, omega=0.85):
    """处理单张图像, 返回深度图."""
    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = estimate_transmission_udcp(img_rgb, patch_size, omega)
    d = transmission_to_depth(t)
    return d


def main():
    ap = argparse.ArgumentParser(description="预计算 UDCP 伪深度图")
    ap.add_argument("--input-dir", default=str(ROOT / "data/UIEB/raw-890"))
    ap.add_argument("--output-dir", default=str(ROOT / "data/UIEB/depth_udcp"))
    ap.add_argument("--split", default=None, choices=["train", "test", None])
    ap.add_argument("--patch-size", type=int, default=15)
    ap.add_argument("--omega", type=float, default=0.85,
                    help="保留系数, 0.85=经典值, 更大=保留更多雾/更少的深度变化")
    ap.add_argument("--visualize", action="store_true",
                    help="生成新旧方法的对比图")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in input_dir.iterdir()
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg"))

    if args.split == "train":
        # 读取训练集文件列表
        split_dir = ROOT / "data/UIEB/split"
        train_files = set()
        train_list = split_dir / "train/degraded"
        if train_list.exists():
            train_files = {p.name for p in train_list.iterdir()
                          if p.suffix in (".png", ".jpg")}
            images = [p for p in images if p.name in train_files]
            print(f"训练集: {len(images)} 张")

    print(f"处理 {len(images)} 张图像 (patch={args.patch_size}, ω={args.omega})")

    stats = {"depth_min": [], "depth_max": [], "depth_std": [], "old_depth_std": []}

    for p in tqdm(images):
        d = process_image(p, args.patch_size, args.omega)
        if d is None:
            continue

        # 保存
        out_path = output_dir / f"{p.stem}.npy"
        np.save(str(out_path), d)

        # 统计
        stats["depth_min"].append(float(d.min()))
        stats["depth_max"].append(float(d.max()))
        stats["depth_std"].append(float(d.std()))

        # 旧版对比
        if args.visualize:
            old_d = old_pseudo_depth(
                cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
            stats["old_depth_std"].append(float(old_d.std()))

    print(f"\n{'='*55}")
    print("伪深度统计对比")
    print(f"{'='*55}")
    print(f"{'指标':<30} {'红通道比(旧)':>12} {'UDCP(新)':>12}")
    print("-" * 55)

    if args.visualize:
        print(f"{'平均标准差':<30} {np.mean(stats['old_depth_std']):>12.4f} "
              f"{np.mean(stats['depth_std']):>12.4f}")

    print(f"{'深度范围 (min)':<30} {'N/A':>12} {np.mean(stats['depth_min']):>12.4f}")
    print(f"{'深度范围 (max)':<30} {'N/A':>12} {np.mean(stats['depth_max']):>12.4f}")
    print(f"{'平均标准差':<30} {'—':>12} {np.mean(stats['depth_std']):>12.4f}")

    # 对比: 旧版标准差通常 < 0.02 (塌缩), 新版 > 0.1 (有空间变化)
    new_std = np.mean(stats['depth_std'])
    if new_std < 0.05:
        print(f"\n[WARN] UDCP 深度变化仍然很小 (σ={new_std:.4f})")
        print(f"       建议: 增大 omega ({args.omega}→0.95) 或减小 patch_size ({args.patch_size}→7)")
    else:
        print(f"\n[OK] UDCP 深度有充分空间变化 (σ={new_std:.4f})")

    if args.visualize:
        # 生成几张对比图
        vis_dir = output_dir / "_comparison"
        vis_dir.mkdir(exist_ok=True)
        for p in images[:5]:
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            old_d = old_pseudo_depth(img)
            new_d = np.load(str(output_dir / f"{p.stem}.npy"))

            # 拼接: [原图 | 旧深度 | 新深度]
            h, w = img.shape[:2]
            canvas = np.zeros((h, w * 3, 3), dtype=np.float32)
            canvas[:, :w] = img
            canvas[:, w:2*w] = np.stack([old_d]*3, axis=-1)
            canvas[:, 2*w:] = np.stack([new_d]*3, axis=-1)
            cv2.imwrite(str(vis_dir / f"{p.stem}_compare.png"),
                       cv2.cvtColor((canvas*255).astype(np.uint8), cv2.COLOR_RGB2BGR))

        print(f"对比图已保存到 {vis_dir}")

    print(f"\n深度图已保存到 {output_dir}/")
    print(f"共 {len(stats['depth_std'])} 个 .npy 文件")


if __name__ == "__main__":
    main()
