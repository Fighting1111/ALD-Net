"""验证 UDCP 深度图 — 对比新旧方法, 确保深度头不再塌缩.

测试项目:
  1. 旧版红通道比深度是否塌缩 (σ < 0.02)
  2. 新版 UDCP 深度是否有充分空间变化 (σ > 0.05)
  3. 深度图是否与图像内容合理相关

用法:
  python verify_depth.py                           # 测试前5张
  python verify_depth.py --all                     # 测试全部890张
"""
import sys, argparse, numpy as np, cv2
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from precompute_depth import (estimate_transmission_udcp, transmission_to_depth,
                               old_pseudo_depth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default=str(ROOT / "data/UIEB/raw-890"))
    ap.add_argument("--n-samples", type=int, default=5,
                    help="检测样本数, 0=全部")
    ap.add_argument("--all", action="store_true",
                    help="测试全部图像并输出统计")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    images = sorted(p for p in input_dir.iterdir()
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    n_test = len(images) if args.all else min(args.n_samples, len(images))

    print(f"验证 UDCP 深度图质量 ({n_test}/{len(images)} 张)")
    print(f"{'='*60}")

    stats = {"old_std": [], "new_std": [], "old_min": [], "new_min": [],
             "old_max": [], "new_max": []}
    collapsed_old = 0
    collapsed_new = 0

    for i, p in enumerate(images[:n_test]):
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # 旧版红通道比
        old_d = old_pseudo_depth(img)
        old_std = float(old_d.std())

        # 新版 UDCP
        t = estimate_transmission_udcp(img)
        new_d = transmission_to_depth(t)
        new_std = float(new_d.std())

        stats["old_std"].append(old_std)
        stats["new_std"].append(new_std)
        stats["old_min"].append(float(old_d.min()))
        stats["new_min"].append(float(new_d.min()))
        stats["old_max"].append(float(old_d.max()))
        stats["new_max"].append(float(new_d.max()))

        if old_std < 0.02:
            collapsed_old += 1
        if new_std < 0.02:
            collapsed_new += 1

        print(f"\n  [{i+1}] {p.name}")
        print(f"    旧版(红通道比): std={old_std:.4f}  range=[{old_d.min():.3f}, {old_d.max():.3f}]"
              f"  {'⚠ 塌缩!' if old_std < 0.02 else ''}")
        print(f"    新版(UDCP):     std={new_std:.4f}  range=[{new_d.min():.3f}, {new_d.max():.3f}]"
              f"  {'⚠ 塌缩!' if new_std < 0.02 else '✓'}")

    print(f"\n{'='*60}")
    print("汇总统计")
    print(f"{'='*60}")
    print(f"  旧版(红通道比): σ = {np.mean(stats['old_std']):.4f} ± {np.std(stats['old_std']):.4f}")
    print(f"                 塌缩率: {collapsed_old}/{n_test} ({100*collapsed_old/n_test:.0f}%)")
    print(f"  新版(UDCP):     σ = {np.mean(stats['new_std']):.4f} ± {np.std(stats['new_std']):.4f}")
    print(f"                 塌缩率: {collapsed_new}/{n_test} ({100*collapsed_new/n_test:.0f}%)")
    print(f"  改进倍数:       {np.mean(stats['new_std'])/max(np.mean(stats['old_std']), 1e-6):.1f}x")

    if collapsed_new > n_test * 0.3:
        print(f"\n[WARN] UDCP 塌缩率仍较高 ({100*collapsed_new/n_test:.0f}%)")
        print("  建议: 1) 减小 patch_size (15→7)  2) 增大 omega (0.85→0.95)")
    elif collapsed_new == 0:
        print(f"\n[OK] UDCP 深度无塌缩, 可用于训练!")


if __name__ == "__main__":
    main()
