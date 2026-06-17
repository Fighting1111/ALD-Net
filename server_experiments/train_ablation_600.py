"""统一协议消融重训 — 全部 256×256, 600ep, UDCP深度, v9权重."""
import sys, os, subprocess, argparse
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# v9 统一协议
BASE_CMD = [
    sys.executable, str(ROOT / "train_naf.py"),
    "--degraded-dir", str(ROOT / "data/UIEB/split_v2_s42/train/degraded"),
    "--clean-dir", str(ROOT / "data/UIEB/split_v2_s42/train/clean"),
    "--depth-dir", str(ROOT / "data/UIEB/depth_udcp"),
    "--size", "256",
    "--epochs", "600",
    "--batch-size", "8",
    "--lr", "5e-4",
    "--model", "nafnet",
]

# v9 权重
V9_WEIGHTS = [
    "--lambda-edge", "0.8",
    "--lambda-freq", "0.2",
    "--lambda-color", "0.2",
    "--lambda-contrast", "0.05",
    "--lambda-perceptual", "0.3",
    "--lambda-ssim", "0.8",
    "--lambda-phys", "0.15",
    "--lambda-depth", "0.15",
    "--lambda-sharp", "0.3",
    "--lambda-highlight", "0.2",
]

# 消融配置 — 逐个移除
ABLATIONS = [
    # (tag, description, override_args)
    ("02_minus_freq", "-Frequency (频谱)", ["--lambda-freq", "0"]),
    ("03_minus_color", "-Color (色彩, Fine①)", ["--lambda-color", "0"]),
    ("04_minus_contrast", "-Contrast (对比度, Fine②)", ["--lambda-contrast", "0"]),
    ("05_minus_sharp", "-Sharpness (清晰度, Fine③)", ["--lambda-sharp", "0"]),
    ("06_minus_highlight", "-Highlight (高光, Fine④)", ["--lambda-highlight", "0"]),
    ("07_minus_percep", "-Perceptual (感知)", ["--lambda-perceptual", "0"]),
    ("08_minus_ssim", "-SSIM (结构)", ["--lambda-ssim", "0"]),
    ("09_minus_phys", "-Physics (物理, 核心)", ["--lambda-phys", "0"]),
    ("10_minus_depth", "-Depth (深度)", ["--lambda-depth", "0"]),
    ("01_minus_edge", "-Edge (边缘)", ["--lambda-edge", "0"]),
    # 对照组
    ("12_fine_group", "-Fine group (4-in-1)", [
        "--lambda-color", "0", "--lambda-contrast", "0",
        "--lambda-sharp", "0", "--lambda-highlight", "0"]),
    ("00_full_v9", "Full 11-loss (v9权重)", []),
]

CKPT_BASE = ROOT / "checkpoints/ablation_v9"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="0", help="GPU 0 / GPU 1 / 0,1")
    ap.add_argument("--configs", type=str, default=None, help="逗号分隔, 默认全部")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpu.split(",")]
    if args.configs:
        tags = set(args.configs.split(","))
        ablations = [(t, d, o) for t, d, o in ABLATIONS if t in tags]
    else:
        ablations = ABLATIONS

    # 跳过已存在的
    to_run = []
    for tag, desc, overrides in ablations:
        ckpt_dir = CKPT_BASE / tag
        best_pt = ckpt_dir / "best.pt"
        if best_pt.exists():
            print(f"  [SKIP] {desc} — 已存在")
        else:
            to_run.append((tag, desc, overrides, ckpt_dir))

    if not to_run:
        print("全部已完成!")
        return

    print(f"\n待训练: {len(to_run)} 个配置, GPU={args.gpu}")
    print(f"输出: {CKPT_BASE}\n")

    # 串行执行 (防止多进程OOM)
    n_done = 0
    n_total = len(to_run)

    for tag, desc, overrides, ckpt_dir in to_run:
        gpu = gpus[0]  # 单 GPU 串行

        cmd = BASE_CMD + V9_WEIGHTS + overrides + [
            "--checkpoint-dir", str(ckpt_dir),
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu

        print(f"\n[{n_done+1}/{n_total}] [{tag}] {desc}  →  GPU {gpu}")
        if args.dry_run:
            print(f"  {' '.join(cmd[:6])} ...")
            continue

        result = subprocess.run(cmd, env=env)
        rc = result.returncode
        status = "OK" if rc == 0 else f"FAIL({rc})"
        n_done += 1
        print(f"  [{tag}] {desc}: {status} ({n_done}/{n_total})")

    print(f"\n消融训练完成!")


if __name__ == "__main__":
    main()
