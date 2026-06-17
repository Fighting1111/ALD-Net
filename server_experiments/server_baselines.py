"""服务器端: 基线重训 — Ucolor + WaterMamba 统一协议.

服务器路径:
  项目根: /data/lyc/
  数据:   /data/lyc/data/UIEB/
  EUVP:   /data/lyc/EUVP/EUVP_Paired
  LSUI:   /data/lyc/TEST/data/LSUI

用法:
  python server_baselines.py --method ucolor --gpu 0
  python server_baselines.py --method watermamba --gpu 1
  python server_baselines.py --method all --gpu 0,1    # 双卡并行
"""
import sys, os, argparse, subprocess, time
from pathlib import Path

ROOT = Path("/data/lyc")


def run_ucolor(gpu_id, epochs=300):
    """训练 Ucolor (物理嵌入架构基线)."""
    print("\n" + "=" * 60)
    print("Ucolor 统一协议重训")
    print("=" * 60)

    # Clone repo if needed
    ucolor_dir = ROOT / "baselines/ucolor"
    if not (ucolor_dir / "README.md").exists() and not (ucolor_dir / "train.py").exists():
        print("克隆 Ucolor 代码...")
        subprocess.run(
            ["git", "clone", "https://github.com/CV-Reimplementation/Ucolor-Reimplementation.git",
             str(ucolor_dir)], check=False)

    # 直接使用我们的训练脚本
    cmd = [
        "python", str(ROOT / "baselines/server_train_ucolor.py"),
        "--degraded-dir", str(ROOT / "data/UIEB/split_v2_s42/train/degraded"),
        "--clean-dir", str(ROOT / "data/UIEB/split_v2_s42/train/clean"),
        "--checkpoint-dir", str(ROOT / "checkpoints/baselines/ucolor"),
        "--epochs", str(epochs),
        "--batch-size", "8",
        "--lr", "1e-4",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return subprocess.Popen(cmd, env=env)


def run_watermamba(gpu_id, epochs=300):
    """训练 WaterMamba (SSM主干基线)."""
    print("\n" + "=" * 60)
    print("WaterMamba 统一协议重训")
    print("=" * 60)

    # Clone repo if needed
    wm_dir = ROOT / "baselines/watermamba"
    if not (wm_dir / "README.md").exists() and not (wm_dir / "train.py").exists():
        print("克隆 WaterMamba 代码...")
        subprocess.run(
            ["git", "clone", "https://github.com/Guan-MS/WaterMamba.git",
             str(wm_dir)], check=False)

    cmd = [
        "python", str(ROOT / "baselines/server_train_watermamba.py"),
        "--degraded-dir", str(ROOT / "data/UIEB/split_v2_s42/train/degraded"),
        "--clean-dir", str(ROOT / "data/UIEB/split_v2_s42/train/clean"),
        "--checkpoint-dir", str(ROOT / "checkpoints/baselines/watermamba"),
        "--epochs", str(epochs),
        "--batch-size", "8",
        "--lr", "2e-4",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return subprocess.Popen(cmd, env=env)


def main():
    ap = argparse.ArgumentParser(description="服务器基线重训")
    ap.add_argument("--method", default="all", choices=["ucolor", "watermamba", "all"])
    ap.add_argument("--gpu", type=str, default="0", help="GPU ID, 如 '0' 或 '0,1'")
    ap.add_argument("--epochs", type=int, default=300)
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpu.split(",")]

    processes = []
    if args.method in ("ucolor", "all"):
        gpu = gpus[0] if gpus else "0"
        processes.append(("Ucolor", run_ucolor(gpu, args.epochs)))

    if args.method in ("watermamba", "all"):
        gpu = gpus[1] if len(gpus) > 1 else gpus[0]
        processes.append(("WaterMamba", run_watermamba(gpu, args.epochs)))

    print(f"\n启动 {len(processes)} 个训练进程:")
    for name, p in processes:
        print(f"  {name}: PID={p.pid}")

    # 等待完成
    for name, p in processes:
        print(f"\n等待 {name} 完成...")
        rc = p.wait()
        status = "OK" if rc == 0 else f"FAIL({rc})"
        print(f"  {name}: {status}")


if __name__ == "__main__":
    main()
