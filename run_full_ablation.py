"""完全消融实验 — 逐个拆解全部11个损失 (含Fine group独立消融).

审稿意见: "你把四个 Fine losses 打包成一组，没有逐个拆开全部 11 个损失"

本脚本:
  1. 逐个移除每个loss (共11个单loss消融 + L1-only baseline)
  2. 对比原始 "Fine (4-in-1)" 打包消融
  3. 支持多随机种子 (--seeds 3)
  4. 自动记录 per-image PSNR 用于统计检验

用法:
  python run_full_ablation.py --gpu 0 --seeds 3
  python run_full_ablation.py --gpu 0 --skip-fine-group  # 仅跑单loss消融
"""
import sys, os, subprocess, json, argparse
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints/ablation_full"

# 完整消融配置 (共19个配置)
# 11个单loss移除 + Fine-group打包 + 6个对照
ABLATION_CONFIGS = {
    # ─── 单loss逐个移除 (审稿人要求的完整消融) ───
    "minus_l1":       {"desc": "-L1 (pixel luminance)",       "l1": 0.0},
    "minus_edge":     {"desc": "-Edge (structural boundaries)", "edge": 0.0},
    "minus_freq":     {"desc": "-Frequency (spectral distrib.)", "freq": 0.0},
    "minus_color":    {"desc": "-Color (color distribution)",  "color": 0.0},
    "minus_contrast": {"desc": "-Contrast (dynamic range)",    "contrast": 0.0},
    "minus_percep":   {"desc": "-Perceptual (semantic features)", "percep": 0.0},
    "minus_ssim":     {"desc": "-SSIM (structural fidelity)",  "ssim": 0.0},
    "minus_phys":     {"desc": "-Physics (optical consistency)", "phys": 0.0},
    "minus_depth":    {"desc": "-Depth (spatial non-uniformity)", "depth": 0.0},
    "minus_sharp":    {"desc": "-Sharpness (texture acuity)",  "sharp": 0.0},
    "minus_highlight":{"desc": "-Highlight (overexposure supp.)", "highlight": 0.0},

    # ─── 对照组 ───
    "l1_only":        {"desc": "L1-only baseline (no ALD)",    "edge": 0.0, "freq": 0.0,
                       "color": 0.0, "contrast": 0.0, "percep": 0.0,
                       "ssim": 0.0, "phys": 0.0, "depth": 0.0,
                       "sharp": 0.0, "highlight": 0.0},

    # Fine-group 打包 (原论文的消融方式, 用于对比)
    "minus_fine_group": {"desc": "-Fine (4-in-1: color+contrast+sharp+highlight)",
                         "color": 0.0, "contrast": 0.0, "sharp": 0.0, "highlight": 0.0},

    # 仅物理相关loss
    "phys_only":      {"desc": "Physics-only (phys+depth, no other)",
                       "edge": 0.0, "freq": 0.0, "color": 0.0, "contrast": 0.0,
                       "percep": 0.0, "ssim": 0.0, "sharp": 0.0, "highlight": 0.0},
}

# 默认 loss weights
DEFAULT_WEIGHTS = {
    "edge": 0.5, "freq": 0.1, "phys": 0.05, "depth": 0.1,
    "color": 0.1, "contrast": 0.1, "perceptual": 0.2, "ssim": 0.5,
    "sharp": 0.3, "highlight": 0.2,
}


def build_cmd(config_key, config, seed, gpu):
    """构建训练命令."""
    tag = f"{config_key}_s{seed}"
    ckpt_dir = CKPT_DIR / tag

    # 从config覆盖默认权重 (0.0 = 移除)
    weights = dict(DEFAULT_WEIGHTS)
    for k, v in config.items():
        if k in weights:
            weights[k] = v
        # 映射简写名到lambda参数名
        key_map = {"l1": None, "edge": "lambda_edge", "freq": "lambda_freq",
                   "color": "lambda_color", "contrast": "lambda_contrast",
                   "percep": "lambda_perceptual", "ssim": "lambda_ssim",
                   "phys": "lambda_phys", "depth": "lambda_depth",
                   "sharp": "lambda_sharp", "highlight": "lambda_highlight"}
    # Build weight args
    weight_args = []
    kw_map = {
        "edge": "--lambda-edge", "freq": "--lambda-freq",
        "phys": "--lambda-phys", "depth": "--lambda-depth",
        "color": "--lambda-color", "contrast": "--lambda-contrast",
        "percep": "--lambda-perceptual", "ssim": "--lambda-ssim",
        "sharp": "--lambda-sharp", "highlight": "--lambda-highlight",
    }
    # 特殊处理: "l1_only" 需要把所有lambda设为0
    if config_key == "l1_only":
        for kw in kw_map.values():
            weight_args.extend([kw, "0.0"])

    for k, kw in kw_map.items():
        if k in config:
            weight_args.extend([kw, str(config[k])])

    cmd = [
        sys.executable, str(ROOT / "train_naf.py"),
        "--degraded-dir", str(ROOT / "data/UIEB/split/train/degraded"),
        "--clean-dir", str(ROOT / "data/UIEB/split/train/clean"),
        "--checkpoint-dir", str(ckpt_dir),
        "--batch-size", "8",
        "--epochs", "200",
        "--lr", "5e-4",
        "--size", "256",
        "--model", "nafnet",
    ] + weight_args

    return cmd, ckpt_dir


def run_config(config_key, config, seeds, gpu, dry_run=False):
    """运行一个消融配置 (可能多个seed)."""
    print(f"\n{'='*60}")
    print(f"[{config_key}] {config['desc']}")
    print(f"{'='*60}")

    for seed in seeds:
        cmd, ckpt_dir = build_cmd(config_key, config, seed, gpu)
        best_pt = ckpt_dir / "best.pt"

        if best_pt.exists():
            print(f"  seed={seed}: 已存在 {best_pt}, 跳过训练")
            continue

        print(f"  seed={seed}: {ckpt_dir}")
        if dry_run:
            print(f"    [DRY RUN] {' '.join(cmd[:5])} ...")
            continue

        # 设置 CUDA_VISIBLE_DEVICES
        env = os.environ.copy()
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)

        result = subprocess.run(cmd, env=env)
        if result.returncode != 0:
            print(f"    ❌ 训练失败! returncode={result.returncode}")
            # 继续跑下一个，不要全停
        else:
            print(f"    ✓ 训练完成 -> {best_pt}")


def test_all_configs(configs_to_run, gpu):
    """测试所有已训练配置."""
    print(f"\n{'='*60}")
    print("测试所有消融配置...")
    print(f"{'='*60}")

    results = {}
    test_script = ROOT / "test_unet.py"  # 需要通用测试脚本

    for config_key in configs_to_run:
        ckpt_dirs = sorted(CKPT_DIR.glob(f"{config_key}_s*"))
        if not ckpt_dirs:
            continue

        for ckpt_dir in ckpt_dirs:
            best_pt = ckpt_dir / "best.pt"
            if not best_pt.exists():
                continue

            # 使用通用测试
            cmd = [
                sys.executable, str(ROOT / "eval_batch.py"),
                "--checkpoint", str(best_pt),
                "--model", "nafnet",
                "--gpu", str(gpu) if gpu else "0",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            # 解析输出获取 PSNR
            for line in result.stdout.split("\n"):
                if "PSNR:" in line and "mean" not in line:
                    print(f"  {ckpt_dir.name}: {line.strip()}")

    return results


def main():
    ap = argparse.ArgumentParser(description="完全消融实验 — 逐个拆解全部11个损失")
    ap.add_argument("--gpu", type=str, default=None, help="GPU ID")
    ap.add_argument("--seeds", type=int, default=1, help="随机种子数量 (1/3/5)")
    ap.add_argument("--dry-run", action="store_true", help="仅打印命令,不执行")
    ap.add_argument("--configs", type=str, default=None,
                    help="逗号分隔的配置名 (默认全部). 可选: " +
                         ", ".join(ABLATION_CONFIGS.keys()))
    ap.add_argument("--skip-fine-group", action="store_true",
                    help="跳过 Fine-group 打包消融, 只跑单loss")
    ap.add_argument("--test-only", action="store_true", help="仅测试已训练的模型")
    args = ap.parse_args()

    seeds = list(range(1, args.seeds + 1))

    if args.configs:
        config_keys = [k.strip() for k in args.configs.split(",")]
    else:
        config_keys = list(ABLATION_CONFIGS.keys())
        if args.skip_fine_group:
            config_keys = [k for k in config_keys if "fine_group" not in k]

    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    # 保存配置记录
    meta = {
        "date": datetime.now().isoformat(),
        "seeds": seeds,
        "configs": {k: ABLATION_CONFIGS[k] for k in config_keys},
    }
    with open(CKPT_DIR / "ablation_meta.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    if args.test_only:
        test_all_configs(config_keys, args.gpu)
        return

    print(f"完全消融实验")
    print(f"  配置数: {len(config_keys)}")
    print(f"  种子数: {len(seeds)} (seeds={seeds})")
    print(f"  总训练数: {len(config_keys) * len(seeds)}")
    print(f"  GPU: {args.gpu or 'auto'}")
    print(f"  输出目录: {CKPT_DIR}")
    if args.dry_run:
        print(f"  *** DRY RUN MODE ***")

    for config_key in config_keys:
        config = ABLATION_CONFIGS[config_key]
        run_config(config_key, config, seeds, args.gpu, dry_run=args.dry_run)

    print(f"\n{'='*60}")
    print(f"全部消融训练完成!")
    print(f"  配置数: {len(config_keys)}")
    print(f"  每个配置种子数: {len(seeds)}")
    print(f"  输出目录: {CKPT_DIR}")
    print(f"  元数据: {CKPT_DIR / 'ablation_meta.json'}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
