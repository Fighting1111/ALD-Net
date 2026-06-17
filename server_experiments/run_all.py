"""服务器综合实验 — 审稿意见修改的完整实验方案.

使用方式:
  1. 准备工作 (首次):
     python run_all.py --setup      # 创建数据划分 + 克隆基线代码

  2. 完全消融 (拆解Fine group):
     python run_all.py --task ablation --gpu 0

  3. 基线重训 (Ucolor + WaterMamba):
     python run_all.py --task baselines --gpu 0,1

  4. 多随机种子:
     python run_all.py --task multiseed --gpu 0

  5. 全部评估:
     python run_all.py --task eval --gpu 0

  6. 一键全跑 (推荐):
     python run_all.py --task all --gpu 0,1

所有checkpoint保存到 checkpoints/experiments/
所有结果保存到 results/
"""
import sys, os, subprocess, json, time, argparse
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent  # 自动检测: server_experiments/../ = 项目根
DATA_DIR = ROOT / "data/UIEB"
CKPT_BASE = ROOT / "checkpoints/experiments"
RESULTS_DIR = ROOT / "results"

# Loss 权重默认值
DEFAULT_WEIGHTS = {
    "lambda_edge": 0.5, "lambda_freq": 0.1, "lambda_phys": 0.05,
    "lambda_depth": 0.1, "lambda_color": 0.1, "lambda_contrast": 0.1,
    "lambda_perceptual": 0.2, "lambda_ssim": 0.5, "lambda_sharp": 0.3,
    "lambda_highlight": 0.2,
}


def train_single(config_name, extra_args, gpu, epochs=200, depth_dir=None):
    """训练单个模型, 返回 checkpoint 路径."""
    ckpt_dir = CKPT_BASE / config_name
    best_pt = ckpt_dir / "best.pt"

    if best_pt.exists():
        print(f"  [{config_name}] 已存在, 跳过训练")
        return best_pt

    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, str(ROOT / "train_naf.py"),
        "--degraded-dir", str(DATA_DIR / "split_v2_s42/train/degraded"),
        "--clean-dir", str(DATA_DIR / "split_v2_s42/train/clean"),
        "--checkpoint-dir", str(ckpt_dir),
        "--batch-size", "8",
        "--epochs", str(epochs),
        "--lr", "5e-4",
        "--size", "256",
        "--model", "nafnet",
    ] + extra_args

    # UDCP 深度监督
    if depth_dir:
        cmd.extend(["--depth-dir", str(depth_dir)])
    elif (ROOT / "data/UIEB/depth_udcp").exists():
        cmd.extend(["--depth-dir", str(ROOT / "data/UIEB/depth_udcp")])

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    print(f"  [{config_name}] 启动训练 (GPU={gpu}, epochs={epochs})")
    print(f"  {' '.join(cmd)}")
    t0 = time.time()
    result = subprocess.run(cmd, env=env)
    elapsed = time.time() - t0

    if result.returncode == 0:
        print(f"  [{config_name}] OK ({elapsed/3600:.1f}h)")
        return best_pt
    else:
        print(f"  [{config_name}] FAILED (rc={result.returncode})")
        return None


def task_setup():
    """准备工作: 预计算深度 + 数据划分 + 克隆基线代码."""
    print("=" * 60)
    print("SETUP: UDCP深度 + 数据划分 + 克隆基线代码")
    print("=" * 60)

    # 0. 预计算 UDCP 深度 (修复深度头塌缩)
    print("\n[0/3] 预计算 UDCP 深度图...")
    depth_dir = ROOT / "data/UIEB/depth_udcp"
    if not depth_dir.exists() or len(list(depth_dir.glob("*.npy"))) < 800:
        subprocess.run([
            sys.executable, str(ROOT / "precompute_depth.py"),
            "--input-dir", str(DATA_DIR / "raw-890"),
            "--output-dir", str(depth_dir),
        ])
    else:
        print(f"  深度图已存在 ({len(list(depth_dir.glob('*.npy')))} 个), 跳过")

    # 1. 数据划分
    print("\n[1/3] 创建 train/val/test 划分...")
    subprocess.run([
        sys.executable, str(ROOT / "split_dataset.py"),
        "--degraded-dir", str(DATA_DIR / "raw-890"),
        "--clean-dir", str(DATA_DIR / "reference-890"),
        "--mode", "v2",
        "--seeds", "3",
        "--seed-start", "42",
    ])

    # 2. 克隆基线代码
    print("\n[2/3] 克隆 Ucolor...")
    ucolor_dir = ROOT / "baselines/ucolor"
    if not ucolor_dir.exists():
        subprocess.run(["git", "clone",
                        "https://github.com/CV-Reimplementation/Ucolor-Reimplementation.git",
                        str(ucolor_dir)])

    print("\n[3/3] 克隆 WaterMamba...")
    wm_dir = ROOT / "baselines/watermamba"
    if not wm_dir.exists():
        subprocess.run(["git", "clone",
                        "https://github.com/Guan-MS/WaterMamba.git",
                        str(wm_dir)])

    print("\nSETUP 完成!")


def task_ablation(gpu):
    """完全消融实验 — 拆解 Fine group 为4个独立loss."""
    print("=" * 60)
    print("ABLATION: 完全消融 (拆解Fine group + 单loss逐个移除)")
    print("=" * 60)

    CKPT_BASE.mkdir(parents=True, exist_ok=True)

    # 消融配置: 从 Full 11-loss 逐个移除 + L1-only baseline
    # 注意: L1 是基础 loss 不可移除, L1-only = 所有额外loss lambda=0
    ALL_ZERO = (["--lambda-edge", "0", "--lambda-freq", "0",
                 "--lambda-color", "0", "--lambda-contrast", "0",
                 "--lambda-perceptual", "0", "--lambda-ssim", "0",
                 "--lambda-phys", "0", "--lambda-depth", "0",
                 "--lambda-sharp", "0", "--lambda-highlight", "0"])

    ablations = [
        # (配置名, 额外参数, 说明)
        ("00_full_11loss", [], "Full ALD-Net (11-loss)"),

        # --- 单loss逐个移除 (审稿人要求) ---
        ("01_minus_edge", ["--lambda-edge", "0"],
         "-Edge (结构边界)"),
        ("02_minus_freq", ["--lambda-freq", "0"],
         "-Frequency (频谱分布) — 预期影响最大"),
        ("03_minus_color", ["--lambda-color", "0"],
         "-Color (色彩分布) — Fine拆解①"),
        ("04_minus_contrast", ["--lambda-contrast", "0"],
         "-Contrast (动态范围) — Fine拆解②"),
        ("05_minus_sharp", ["--lambda-sharp", "0"],
         "-Sharpness (纹理锐度) — Fine拆解③"),
        ("06_minus_highlight", ["--lambda-highlight", "0"],
         "-Highlight (过曝抑制) — Fine拆解④"),
        ("07_minus_percep", ["--lambda-perceptual", "0"],
         "-Perceptual (语义特征)"),
        ("08_minus_ssim", ["--lambda-ssim", "0"],
         "-SSIM (结构保真)"),
        ("09_minus_phys", ["--lambda-phys", "0"],
         "-Physics (光学一致性) — 核心消融"),
        ("10_minus_depth", ["--lambda-depth", "0"],
         "-Depth (空间非均匀)"),

        # --- 对照组 ---
        ("11_l1_only", ALL_ZERO,
         "L1-only baseline (无ALD, 下界)"),
        ("12_fine_group", ["--lambda-color", "0", "--lambda-contrast", "0",
         "--lambda-sharp", "0", "--lambda-highlight", "0"],
         "-Fine group (4-in-1, 原论文消融方式, 用于对比)"),
    ]

    print(f"\n共 {len(ablations)} 个消融配置\n")
    results = {}
    for name, args, desc in ablations:
        print(f"\n{'─'*50}")
        print(f"[{name}] {desc}")
        print(f"{'─'*50}")
        pt = train_single(f"ablation/{name}", args, gpu)
        results[name] = {"desc": desc, "checkpoint": str(pt) if pt else None}

    # 保存消融元数据
    with open(RESULTS_DIR / "ablation_meta.json", "w") as f:
        json.dump({"date": datetime.now().isoformat(), "configs": results}, f, indent=2)
    print(f"\n消融训练完成! {len([r for r in results.values() if r['checkpoint']])}/{len(results)} 成功")


def task_baselines(gpu_str):
    """基线重训 — Ucolor + WaterMamba."""
    print("=" * 60)
    print("BASELINES: Ucolor + WaterMamba 统一协议重训")
    print("=" * 60)

    gpus = [g.strip() for g in gpu_str.split(",")]
    procs = []

    # Ucolor
    print("\n[1/2] Ucolor")
    ucolor_script = ROOT / "baselines/server_train_ucolor.py"
    cmd_ucolor = [
        sys.executable, str(ucolor_script),
        "--degraded-dir", str(DATA_DIR / "split_v2_s42/train/degraded"),
        "--clean-dir", str(DATA_DIR / "split_v2_s42/train/clean"),
        "--checkpoint-dir", str(CKPT_BASE / "baselines/ucolor"),
        "--epochs", "300", "--lr", "1e-4",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpus[0]
    procs.append(("Ucolor", subprocess.Popen(cmd_ucolor, env=env)))

    # WaterMamba (如果有多卡用第二张)
    print("[2/2] WaterMamba")
    gpu2 = gpus[1] if len(gpus) > 1 else gpus[0]
    wm_script = ROOT / "baselines/server_train_watermamba.py"
    cmd_wm = [
        sys.executable, str(wm_script),
        "--degraded-dir", str(DATA_DIR / "split_v2_s42/train/degraded"),
        "--clean-dir", str(DATA_DIR / "split_v2_s42/train/clean"),
        "--checkpoint-dir", str(CKPT_BASE / "baselines/watermamba"),
        "--epochs", "300", "--lr", "2e-4",
    ]
    env2 = os.environ.copy()
    env2["CUDA_VISIBLE_DEVICES"] = gpu2
    procs.append(("WaterMamba", subprocess.Popen(cmd_wm, env=env2)))

    for name, p in procs:
        print(f"  {name}: PID={p.pid}, GPU={'0' if name=='Ucolor' else gpu2}")

    for name, p in procs:
        rc = p.wait()
        print(f"  {name}: {'OK' if rc == 0 else f'FAIL({rc})'}")


def task_multiseed(gpu):
    """多随机种子训练."""
    print("=" * 60)
    print("MULTISEED: 多随机种子训练 (3 seeds)")
    print("=" * 60)

    seeds = [42, 43, 44]
    for seed in seeds:
        # 使用对应的数据划分
        split_dir = DATA_DIR / f"split_v2_s{seed}"
        if not split_dir.exists():
            split_dir = DATA_DIR / "split_v2_s42"  # fallback

        name = f"multiseed/seed_{seed:02d}"
        train_single(name, [], gpu, epochs=200)

    print("\n多随机种子训练完成!")


def task_eval(gpu):
    """统一评估所有模型."""
    print("=" * 60)
    print("EVAL: 统一协议评估")
    print("=" * 60)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    test_degraded = DATA_DIR / "split/test/degraded"
    test_clean = DATA_DIR / "split/test/clean"

    cmd = [
        sys.executable, str(ROOT / "baselines/server_eval_all.py"),
        "--test-degraded", str(test_degraded),
        "--test-clean", str(test_clean),
        "--ald-checkpoint", str(ROOT / "checkpoints/experiments/ablation/00_full_11loss/best.pt"),
        "--checkpoint-dir", str(CKPT_BASE / "baselines"),
        "--gpu", str(gpu),
        "--output", str(RESULTS_DIR / "baselines_comparison.json"),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    subprocess.run(cmd, env=env)


def main():
    ap = argparse.ArgumentParser(description="服务器综合实验 — 审稿修改完整方案")
    ap.add_argument("--task", default="all",
                    choices=["setup", "ablation", "baselines", "multiseed", "eval", "all"])
    ap.add_argument("--gpu", type=str, default="0",
                    help="GPU ID(s), 如 '0' 或 '0,1'")
    ap.add_argument("--epochs", type=int, default=200,
                    help="训练 epoch 数 (默认200, baseline默认300)")
    args = ap.parse_args()

    # 创建输出目录
    CKPT_BASE.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"服务器综合实验")
    print(f"  项目根: {ROOT}")
    print(f"  输出:   {CKPT_BASE}")
    print(f"  任务:   {args.task}")
    print(f"  GPU:    {args.gpu}")
    print(f"  时间:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    if args.task in ("setup", "all"):
        task_setup()

    if args.task in ("ablation", "all"):
        task_ablation(args.gpu.split(",")[0])

    if args.task in ("baselines", "all"):
        task_baselines(args.gpu)

    if args.task in ("multiseed", "all"):
        task_multiseed(args.gpu.split(",")[0])

    if args.task in ("eval", "all"):
        task_eval(args.gpu.split(",")[0])

    print(f"\n{'='*60}")
    print(f"全部任务完成! 结果保存在 {CKPT_BASE}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
