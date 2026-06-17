"""UIEB 890 对 → train/val/test 划分 + 多随机种子.

审稿意见: "UIEB 800/90 把全部 paired 数据用尽,没有留验证集,存在 test leakage 风险"

本脚本创建:
  - train: 720 (80.9%) — 训练
  - val:   80 (9.0%)  — 验证 (模型选择 + loss 权重搜索)
  - test:  90 (10.1%) — 测试 (仅最终评估, 训练期间不可见)

用法:
  python split_dataset.py                        # 默认 train/val/test + seed=42
  python split_dataset.py --seeds 3              # 创建3个独立划分
  python split_dataset.py --mode legacy          # 原 800/90 划分 (向后兼容)
"""
import random, shutil, argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def create_split_v2(degraded_dir, clean_dir, out_dir, seed,
                    train_n=720, val_n=80, test_n=90):
    """创建 train/val/test 划分 (新版, 含验证集)."""
    refs = {p.name: p for p in Path(clean_dir).iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    degs = sorted(p for p in Path(degraded_dir).iterdir()
                  if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.name in refs)

    rng = random.Random(seed)
    indices = list(range(len(degs)))
    rng.shuffle(indices)

    splits = {
        "train": set(indices[:train_n]),
        "val":   set(indices[train_n:train_n + val_n]),
        "test":  set(indices[train_n + val_n:]),
    }

    manifest = {"seed": seed, "splits": {}}
    for split_name, idx_set in splits.items():
        d = out_dir / split_name / "degraded"
        c = out_dir / split_name / "clean"
        d.mkdir(parents=True, exist_ok=True)
        c.mkdir(parents=True, exist_ok=True)
        file_list = []
        for i in sorted(idx_set):
            dp, rp = degs[i], refs[degs[i].name]
            shutil.copy2(str(dp), str(d / dp.name))
            shutil.copy2(str(rp), str(c / rp.name))
            file_list.append(dp.name)
        manifest["splits"][split_name] = file_list
        print(f"  {split_name}: {len(idx_set)} 对 → {d}")

    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def create_split_legacy(degraded_dir, clean_dir, out_dir, seed,
                        train_n=800, test_n=90):
    """原 800/90 划分 (向后兼容)."""
    refs = {p.name: p for p in Path(clean_dir).iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    degs = sorted(p for p in Path(degraded_dir).iterdir()
                  if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.name in refs)

    rng = random.Random(seed)
    pairs = list(degs)
    rng.shuffle(pairs)
    train_files = pairs[:train_n]
    test_files = pairs[train_n:]

    for split_name, files in [("train", train_files), ("test", test_files)]:
        d = out_dir / split_name / "degraded"
        c = out_dir / split_name / "clean"
        d.mkdir(parents=True, exist_ok=True)
        c.mkdir(parents=True, exist_ok=True)
        for dp in files:
            rp = refs[dp.name]
            shutil.copy2(str(dp), str(d / dp.name))
            shutil.copy2(str(rp), str(c / rp.name))
        print(f"  {split_name}: {len(files)} 对 → {d}")


def main():
    ap = argparse.ArgumentParser(description="UIEB train/val/test 划分")
    ap.add_argument("--degraded-dir", default=str(ROOT / "data/UIEB/raw-890"))
    ap.add_argument("--clean-dir", default=str(ROOT / "data/UIEB/reference-890"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--mode", default="v2", choices=["v2", "legacy"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=42)
    args = ap.parse_args()

    deg_dir = Path(args.degraded_dir)
    ref_dir = Path(args.clean_dir)

    for i in range(args.seeds):
        seed = args.seed_start + i
        if args.out_dir:
            out = Path(args.out_dir)
        elif args.mode == "legacy":
            out = ROOT / "data/UIEB/split"
        else:
            out = ROOT / f"data/UIEB/split_v2_s{seed}"

        print(f"\n--- Seed {seed} → {out} ---")
        if args.mode == "legacy":
            create_split_legacy(deg_dir, ref_dir, out, seed)
        else:
            create_split_v2(deg_dir, ref_dir, out, seed)

    print(f"\n完成! 模式={args.mode}, seeds={args.seeds}")
    if args.mode == "v2":
        print("使用方式:")
        for i in range(args.seeds):
            seed = args.seed_start + i
            print(f"  python train_naf.py --degraded-dir data/UIEB/split_v2_s{seed}/train/degraded"
                  f" --clean-dir data/UIEB/split_v2_s{seed}/train/clean")


if __name__ == "__main__":
    main()
