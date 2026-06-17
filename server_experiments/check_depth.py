"""检查深度头是否塌缩 — 从checkpoint加载模型, 测试深度输出."""
import sys, os, torch, numpy as np, cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints/experiments/ablation/00_full_11loss/best.pt"))
    ap.add_argument("--gpu", type=str, default="0")
    args = ap.parse_args()

    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from models.nafnet import NAFNetEnhance
    model = NAFNetEnhance(in_ch=3, out_ch=3, width=32, middle_blk=4,
                          enc_blk=(1, 1, 1, 4), dec_blk=(1, 1, 1, 1)).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Epoch: {ckpt.get('epoch', '?')}")

    # 测试几张图
    test_dir = ROOT / "data/UIEB/split/test/degraded"
    images = sorted(p for p in test_dir.iterdir() if p.suffix in (".png", ".jpg"))[:5]

    print(f"\n{'='*55}")
    print(f"{'Image':<30} {'depth_mean':>10} {'depth_std':>10} {'collapsed?':>12}")
    print("-" * 55)

    all_stds = []
    for p in images:
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            _, depth, _ = model(inp)
        d = depth.cpu().numpy()
        m, s = float(d.mean()), float(d.std())
        all_stds.append(s)
        collapsed = "YES ⚠" if s < 0.02 else "OK ✓"
        print(f"{p.name:<30} {m:>10.4f} {s:>10.4f} {collapsed:>12}")

    avg_std = np.mean(all_stds)
    print("-" * 55)
    print(f"{'AVERAGE':<30} {'':>10} {avg_std:>10.4f} {'':>12}")

    if avg_std < 0.02:
        print(f"\n❌ 深度头仍在塌缩! (σ={avg_std:.4f} < 0.02)")
        print("   可能原因: --depth-dir 未传入训练, 或防塌缩正则化权重不够")
    else:
        print(f"\n✓ 深度头有空间变化 (σ={avg_std:.4f} > 0.02)")

    # 对比旧模型 (如果有)
    old_pt = ROOT / "checkpoints/naf_v7/best.pt"
    if old_pt.exists():
        print(f"\n--- 对比旧模型 (naf_v7, 无UDCP) ---")
        old_ckpt = torch.load(str(old_pt), map_location=device, weights_only=False)
        model.load_state_dict(old_ckpt["model_state"])
        model.eval()
        old_stds = []
        for p in images[:2]:
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                _, depth, _ = model(inp)
            d = depth.cpu().numpy()
            old_stds.append(float(d.std()))
            print(f"  {p.name}: σ={float(d.std()):.4f}")
        print(f"  旧模型平均 σ={np.mean(old_stds):.4f}")


if __name__ == "__main__":
    main()
