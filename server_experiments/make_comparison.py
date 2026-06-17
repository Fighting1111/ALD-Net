"""生成对比图 — degraded / ALD-Net / GT 并排."""
import sys, os, torch, numpy as np, cv2, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def read_image(p):
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints/naf_v9_full/best.pt"))
    ap.add_argument("--output", default=str(ROOT / "comparison_figures"))
    ap.add_argument("--n", type=int, default=8, help="生成对比图数量")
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

    test_d = ROOT / "data/UIEB/split/test/degraded"
    test_c = ROOT / "data/UIEB/split/test/clean"
    refs = {p.name: p for p in test_c.iterdir() if p.suffix in (".png", ".jpg")}
    degs = sorted(p for p in test_d.iterdir() if p.suffix in (".png", ".jpg") and p.name in refs)

    # 选 N 张: 最好+最差+随机
    psnr_list = []
    enhanced_list = []
    for dp in degs:
        img = read_image(str(dp)).astype(np.float32) / 255.0
        h, w = img.shape[:2]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        inp = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        inp_t = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            out, depth, _ = model(inp_t)
        enhanced = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:h, :w]
        ref = read_image(str(refs[dp.name])).astype(np.float32) / 255.0
        mse = np.mean((enhanced.astype(np.float64) - ref.astype(np.float64)) ** 2)
        p = float("inf") if mse == 0 else float(20 * np.log10(1.0) - 10 * np.log10(mse))
        psnr_list.append((p, dp, img, enhanced, ref, depth))
        enhanced_list.append(enhanced)

    psnr_list.sort(key=lambda x: x[0])

    # 选图
    selected = []
    selected.append(("best", psnr_list[-1]))
    selected.append(("best2", psnr_list[-2]))
    if len(psnr_list) >= 60:
        selected.append(("median", psnr_list[len(psnr_list)//2]))
        selected.append(("median2", psnr_list[len(psnr_list)//2 + 1]))
    selected.append(("worst", psnr_list[0]))
    selected.append(("worst2", psnr_list[1]))
    selected.append(("worst3", psnr_list[2]))
    # 加两张随机的
    import random
    random.seed(42)
    for i, idx in enumerate(random.sample(range(len(psnr_list)), 2)):
        selected.append((f"random{i+1}", psnr_list[idx]))

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    for tag, (p, dp, degraded, enhanced, ref, depth) in selected:
        # 拼接: [degraded | enhanced | GT] + PSNR标注
        h, w = degraded.shape[:2]
        label_h = 24
        canvas = np.ones((h + label_h, w * 3, 3), dtype=np.float32)

        # 标题行
        def put_label(col, text):
            x = col * w + 5
            cv2.putText(canvas, text, (x, 18), cv2.FONT_HERSHEY_SIMPLEX,
                       0.5, (0, 0, 0), 1, cv2.LINE_AA)

        put_label(0, "Degraded")
        put_label(1, f"ALD-Net (PSNR={p:.1f}dB)")
        put_label(2, "Ground Truth")

        canvas[label_h:, :w] = degraded
        canvas[label_h:, w:2*w] = enhanced
        canvas[label_h:, 2*w:] = ref

        # 深度图 (叠加在增强图上角)
        d_vis = (depth.squeeze().cpu().numpy() * 255).astype(np.uint8)
        d_vis = cv2.applyColorMap(d_vis, cv2.COLORMAP_TURBO)
        d_vis = cv2.resize(d_vis, (w//3, h//3))
        d_rgb = cv2.cvtColor(d_vis, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        canvas[label_h:label_h+h//3, w + w - w//3:w + w] = d_rgb

        save_path = out_dir / f"{tag}_{dp.stem}.png"
        cv2.imwrite(str(save_path),
                   cv2.cvtColor((canvas * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        print(f"  [{tag}] PSNR={p:.1f} -> {save_path}")

    print(f"\n保存到 {out_dir}/")


if __name__ == "__main__":
    main()
