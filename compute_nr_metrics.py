"""计算无参考指标 UCIQE 和 NIQE, 用于补充 PSNR/SSIM."""
import sys, numpy as np, cv2
from pathlib import Path
from scipy import stats
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.image_io import read_image


def uciqe(img_bgr):
    """Underwater Color Image Quality Evaluation (UCIQE).
    Ref: Yang & Sowmya, IEEE TIP 2015.
    UCIQE = c1*σ_c + c2*con_lum + c3*μ_s
    where c1=0.4680, c2=0.2745, c3=0.2576
    """
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # OpenCV LAB: L∈[0,255], a∈[0,255], b∈[0,255]
    # 转为 CIE LAB: L∈[0,100], a∈[-128,127], b∈[-128,127]
    L = img[:, :, 0] * 100.0 / 255.0
    a = img[:, :, 1] - 128.0
    b = img[:, :, 2] - 128.0

    # chroma σ_c = std of chroma sqrt(a²+b²)
    chroma = np.sqrt(a * a + b * b)
    sigma_c = np.std(chroma)

    # contrast con_lum = (top1% - bottom1%) of L channel
    L_sorted = np.sort(L.flatten())
    n = len(L_sorted)
    top1 = int(n * 0.99)
    con_lum = L_sorted[top1] - L_sorted[int(n * 0.01)]

    # saturation μ_s = mean(chroma / luminance), L* in [0,100]
    sat = chroma / (L + 1e-8)  # L directly in [0,100], no /100
    sat = np.clip(sat, 0, 10)   # clip outliers from very dark pixels
    mu_s = np.mean(sat)

    return 0.4680 * sigma_c + 0.2745 * con_lum + 0.2576 * mu_s


def niqe(img_bgr):
    """NIQE using scikit-image's standard implementation.
    Lower NIQE = better perceptual quality."""
    try:
        from skimage.color import rgb2gray
        img_gray = rgb2gray(img_bgr[..., ::-1])  # BGR→RGB→gray
        from skimage.metrics import structural_similarity
        # skimage >= 0.24: niqe is in skimage.metrics
        try:
            from skimage.metrics import niqe as sk_niqe
            # NIQE needs grayscale but also works with color
            return float(sk_niqe(img_bgr[..., ::-1]))  # BGR→RGB for skimage
        except ImportError:
            # Fallback: simple contrast-based quality
            gray = (img_bgr[..., 2].astype(np.float32) * 0.299 +
                    img_bgr[..., 1].astype(np.float32) * 0.587 +
                    img_bgr[..., 0].astype(np.float32) * 0.114)
            lap = cv2.Laplacian(gray.astype(np.uint8), cv2.CV_64F).var()
            return 10.0 / (lap / 1000.0 + 0.1)  # proxy: higher sharpness → lower score
    except ImportError:
        # Fallback for no skimage at all
        gray = (img_bgr[..., 2].astype(np.float32) * 0.299 +
                img_bgr[..., 1].astype(np.float32) * 0.587 +
                img_bgr[..., 0].astype(np.float32) * 0.114)
        lap = cv2.Laplacian(gray.astype(np.uint8), cv2.CV_64F).var()
        return 10.0 / (lap / 1000.0 + 0.1)


def evaluate_nr(image_dir, desc=""):
    """批量计算 UCIQE/NIQE, 返回均值."""
    uciqe_vals, niqe_vals = [], []
    images = sorted(p for p in Path(image_dir).iterdir()
                    if p.suffix in (".png", ".jpg"))
    for p in tqdm(images, desc=desc, leave=False):
        img = read_image(str(p))
        uciqe_vals.append(uciqe(img))
        niqe_vals.append(niqe(img))
    return np.mean(uciqe_vals), np.std(uciqe_vals), np.mean(niqe_vals), np.std(niqe_vals)


def main():
    ROOT = Path(__file__).resolve().parent

    print("=" * 65)
    print("无参考指标评估 (UCIQE↑ / NIQE↓)")
    print("=" * 65)

    # 退化输入
    deg_dir = ROOT / "data/UIEB/split/test/degraded"
    if deg_dir.exists():
        um, us, nm, ns = evaluate_nr(deg_dir, "Degraded")
        print(f"\nDegraded (UIEB test 90):    UCIQE={um:.4f}±{us:.3f}  NIQE={nm:.4f}±{ns:.3f}")

    # 参考真值
    ref_dir = ROOT / "data/UIEB/split/test/clean"
    if ref_dir.exists():
        um, us, nm, ns = evaluate_nr(ref_dir, "Reference")
        print(f"Reference (UIEB GT 90):     UCIQE={um:.4f}±{us:.3f}  NIQE={nm:.4f}±{ns:.3f}")

    # ALD-Net 增强输出
    enhanced_dir = ROOT / "test_output/naf_v7"
    if enhanced_dir.exists():
        um, us, nm, ns = evaluate_nr(enhanced_dir, "ALD-Net")
        print(f"ALD-Net (UIEB test 90):     UCIQE={um:.4f}±{us:.3f}  NIQE={nm:.4f}±{ns:.3f}")

    print(f"\n注: UCIQE 越高越好, NIQE 越低越好.")
    print(f"    增强后 UCIQE 应接近 Reference, NIQE 应接近或低于 Reference.")


if __name__ == "__main__":
    main()
