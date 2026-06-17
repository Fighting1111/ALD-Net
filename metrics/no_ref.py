"""无参考评价指标。

不需要 ground truth:
    - UIQM: Underwater Image Quality Measure (色彩+清晰度+对比度)
    - UCIQE: Underwater Color Image Quality Evaluation
    - CIEDE2000: 色差 (需要参考图, 放在这里因需额外依赖)

引用:
    - Panetta et al., "UIQM", OE 2016
    - Yang & Sowmya, "UCIQE", OE 2015
    - Sharma et al., "CIEDE2000", CIE 2001
"""

import numpy as np
import cv2


def uiqm(image: np.ndarray) -> float:
    """UIQM = 0.0282*UICM + 0.2953*UISM + 3.5753*UIConM (Panetta 2016)。"""
    c1, c2, c3 = 0.0282, 0.2953, 3.5753
    if image.dtype in (np.float32, np.float64):
        img = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    else:
        img = image
    return c1 * _uicm(img) + c2 * _uism(img) + c3 * _uiconm(img)


def _uicm(img: np.ndarray) -> float:
    rg = img[..., 0].astype(np.float32) - img[..., 1].astype(np.float32)
    yb = 0.5 * (img[..., 0].astype(np.float32) + img[..., 1].astype(np.float32)) - img[..., 2].astype(np.float32)
    mu_rg, mu_yb = rg.mean(), yb.mean()
    sigma_rg, sigma_yb = rg.std(), yb.std()
    return -0.0268 * np.sqrt(mu_rg**2 + mu_yb**2) + 0.1586 * np.sqrt(sigma_rg**2 + sigma_yb**2 + 1e-6)


def _uism(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    r = (sobel_x**2 + sobel_y**2).sum()
    return r / (img.shape[0] * img.shape[1]) / max(img.shape)


def _uiconm(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mu, sigma = gray.mean(), gray.std()
    return sigma / (mu + 1e-6)


def uciqe(image: np.ndarray) -> float:
    """UCIQE = 0.4680*sigma_c + 0.2745*contrast_l + 0.2576*mu_s (Yang 2015)。"""
    if image.dtype in (np.float32, np.float64):
        img = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    else:
        img = image
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    l = lab[..., 0]
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    chroma = np.sqrt(a**2 + b**2)
    sigma_c = chroma.std()
    contrast_l = (l.max() - l.min()) / (l.max() + l.min() + 1e-6)
    s = chroma / (l + 1e-6)
    mu_s = s.mean()
    return 0.4680 * sigma_c + 0.2745 * contrast_l + 0.2576 * mu_s


def ciede2000(enhanced: np.ndarray, reference: np.ndarray) -> float:
    """CIEDE2000 色差: 需要 enhanced 和 reference 都是 [0,1] float RGB。"""
    try:
        from skimage.color import deltaE_ciede2000, rgb2lab
    except ImportError:
        return float("nan")
    if enhanced.dtype == np.uint8:
        enhanced = enhanced.astype(np.float32) / 255.0
    if reference.dtype == np.uint8:
        reference = reference.astype(np.float32) / 255.0
    lab1 = rgb2lab(np.clip(enhanced, 0, 1))
    lab2 = rgb2lab(np.clip(reference, 0, 1))
    return float(deltaE_ciede2000(lab1, lab2).mean())


def compute_all_no_ref(image: np.ndarray) -> dict:
    return {
        "UIQM": uiqm(image),
        "UCIQE": uciqe(image),
    }
