"""波长相关衰减系数估计。

水下光衰减:
    c(λ) = a(λ) + b(λ)

其中:
    a(λ): 吸收系数 (纯水 + 溶解有机物 + 叶绿素)
    b(λ): 散射系数 (纯水 + 悬浮颗粒)

参考:
    - Jerlov 水体分类 (I, IA, IB, II, III)
    - Smith-Baker 纯水吸收光谱
    - Pope-Fry 纯水散射光谱
"""

import numpy as np
from typing import Tuple, Dict

# Jerlov 水体类型的典型衰减系数 (450nm, 520nm, 630nm) ~ (B, G, R)
# 单位为 m^{-1}
JERLOV_COEFFS: Dict[str, Tuple[float, float, float]] = {
    "I":    (0.03, 0.05, 0.30),       # 极清澈大洋
    "IA":   (0.04, 0.06, 0.35),
    "IB":   (0.05, 0.08, 0.40),
    "II":   (0.08, 0.12, 0.50),       # 一般沿海
    "III":  (0.12, 0.18, 0.60),       # 沿岸/浑浊
    "1C":   (0.20, 0.25, 0.70),       # 极浑浊河口
    "3C":   (0.40, 0.45, 1.00),
    "5C":   (0.60, 0.65, 1.30),
    "7C":   (0.80, 0.85, 1.60),
    "9C":   (1.00, 1.05, 1.90),
}

# 纯水吸收系数 (波长 nm → 吸收 m^{-1})
PURE_WATER_ABSORPTION = {
    400: 0.017, 420: 0.016, 440: 0.015, 460: 0.015,
    480: 0.017, 500: 0.026, 520: 0.048, 540: 0.055,
    560: 0.064, 580: 0.106, 600: 0.244, 620: 0.310,
    640: 0.340, 660: 0.410, 680: 0.460, 700: 0.650,
}


def get_jerlov_coeffs(water_type: str) -> np.ndarray:
    """获取 Jerlov 水体类型的 RGB 衰减系数。"""
    if water_type not in JERLOV_COEFFS:
        raise ValueError(f"未知水体类型: {water_type}. 可选: {list(JERLOV_COEFFS.keys())}")
    return np.array(JERLOV_COEFFS[water_type], dtype=np.float32)


def estimate_attenuation_from_image(
    image: np.ndarray,
    depth: np.ndarray,
    veiling_light: np.ndarray,
    min_ratio: float = 0.1,
) -> np.ndarray:
    """
    从水下图像和深度图联合估计衰减系数。

    利用: I(x) ≈ A - (A - J0) * exp(-c * d(x))
    当 J0 ≈ 0 (在暗物体上): c ≈ -ln(1 - I/A) / d

    Args:
        image: 水下图像 (H, W, 3), float32 [0, 1]
        depth: 深度图 (H, W), 米
        veiling_light: veiling light (3,)
        min_ratio: 像素选取阈值 (depth > min_ratio * max_depth)
    Returns:
        attenuation: (3,) RGB 衰减系数
    """
    h, w = image.shape[:2]
    depth_flat = depth.ravel()
    d_max = depth.max()

    # 选取深度足够大且非饱和的像素
    valid = (depth_flat > min_ratio * d_max) & (image.reshape(-1, 3).max(axis=1) < 0.95)

    if valid.sum() < 100:
        return get_jerlov_coeffs("II")

    d = depth_flat[valid]
    I = image.reshape(-1, 3)[valid]
    A = veiling_light.reshape(1, 3)

    # c = -ln(1 - I/A) / d
    ratio = np.clip(I / (A + 1e-8), 0.01, 0.99)
    c_pixels = -np.log(1.0 - ratio) / (d[:, None] + 1e-6)
    # 取中位数（抗噪）
    c = np.median(c_pixels, axis=0)
    c = np.clip(c, 0.01, 2.0)
    return c.astype(np.float32)


def estimate_attenuation_bayesian(
    image: np.ndarray,
    depth: np.ndarray,
    veiling_light: np.ndarray,
    jerlov_prior: str = "II",
) -> np.ndarray:
    """
    Bayesian 估计衰减系数。
    用 Jerlov 先验 + 图像观测结合。

    Returns:
        attenuation: (3,) RGB 衰减系数
    """
    prior = get_jerlov_coeffs(jerlov_prior)
    observed = estimate_attenuation_from_image(image, depth, veiling_light)

    # 简单加权：先验方差大时倾向观测，否则倾向先验
    prior_weight = 0.3
    c = prior_weight * prior + (1 - prior_weight) * observed
    return c.astype(np.float32)
