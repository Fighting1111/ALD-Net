"""低频散射抑制。

水下后向散射表现为低频"雾化"噪声，在频域中心附近聚集。
通过设计频域掩膜衰减低频成分来抑制散射。

方法:
    1. 高斯高通滤波: 平滑衰减低频
    2. Butterworth 高通滤波: 更尖锐的截止特性
    3. 自适应频域掩膜: 根据频谱能量分布自动调整
"""

import numpy as np
from typing import Tuple
from frequency.fft_decompose import fft2, ifft2, freq_distance


def gaussian_highpass_filter(
    shape: Tuple[int, int],
    sigma: float = 15.0,
) -> np.ndarray:
    """
    高斯高通滤波器。

    Args:
        shape: (H, W)
        sigma: 低频抑制范围 (越大抑制更多低频)
    Returns:
        mask: (H, W) float32, [0, 1]
    """
    d = freq_distance(*shape)
    mask = 1.0 - np.exp(-d**2 / (2.0 * sigma**2))
    return mask.astype(np.float32)


def butterworth_highpass_filter(
    shape: Tuple[int, int],
    cutoff: float = 30.0,
    order: int = 2,
) -> np.ndarray:
    """
    Butterworth 高通滤波器。

    Args:
        shape: (H, W)
        cutoff: 截止频率 (像素距离)
        order: 阶数 (越大越陡峭)
    Returns:
        mask: (H, W) float32, [0, 1]
    """
    d = freq_distance(*shape)
    mask = 1.0 / (1.0 + (cutoff / (d + 1e-6)) ** (2 * order))
    return mask.astype(np.float32)


def adaptive_scattering_mask(
    image: np.ndarray,
    smoothness: float = 0.8,
) -> np.ndarray:
    """
    自适应散射抑制掩膜。
    根据频谱能量分布自适应调整抑制强度。

    散射在频域主要表现为中心附近的强能量团。
    检测这个能量团的"半径"，构造对应的衰减掩膜。

    Args:
        image: (H, W) or (H, W, C), float32 [0, 1]
        smoothness: 掩膜平滑度 (0=锐利, 1=平滑)
    Returns:
        mask: 与输入同 shape
    """
    f = fft2(image)
    mag = np.abs(f)

    if mag.ndim == 3:
        mag = mag.mean(axis=2)

    h, w = mag.shape

    # 径向平均功率谱
    cy, cx = h // 2, w // 2
    ys, xs = np.ogrid[:h, :w]
    radius = np.sqrt((ys - cy)**2 + (xs - cx)**2)

    # 自适应截止: 功率谱下降到峰值的 1/e 时作为散射区域半径
    r_max = min(cy, cx)
    bins = np.arange(0, r_max, 1.0)
    profile = np.zeros_like(bins)
    for i, b in enumerate(bins):
        mask = (radius >= b) & (radius < b + 1)
        profile[i] = mag[mask].mean() if mask.any() else 0

    if profile[0] > 0:
        cutoff_idx = np.argmax(profile < profile[0] / np.e)
        cutoff = float(bins[min(cutoff_idx, len(bins) - 1)])
    else:
        cutoff = 15.0

    # 构造掩膜: 低频衰减，高频保留
    sigma = cutoff * (1.0 + smoothness)
    mask = 1.0 - (1.0 - smoothness) * np.exp(-radius**2 / (2.0 * sigma**2))

    if image.ndim == 3:
        mask = mask[..., None]

    return mask.astype(np.float32)


def suppress_scattering(
    image: np.ndarray,
    method: str = "adaptive",
    strength: float = 1.0,
    **kwargs,
) -> np.ndarray:
    """
    抑制频域低频散射。

    Args:
        image: (H, W, 3) float32 [0, 1]
        method: 'gaussian', 'butterworth', 'adaptive'
        strength: 抑制强度 (0=不过滤, 1=标准, >1=更强)
    Returns:
        filtered: 散射抑制后的图像
    """
    f = fft2(image)
    h, w = f.shape[:2]

    if method == "gaussian":
        mask = gaussian_highpass_filter((h, w), sigma=kwargs.get("sigma", 15))
    elif method == "butterworth":
        mask = butterworth_highpass_filter(
            (h, w),
            cutoff=kwargs.get("cutoff", 30),
            order=kwargs.get("order", 2),
        )
    elif method == "adaptive":
        mask = adaptive_scattering_mask(image, smoothness=kwargs.get("smoothness", 0.8))
    else:
        raise ValueError(f"未知方法: {method}")

    # 施加抑制强度: mask^strength
    if strength != 1.0:
        actual_mask = mask ** strength
    else:
        actual_mask = mask

    if actual_mask.ndim == 2 and f.ndim == 3:
        actual_mask = actual_mask[..., None]

    filtered_f = f * actual_mask
    result = ifft2(filtered_f)
    return np.clip(result, 0.0, 1.0).astype(np.float32)
