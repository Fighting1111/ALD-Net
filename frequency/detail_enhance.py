"""高频细节增强。

水下光衰减主要影响高频细节 (纹理、边缘)。
在频域通过带通/高通滤波增强高频成分。

方法:
    1. 拉普拉斯频域增强: 频域拉普拉斯算子 = ω^2
    2. Unsharp masking (频域版)
    3. 自适应高频增强
"""

import numpy as np
from typing import Tuple
from frequency.fft_decompose import fft2, ifft2, freq_distance


def laplacian_frequency_boost(
    shape: Tuple[int, int],
    boost: float = 1.5,
    sigma: float = 30.0,
) -> np.ndarray:
    """
    频域拉普拉斯增强核。
    H(u, v) = 1 + boost * (1 - exp(-r^2 / 2σ^2))
    低频不变，高频放大。

    Args:
        shape: (H, W)
        boost: 增强强度
        sigma: 高频起始距离
    Returns:
        kernel: (H, W) float32
    """
    d = freq_distance(*shape)
    kernel = 1.0 + boost * (1.0 - np.exp(-d**2 / (2.0 * sigma**2)))
    return kernel.astype(np.float32)


def unsharp_mask_frequency(
    shape: Tuple[int, int],
    amount: float = 1.5,
    radius: float = 10.0,
) -> np.ndarray:
    """
    频域 Unsharp Masking。
    H(u, v) = 1 + amount * (1 - G_σ(u, v))
    其中 G_σ 是高斯低通。

    Args:
        shape: (H, W)
        amount: 增强量
        radius: 模糊半径 (像素)
    Returns:
        kernel: (H, W) float32
    """
    d = freq_distance(*shape)
    gaussian = np.exp(-d**2 / (2.0 * radius**2))
    kernel = 1.0 + amount * (1.0 - gaussian)
    return kernel.astype(np.float32)


def adaptive_detail_boost(
    image: np.ndarray,
    boost: float = 1.5,
    noise_suppress: bool = True,
) -> np.ndarray:
    """
    自适应高频增强。
    根据局部频谱能量自适应调节增强强度。
    低能量区域 (平坦区) 少增强以抑制噪声。

    Args:
        image: (H, W) 或 (H, W, 3), float32 [0, 1]
        boost: 基础增强强度
        noise_suppress: 是否抑制平坦区噪声
    Returns:
        kernel: 与输入同 shape
    """
    f = fft2(image)
    mag = np.abs(f)

    if mag.ndim == 3:
        mag = mag.mean(axis=2)

    h, w = mag.shape

    # 将 mag 归一化到 [0, 1]
    mag_norm = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)

    # 频率距离
    d = freq_distance(h, w)

    # 自适应增强: 高频区域增强更多，但低能量位置少增强
    sigma = min(h, w) * 0.03
    highpass = 1.0 - np.exp(-d**2 / (2 * sigma**2))

    if noise_suppress:
        # 低能量的高频可能只是噪声，减少增强
        energy_factor = mag_norm ** 0.5
        adaptive_boost = boost * highpass * energy_factor
    else:
        adaptive_boost = boost * highpass

    kernel = 1.0 + adaptive_boost

    if image.ndim == 3:
        kernel = kernel[..., None]

    return kernel.astype(np.float32)


def enhance_details(
    image: np.ndarray,
    method: str = "adaptive",
    boost: float = 1.5,
    **kwargs,
) -> np.ndarray:
    """
    频域高频细节增强。

    Args:
        image: (H, W, 3) float32 [0, 1]
        method: 'laplacian', 'unsharp', 'adaptive'
        boost: 增强强度
    Returns:
        enhanced: 细节增强后的图像
    """
    f = fft2(image)
    h, w = f.shape[:2]

    if method == "laplacian":
        kernel = laplacian_frequency_boost(
            (h, w), boost=boost, sigma=kwargs.get("sigma", 30)
        )
    elif method == "unsharp":
        kernel = unsharp_mask_frequency(
            (h, w), amount=boost, radius=kwargs.get("radius", 10)
        )
    elif method == "adaptive":
        kernel = adaptive_detail_boost(image, boost=boost)
    else:
        raise ValueError(f"未知方法: {method}")

    if kernel.ndim == 2 and f.ndim == 3:
        kernel = kernel[..., None]

    enhanced_f = f * kernel
    result = ifft2(enhanced_f)
    return np.clip(result, 0.0, 1.0).astype(np.float32)
