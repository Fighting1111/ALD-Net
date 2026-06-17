"""FFT 频域分解。

将水下图像从空间域转换到频率域:
    F(u, v) = sum_{x,y} I(x, y) * exp(-j2π(ux/M + vy/N))

频域特性:
    - 低频 (中心附近): 全局光照、颜色分布、散射雾化
    - 高频 (远离中心): 边缘、纹理、细节
    - 水下图像: 低频散射过强，高频细节衰减

该模块提供:
    - FFT/IFFT 变换
    - 幅度谱/相位谱提取
    - 频带分解 (低/中/高频分离)
    - 频域可视化
"""

import numpy as np
from typing import Tuple, Optional


def fft2(image: np.ndarray) -> np.ndarray:
    """2D FFT, 返回中心化频谱。"""
    f = np.fft.fft2(image.astype(np.float32), axes=(0, 1))
    return np.fft.fftshift(f, axes=(0, 1))


def ifft2(spectrum: np.ndarray) -> np.ndarray:
    """2D IFFT, 从中心化频谱恢复空间域图像。"""
    f = np.fft.ifftshift(spectrum, axes=(0, 1))
    img = np.fft.ifft2(f, axes=(0, 1))
    return np.real(img)


def magnitude_spectrum(image: np.ndarray) -> np.ndarray:
    """计算幅度谱 (log 域)。"""
    f = fft2(image)
    mag = np.abs(f) + 1e-12
    return np.log(mag)


def phase_spectrum(image: np.ndarray) -> np.ndarray:
    """计算相位谱。"""
    f = fft2(image)
    return np.angle(f)


def decompose_bands(
    image: np.ndarray,
    low_ratio: float = 0.02,
    high_ratio: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    将图像分解为低频、中频、高频三个频带。

    Args:
        image: (H, W) 或 (H, W, C) 图像
        low_ratio: 低频截止半径比例 (相对于图像对角线)
        high_ratio: 高频起始半径比例
    Returns:
        low_freq, mid_freq, high_freq
    """
    f = fft2(image)
    h, w = f.shape[:2]

    # 计算归一化半径
    cy, cx = h // 2, w // 2
    diag = np.sqrt(cy**2 + cx**2)

    ys, xs = np.ogrid[:h, :w]
    ys = ys - cy
    xs = xs - cx

    radius = np.sqrt(ys**2 + xs**2)
    radius_norm = radius / diag

    # 掩膜
    if radius_norm.ndim == 2 and image.ndim == 3:
        radius_norm = radius_norm[..., None]

    low_mask = (radius_norm <= low_ratio).astype(np.float32)
    high_mask = (radius_norm >= high_ratio).astype(np.float32)
    mid_mask = 1.0 - low_mask - high_mask

    low_freq = ifft2(f * low_mask)
    mid_freq = ifft2(f * mid_mask)
    high_freq = ifft2(f * high_mask)

    return low_freq, mid_freq, high_freq


def radial_profile(spectrum: np.ndarray, num_bins: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """计算径向平均功率谱 (1D 表示)。"""
    h, w = spectrum.shape[:2]
    cy, cx = h // 2, w // 2

    ys, xs = np.ogrid[:h, :w]
    radius = np.sqrt((ys - cy)**2 + (xs - cx)**2).astype(np.int32)

    mag = np.abs(spectrum)
    if mag.ndim == 3:
        mag = mag.mean(axis=2)

    r_max = min(cy, cx)
    bins = np.linspace(0, r_max, num_bins)
    profile = np.zeros(num_bins - 1)

    for i in range(num_bins - 1):
        mask = (radius >= bins[i]) & (radius < bins[i + 1])
        if mask.any():
            profile[i] = mag[mask].mean()

    return (bins[:-1] + bins[1:]) / 2, profile


def freq_distance(
    height: int,
    width: int,
) -> np.ndarray:
    """
    生成频率距离图。中心为 (0, 0), 最大值为对角线半长。

    Returns:
        dist: (H, W) float32
    """
    cy, cx = height // 2, width // 2
    ys, xs = np.ogrid[:height, :width]
    dist = np.sqrt((ys - cy).astype(np.float32)**2 + (xs - cx).astype(np.float32)**2)
    return dist
