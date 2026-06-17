"""深度图估计。

利用水下散射先验估计场景深度:
    - 暗通道先验 (Dark Channel Prior) 用于初始深度
    - 红通道衰减最快，可用于深度线索
    - 散射/雾的先验知识

    方法:
    1. RDE (Red channel Dark channel Estimation)
    2. BL-TM (Blurriness-based depth from Underwater Dark Channel Prior)
"""

import numpy as np
import cv2
from typing import Tuple, Optional


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """纯 NumPy 引导滤波 (避免依赖 opencv-contrib)。

    参考: He et al., "Guided Image Filtering", IEEE TPAMI 2013
    """
    # 若 guide 是多通道, 转灰度 (取均值)
    if guide.ndim == 3 and guide.shape[2] > 1:
        guide_gray = guide.mean(axis=2)
    else:
        guide_gray = guide.squeeze()

    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.blur(guide_gray, ksize)
    mean_p = cv2.blur(src, ksize)
    corr_I = cv2.blur(guide_gray * guide_gray, ksize)
    corr_Ip = cv2.blur(guide_gray * src, ksize)
    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.blur(a, ksize)
    mean_b = cv2.blur(b, ksize)
    return mean_a * guide_gray + mean_b


def estimate_depth_dark_channel(
    image: np.ndarray,
    patch_size: int = 15,
    max_depth: float = 30.0,
) -> np.ndarray:
    """
    基于暗通道先验估计深度图。
    暗通道值越大 → 散射越多 → 距离越远。

    Args:
        image: 水下图像 (H, W, 3), float32 [0, 1] or uint8
        patch_size: 暗通道 patch 大小
        max_depth: 最大深度 (m)
    Returns:
        depth: (H, W) float32, 深度 (m)
    """
    if image.dtype == np.float32 or image.dtype == np.float64:
        image_u8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    else:
        image_u8 = image

    # 暗通道
    kernel = np.ones((patch_size, patch_size), np.uint8)
    dark = cv2.erode(image_u8.min(axis=2), kernel)

    # 暗通道 → 传输图 → 深度 (简化映射)
    dark_norm = dark.astype(np.float32) / 255.0
    # 暗通道越高 → 散射越多 → 深度越大
    depth = dark_norm * max_depth

    # 引导滤波平滑
    depth = _guided_filter(
        guide=image_u8.astype(np.float32) / 255.0,
        src=depth,
        radius=round(patch_size * 1.5),
        eps=1e-4,
    )
    depth = np.clip(depth, 0.1, max_depth)
    return depth.astype(np.float32)


def estimate_depth_red_channel(
    image: np.ndarray,
    max_depth: float = 30.0,
) -> np.ndarray:
    """
    基于红通道衰减估计深度。
    水下红光衰减最快，红通道强度与深度成反比。

    Args:
        image: (H, W, 3), float32 [0, 1]
        max_depth: 最大深度 (m)
    Returns:
        depth: (H, W) float32, 深度 (m)
    """
    if image.dtype == np.float32 or image.dtype == np.float64:
        pass
    else:
        image = image.astype(np.float32) / 255.0

    r = image[..., 0]
    r_smooth = cv2.GaussianBlur(r, (15, 15), 5)
    # 红通道越低 → 衰减越多 → 更深
    depth = (1.0 - r_smooth) * max_depth
    depth = np.clip(depth, 0.1, max_depth)
    return depth.astype(np.float32)


def estimate_depth_blur(
    image: np.ndarray,
    num_scales: int = 3,
    max_depth: float = 30.0,
) -> np.ndarray:
    """
    基于模糊度估计深度。
    远处物体更模糊（后向散射导致对比度下降）。

    Args:
        image: (H, W, 3), float32 [0, 1]
        num_scales: 多尺度模糊检测
        max_depth: 最大深度 (m)
    Returns:
        depth: (H, W) float32, 深度 (m)
    """
    if image.dtype != np.float32:
        image = image.astype(np.float32) / 255.0

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    blur_maps = []
    for i in range(num_scales):
        ksize = 2 ** (i + 2) + 1
        blurred = cv2.GaussianBlur(gray, (ksize, ksize), 0)
        edge = cv2.Laplacian(blurred, cv2.CV_32F)
        blur_maps.append(np.abs(edge))
        if i < num_scales - 1:
            blur_maps[-1] = cv2.resize(blur_maps[-1], (gray.shape[1], gray.shape[0]))

    blur_map = np.mean(blur_maps, axis=0)
    # 边缘越弱 → 越模糊 → 更深
    blur_map = 1.0 - (blur_map - blur_map.min()) / (blur_map.max() - blur_map.min() + 1e-8)
    depth = blur_map * max_depth
    depth = np.clip(depth, 0.1, max_depth)
    return depth.astype(np.float32)


def estimate_depth_hybrid(
    image: np.ndarray,
    max_depth: float = 30.0,
    dark_weight: float = 0.4,
    red_weight: float = 0.3,
    blur_weight: float = 0.3,
) -> np.ndarray:
    """
    混合深度估计：加权融合三种方法。

    Returns:
        depth: (H, W) float32, 深度 (m)
    """
    d_dark = estimate_depth_dark_channel(image, max_depth=max_depth)
    d_red = estimate_depth_red_channel(image, max_depth=max_depth)
    d_blur = estimate_depth_blur(image, max_depth=max_depth)

    depth = (
        dark_weight * d_dark +
        red_weight * d_red +
        blur_weight * d_blur
    )

    depth = cv2.bilateralFilter(depth.astype(np.float32), 9, 0.1, 1.0)
    depth = np.clip(depth, 0.1, max_depth)
    return depth.astype(np.float32)
