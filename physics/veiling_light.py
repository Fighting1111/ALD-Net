"""Veiling Light (后向散射光) 估计。

Veiling light A(λ) 是水体后向散射形成的"雾化"环境光。
准确估计 A 是物理模型恢复的关键步骤。

方法:
    1. Dark Channel 法: 暗通道最亮的 0.1% 像素对应无穷远
    2. Hierarchical 搜索法: 四叉树搜索最平滑最亮的区域
    3. 分块 DCP 法: 分块估计后融合
"""

import numpy as np
from typing import Tuple, Optional


def estimate_by_dark_channel(
    image: np.ndarray,
    top_percent: float = 0.1,
    patch_size: int = 15,
) -> np.ndarray:
    """
    暗通道法估计 veiling light。
    暗通道最亮的前 top_percent% 像素，取它们在原图中的平均 RGB。

    Args:
        image: (H, W, 3), float32 [0,1] or uint8
        top_percent: 选取比例
        patch_size: 暗通道 patch 大小
    Returns:
        A: (3,) veiling light
    """
    if image.dtype != np.uint8:
        img_u8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    else:
        img_u8 = image

    # 暗通道
    kernel = (patch_size, patch_size)
    dark = cv2_erode_min(img_u8, kernel)

    # 找到最亮像素
    k = max(1, int(dark.size * top_percent / 100))
    indices = np.argsort(dark.ravel())[-k:]

    ys, xs = np.unravel_index(indices, dark.shape)
    A = img_u8[ys, xs].mean(axis=0).astype(np.float32) / 255.0
    return A


def estimate_by_quadtree(
    image: np.ndarray,
    min_block_size: int = 16,
) -> np.ndarray:
    """
    四叉树搜索法估计 veiling light。
    递归地选择 (均值 - 标准差) 最大的象限，收敛到最平滑亮区。

    Args:
        image: (H, W, 3), float32 [0,1]
        min_block_size: 最小块尺寸
    Returns:
        A: (3,) veiling light
    """
    if image.dtype != np.float32:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.copy()

    h, w = img.shape[:2]
    y, x = 0, 0

    while h > min_block_size and w > min_block_size:
        half_h, half_w = h // 2, w // 2
        if half_h < min_block_size or half_w < min_block_size:
            break

        # 四个象限
        quads = [
            (y,          x,           half_h, half_w),  # 左上
            (y,          x + half_w,  half_h, half_w),  # 右上
            (y + half_h, x,           half_h, half_w),  # 左下
            (y + half_h, x + half_w,  half_h, half_w),  # 右下
        ]

        best_score = -np.inf
        best_quad = None
        for qy, qx, qh, qw in quads:
            patch = img[qy:qy+qh, qx:qx+qw]
            mean_val = patch.mean()
            std_val = patch.std()
            score = mean_val - std_val
            if score > best_score:
                best_score = score
                best_quad = (qy, qx, qh, qw)

        y, x, h, w = best_quad

    patch = img[y:y+h, x:x+w]
    A = patch.mean(axis=(0, 1))
    return A.astype(np.float32)


def estimate_robust(
    image: np.ndarray,
    top_percent: float = 0.1,
) -> np.ndarray:
    """
    鲁棒 veiling light 估计：综合多种方法。
    用暗通道初筛，再用四叉树精定位。

    Returns:
        A: (3,) veiling light
    """
    A_dc = estimate_by_dark_channel(image, top_percent)
    A_qt = estimate_by_quadtree(image)
    # 取平均作为稳健估计
    A = (A_dc + A_qt) / 2.0
    return A.astype(np.float32)


def cv2_erode_min(img: np.ndarray, kernel_size: Tuple[int, int]) -> np.ndarray:
    """OpenCV 腐蚀（暗通道计算）。"""
    import cv2
    if img.ndim == 3:
        dark = img.min(axis=2)
    else:
        dark = img
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, kernel_size
    )
    return cv2.erode(dark, kernel)
