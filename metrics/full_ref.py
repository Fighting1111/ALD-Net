"""全参考评价指标。

需要参考图像 (ground truth):
    - PSNR: 峰值信噪比
    - SSIM: 结构相似性
    - LPIPS: 感知相似性 (AlexNet/VGG backbone)
"""

import torch
import torch.nn.functional as F
import numpy as np
from math import log10
from typing import Optional
try:
    import lpips
    _has_lpips = True
except ImportError:
    _has_lpips = False


def psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    """计算 PSNR。

    Args:
        pred, target: (H, W, C) or (H, W), float
        data_range: 数据范围 (1.0 for [0,1], 255.0 for [0,255])
    """
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * log10(data_range) - 10 * log10(mse)


def ssim(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0,
    window_size: int = 11,
) -> float:
    """计算 SSIM (简化版, 全局平均)。"""
    from skimage.metrics import structural_similarity

    if pred.ndim == 3:
        ssim_val = structural_similarity(
            pred, target,
            data_range=data_range,
            channel_axis=2,
            win_size=window_size,
        )
    else:
        ssim_val = structural_similarity(
            pred, target,
            data_range=data_range,
            win_size=window_size,
        )
    return float(ssim_val)


class LPIPSMetric:
    """LPIPS 感知相似度 (使用预训练网络)。

    值越低越好 (0 = 完全相同)。
    """

    def __init__(self, net: str = "alex", device: str = "cuda"):
        if not _has_lpips:
            raise ImportError("lpips 未安装, 使用 'pip install lpips' 或设置 use_lpips=False")
        self.device = device
        self._model = lpips.LPIPS(net=net).to(device)

    @torch.no_grad()
    def __call__(self, pred: np.ndarray, target: np.ndarray) -> float:
        """
        Args:
            pred, target: (H, W, 3), float [0,1] or uint8
        Returns:
            lpips value
        """
        if pred.dtype == np.uint8:
            pred = pred.astype(np.float32) / 255.0
        if target.dtype == np.uint8:
            target = target.astype(np.float32) / 255.0

        pred_t = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).to(self.device) * 2 - 1
        target_t = torch.from_numpy(target).permute(2, 0, 1).unsqueeze(0).to(self.device) * 2 - 1

        return float(self._model(pred_t, target_t).item())


def compute_all_full_ref(
    pred: np.ndarray,
    target: np.ndarray,
    lpips_model: Optional[LPIPSMetric] = None,
) -> dict:
    """一次性计算所有全参考指标。"""
    if pred.dtype == np.uint8:
        pred = pred.astype(np.float32) / 255.0
        target = target.astype(np.float32) / 255.0
    results = {
        "PSNR": psnr(pred, target),
        "SSIM": ssim(pred, target),
    }
    if lpips_model:
        results["LPIPS"] = lpips_model(pred, target)
    return results
