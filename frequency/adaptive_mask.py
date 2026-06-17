"""自适应频域掩膜。

结合散射抑制和细节增强的自适应频域处理。
根据图像内容和退化程度自动调节参数。

输出: 频域预处理后的图像 + 频域先验特征
"""

import numpy as np
from typing import Dict, Optional
from frequency.fft_decompose import fft2, ifft2
from frequency.scattering_suppress import adaptive_scattering_mask
from frequency.detail_enhance import adaptive_detail_boost
from config.defaults import FrequencyConfig


class AdaptiveFrequencyProcessor:
    """自适应频域预处理。"""

    def __init__(self, config: FrequencyConfig = None):
        self.cfg = config or FrequencyConfig()

    def __call__(
        self,
        image: np.ndarray,
        return_features: bool = False,
    ) -> Dict[str, np.ndarray]:
        """
        对输入图像执行频域预处理。

        Args:
            image: (H, W, 3) float32 [0, 1]
            return_features: 是否返回频域特征 (用于后续分析/可视化)

        Returns:
            dict:
                'enhanced': 频域增强图像 (H, W, 3) float32 [0, 1]
                'scattering_mask': 散射抑制掩膜 (可选)
                'detail_kernel': 细节增强核 (可选)
                'spectrum_before': 处理前频谱 (可选)
                'spectrum_after': 处理后频谱 (可选)
        """
        h, w = image.shape[:2]

        # 记录处理前频谱 (可选)
        if return_features:
            spectrum_before = np.abs(fft2(image))

        # Step 1: 散射抑制
        scat_mask = adaptive_scattering_mask(
            image, smoothness=self.cfg.mask_smoothness
        )
        f = fft2(image)
        if scat_mask.ndim == 2:
            scat_mask = scat_mask[..., None]
        f_scat_suppressed = f * scat_mask

        # Step 2: 细节增强
        # 在散射抑制后的频谱上做细节增强
        detail_kernel = adaptive_detail_boost(
            ifft2(f_scat_suppressed),
            boost=self.cfg.high_boost,
        )
        if detail_kernel.ndim == 2:
            detail_kernel = detail_kernel[..., None]
        f_enhanced = f_scat_suppressed * detail_kernel

        # Step 3: IFFT 恢复
        enhanced = ifft2(f_enhanced)
        enhanced = np.clip(enhanced, 0.0, 1.0).astype(np.float32)

        result = {"enhanced": enhanced}

        if return_features:
            result["scattering_mask"] = scat_mask.squeeze()
            result["detail_kernel"] = detail_kernel.squeeze()
            result["spectrum_before"] = spectrum_before
            result["spectrum_after"] = np.abs(f_enhanced)
            result["combined_mask"] = (scat_mask * detail_kernel).squeeze()

        return result


def compute_frequency_prior(
    image: np.ndarray,
) -> np.ndarray:
    """
    提取频域先验特征，作为扩散模型的额外 condition。

    频率先验包含:
        channel 0: 归一化幅度谱 (低频 → 高频)
        channel 1: 散射掩膜
        channel 2: 细节增强核

    Args:
        image: (H, W, 3) float32 [0, 1]
    Returns:
        prior: (H, W, 3) float32 频域先验
    """
    f = fft2(image)
    mag = np.abs(f)
    h, w = mag.shape[:2]

    # Channel 0: 幅度谱 (log 归一化)
    mag_log = np.log(mag.mean(axis=2) + 1e-12) if mag.ndim == 3 else np.log(mag + 1e-12)
    mag_log = (mag_log - mag_log.min()) / (mag_log.max() - mag_log.min() + 1e-8)

    # Channel 1: 散射掩膜
    scat_mask = adaptive_scattering_mask(image)
    if scat_mask.ndim == 3:
        scat_mask = scat_mask[..., 0]

    # Channel 2: 细节增强核
    detail_kernel = adaptive_detail_boost(image)
    if detail_kernel.ndim == 3:
        detail_kernel = detail_kernel[..., 0]

    prior = np.stack([mag_log, scat_mask, detail_kernel], axis=-1)
    return prior.astype(np.float32)
