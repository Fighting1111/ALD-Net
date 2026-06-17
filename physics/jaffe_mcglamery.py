"""Jaffe-McGlamery 水下成像物理模型。

Jaffe-McGlamery 模型:
    I(x, λ) = J(x, λ) * t(x, λ) + A(λ) * (1 - t(x, λ))

其中:
    I: 相机接收的图像
    J: 场景原始辐射 (目标恢复值)
    t(x, λ) = exp(-c(λ) * d(x)): 传输图
    c(λ) = a(λ) + b(λ): 衰减系数 (吸收+散射)
    d(x): 场景深度
    A(λ): veiling light (后向散射环境光)

该模块提供:
    - 传输图计算
    - 正向退化模拟 (生成合成水下图像)
    - 逆向恢复 (根据深度和衰减系数恢复)
"""

import numpy as np
from typing import Tuple, Optional, Dict
from config.defaults import PhysicsConfig


class JaffeMcglamery:
    def __init__(self, config: PhysicsConfig = None):
        self.cfg = config or PhysicsConfig()
        self._attenuation = np.array([
            self.cfg.attenuation_r,
            self.cfg.attenuation_g,
            self.cfg.attenuation_b,
        ], dtype=np.float32)

    @property
    def attenuation_rgb(self) -> np.ndarray:
        return self._attenuation

    def set_attenuation(self, rgb: Tuple[float, float, float]) -> None:
        self._attenuation = np.array(rgb, dtype=np.float32)

    def set_water_type(self, water_type: str) -> None:
        """预定义水体类型的衰减系数。"""
        types = {
            "oceanic": (0.15, 0.06, 0.03),
            "coastal": (0.25, 0.10, 0.05),
            "turbid": (0.40, 0.20, 0.10),
            "very_turbid": (0.60, 0.35, 0.20),
        }
        if water_type in types:
            self._attenuation = np.array(types[water_type], dtype=np.float32)

    def transmission_map(self, depth: np.ndarray) -> np.ndarray:
        """
        计算传输图 t(x, λ)。
        t(x, λ) = exp(-c(λ) * d(x))

        Args:
            depth: 深度图 (H, W) 或 (H, W, 1), 范围 [0, max_depth] 米
        Returns:
            transmission: (H, W, 3), per-channel 传输率
        """
        depth = depth.reshape(*depth.shape[:2], 1).astype(np.float32)
        c = self._attenuation.reshape(1, 1, 3)
        return np.exp(-c * depth)

    def forward_degrade(
        self,
        clean: np.ndarray,
        depth: np.ndarray,
        veiling_light: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        正向退化：干净图像 → 水下退化图像。

        Args:
            clean: 干净图像 (H, W, 3), float32 [0, 1]
            depth: 深度图 (H, W), 米
            veiling_light: (H, W, 3) 或标量 float32 [0,1], None 则自动估计
        Returns:
            dict with 'degraded', 'transmission', 'veiling_light'
        """
        t = self.transmission_map(depth)

        if veiling_light is None:
            veiling_light = np.full(3, 0.85, dtype=np.float32)
        if veiling_light.ndim == 1:
            veiling_light = veiling_light.reshape(1, 1, 3)

        degraded = clean * t + veiling_light * (1.0 - t)
        degraded = np.clip(degraded, 0.0, 1.0)

        return {
            "degraded": degraded,
            "transmission": t,
            "veiling_light": veiling_light,
        }

    def inverse_restore(
        self,
        degraded: np.ndarray,
        depth: np.ndarray,
        veiling_light: np.ndarray,
        epsilon: float = 1e-6,
    ) -> Dict[str, np.ndarray]:
        """
        逆向恢复：水下图像 → 粗恢复图像。
        J = (I - A) / t + A

        Args:
            degraded: 水下退化图像 (H, W, 3), float32 [0, 1]
            depth: 深度图 (H, W), 米
            veiling_light: veiling light (3,) or (H, W, 3)
            epsilon: 防除零
        Returns:
            dict with 'restored', 'transmission', 'restored_noclip'
        """
        t = self.transmission_map(depth)
        t_safe = np.maximum(t, epsilon)

        if veiling_light.ndim == 1:
            veiling_light = veiling_light.reshape(1, 1, 3)

        restored = (degraded - veiling_light) / t_safe + veiling_light
        restored_clipped = np.clip(restored, 0.0, 1.0)

        return {
            "restored": restored_clipped,
            "restored_noclip": restored,
            "transmission": t,
        }

    def estimate_veiling_light_from_image(
        self,
        image: np.ndarray,
        percentile: float = 99.5,
    ) -> np.ndarray:
        """
        从水下图像估计 veiling light A。
        取暗通道中最亮像素的 RGB 值。

        Args:
            image: 水下图像 (H, W, 3), float32 [0, 1]
            percentile: 选取前 (100 - percentile)% 最亮的像素
        Returns:
            veiling_light: (3,)
        """
        dark_channel = image.min(axis=2)
        threshold = np.percentile(dark_channel, percentile)
        candidates = image[dark_channel >= threshold]
        if len(candidates) == 0:
            return np.array([0.8, 0.8, 0.8], dtype=np.float32)
        veiling = candidates.mean(axis=0)
        return veiling.astype(np.float32)
