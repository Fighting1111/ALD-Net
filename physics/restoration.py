"""物理模型粗恢复。

组合深度估计、衰减系数估计、veiling light 估计，执行 Jaffe-McGlamery 逆恢复。

输入: 水下退化图像
输出: 物理粗恢复图像 + 物理先验图 (深度/传输/衰减)
"""

import numpy as np
from typing import Dict, Optional, Tuple

from physics.jaffe_mcglamery import JaffeMcglamery
from physics.depth_estimator import estimate_depth_hybrid
from physics.veiling_light import estimate_robust
from physics.attenuation import estimate_attenuation_bayesian, get_jerlov_coeffs
from config.defaults import PhysicsConfig


class PhysicsRestoration:
    """物理模型粗恢复流水线。"""

    def __init__(self, config: PhysicsConfig = None):
        self.cfg = config or PhysicsConfig()
        self.model = JaffeMcglamery(self.cfg)

    def __call__(
        self,
        image: np.ndarray,
        return_priors: bool = False,
    ) -> Dict[str, np.ndarray]:
        """
        执行完整物理恢复流水线。

        Args:
            image: 水下退化图像 (H, W, 3), float32 [0, 1] or uint8
            return_priors: 是否返回所有物理先验图

        Returns:
            dict:
                'restored': 粗恢复图像 (H, W, 3) float32 [0, 1]
                'depth': 估计深度图 (H, W)
                'transmission': 传输图 (H, W, 3)
                'veiling_light': veiling light (3,)
                'attenuation': 衰减系数 (3,)
        """
        # 归一化
        if image.dtype == np.uint8:
            img_f = image.astype(np.float32) / 255.0
        elif image.dtype in (np.float64,):
            img_f = image.astype(np.float32)
        else:
            img_f = image.copy()

        # Step 1: 估计 depth
        depth = estimate_depth_hybrid(
            img_f,
            max_depth=self.cfg.max_depth,
        )

        # Step 2: 估计 veiling light
        A = estimate_robust(img_f)

        # Step 3: 估计衰减系数
        c = estimate_attenuation_bayesian(
            img_f, depth, A, jerlov_prior="II"
        )
        self.model.set_attenuation(tuple(c))

        # Step 4: Jaffe-McGlamery 逆恢复
        result = self.model.inverse_restore(img_f, depth, A)

        return {
            "restored": result["restored"],
            "depth": depth,
            "transmission": result["transmission"],
            "veiling_light": A,
            "attenuation": c,
        }

    def estimate_priors(
        self, image: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        只估计物理先验，不做恢复。
        用于给扩散模型提供 condition。

        Returns:
            dict 包含 depth, attenuation_map, veiling_light_map
        """
        if image.dtype == np.uint8:
            img_f = image.astype(np.float32) / 255.0
        else:
            img_f = image.astype(np.float32)

        depth = estimate_depth_hybrid(img_f, max_depth=self.cfg.max_depth)
        A = estimate_robust(img_f)
        c = estimate_attenuation_bayesian(img_f, depth, A)

        self.model.set_attenuation(tuple(c))
        t = self.model.transmission_map(depth)

        h, w = img_f.shape[:2]

        # 构建物理先验 condition map (3 通道)
        prior = np.stack([
            depth / (self.cfg.max_depth + 1e-8),          # channel 0: 归一化深度图
            t.mean(axis=2),                                 # channel 1: 平均传输率
            (1.0 - t.mean(axis=2)),                        # channel 2: 散射强度
        ], axis=-1).astype(np.float32)

        return {
            "prior": prior,
            "depth": depth,
            "transmission": t,
            "veiling_light": A,
            "attenuation": c,
        }
