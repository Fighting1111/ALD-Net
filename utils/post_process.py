"""PED 轻量后处理: 白平衡 + 色彩直方图匹配 + 微纹理恢复。

设计原则:
  1. 不做空间滤波 — 不破坏 PED 重构的细节
  2. 色彩校正用灰度世界白平衡, 不做粗暴的 RGB 缩放
  3. 微纹理注入 — 扩散模型天然抹除高频噪声, 补回1个sigma的自然颗粒感
  4. 高光仅做软肩压缩, 不拉曲线
"""
import numpy as np
import cv2


def gray_world(img_u8):
    """灰度世界白平衡 — 假设场景平均反射为灰色, 纠正全局色偏。"""
    b, g, r = cv2.split(img_u8.astype(np.float64))
    mu_b, mu_g, mu_r = b.mean(), g.mean(), r.mean()
    mu_gray = (mu_b + mu_g + mu_r) / 3.0
    b = np.clip(b * mu_gray / (mu_b + 1e-6), 0, 255)
    g = np.clip(g * mu_gray / (mu_g + 1e-6), 0, 255)
    r = np.clip(r * mu_gray / (mu_r + 1e-6), 0, 255)
    return cv2.merge([b, g, r]).astype(np.uint8)


def highlight_soft_shoulder(img_f, threshold=0.85, strength=0.5):
    """高光软肩: 对 >threshold 的像素做非线性压缩。
    out = x  (x <= t)
    out = t + (1-t) * tanh((x-t) * strength / (1-t))  (x > t)
    """
    t = threshold
    s = strength
    mask = img_f > t
    result = img_f.copy()
    x = img_f[mask]
    result[mask] = t + (1.0 - t) * np.tanh((x - t) * s / (1.0 - t))
    return result


def add_micro_texture(img_f, sigma=1.0):
    """注入微纹理噪声, 恢复扩散模型抹除的自然颗粒感。"""
    h, w = img_f.shape[:2]
    noise = np.random.randn(h, w, 3).astype(np.float32) * (sigma / 255.0)
    return np.clip(img_f + noise, 0, 1)


def post_process(img, sat_scale=0.88, highlight_thr=0.88, noise_sigma=0.8):
    """
    Args:
        img: (H,W,3) float32 [0,1]
        sat_scale: 饱和度缩放, <1 去红烧和过饱和
        highlight_thr: 高光压缩阈值
        noise_sigma: 微纹理噪声强度 (太小没效果, 太大显噪)
    """
    img_u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)

    # 1. 白平衡
    img_u8 = gray_world(img_u8)

    # 2. 降饱和度
    hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0, 255)
    img_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    # 3. 高光软肩
    img_f = img_u8.astype(np.float32) / 255.0
    img_f = highlight_soft_shoulder(img_f, threshold=highlight_thr, strength=0.5)

    # 4. 微纹理恢复
    img_f = add_micro_texture(img_f, sigma=noise_sigma)

    return np.clip(img_f, 0, 1)
