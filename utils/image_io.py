"""图像 I/O 工具。"""

from pathlib import Path
from typing import Union, List

import cv2
import numpy as np


def read_image(path: Union[str, Path]) -> np.ndarray:
    """读取图像，返回 RGB uint8 HxWx3。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"图像不存在: {path}")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"无法读取图像: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_image(path: Union[str, Path], img: np.ndarray) -> None:
    """写入图像，输入 RGB uint8 HxWx3 或 float [0,1]。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.dtype == np.float32 or img.dtype == np.float64:
        img = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def read_images_from_dir(directory: Union[str, Path], extensions: tuple = (".png", ".jpg", ".jpeg", ".bmp")) -> List[Path]:
    """读取目录下所有图像文件路径。"""
    directory = Path(directory)
    paths = []
    for ext in extensions:
        paths.extend(directory.rglob(f"*{ext}"))
    return sorted(paths)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """BGR → RGB。"""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(img: np.ndarray) -> np.ndarray:
    """RGB → BGR。"""
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def normalize_to_float(img: np.ndarray) -> np.ndarray:
    """uint8 [0,255] → float32 [0,1]。"""
    return img.astype(np.float32) / 255.0


def denormalize_to_uint8(img: np.ndarray) -> np.ndarray:
    """float32 [0,1] → uint8 [0,255]。"""
    return (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)


def resize_to(img: np.ndarray, target_size: int) -> np.ndarray:
    """等比例 resize，最短边为 target_size。"""
    h, w = img.shape[:2]
    scale = target_size / min(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


def center_crop(img: np.ndarray, size: int) -> np.ndarray:
    """中心裁剪为 size x size。"""
    h, w = img.shape[:2]
    top = (h - size) // 2
    left = (w - size) // 2
    return img[top:top+size, left:left+size]
