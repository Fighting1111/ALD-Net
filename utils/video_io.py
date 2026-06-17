"""视频 I/O 工具。"""

from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np


class VideoReader:
    """视频读取器，帧迭代器。"""

    def __init__(self, source: str, rgb: bool = True):
        """
        Args:
            source: 视频文件路径或摄像头索引 (0, 1, ...)。
            rgb: 是否返回 RGB (默认), 否则 BGR。
        """
        self.source = source
        self.rgb = rgb
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开视频源: {source}")

    @property
    def fps(self) -> float:
        return self._cap.get(cv2.CAP_PROP_FPS)

    @property
    def frame_count(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def resolution(self) -> Tuple[int, int]:
        return (self.width, self.height)

    @property
    def is_file(self) -> bool:
        return isinstance(self.source, (str, Path)) and Path(str(self.source)).exists()

    def __iter__(self) -> Iterator[np.ndarray]:
        """逐帧迭代。"""
        while True:
            ret, frame = self._cap.read()
            if not ret:
                break
            if self.rgb:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            yield frame

    def read_frame(self, index: Optional[int] = None) -> Optional[np.ndarray]:
        """读取单帧。"""
        if index is not None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ret, frame = self._cap.read()
        if not ret:
            return None
        if self.rgb:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame

    def close(self) -> None:
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class VideoWriter:
    """视频写入器。"""

    def __init__(
        self,
        path: str,
        fps: float,
        resolution: Tuple[int, int],
        codec: str = "mp4v",
        rgb: bool = True,
    ):
        """
        Args:
            path: 输出路径。
            fps: 帧率。
            resolution: (width, height)。
            codec: FourCC 编码。
            rgb: 输入帧是否为 RGB (会转为 BGR 写入)。
        """
        self.path = Path(path)
        self.rgb = rgb
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self._writer = cv2.VideoWriter(str(path), fourcc, fps, resolution)
        if not self._writer.isOpened():
            raise RuntimeError(f"无法创建视频写入器: {path}")

    def write(self, frame: np.ndarray) -> None:
        """写入一帧。"""
        if self.rgb:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def get_video_metadata(path: str) -> dict:
    """读取视频元数据（不解码帧）。"""
    cap = cv2.VideoCapture(path)
    meta = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "duration_sec": 0.0,
    }
    if meta["fps"] > 0:
        meta["duration_sec"] = meta["frame_count"] / meta["fps"]
    cap.release()
    return meta
