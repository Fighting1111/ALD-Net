"""时域一致性指标。

视频级增强需要评估时域稳定性:
    - TCM (Temporal Consistency Metric): 光流 warp 误差
    - Flicker Score: 相邻帧增强结果差异
    - Warp Error: 光流对齐后 L1 误差
"""

import numpy as np
import cv2
from typing import List, Tuple, Optional


def temporal_consistency(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    prev_degraded: Optional[np.ndarray] = None,
    curr_degraded: Optional[np.ndarray] = None,
) -> float:
    """
    计算帧间一致性 (TCM)。

    值越低越好。
    """
    if prev_frame.dtype in (np.float32, np.float64):
        prev = (np.clip(prev_frame, 0, 1) * 255).astype(np.uint8)
        curr = (np.clip(curr_frame, 0, 1) * 255).astype(np.uint8)
    else:
        prev = prev_frame
        curr = curr_frame

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
    curr_gray = cv2.cvtColor(curr, cv2.COLOR_RGB2GRAY)

    # Farneback 光流
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )

    # Warp prev 到 curr
    h, w = flow.shape[:2]
    flow_x = flow[..., 0] + np.arange(w)
    flow_y = flow[..., 1] + np.arange(h)[:, None]
    warped = cv2.remap(prev, flow_x.astype(np.float32), flow_y.astype(np.float32),
                       cv2.INTER_LINEAR)

    # Warp error
    error = np.mean(np.abs(warped.astype(np.float32) - curr.astype(np.float32)))
    return float(error)


def flicker_score(
    enhanced_frames: List[np.ndarray],
    window_size: int = 3,
) -> float:
    """
    闪烁分数。相邻帧的增强差异越大，闪烁越严重。

    值越低越好。
    """
    if len(enhanced_frames) < 2:
        return 0.0

    total_diff = 0.0
    count = 0
    for i in range(1, len(enhanced_frames)):
        prev = enhanced_frames[i - 1].astype(np.float32)
        curr = enhanced_frames[i].astype(np.float32)

        if prev.dtype == np.uint8:
            prev = prev / 255.0
        if curr.dtype == np.uint8:
            curr = curr / 255.0

        diff = np.mean(np.abs(prev - curr))
        total_diff += diff
        count += 1

    return total_diff / count


def warp_error_sequence(
    enhanced_frames: List[np.ndarray],
) -> Tuple[float, List[float]]:
    """
    计算整个序列的 warp error。

    Returns:
        mean_error, per_frame_errors
    """
    errors = []
    for i in range(1, len(enhanced_frames)):
        err = temporal_consistency(
            enhanced_frames[i - 1],
            enhanced_frames[i],
        )
        errors.append(err)

    return np.mean(errors), errors
