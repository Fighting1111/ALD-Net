"""CUDA 工具。"""

import torch


def get_device(preferred: str = "auto") -> torch.device:
    """获取最佳可用设备。"""
    if preferred == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preferred)


def get_gpu_count() -> int:
    """可用 GPU 数量。"""
    return torch.cuda.device_count()


def get_gpu_memory_info(device_id: int = 0) -> dict:
    """GPU 显存信息 (已用/总量, GB)。"""
    if not torch.cuda.is_available():
        return {"used_gb": 0.0, "total_gb": 0.0, "free_gb": 0.0}
    total = torch.cuda.get_device_properties(device_id).total_mem / 1024**3
    reserved = torch.cuda.memory_reserved(device_id) / 1024**3
    allocated = torch.cuda.memory_allocated(device_id) / 1024**3
    free = total - reserved
    return {"used_gb": allocated, "reserved_gb": reserved, "total_gb": total, "free_gb": free}


def enable_tf32() -> None:
    """启用 TF32 加速 (Ampere+ GPU)。"""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def set_benchmark(mode: bool = True) -> None:
    """设置 CUDNN benchmark 模式。"""
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = mode


def empty_cache() -> None:
    """清空 CUDA 缓存。"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def to_device(data, device: torch.device):
    """递归将 tensor / list / tuple / dict 移动到 device。"""
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, (list, tuple)):
        return type(data)(to_device(d, device) for d in data)
    if isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    return data
