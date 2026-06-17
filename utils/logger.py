"""训练日志工具。"""

import logging
import sys
from pathlib import Path
from datetime import datetime

_logger_initialized = False


def setup_logger(
    name: str = "pwdm",
    log_dir: str = None,
    level: int = logging.INFO,
    to_console: bool = True,
) -> logging.Logger:
    """
    配置全局日志器。
    同时输出到文件和控制台。
    """
    global _logger_initialized

    logger = logging.getLogger(name)
    if _logger_initialized:
        return logger

    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if to_console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fh = logging.FileHandler(log_dir / f"{timestamp}.log")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    _logger_initialized = True
    return logger


def get_logger(name: str = "pwdm") -> logging.Logger:
    """获取已有日志器。"""
    return logging.getLogger(name)
