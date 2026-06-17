"""数据与模型路径配置。"""

from pathlib import Path

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent

# 数据根目录 (根据实际情况修改)
DATA_ROOT = Path("D:/datasets/underwater")

# 标准数据集路径
UIEB_DIR = DATA_ROOT / "UIEB"
EUVP_DIR = DATA_ROOT / "EUVP"
UVEB_DIR = DATA_ROOT / "UVEB"
SUID_DIR = DATA_ROOT / "SUID"
LSUI_DIR = DATA_ROOT / "LSUI"

# 模型 checkpoints
CHECKPOINT_DIR = ROOT / "checkpoints"
PWDM_CKPT = CHECKPOINT_DIR / "pwdm"

# 输出目录
OUTPUT_DIR = ROOT / "outputs"
ENHANCED_IMAGES = OUTPUT_DIR / "enhanced"
ENHANCED_VIDEOS = OUTPUT_DIR / "videos"
COMPARISON_DIR = OUTPUT_DIR / "comparisons"

# 日志
LOG_DIR = ROOT / "logs"
TENSORBOARD_DIR = LOG_DIR / "tensorboard"

# 论文素材
PAPER_DIR = ROOT / "paper"
FIGURE_DIR = PAPER_DIR / "figures"
TABLE_DIR = PAPER_DIR / "tables"

# 预训练权重 (可选，用于对比方法)
PRETRAINED_DIR = ROOT / "pretrained"


def ensure_dirs() -> None:
    """确保所有必要的目录存在。"""
    for d in [
        CHECKPOINT_DIR, PWDM_CKPT, OUTPUT_DIR,
        ENHANCED_IMAGES, ENHANCED_VIDEOS, COMPARISON_DIR,
        LOG_DIR, TENSORBOARD_DIR, FIGURE_DIR, TABLE_DIR,
        PRETRAINED_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
