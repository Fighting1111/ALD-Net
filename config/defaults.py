"""默认超参数配置。"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class PhysicsConfig:
    """Jaffe-McGlamery 物理模型参数。"""
    # 水体类型: 'oceanic', 'coastal', 'turbid', 'custom'
    water_type: str = "oceanic"
    # 波长相关衰减系数 (R, G, B)
    attenuation_r: float = 0.15
    attenuation_g: float = 0.06
    attenuation_b: float = 0.03
    # 后向散射系数
    backscatter_coeff: float = 0.02
    # veiling light 估计窗口大小
    veiling_window: int = 15
    # 深度估计最远距离 (m)
    max_depth: float = 30.0


@dataclass
class FrequencyConfig:
    """频域预处理参数。"""
    # 低频截止比例 (0-0.5, 越低阻塞更多低频)
    low_cut_ratio: float = 0.02
    # 高频增强强度
    high_boost: float = 1.5
    # 自适应掩膜平滑度
    mask_smoothness: float = 0.8


@dataclass
class DiffusionConfig:
    """小波域扩散模型参数。"""
    # 小波基类型: 'haar', 'db2', 'db4', 'bior2.2', 'learnable'
    wavelet_basis: str = "db4"
    # 扩散步数
    t_max: int = 1000
    # DDIM 推理步数
    ddim_steps: int = 50
    # U-Net 特征维度
    unet_channels: List[int] = field(default_factory=lambda: [64, 128, 256, 512])
    # 注意力分辨率
    attention_resolutions: List[int] = field(default_factory=lambda: [16, 8])
    # 条件注入方式: 'film', 'concat', 'cross_attn'
    cond_mode: str = "film"
    # 频带独立噪声权重
    band_noise_weights: Tuple[float, float, float, float] = (0.5, 1.0, 1.0, 1.5)
    # 学习率
    lr: float = 2e-4
    # 批量大小
    batch_size: int = 8
    # 训练轮数
    epochs: int = 200
    # 输入尺寸
    image_size: int = 256


@dataclass
class TemporalConfig:
    """时域一致性参数。"""
    # 光流方法: 'farneback', 'raft', 'wavelet_flow'
    flow_method: str = "wavelet_flow"
    # 一致性 loss 权重
    consistency_weight: float = 0.1
    # 帧窗口大小
    window_size: int = 5


@dataclass
class ExperimentConfig:
    """实验与训练配置。"""
    # 随机种子
    seed: int = 42
    # 设备: 'cuda', 'cpu', 'auto'
    device: str = "auto"
    # 混合精度
    mixed_precision: bool = True
    # 数据并行
    use_ddp: bool = False
    # 日志间隔 (步)
    log_interval: int = 100
    # 保存间隔 (epoch)
    save_interval: int = 10
    # 早停 patience
    early_stop_patience: int = 30


@dataclass
class DefaultConfig:
    """总配置，聚合所有子模块配置。"""
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    frequency: FrequencyConfig = field(default_factory=FrequencyConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "DefaultConfig":
        """从 YAML 文件加载配置。"""
        import yaml
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_yaml(self, path: str) -> None:
        """保存配置到 YAML 文件。"""
        import yaml
        from dataclasses import asdict
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False)
