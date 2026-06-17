"""物理退化补偿模块。"""

from physics.jaffe_mcglamery import JaffeMcglamery
from physics.depth_estimator import (
    estimate_depth_dark_channel,
    estimate_depth_red_channel,
    estimate_depth_blur,
    estimate_depth_hybrid,
)
from physics.veiling_light import (
    estimate_by_dark_channel,
    estimate_by_quadtree,
    estimate_robust,
)
from physics.attenuation import (
    estimate_attenuation_from_image,
    estimate_attenuation_bayesian,
    get_jerlov_coeffs,
    JERLOV_COEFFS,
)
from physics.restoration import PhysicsRestoration
