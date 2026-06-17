"""NAFNet 训练包装器 — 集成 V9 全部 loss (L1+边缘+频域+物理+深度+色彩+对比+感知+SSIM+锐化+高光)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _rgb_to_hsv(x):
    """RGB [0,1] -> HSV [0,1] (可微). eps 防止 torch.where 未选中分支 div/0 → 0*Inf=NaN."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    mx, _ = torch.max(x, dim=1, keepdim=True)
    mn, _ = torch.min(x, dim=1, keepdim=True)
    df = mx - mn + 1e-8  # eps 防止纯色区域 /0
    h = torch.where(g == mx, (b - r) / df + 2.0,
                    torch.where(b == mx, (r - g) / df + 4.0,
                                (g - b) / df % 6.0))  # r==mx 是唯一剩余情况
    h = h / 6.0
    s = torch.where(mx < 1e-6, torch.zeros_like(r), df / (mx + 1e-8))
    v = mx
    return torch.cat([h, s, v], dim=1)


class NAFEnhanceTrainer(nn.Module):
    def __init__(self, model, image_size=256):
        super().__init__()
        self.model = model
        self.image_size = image_size
        self._vgg = None

    def forward(self, degraded, clean, depth_gt=None, c_gt=None, A_gt=None, **kw):
        b = degraded.shape[0]
        d = degraded.device

        # 推理 (兼容 PA_NAFNet 返回 5 个值)
        out = self.model(degraded)
        x0_pred, depth_pred, phys_raw = out[0], out[1], out[2]

        # 模型输出 NaN 检测 — 说明模型内部激活值溢出
        if torch.isnan(x0_pred).any() or torch.isinf(x0_pred).any():
            return torch.tensor(float("nan"), device=d, requires_grad=True), {}

        self._last_t = out[3] if len(out) > 3 else None  # PA-NAFNet 的 t
        c_pred = F.softplus(phys_raw[:, :3])
        A_pred = phys_raw[:, 3:6].sigmoid()
        w_obj, w_water = self._depth_weight_map(depth_pred)

        # Loss 计算用 clamped 版本，防止无界输出导致数值溢出
        x0_clamped = x0_pred.clamp(0, 1)
        # 物理层也用 clamped 输入，防止 x0 发散后通过 phys loss 产生大梯度
        y_hat = self._physics_layer(x0_clamped, depth_pred, c_pred, A_pred)

        # Loss weights
        le = kw.get("lambda_edge", 0.5)
        lf = kw.get("lambda_freq", 0.1)
        lp = kw.get("lambda_phys", 0.05)
        ld = kw.get("lambda_depth", 0.1)
        lpar = kw.get("lambda_param", 0.01)
        lc = kw.get("lambda_color", 0.1)
        lct = kw.get("lambda_contrast", 0.1)
        lperc = kw.get("lambda_perceptual", 0.2)
        lssim = kw.get("lambda_ssim", 0.5)
        lsh = kw.get("lambda_sharp", 0.3)
        lh = kw.get("lambda_highlight", 0.2)

        # Losses — 逐项计算并检测 NaN，定位不稳定组件
        loss_l1 = F.l1_loss(x0_clamped, clean)
        loss_edge = self._gradient_loss(x0_clamped, clean)
        loss_freq = self._frequency_loss(x0_clamped, clean)
        loss_phys = F.l1_loss(y_hat, degraded)
        loss_color = self._color_constancy_loss(x0_clamped, clean, w_water)
        loss_contrast = self._local_contrast_loss(x0_clamped, clean, w_obj)
        loss_percep = self._perceptual_loss(x0_clamped, clean, w_obj)
        loss_ssim = self._ssim_loss(x0_clamped, clean)
        loss_sharp = self._sharpness_loss(x0_clamped, clean)
        loss_highlight = self._highlight_loss(x0_clamped, clean)
        loss_depth = F.mse_loss(depth_pred, depth_gt) if depth_gt is not None else torch.tensor(0.0, device=d)
        # 防塌缩正则化: 惩罚深度方差过低 (>0.02 即通过, <0.02 线性惩罚)
        depth_var = depth_pred.var()
        loss_depth_var = torch.relu(0.02 - depth_var) * 0.5  # λ=0.5, threshold τ=0.02
        loss_param = torch.tensor(0.0, device=d)
        if c_gt is not None and A_gt is not None:
            loss_param = F.mse_loss(c_pred, c_gt) + F.mse_loss(A_pred, A_gt)

        # 逐项 NaN 检测 — 找出首个出问题的 loss
        loss_names = ["l1", "edge", "freq", "phys", "color", "contrast", "percep",
                       "ssim", "sharp", "highlight", "depth", "depth_var", "param"]
        loss_vals = [loss_l1, loss_edge, loss_freq, loss_phys, loss_color, loss_contrast,
                      loss_percep, loss_ssim, loss_sharp, loss_highlight, loss_depth,
                      loss_depth_var, loss_param]
        for name, val in zip(loss_names, loss_vals):
            if torch.isnan(val) or torch.isinf(val):
                print(f"  ⚡ NaN/Inf in [{name}] loss!")
                return torch.tensor(float("nan"), device=d, requires_grad=True), {
                    "l1": float("nan"), "edge": 0, "freq": 0,
                    "phys": 0, "depth": 0, "depth_var": 0, "param": 0,
                    "color": 0, "contrast": 0,
                    "percep": float("nan"), "ssim": 0,
                    "sharp": 0, "highlight": 0,
                }

        total = (loss_l1 + le * loss_edge + lf * loss_freq + lp * loss_phys
                 + ld * loss_depth + lpar * loss_param
                 + lc * loss_color + lct * loss_contrast
                 + lperc * loss_percep + lssim * loss_ssim
                 + lsh * loss_sharp + lh * loss_highlight
                 + loss_depth_var)  # 防塌缩正则化

        return total, {
            "l1": loss_l1.item(), "edge": loss_edge.item(), "freq": loss_freq.item(),
            "phys": loss_phys.item(), "depth": loss_depth.item(), "depth_var": loss_depth_var.item(),
            "param": loss_param.item(),
            "color": loss_color.item(), "contrast": loss_contrast.item(),
            "percep": loss_percep.item(), "ssim": loss_ssim.item(),
            "sharp": loss_sharp.item(), "highlight": loss_highlight.item(),
        }

    # ═══════════ Loss 函数 (从 PED V9 迁移) ═══════════

    def _gradient_loss(self, pred, target):
        def sobel_edges(x):
            kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                              device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
            ky = kx.transpose(-2, -1)
            gx = F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), kx.repeat(x.shape[1], 1, 1, 1), groups=x.shape[1])
            gy = F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), ky.repeat(x.shape[1], 1, 1, 1), groups=x.shape[1])
            return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        return F.l1_loss(sobel_edges(pred), sobel_edges(target))

    def _frequency_loss(self, pred, target):
        # float64 FFT 保证跨 GPU/CUDA 版本数值稳定
        def fft_mag(x):
            x64 = x.double()
            return torch.abs(torch.fft.rfft2(x64, norm='ortho')).float()
        return F.l1_loss(fft_mag(pred), fft_mag(target))

    def _depth_weight_map(self, depth):
        d = F.avg_pool2d(F.avg_pool2d(depth, 21, stride=1, padding=10), 21, stride=1, padding=10)
        return 1.0 - d, d  # w_obj, w_water

    def _physics_layer(self, x0, depth, c, A, max_depth=30.0):
        d = depth * max_depth
        t = torch.exp(-c.unsqueeze(-1).unsqueeze(-1) * d)
        return x0 * t + A.unsqueeze(-1).unsqueeze(-1) * (1 - t)

    def _color_constancy_loss(self, pred, target, w_water):
        ph = _rgb_to_hsv(pred.clamp(1e-6, 1))  # 防止 mx≈0 除零
        th = _rgb_to_hsv(target.clamp(1e-6, 1))
        wh = F.interpolate(w_water, size=pred.shape[2:], mode='bilinear')
        return (F.l1_loss(ph[:, :2], th[:, :2], reduction='none').mean(dim=1, keepdim=True) * wh).mean()

    def _local_contrast_loss(self, pred, target, w_obj):
        ks = 7
        k = torch.ones(1, 1, ks, ks, device=pred.device) / (ks * ks)
        kernel = k.expand(3, 1, ks, ks)
        pl = F.conv2d(pred, kernel, padding=ks // 2, groups=3)
        tl = F.conv2d(target, kernel, padding=ks // 2, groups=3)
        wo = F.interpolate(w_obj, size=pred.shape[2:], mode='bilinear')
        return ((F.l1_loss(pl, tl, reduction='none').mean(dim=1, keepdim=True)) * wo).mean()

    def _perceptual_loss(self, pred, target, w_obj=None):
        pred = pred.clamp(0, 1)  # 防止无界输出炸 VGG
        if self._vgg is None:
            import torchvision.models as tv_models
            try:
                vgg = tv_models.vgg19(weights=tv_models.VGG19_Weights.IMAGENET1K_V1).features.eval().to(pred.device)
            except AttributeError:
                vgg = tv_models.vgg19(pretrained=True).features.eval().to(pred.device)
            for p in vgg.parameters():
                p.requires_grad_(False)
            self._vgg = [
                vgg[:4].to(pred.device),
                vgg[:9].to(pred.device),
                vgg[:14].to(pred.device),
            ]
            self._vgg_mean = torch.tensor([0.485, 0.456, 0.406], device=pred.device).view(1, 3, 1, 1)
            self._vgg_std = torch.tensor([0.229, 0.224, 0.225], device=pred.device).view(1, 3, 1, 1)
        pn = (pred - self._vgg_mean) / self._vgg_std
        tn = (target - self._vgg_mean) / self._vgg_std
        total = 0.0
        for sl in self._vgg:
            pf = sl(pn)
            with torch.no_grad():
                tf = sl(tn)
            diff = F.l1_loss(pf, tf, reduction='none').mean(dim=1, keepdim=True)
            if w_obj is not None and diff.shape[2] > 1:
                w = F.interpolate(w_obj, size=diff.shape[2:], mode='bilinear', align_corners=False)
                diff = diff * w
            total += diff.mean()
        return total / len(self._vgg)

    def _ssim_loss(self, pred, target):
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        pred = pred.clamp(0, 1)  # 防止无界输出导致数值溢出
        mu_x = F.avg_pool2d(pred, 11, 1)
        mu_y = F.avg_pool2d(target, 11, 1)
        sigma_x = torch.relu(F.avg_pool2d(pred ** 2, 11, 1) - mu_x ** 2)
        sigma_y = torch.relu(F.avg_pool2d(target ** 2, 11, 1) - mu_y ** 2)
        sigma_xy = torch.relu(F.avg_pool2d(pred * target, 11, 1) - mu_x * mu_y)
        ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
            (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2) + 1e-8)
        return 1.0 - ssim_map.mean()

    def _sharpness_loss(self, pred, target):
        k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                         device=pred.device, dtype=pred.dtype).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        return F.l1_loss(
            F.conv2d(F.pad(pred, (1, 1, 1, 1), mode='reflect'), k, groups=3),
            F.conv2d(F.pad(target, (1, 1, 1, 1), mode='reflect'), k, groups=3),
        )

    def _highlight_loss(self, pred, target):
        mask = (target > 0.75).float().detach()
        n = mask.sum()
        if n < 1:
            return torch.tensor(0.0, device=pred.device)
        # 用 sum 归一化代替 mean 倒数，避免稀疏 mask 时分母极小 → 梯度爆炸
        return F.l1_loss(pred * mask, target * mask, reduction='sum') / n.clamp_min(16)
