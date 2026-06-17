"""NAFNet 水下增强 — 非线性无激活网络 + 物理嵌入 + 深度引导.

基于 NAFNet (Chen et al., ECCV 2022), 保持其 SimpleGate + SCA 核心,
添加 V9 的创新点: 深度头、物理头、双解耦 loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════ 基础模块 ═══════════════════

class LayerNorm2d(nn.LayerNorm):
    """2D LayerNorm (通道维度)."""
    def forward(self, x):  # (B,C,H,W)
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SimpleGate(nn.Module):
    """非线性门控: 通道对半 → x1 * x2, 替代 ReLU."""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SCA(nn.Module):
    """简化通道注意力 (SCA): GAP → Conv1d → Sigmoid."""
    def __init__(self, ch):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        att = self.gap(x).squeeze(-1).squeeze(-1)  # (B,C)
        att = self.conv(att.unsqueeze(1)).sigmoid().squeeze(1)  # (B,C)
        return x * att.unsqueeze(-1).unsqueeze(-1)


class NAFBlock(nn.Module):
    """NAFNet 基础块: LN → 1×1→3×3DW→1×1 → SimpleGate → SCA → +残差."""
    def __init__(self, ch, dw_expand=2):
        super().__init__()
        hidden = int(ch * dw_expand * 2)  # ×2 for SimpleGate split
        self.norm = LayerNorm2d(ch)
        self.conv1 = nn.Conv2d(ch, hidden, 1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)  # depthwise
        self.conv3 = nn.Conv2d(hidden // 2, ch, 1)  # hidden//2 after SimpleGate split
        self.sg = SimpleGate()
        self.sca = SCA(ch)

    def forward(self, x):
        r = self.norm(x)
        r = self.conv1(r)
        r = self.conv2(r)
        r = self.sg(r)
        r = self.conv3(r)
        r = self.sca(r)
        return x + r


# ═══════════════════ 下采样/上采样 ═══════════════════

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 2, stride=2)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 4, 1)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x):
        return self.ps(self.conv(x))


# ═══════════════════ NAFNet 增强网络 ═══════════════════

class NAFNetEnhance(nn.Module):
    """NAFNet 水下增强网络 — 深度引导 + 物理嵌入.

    encoder → bottleneck → decoder → enhanced image
                              ├→ depth_head (1ch)
                              └→ phys_head (6ch)
    """
    def __init__(self, in_ch=3, out_ch=3, width=32, middle_blk=4,
                 enc_blk=(1, 1, 1, 4), dec_blk=(1, 1, 1, 1)):
        super().__init__()
        self.width = width
        # 输入投影
        self.intro = nn.Conv2d(in_ch, width, 3, padding=1)

        # 编码器: Stage 0→1→2→3 (ch: 32→64→128→256)
        self.enc_stages = [width] + [width * (2 ** (i + 1)) for i in range(len(enc_blk) - 1)]
        # self.enc_stages = [32, 64, 128, 256]
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        ch = width
        for i, nb in enumerate(enc_blk):
            self.encoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(nb)]))
            if i < len(enc_blk) - 1:
                self.downs.append(Down(ch, self.enc_stages[i + 1]))
                ch = self.enc_stages[i + 1]

        # 瓶颈 (ch=256)
        self.bottleneck = nn.Sequential(*[NAFBlock(ch) for _ in range(middle_blk)])

        # 解码器: ch 256→128→64→32
        dec_chs = list(reversed(self.enc_stages[:-1]))  # [128, 64, 32]
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        for oc, nb in zip(dec_chs, dec_blk):
            self.ups.append(Up(ch, oc))
            dec_body = [NAFBlock(oc * 2) for _ in range(nb)]
            dec_body.append(nn.Conv2d(oc * 2, oc, 1))  # 投影到 oc
            self.decoders.append(nn.Sequential(*dec_body))
            ch = oc

        # 输出头
        self.out_norm = LayerNorm2d(ch)
        self.out_proj = nn.Conv2d(ch, out_ch, 3, padding=1)

        # 深度头 (从 bottleneck 特征预测)
        self.depth_head = nn.Sequential(
            nn.Conv2d(self.enc_stages[-1], width, 3, padding=1),
            nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, 1, 3, padding=1),
            nn.Sigmoid(),
        )

        # 物理参数头: GAP → FC → 6 (c_r,c_g,c_b, A_r,A_g,A_b)
        self.phys_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.enc_stages[-1], 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 6),
        )

    def forward(self, degraded):
        # 编码
        x = self.intro(degraded)
        skips = []
        for i, enc in enumerate(self.encoders):
            x = enc(x)
            if i < len(self.encoders) - 1:
                skips.append(x)
            if i < len(self.downs):
                x = self.downs[i](x)

        # 瓶颈
        b_feat = self.bottleneck(x)

        # 辅助输出
        depth = self.depth_head(b_feat)
        phys = self.phys_head(b_feat)

        # 解码
        x = b_feat
        for j, (up, dec) in enumerate(zip(self.ups, self.decoders)):
            x = up(x)
            s = skips.pop()
            if x.shape[2:] != s.shape[2:]:
                x = F.interpolate(x, size=s.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, s], dim=1)
            x = dec(x)

        out = self.out_proj(self.out_norm(x))
        enhanced = degraded + out
        return enhanced, depth, phys
