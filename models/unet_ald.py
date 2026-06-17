"""UNet backbone + ALD loss heads — cross-backbone validation.
Proves the 11-loss framework is backbone-agnostic, not NAFNet-specific."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.conv(x)


class UNetEnhance(nn.Module):
    """Simple UNet with ALD auxiliary heads (depth + physics).
    Matches the ALD training interface: forward returns (enhanced, depth, physics).
    """
    def __init__(self, in_ch=3, out_ch=3, base_ch=32):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv(in_ch, base_ch)
        self.enc2 = DoubleConv(base_ch, base_ch * 2)
        self.enc3 = DoubleConv(base_ch * 2, base_ch * 4)
        self.enc4 = DoubleConv(base_ch * 4, base_ch * 8)
        # Bottleneck
        self.bottleneck = DoubleConv(base_ch * 8, base_ch * 8)
        # Decoder
        self.up4 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec4 = DoubleConv(base_ch * 8 + base_ch * 4, base_ch * 4)   # 384→128
        self.up3 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec3 = DoubleConv(base_ch * 4 + base_ch * 2, base_ch * 2)   # 192→64
        self.up2 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec2 = DoubleConv(base_ch * 2 + base_ch, base_ch)            # 96→32
        self.up1 = nn.ConvTranspose2d(base_ch, base_ch, 2, stride=2)
        self.dec1 = DoubleConv(base_ch * 2, base_ch)                       # 64→32
        self.out_conv = nn.Conv2d(base_ch, out_ch, 1)

        # ALD auxiliary heads (same as NAFNet version)
        self.depth_head = nn.Sequential(
            nn.Conv2d(base_ch * 8, base_ch, 3, padding=1),
            nn.Upsample(scale_factor=16, mode='bilinear', align_corners=False),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, 1, 3, padding=1),
            nn.Sigmoid(),
        )
        self.phys_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(base_ch * 8, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 6),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x);    p1 = self.pool(e1)   # base_ch
        e2 = self.enc2(p1);   p2 = self.pool(e2)   # base_ch*2
        e3 = self.enc3(p2);   p3 = self.pool(e3)   # base_ch*4
        e4 = self.enc4(p3);   b  = self.pool(e4)   # base_ch*8

        # Bottleneck
        b = self.bottleneck(b)

        # Auxiliary heads
        depth = self.depth_head(b)
        phys = self.phys_head(b)

        # Decoder
        d4 = self.up4(b); d4 = self.dec4(torch.cat([d4, e4], dim=1))
        d3 = self.up3(d4); d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3); d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2); d1 = self.dec1(torch.cat([d1, e1], dim=1))
        out = self.out_conv(d1)

        enhanced = x[:, :3, :, :] + out  # residual
        return enhanced, depth, phys
