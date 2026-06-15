"""
EMA (Efficient Multi-scale Attention) 模块
用于插入 YOLO11 的 C3k2 模块中，提升小目标检测能力。

EMA 通过跨维度交互（通道分组 + 并行 1D×3D 卷积）捕获多尺度上下文，
在 2024-2025 红外小目标检测论文中表现最佳，几乎不增加参数量。
"""

import torch
import torch.nn as nn


class EMAAttention(nn.Module):
    """
    Efficient Multi-scale Attention.
    参考: "EMA: Efficient Multi-scale Attention Module" (ICASSP 2023 / 扩展版)
    适配 YOLO 特征图: (B, C, H, W)

    参数量: ~0.02M (几乎可忽略)
    """

    def __init__(self, channels: int, groups: int = 8, factor: int = 4):
        """
        Args:
            channels: 输入通道数
            groups: 分组数，用于通道分组归一化
            factor: 降维因子，控制 bottleneck 维度
        """
        super().__init__()
        self.groups = groups
        bottleneck = channels // factor

        # 1x1 卷积将通道分组并降维
        self.conv_1x1_1 = nn.Conv2d(channels, bottleneck, kernel_size=1)
        self.conv_1x1_2 = nn.Conv2d(channels, bottleneck, kernel_size=1)
        self.conv_1x1_3 = nn.Conv2d(bottleneck, channels, kernel_size=1)

        # 并行分支: 1x3 和 3x1 非对称卷积
        self.conv_3x3 = nn.Conv2d(bottleneck, bottleneck, kernel_size=3, padding=1, groups=bottleneck)
        self.conv_1x3 = nn.Conv2d(bottleneck, bottleneck, kernel_size=(1, 3), padding=(0, 1))
        self.conv_3x1 = nn.Conv2d(bottleneck, bottleneck, kernel_size=(3, 1), padding=(1, 0))

        # 通道归一化
        self.gn = nn.GroupNorm(groups, channels)

        # 激活函数
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            (B, C, H, W) attention-weighted feature map
        """
        identity = x
        b, c, h, w = x.shape

        # 分支 1: 全局平均池化 → 1x1x1
        gap = x.mean(dim=[2, 3], keepdim=True)
        gap_out = self.conv_1x1_1(gap)

        # 分支 2: 空间信息分支 — 1x1 降维 → 多尺度卷积
        spatial = self.conv_1x1_2(x)
        spatial_3x3 = self.conv_3x3(spatial)
        spatial_1x3 = self.conv_1x3(spatial)
        spatial_3x1 = self.conv_3x1(spatial)
        spatial_out = spatial_3x3 + spatial_1x3 + spatial_3x1

        # 融合
        gap_out = gap_out.expand(-1, -1, h, w)
        fused = self.relu(gap_out + spatial_out)

        # 通过 1x1 恢复到原通道数
        weights = self.conv_1x1_3(fused)

        # 通道归一化 + Sigmoid
        weights = self.gn(weights)
        weights = self.sigmoid(weights)

        return identity * weights


class CBAMAttention(nn.Module):
    """
    CBAM (备选方案): 通道 + 空间注意力
    """

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        # 通道注意力
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        # 空间注意力
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca = self.channel_attn(x)
        x = x * ca
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.max(dim=1, keepdim=True)[0]
        sa = self.spatial_attn(torch.cat([avg_out, max_out], dim=1))
        return x * sa
