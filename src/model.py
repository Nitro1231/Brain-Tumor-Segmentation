# src/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock3D(nn.Module):
    """
    Two 3D convolutions + BatchNorm + ReLU.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        return x


class AttentionBlock3D(nn.Module):
    """
    Attention gate for 3D features.

    g: gating signal (from decoder)
    x: skip connection (from encoder)
    """

    def __init__(self, F_g: int, F_l: int, F_int: int) -> None:
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv3d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm3d(F_int),
        )

        self.W_x = nn.Sequential(
            nn.Conv3d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm3d(F_int),
        )

        self.psi = nn.Sequential(
            nn.Conv3d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm3d(1),
            nn.Sigmoid(),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class UpBlock3D(nn.Module):
    """
    Upsampling block:
    - Upsample by factor 2
    - Apply attention gate on skip connection
    - Concatenate and apply ConvBlock3D
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        # Upsample via trilinear + 1x1 conv for stable shapes
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(in_channels, out_channels, kernel_size=1),
        )
        self.attention = AttentionBlock3D(
            F_g=out_channels,
            F_l=skip_channels,
            F_int=out_channels // 2,
        )
        self.conv = ConvBlock3D(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)

        # Adjust spatial size if there is an off-by-one mismatch
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(
                x, size=skip.shape[2:], mode="trilinear", align_corners=False
            )

        skip_att = self.attention(g=x, x=skip)
        x = torch.cat([skip_att, x], dim=1)
        x = self.conv(x)
        return x


class AttentionUNet3D(nn.Module):
    """
    3D Attention U-Net.

    Example input shape: (B, 4, D, H, W)
    Output shape: (B, num_classes, D, H, W)
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        # Encoder
        self.enc1 = ConvBlock3D(in_channels, c1)
        self.pool1 = nn.MaxPool3d(kernel_size=2)

        self.enc2 = ConvBlock3D(c1, c2)
        self.pool2 = nn.MaxPool3d(kernel_size=2)

        self.enc3 = ConvBlock3D(c2, c3)
        self.pool3 = nn.MaxPool3d(kernel_size=2)

        self.enc4 = ConvBlock3D(c3, c4)
        self.pool4 = nn.MaxPool3d(kernel_size=2)

        # Bottleneck
        self.center = ConvBlock3D(c4, c5)

        # Decoder (with attention gates)
        self.up4 = UpBlock3D(c5, c4, c4)
        self.up3 = UpBlock3D(c4, c3, c3)
        self.up2 = UpBlock3D(c3, c2, c2)
        self.up1 = UpBlock3D(c2, c1, c1)

        # Final segmentation head
        self.out_conv = nn.Conv3d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)

        e4 = self.enc4(p3)
        p4 = self.pool4(e4)

        center = self.center(p4)

        # Decoder
        d4 = self.up4(center, e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        out = self.out_conv(d1)
        return out
