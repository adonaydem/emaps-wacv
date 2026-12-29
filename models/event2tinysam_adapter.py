import logging
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from ECOS.models.lstm_backbone import RecurrentEncoder


class RTEEFeatureExtractor(nn.Module):
    """
    Wrapper for ECOS RTEE_seg backbone to produce (F1, F2, F3).
    """

    def __init__(
        self,
        *,
        input_dim: int = 5,
        base_num_channels: int = 32,
        num_encoders: int = 3,
        norm: str = "GN",
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = RecurrentEncoder(
            num_input_channels=input_dim,
            base_num_channels=base_num_channels,
            num_encoders=num_encoders,
            norm=norm,
        )
        self.logger = logging.getLogger(__name__)
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats, _ = self.backbone(x, None)
        if len(feats) != 3:
            raise ValueError(f"Expected 3 feature maps, got {len(feats)}.")
        return feats[0], feats[1], feats[2]


class Event2TinySAMAdapter(nn.Module):
    """
    F1-only adapter: channel compression + explicit-size interpolation upsampling + refinement convs.
    """

    def __init__(
        self,
        in_channels: int = 256,
        out_channels: int = 64,
        mid_size: int = 128,
        out_size: int = 256,
        up_mode: str = "bilinear",
        align_corners: bool = False,
    ) -> None:
        super().__init__()

        self.compress = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

        self.refine1 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

        self.refine2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        self.mid_size = mid_size
        self.out_size = out_size
        self.up_mode = up_mode
        self.align_corners = align_corners

    def _resize(self, x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        align = self.align_corners if self.up_mode in {"linear", "bilinear", "bicubic", "trilinear"} else None
        return F.interpolate(x, size=size, mode=self.up_mode, align_corners=align)

    def forward(
        self,
        f1: torch.Tensor,
        f2: Optional[torch.Tensor] = None,
        f3: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.compress(f1)

        x = self._resize(x, (self.mid_size, self.mid_size))
        x = self.refine1(x)

        x = self._resize(x, (self.out_size, self.out_size))
        x = self.refine2(x)

        return x
