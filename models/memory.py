import random
import torch
import torch.nn as nn
import logging
from typing import List

from ECOS.models.lstm_backbone import build_recurrent_backbone
from ECOS.models.transformer import build_CSFM


class Memory(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.logger = logging.getLogger(__name__)

        self.ref_backbone = build_recurrent_backbone(cfg, 'ref')
        self.transformer = build_CSFM(cfg)

        hidden_dim = cfg.MODEL.HIDDEN_DIM
        self.bottleneck = nn.Conv2d(hidden_dim * 4, hidden_dim, kernel_size=1)

        self.reset_memory()

    def reset_memory(self):
        self.ref_states = None
        self.match_states = None

        self.total_value = None
        self.total_key = None

        self.k16 = None
        self.values = None

    def _extract_ref_feats(self, frame, obj_mask):
        """
        frame: [B, 5, H, W]
        obj_mask: [B, N, H, W]
        """
        features, self.ref_states = self.ref_backbone(frame, obj_mask, self.ref_states)
        return features

    def initialize_memory(self, frame: torch.Tensor, obj_mask: torch.Tensor, f3: torch.Tensor):
        """
        Initialize memory at t=0.
        frame: [B, 5, H, W]
        obj_mask: [B, N, H, W] (Binary masks per object)
        """
        self.reset_memory()

        v16 = self._extract_ref_feats(frame, obj_mask)

        v16 = v16.unsqueeze(3)

        self.total_value = v16
        self.values = self.total_value

        self.k16  = self.bottleneck(f3).unsqueeze(2)

    def update_memory(self, frame: torch.Tensor, obj_mask: torch.Tensor):
        """
        Add a new reference frame (usually from previous prediction).
        frame: [B, 5, H, W]
        obj_mask: [B, N, H, W]
        """
        if self.total_value is None:
            raise RuntimeError("Memory not initialized. Call initialize_memory first.")

        v16 = self._extract_ref_feats(frame, obj_mask)
        self.total_value = torch.cat([self.total_value, v16.unsqueeze(3)], dim=3)
        self.values = self.total_value

    def forward(self, features: List[torch.Tensor], val=False):
        """
        Process current frame features, update Key memory, run CSFM, return Ematch_t.
        features: [f1, f2, f3] from seg_backbone. f3=features[-1] is stride 16.
        Returns: 
           enc_mem: [B, N, C, H, W]
        """
        f16_raw = features[-1]
        f16 = self.bottleneck(f16_raw)
        if not val:
            t = self.total_value.shape[3]
            idx_list = list(range(t))
            index = idx_list
            if t > 3:
                idx_list = list(range(1, t - 1))
                random.shuffle(idx_list)
                index = [0] + idx_list[:1] + [t - 1]
            self.values = self.total_value[:, :, :, index]
        else:
            self.values = self.total_value[:, :, :, ::4]
            index = list(range(self.total_value.shape[3]))[::4]

        k16 = self.k16[:, :, index]
        enc_mem = self.transformer(f16, k16, self.values)
        self.k16 = torch.cat([self.k16, f16.unsqueeze(2)], dim=2)

        HW, BN, C = enc_mem.shape
        B, N_obj, _, _, _, _ = self.values.shape
        H = int(HW**0.5)
        W = H

        enc_mem = enc_mem.permute(1, 2, 0).contiguous().view(BN, C, H, W)

        enc_mem = enc_mem.view(B, N_obj, C, H, W)

        return enc_mem
