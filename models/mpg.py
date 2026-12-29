import torch
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, dropout=0.1, act="gelu"):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)
        if act == "gelu":
            self.act = nn.GELU()
        elif act == "silu":
            self.act = nn.SiLU()
        else:
            raise ValueError(f"Unknown act: {act}")

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = 32
    if channels % groups != 0:
        groups = 8
    if channels % groups != 0:
        groups = 4
    return nn.GroupNorm(groups, channels)


class MPG(nn.Module):
    """
    Equivalent to MAP (Memory-Aware Prompting) module in the paper.
    """
    def __init__(
        self,
        embed_dim=256,
        num_tokens=3,
        num_heads=8,
        dropout=0.1,
        attn_dropout=0.1,
        mlp_ratio=4.0,
        act="gelu",
        out_proj=True,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.embed_dim = embed_dim

        self.match_query = nn.Embedding(num_tokens, embed_dim)

        self.f3_proj = nn.Conv2d(1024, embed_dim, kernel_size=1, bias=False)
        self.f3_proj_norm = _group_norm(embed_dim)
        self.f3_proj_act = nn.GELU()

        self.cross_attn_f3 = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=attn_dropout, batch_first=True
        )
        self.q_norm_f3 = nn.LayerNorm(embed_dim)
        self.kv_norm_f3 = nn.LayerNorm(embed_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=attn_dropout, batch_first=True
        )
        if num_tokens > 1:
            self.self_attn = nn.MultiheadAttention(
                embed_dim, num_heads, dropout=attn_dropout, batch_first=True
            )
        else:
            self.self_attn = None

        self.q_norm = nn.LayerNorm(embed_dim)
        self.kv_norm = nn.LayerNorm(embed_dim)
        self.ca_norm = nn.LayerNorm(embed_dim)

        self.sa_norm1 = nn.LayerNorm(embed_dim) if num_tokens > 1 else None
        self.sa_norm2 = nn.LayerNorm(embed_dim) if num_tokens > 1 else None

        self.cross_ffn = FeedForward(embed_dim, mlp_ratio=mlp_ratio, dropout=dropout, act=act)
        self.self_ffn = (
            FeedForward(embed_dim, mlp_ratio=mlp_ratio, dropout=dropout, act=act)
            if num_tokens > 1
            else None
        )

        self.drop = nn.Dropout(dropout)

        self.out_proj = nn.Linear(embed_dim, embed_dim) if out_proj else nn.Identity()
        self.out_norm = nn.LayerNorm(embed_dim)

        self.fuse_conv = nn.Sequential(
            nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, bias=False),
            _group_norm(embed_dim),
            nn.GELU(),
        )

    def _build_2d_sincos_pos_embed(self, h, w, device, dtype):
        num_feats = self.embed_dim // 4
        if num_feats == 0:
            return torch.zeros(1, h * w, self.embed_dim, device=device, dtype=dtype)
        y = torch.arange(h, device=device, dtype=torch.float32)
        x = torch.arange(w, device=device, dtype=torch.float32)
        yy = y[:, None].repeat(1, w).reshape(-1)
        xx = x[None, :].repeat(h, 1).reshape(-1)
        omega = torch.arange(num_feats, device=device, dtype=torch.float32)
        omega = 1.0 / (10000 ** (omega / num_feats))
        out_y = yy[:, None] * omega[None, :]
        out_x = xx[:, None] * omega[None, :]
        pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
        if pos.shape[1] < self.embed_dim:
            pad = self.embed_dim - pos.shape[1]
            pos = torch.cat([pos, torch.zeros(pos.shape[0], pad, device=device, dtype=pos.dtype)], dim=1)
        return pos.to(dtype=dtype).unsqueeze(0)

    def forward(self, ematch, f3=None):
        """
        ematch: [B, N, C, H, W]
        Returns: [B, N * num_tokens, C]
        """
        assert ematch.dim() == 5, f"Expected ematch [B,N,C,H,W], got {tuple(ematch.shape)}"
        B, N, C, H, W = ematch.shape
        assert C == self.embed_dim, f"ematch channels must be {self.embed_dim}, got {C}"

        assert f3 is not None, "MPG requires f3 for the f3-only attention stage"
        assert f3.dim() == 4, f"Expected f3 [B,1024,H,W], got {tuple(f3.shape)}"
        assert f3.shape[0] == B, f"Batch mismatch: ematch B={B}, f3 B={f3.shape[0]}"
        assert f3.shape[1] == 1024, f"f3 channels must be 1024 (project backbone), got {f3.shape[1]}"
        assert f3.shape[-2] == H and f3.shape[-1] == W, (
            f"Spatial mismatch: ematch (H,W)=({H},{W}), f3 (H,W)=({f3.shape[-2]},{f3.shape[-1]})"
        )

        f3p_map = self.f3_proj_act(self.f3_proj_norm(self.f3_proj(f3)))
        f3_features = f3p_map.reshape(B, self.embed_dim, H * W).permute(0, 2, 1)
        f3_pos = self._build_2d_sincos_pos_embed(H, W, f3_features.device, f3_features.dtype)
        f3_features = f3_features + f3_pos
        f3_features = f3_features.unsqueeze(1).expand(-1, N, -1, -1).reshape(B * N, H * W, self.embed_dim)

        queries0 = self.match_query.weight.unsqueeze(0).expand(B * N, -1, -1)

        q1 = self.q_norm_f3(queries0)
        kv1 = self.kv_norm_f3(f3_features)
        ca1, _ = self.cross_attn_f3(q1, kv1, kv1, need_weights=False)
        x = queries0 + self.drop(ca1)

        f3p_bn = f3p_map.unsqueeze(1).expand(-1, N, -1, -1, -1)
        fused = torch.cat([ematch, f3p_bn], dim=2)
        fused_flat = fused.reshape(B * N, 2 * self.embed_dim, H, W)
        fused_map = self.fuse_conv(fused_flat).view(B, N, self.embed_dim, H, W)

        features = fused_map.reshape(B * N, self.embed_dim, H * W).permute(0, 2, 1)
        pos = self._build_2d_sincos_pos_embed(H, W, features.device, features.dtype)
        features = features + pos

        q = self.q_norm(x)
        kv = self.kv_norm(features)
        ca_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        x = x + self.drop(ca_out)
        x = x + self.drop(self.cross_ffn(self.ca_norm(x)))

        if self.self_attn is not None:
            sa_in = self.sa_norm1(x)
            sa_out, _ = self.self_attn(sa_in, sa_in, sa_in, need_weights=False)
            x = x + self.drop(sa_out)
            x = x + self.drop(self.self_ffn(self.sa_norm2(x)))

        x = self.out_norm(self.out_proj(x))

        x = x.view(B, N, self.num_tokens, C).reshape(B, N * self.num_tokens, C)
        return x
