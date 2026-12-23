"""
1D 條件 U-Net（0729 稿 §2.3）。
base channel 64、mult [1,2,4,8]、每層2個 residual block、self-attention bottleneck、
FiLM 條件注入（式2.8）。x0-prediction。目標參數約 18.6M。

輸入 x: (B, 2, N)  上下表面各 N 點
     t: (B,)      diffusion timestep
     v: (B, 3)    條件 [log10Re, CL*, alpha]（已正規化或由 null 置換）
輸出  : (B, 2, N) 預測乾淨翼型 x0
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(c: int) -> int:
    for g in (8, 4, 2, 1):
        if c % g == 0:
            return g
    return 1


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class FiLM(nn.Module):
    """由 (t_emb ⊕ v) 產生每通道 γ,β，調變 h ← h⊙(1+γ)+β（式2.8）。"""
    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        hidden = max(channels, 64)
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, channels * 2),
        )

    def forward(self, h, cond):
        gb = self.net(cond)                      # (B, 2C)
        gamma, beta = gb.chunk(2, dim=-1)
        gamma = gamma[:, :, None]; beta = beta[:, :, None]
        return h * (1 + gamma) + beta


class ResBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(cin), cin)
        self.conv1 = nn.Conv1d(cin, cout, 3, padding=1)
        self.film = FiLM(cond_dim, cout)
        self.norm2 = nn.GroupNorm(_groups(cout), cout)
        self.conv2 = nn.Conv1d(cout, cout, 3, padding=1)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.film(h, cond)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SelfAttention1D(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj = nn.Conv1d(channels, channels, 1)
        self.heads = heads

    def forward(self, x):
        B, C, L = x.shape
        qkv = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, L)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = torch.softmax((q.transpose(-1, -2) @ k) / math.sqrt(C // self.heads), dim=-1)
        out = (v @ attn.transpose(-1, -2)).reshape(B, C, L)
        return x + self.proj(out)


class UNet1D(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        u = cfg["unet"]; cd = cfg["condition"]["dim"]
        base = u["base_channels"]
        mults = u["channel_mult"]
        nrb = u["res_blocks_per_level"]
        t_dim = base * 4
        cond_dim = t_dim + cd
        self.t_dim = t_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.in_conv = nn.Conv1d(2, base, 3, padding=1)

        chs = [base * m for m in mults]           # [64,128,256,512]
        # Encoder
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        cin = base
        self.enc_out_ch = []
        for ci in chs:
            blocks = nn.ModuleList([ResBlock(cin if j == 0 else ci, ci, cond_dim)
                                    for j in range(nrb)])
            self.down_blocks.append(blocks)
            self.enc_out_ch.append(ci)
            self.downsamples.append(nn.Conv1d(ci, ci, 4, stride=2, padding=1))
            cin = ci
        # Bottleneck
        self.mid1 = ResBlock(cin, cin, cond_dim)
        self.attn = SelfAttention1D(cin) if u["attention_bottleneck"] else nn.Identity()
        self.mid2 = ResBlock(cin, cin, cond_dim)
        # Decoder（鏡像 + skip）
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for ci in reversed(chs):
            self.upsamples.append(nn.Upsample(scale_factor=2, mode="nearest"))
            blocks = nn.ModuleList()
            for j in range(nrb):
                in_ch = (cin + ci) if j == 0 else ci
                blocks.append(ResBlock(in_ch, ci, cond_dim))
            self.up_blocks.append(blocks)
            cin = ci
        self.out_norm = nn.GroupNorm(_groups(cin), cin)
        self.out_conv = nn.Conv1d(cin, 2, 3, padding=1)

    def forward(self, x, t, v):
        temb = self.time_mlp(timestep_embedding(t, self.t_dim))
        cond = torch.cat([temb, v], dim=-1)
        h = self.in_conv(x)
        skips = []
        for blocks, ds in zip(self.down_blocks, self.downsamples):
            for b in blocks:
                h = b(h, cond)
            skips.append(h)
            h = ds(h)
        h = self.mid1(h, cond); h = self.attn(h); h = self.mid2(h, cond)
        for blocks, us, skip in zip(self.up_blocks, self.upsamples, reversed(skips)):
            h = us(h)
            # 對齊長度（奇偶）
            if h.shape[-1] != skip.shape[-1]:
                h = F.interpolate(h, size=skip.shape[-1], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            for b in blocks:
                h = b(h, cond)
        return self.out_conv(F.silu(self.out_norm(h)))


def build_model(cfg):
    m = UNet1D(cfg)
    n = sum(p.numel() for p in m.parameters())
    print(f"[model] UNet1D params = {n/1e6:.2f}M (目標 ~{cfg['unet']['target_params_million']}M)")
    return m
