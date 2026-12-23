"""
DDPM 排程與前向/損失工具（0729 稿 §2.3, §2.10）。
cosine beta schedule、x0-prediction、Min-SNR-γ 加權。
"""
from __future__ import annotations
import torch
import numpy as np


def cosine_alpha_bar(T: int, s: float = 0.008) -> torch.Tensor:
    """Nichol & Dhariwal cosine schedule -> ᾱ_t, t=0..T。"""
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1 + s) * np.pi / 2) ** 2
    abar = f / f[0]
    return abar.clamp(1e-8, 1.0)  # shape (T+1,)


class DDPMSchedule:
    def __init__(self, T: int, device="cpu"):
        self.T = T
        abar = cosine_alpha_bar(T).to(device=device, dtype=torch.float32)  # (T+1,)
        self.alpha_bar = abar
        self.betas = (1 - abar[1:] / abar[:-1]).clamp(1e-8, 0.999)  # (T,)
        self.device = device

    def abar(self, t: torch.Tensor) -> torch.Tensor:
        return self.alpha_bar[t]

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor):
        """前向加噪（式2.6）：x_t = √ᾱ x0 + √(1-ᾱ) ε。"""
        ab = self.alpha_bar[t].view(-1, *([1] * (x0.dim() - 1)))
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def snr(self, t: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bar[t]
        return ab / (1 - ab)

    def min_snr_weight(self, t: torch.Tensor, gamma: float) -> torch.Tensor:
        """Min-SNR-γ：min(SNR,γ)/SNR（式2.10 權重）。"""
        snr = self.snr(t)
        return torch.minimum(snr, torch.full_like(snr, gamma)) / snr


def denoising_loss(model, sched: DDPMSchedule, x0, v, gamma, p_drop, null_v):
    """
    x0-prediction 的 Min-SNR 加權 Frobenius 損失。
    v: 條件 (B,3)；以 p_drop 隨機置換為 null_v（CFG 訓練）。
    """
    B = x0.shape[0]
    device = x0.device
    t = torch.randint(1, sched.T + 1, (B,), device=device)
    noise = torch.randn_like(x0)
    xt = sched.q_sample(x0, t, noise)
    # CFG dropout
    vin = v.clone()
    mask = torch.rand(B, device=device) < p_drop
    vin[mask] = null_v.to(device)
    x0_pred = model(xt, t, vin)
    w = sched.min_snr_weight(t, gamma).view(-1, *([1] * (x0.dim() - 1)))
    per = ((x0 - x0_pred) ** 2).flatten(1).sum(1, keepdim=True)  # Frobenius^2
    loss = (w.flatten(1) * per).mean()
    return loss
