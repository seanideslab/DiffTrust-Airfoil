"""
六層穩定化架構（0729 稿 §3.3）。純 numpy，作用於單一翼型 X(2×N)。
每層都是獨立函式，便於消融（抽掉任一層 -> 幾何有效率應掉回 0%）。

Stab-1 自適應有限差分步長   (式3.6)
Stab-2 上下面獨立梯度        (式3.14, 201次評估，在 sampler 中呼叫)
Stab-3 低通+trust-region clip
Stab-4 幾何投影              (式3.7-3.8)
Stab-5 sigmoid ramp         (式3.9)
Stab-6 動態對齊              (式3.10-3.12)
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter


# ---------- Stab-1：自適應有限差分步長（式3.6）----------
def stab1_eps(X, xs, sf, eps_bounds):
    eps_o, eps_h = eps_bounds
    N = X.shape[1]
    dy = np.abs(X[0] - X[1])                    # 局部表面間隙 d^y
    dx = np.empty(N); dx[:-1] = np.diff(xs); dx[-1] = dx[-2]   # 弦向間距 d^x
    eps = np.minimum(eps_h, np.maximum(eps_o, sf * np.maximum(dy, dx * 0.1)))
    return eps                                  # (N,)


# ---------- Stab-3：低通 + trust-region clip ----------
def stab3_stabilize(G, lowpass_sigma, trust_clip):
    Gs = np.empty_like(G)
    Gs[0] = gaussian_filter1d(G[0], lowpass_sigma)
    Gs[1] = gaussian_filter1d(G[1], lowpass_sigma)
    return np.clip(Gs, -trust_clip, trust_clip)


# ---------- Stab-4：幾何投影（式3.7-3.8）----------
def _enforce_noncross(X, dm):
    """表面不交叉：midpoint 須在更新前先算（0729 稿修正點）。可重入。"""
    cross = X[0] < X[1] + dm
    if np.any(cross):
        m = (X[0] + X[1]) / 2.0
        idx = np.where(cross)[0]
        X[0, idx] = m[idx] + dm / 2
        X[1, idx] = m[idx] - dm / 2
    return X


def _enforce_te_gap(X, dm):
    de = X[0, -1] - X[1, -1]
    if de < dm:
        adj = (dm - de) / 2
        X[0, -1] += adj; X[1, -1] -= adj
    return X


def stab4_project(X, cfg_s):
    X = X.copy()
    dm = cfg_s["s4_te_gap_min"]
    N = X.shape[1]
    # (a) 尾緣最小間隙
    X = _enforce_te_gap(X, dm)
    # (b) 表面不交叉
    X = _enforce_noncross(X, dm)
    # (c) Savitzky-Golay 平滑（兩面獨立），平滑後還原端點
    w = cfg_s["s4_savgol_window"]; p = cfg_s["s4_savgol_polyorder"]
    if N >= w:
        le_u, te_u, le_l, te_l = X[0, 0], X[0, -1], X[1, 0], X[1, -1]
        X[0] = savgol_filter(X[0], w, p)
        X[1] = savgol_filter(X[1], w, p)
        X[0, 0], X[0, -1], X[1, 0], X[1, -1] = le_u, te_u, le_l, te_l
    # (d) 平滑可能重新引入微小交叉：再驗不交叉 + 尾緣（原稿只驗尾緣，此處補強不交叉）
    X = _enforce_noncross(X, dm)
    X = _enforce_te_gap(X, dm)
    return X


# ---------- Stab-5：sigmoid ramp（式3.9）----------
def stab5_psi(t, T, kr, cr):
    pi_t = 1.0 - t / T
    return 1.0 / (1.0 + np.exp(-kr * (pi_t - cr)))


# ---------- Stab-6：動態對齊（式3.10-3.12）----------
def stab6_scale(x0_u, x0_q, g, cfg_s):
    d_m = (x0_u - x0_q).ravel()
    gv = g.ravel()
    eps = cfg_s["eps_div"]
    rho = float(d_m @ (-gv) / (np.linalg.norm(d_m) * np.linalg.norm(gv) + eps))
    rho = np.clip(rho, -1, 1)
    ka, so, sh = cfg_s["s6_ka"], cfg_s["s6_s_min"], cfg_s["s6_s_max"]
    sa = so + (sh - so) * (1.0 / (1.0 + np.exp(-ka * rho)))
    return sa, rho
