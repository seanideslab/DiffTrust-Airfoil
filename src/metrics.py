"""
評估指標與統計工具（對應論文 Ch4）。
- 幾何有效率、L/D、t/c
- LSB（層流分離泡）分析：用 NeuralFoil 回傳的形狀因子 H
    H < 4 健康；4<=H<~6 警戒；H>=~6 分離/LSB（閾值可調，依論文定義）
- 分佈統計：mean/median/CI/skewness/kurtosis/IQR（供 §4.6.4 / §4.7.4）
"""
from __future__ import annotations
import numpy as np
from scipy import stats as sps

from .geometry import cosine_x, geom_metrics
from . import aero

# LSB 判定門檻（形狀因子 H）；可依論文定義調整
H_HEALTHY = 4.0
H_CAUTION = 6.0


def geometry_valid(X, te_gap_min=1e-4):
    """幾何有效：內部不交叉 + 尾緣間隙達標。"""
    thick = X[0] - X[1]
    interior_ok = np.min(thick[1:-1]) >= -1e-9
    te_ok = (X[0, -1] - X[1, -1]) >= te_gap_min - 1e-9
    return bool(interior_ok and te_ok)


def evaluate_airfoil(X, Re, alpha, want_bl=True):
    """單翼型完整評估（含 H）。回傳 aero.evaluate 的 dict + geom。"""
    N = X.shape[1]; xs = cosine_x(N)
    r = aero.evaluate(X, xs, Re, alpha, want_bl=want_bl)
    g = geom_metrics(X)
    r["tc_max"] = g["tc_max"]; r["camber_max"] = g["camber_max"]
    r["valid"] = geometry_valid(X)
    return r


def lsb_classify(H_profile):
    """回傳 (max_H, regime)；regime ∈ {healthy, caution, separated}。"""
    if H_profile is None or len(H_profile) == 0:
        return np.nan, "unknown"
    mh = float(np.max(H_profile))
    if mh < H_HEALTHY:
        return mh, "healthy"
    if mh < H_CAUTION:
        return mh, "caution"
    return mh, "separated"


def distribution_stats(values):
    """§4.6.4 / §4.7.4 分佈統計。95% CI 用 t 分佈。"""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return {}
    mean = float(np.mean(v)); sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    tcrit = float(sps.t.ppf(0.975, n - 1)) if n > 1 else 0.0
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {
        "n": n, "mean": mean, "median": float(med), "std": sd,
        "ci95_lo": mean - tcrit * se, "ci95_hi": mean + tcrit * se,
        "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
        "min": float(np.min(v)), "max": float(np.max(v)),
        "skewness": float(sps.skew(v)) if n > 2 else 0.0,
        "excess_kurtosis": float(sps.kurtosis(v)) if n > 3 else 0.0,
    }
