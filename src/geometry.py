"""
翼型幾何工具：UIUC 讀取、cosine 重取樣、CST 參數化與擬合。
依 0729 稿 §2.2。所有常數由 config 傳入，本模組不硬編。
"""
from __future__ import annotations
import numpy as np
from math import comb


# ---------------------------------------------------------------
# cosine spacing  (式 2.4)
# ---------------------------------------------------------------
def cosine_x(N: int) -> np.ndarray:
    n = np.arange(N)
    return 0.5 * (1.0 - np.cos(n * np.pi / (N - 1)))


# ---------------------------------------------------------------
# UIUC .dat 讀取。UIUC 有兩種格式：Selig（單迴路，TE->上->LE->下->TE）
# 與 Lednicer（兩段點數行）。此函式自動判別，回傳 (x, y) 原始點。
# ---------------------------------------------------------------
def read_uiuc_dat(path: str):
    with open(path, "r", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    coords = []
    header_skipped = False
    for ln in lines:
        parts = ln.replace(",", " ").split()
        if len(parts) < 2:
            header_skipped = True
            continue
        try:
            x, y = float(parts[0]), float(parts[1])
        except ValueError:
            header_skipped = True
            continue
        # Lednicer 的「點數行」如 "61. 61."：x,y 都遠大於 1
        if x > 1.5 and y > 1.5:
            continue
        coords.append((x, y))
    if not coords:
        return None
    return np.asarray(coords, dtype=float)


# ---------------------------------------------------------------
# 把原始點分成上下表面，重取樣到共用 cosine 弦向站位。
# 回傳 X ∈ R^{2×N}（第0列上表面、第1列下表面），失敗回 None。
# ---------------------------------------------------------------
def to_surface_matrix(coords: np.ndarray, N: int):
    if coords is None or len(coords) < 10:
        return None
    x = coords[:, 0]
    y = coords[:, 1]
    # 正規化弦長到 [0,1]
    x0, x1 = x.min(), x.max()
    if x1 - x0 < 1e-6:
        return None
    x = (x - x0) / (x1 - x0)
    # 以最小 x（前緣）為界分上下
    le = int(np.argmin(x))
    xu, yu = x[: le + 1][::-1], y[: le + 1][::-1]   # 前緣->後緣
    xl, yl = x[le:], y[le:]                          # 前緣->後緣
    if len(xu) < 3 or len(xl) < 3:
        return None
    xs = cosine_x(N)
    # 單調化後內插
    def interp(xa, ya):
        order = np.argsort(xa)
        xa, ya = xa[order], ya[order]
        xa, idx = np.unique(xa, return_index=True)
        ya = ya[idx]
        return np.interp(xs, xa, ya)
    Yu = interp(xu, yu)
    Yl = interp(xl, yl)
    # 確保上>=下（容忍微小）；明顯反了就交換
    if np.mean(Yu) < np.mean(Yl):
        Yu, Yl = Yl, Yu
    return np.vstack([Yu, Yl])


# ---------------------------------------------------------------
# CST（Class-Shape Transformation），式 2.1–2.3
# C(x)=x^0.5 (1-x);  S(x)=Σ w_i C(n,i) x^i (1-x)^{n-i}
# ---------------------------------------------------------------
def _bernstein(n: int, x: np.ndarray) -> np.ndarray:
    # 回傳 shape (len(x), n+1)：每個基底
    B = np.zeros((len(x), n + 1))
    for i in range(n + 1):
        B[:, i] = comb(n, i) * x**i * (1 - x) ** (n - i)
    return B


def cst_fit_surface(x: np.ndarray, y: np.ndarray, nc: int):
    """最小二乘擬合單一表面，回傳 w ∈ R^{nc}。"""
    n = nc - 1
    C = np.sqrt(np.clip(x, 0, 1)) * (1 - x)
    B = _bernstein(n, x)              # (len,x nc)
    A = B * C[:, None]               # y ≈ A @ w
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    return w


def cst_eval_surface(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    n = len(w) - 1
    C = np.sqrt(np.clip(x, 0, 1)) * (1 - x)
    B = _bernstein(n, x)
    return (B @ w) * C


def cst_fit_matrix(X: np.ndarray, N: int, nc: int):
    """對 X(2×N) 上下面各擬合 CST，回傳 (w_u, w_l) 與重建矩陣與最大誤差。"""
    xs = cosine_x(N)
    w_u = cst_fit_surface(xs, X[0], nc)
    w_l = cst_fit_surface(xs, X[1], nc)
    Xr = np.vstack([cst_eval_surface(xs, w_u), cst_eval_surface(xs, w_l)])
    err = float(np.max(np.abs(Xr - X)))
    return (w_u, w_l), Xr, err


def cst_to_matrix(w_u, w_l, N: int) -> np.ndarray:
    xs = cosine_x(N)
    return np.vstack([cst_eval_surface(xs, w_u), cst_eval_surface(xs, w_l)])


# ---------------------------------------------------------------
# 幾何量：最大厚度 t/c、最大 camber、前緣 gap、尾緣 gap
# ---------------------------------------------------------------
def geom_metrics(X: np.ndarray):
    thickness = X[0] - X[1]
    camber = 0.5 * (X[0] + X[1])
    # 前緣點上下表面本就交於一點（厚度=0），尾緣可能閉合；判定表面交叉
    # 只看「內部點」，排除首尾端點，否則每個正常翼型都會被誤判為交叉。
    interior = thickness[1:-1] if len(thickness) > 2 else thickness
    return {
        "tc_max": float(np.max(thickness)),
        "camber_max": float(np.max(np.abs(camber))),
        "te_gap": float(X[0, -1] - X[1, -1]),
        "le_gap": float(X[0, 0] - X[1, 0]),
        "min_thickness": float(np.min(thickness)),              # 含端點（通常=0）
        "min_interior_thickness": float(np.min(interior)),       # 排除首尾，用於交叉判定
    }
