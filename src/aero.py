"""
NeuralFoil 封裝。所有氣動評估統一經此，確保版本/設定一致。
依 0729 稿：α=5°、Re∈[1e4,1e5]、CST 18 維介面（8 係數/面 + LEM + TE）。

注意：不同 NeuralFoil 版本 API 可能不同；本封裝集中隔離，日後換版只改這裡。
失敗一律回傳 converged=False，呼叫端據此過濾（對應 Stage 6 與 Stab 的「不收斂」判定）。
"""
from __future__ import annotations
import numpy as np

try:
    import neuralfoil as nf
    import aerosandbox as asb
    _HAS_NF = True
except Exception:
    _HAS_NF = False


def _matrix_to_coords(X: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """X(2×N) + 弦向站位 -> NeuralFoil/XFoil 慣用單迴路座標 (TE->上->LE->下->TE)。"""
    upper = np.column_stack([xs, X[0]])
    lower = np.column_stack([xs, X[1]])
    loop = np.vstack([upper[::-1], lower[1:]])
    return loop


def _scalar(out, key, default=np.nan):
    v = out.get(key, default)
    arr = np.ravel(v)
    return float(arr[0]) if arr.size else float(default)


def _collect_bl(out, prefix, nmax=64):
    """把 upper_bl_H_0.. / lower_bl_H_0.. 這類序列欄位收成一維陣列。"""
    vals = []
    i = 0
    while i < nmax:
        k = f"{prefix}_{i}"
        if k not in out:
            break
        vals.append(float(np.ravel(out[k])[0]))
        i += 1
    return np.asarray(vals) if vals else None


def evaluate(X: np.ndarray, xs: np.ndarray, Re: float, alpha_deg: float,
             model_size: str = "medium", want_bl: bool = False):
    """
    回傳 dict：{CL, CD, CM, LD, converged, conf}
    want_bl=True 時另附 {H_upper, H_lower, H_upper_max, H_lower_max}
      —— 形狀因子 H，供 LSB（層流分離泡）分析與論文邊界層段落使用。
    NeuralFoil 本身就回傳 upper_bl_H_* / lower_bl_H_*，不必再另跑 XFoil。
    失敗一律 converged=False。
    """
    if not _HAS_NF:
        return {"CL": np.nan, "CD": np.nan, "CM": np.nan, "LD": np.nan,
                "conf": 0.0, "converged": False, "reason": "neuralfoil_unavailable"}
    try:
        coords = _matrix_to_coords(X, xs)
        af = asb.Airfoil(coordinates=coords)
        out = nf.get_aero_from_airfoil(
            airfoil=af, alpha=alpha_deg, Re=Re, model_size=model_size)
        CL = _scalar(out, "CL"); CD = _scalar(out, "CD"); CM = _scalar(out, "CM")
        conf = _scalar(out, "analysis_confidence", 1.0)
        converged = bool(np.isfinite(CL) and np.isfinite(CD) and CD > 1e-6 and conf > 0.3)
        LD = CL / CD if converged else np.nan
        res = {"CL": CL, "CD": CD, "CM": CM, "LD": LD, "conf": conf,
               "converged": converged}
        if want_bl:
            Hu = _collect_bl(out, "upper_bl_H")
            Hl = _collect_bl(out, "lower_bl_H")
            res["H_upper"] = Hu; res["H_lower"] = Hl
            res["H_upper_max"] = float(np.max(Hu)) if Hu is not None else np.nan
            res["H_lower_max"] = float(np.max(Hl)) if Hl is not None else np.nan
        return res
    except Exception as e:
        return {"CL": np.nan, "CD": np.nan, "CM": np.nan, "LD": np.nan,
                "conf": 0.0, "converged": False, "reason": str(e)[:80]}


def best_ld_over_grid(X, xs, re_range, alpha_range_deg, n_re=5, n_alpha=9,
                      model_size="medium"):
    """Stage 2 用：在 Re×α 網格上取最佳 L/D（任一組合達標即可）。"""
    res, aes = np.geomspace(*re_range, n_re), np.linspace(*alpha_range_deg, n_alpha)
    best = -np.inf
    for Re in res:
        for a in aes:
            r = evaluate(X, xs, Re, a, model_size)
            if r["converged"] and r["LD"] > best:
                best = r["LD"]
    return best
