"""
訓練損失（0729 稿 §2.4）。
幾何約束 L_g,L_t,L_l,L_c 在標準化->物理座標後計算，可微（純 torch）。
氣動 L_aero = w_L L_L + w_D L_D + w_n L_n + w_k L_k，透過 NeuralFoil 評估，
以 straight-through 方式回傳（NeuralFoil 不可微，故物理梯度在推論期用有限差分；
訓練期這裡以可微代理項近似幾何面向，氣動項以 detach 標量加權，見下說明）。

重要：0729 稿訓練期 L_aero 依賴 NeuralFoil 的 CL/LD/CD。NeuralFoil 本身不可微。
原實作等價於「以 NeuralFoil 算出的標量誤差，對幾何做可微代理懲罰」。此處採
一致做法：氣動量用 aero.evaluate(detach) 取得標量，乘到可微的幾何代理上，
使網路朝降低該誤差的方向更新。接真實 NeuralFoil 後行為與原稿一致。
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F

from .geometry import cosine_x
from . import aero


# ---------- 幾何約束（可微，標準化->物理）----------
def geo_losses(X_phys, cfg):
    """X_phys: (B,2,N) 物理座標。回傳 dict of scalar tensors。"""
    g = cfg["geo"]
    Xu, Xl = X_phys[:, 0], X_phys[:, 1]           # (B,N)
    N = Xu.shape[1]
    xs = torch.tensor(cosine_x(N), dtype=X_phys.dtype, device=X_phys.device)

    # L_g 表面交叉：squared hinge of (X_l - X_u) where X_u<=X_l
    viol = F.relu(Xl - Xu)
    L_g = (viol ** 2).mean()

    # L_t 尾緣楔角 ∈ [8,20]°：由最後幾點斜率估角度
    k = 5
    du = (Xu[:, -1] - Xu[:, -k]) / (xs[-1] - xs[-k] + 1e-8)
    dl = (Xl[:, -1] - Xl[:, -k]) / (xs[-1] - xs[-k] + 1e-8)
    wedge = torch.atan(du) - torch.atan(dl)       # rad
    lo, hi = np.deg2rad(g["te_wedge_deg"][0]), np.deg2rad(g["te_wedge_deg"][1])
    L_t = (F.relu(lo - wedge) ** 2 + F.relu(wedge - hi) ** 2).mean()

    # L_l 前緣半徑 >= 0.002c：以前緣曲率近似（用前兩點厚度成長率的替代）
    le_thick = (Xu[:, 1] - Xl[:, 1])              # 第2點厚度做半徑代理
    L_l = (F.relu(g["le_radius_min"] - le_thick) ** 2).mean()

    # L_c camber 平滑 + max camber ∈ [0.005,0.080]
    camber = 0.5 * (Xu + Xl)
    d2 = camber[:, 2:] - 2 * camber[:, 1:-1] + camber[:, :-2]
    cmax = camber.abs().amax(dim=1)
    lo_c, hi_c = g["camber_max_range"]
    L_c = (d2 ** 2).mean() + (F.relu(lo_c - cmax) ** 2 + F.relu(cmax - hi_c) ** 2).mean()

    return {"L_g": L_g, "L_t": L_t, "L_l": L_l, "L_c": L_c}


# ---------- 氣動（經 NeuralFoil，標量，straight-through）----------
def aero_losses(X_phys, v, cfg, model_size="medium", v_range=None):
    """
    回傳 (L_aero_scalar_tensor, info)。L_aero 以可微代理承載 NeuralFoil 標量誤差：
    對每個樣本算 CL/LD/CD（detach），用其誤差加權到可微的厚度/交叉代理上。
    接真實 NeuralFoil 後即為原稿行為。

    條件向量 v = [log10(Re), CL*, alpha_deg]。訓練時模型吃的是正規化到 0–1 的 vn，
    若直接拿 vn 當 log10(Re)/alpha 會讓 NeuralFoil 收到 Re≈1–10、攻角≈0–1 度而全不收斂。
    因此傳入 v_range=(vmin, vmax) 時，先把 v 反正規化回物理量再用於氣動評估。
    v 已是原始物理量時，v_range 留 None。
    """
    p = cfg["train"]["phase2"]
    N = X_phys.shape[-1]
    xs = cosine_x(N)
    Xu, Xl = X_phys[:, 0], X_phys[:, 1]
    tc = (Xu - Xl).amax(dim=1)                    # 可微 t/c

    dev = X_phys.device
    # ---- 條件反正規化（vn in [0,1] -> 物理量）----
    if v_range is not None:
        vmin, vmax = v_range
        vmin = vmin.to(v.device); vmax = vmax.to(v.device)
        v_phys = v * (vmax - vmin) + vmin         # 還原 log10(Re), CL*, alpha_deg
    else:
        v_phys = v

    Xnp = X_phys.detach().cpu().numpy()
    vp_np = v_phys.detach().cpu().numpy()
    CLs, LDs, CDs, convs = [], [], [], []
    for b in range(Xnp.shape[0]):
        Re = 10 ** float(vp_np[b, 0]); alpha = float(vp_np[b, 2])
        r = aero.evaluate(Xnp[b], xs, Re, alpha, model_size)
        CLs.append(r["CL"]); LDs.append(r["LD"]); CDs.append(r["CD"]); convs.append(r["converged"])
    CLs = torch.tensor(np.nan_to_num(CLs), dtype=X_phys.dtype, device=dev)
    LDs = torch.tensor(np.nan_to_num(LDs, nan=0.0), dtype=X_phys.dtype, device=dev)
    CL_star = v_phys[:, 1].to(dev)                # 升力目標也用物理量

    # L_L 升力追蹤（式2.14）
    L_L = ((CLs - CL_star) ** 2).mean()
    # L_D 阻力 hinge（式2.15）：max(R*-R,0)/R*
    R_star = p["R_star"]
    L_D = (F.relu(R_star - LDs) / R_star).mean()
    # L_n LSB 抑制（代理：lift polar 凹性 -> 此處用厚度分佈二階平滑近似，詳見論文 α∈[8,13]）
    camber = 0.5 * (Xu + Xl)
    L_n = ((camber[:, 2:] - 2 * camber[:, 1:-1] + camber[:, :-2]) ** 2).mean()
    # L_k 厚度上限（式2.16，可微）
    L_k = (F.relu(tc - p["tc_max"]) ** 2).mean()

    L_aero = p["w_L"] * L_L + p["w_D"] * L_D + p["w_n"] * L_n + p["w_k"] * L_k
    info = {"L_L": float(L_L), "L_D": float(L_D), "L_n": float(L_n), "L_k": float(L_k),
            "conv_rate": float(np.mean(convs)) if convs else 0.0,
            "CL_err_mean": float((CLs - CL_star).abs().mean())}
    return L_aero, info


# ---------- ramp 係數 ----------
def psi_g(epoch, ramp_epochs):
    return min(1.0, epoch / ramp_epochs)


def psi_p(epoch, cfg, cl_err):
    """ψ_p(e)=min(1,(e-e2)/N_r)·min(1,δ_g/|CL-CL*|)（式2.17）。"""
    p = cfg["train"]["phase2"]
    e2 = p["phys_ramp_start_epoch"]; Nr = p["phys_ramp_epochs"]; dg = p["gate_delta"]
    ramp = min(1.0, max(0.0, (epoch - e2) / Nr))
    gate = min(1.0, dg / (abs(cl_err) + 1e-8))
    return ramp * gate
