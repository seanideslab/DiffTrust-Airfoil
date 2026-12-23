"""
Physics-Guided DPM-Solver++ 2M 取樣器（0729 稿 §3.1-3.5）。
整合六層穩定化、physics-guided prediction update、CFG、SDEdit 熱啟動。

每步嚴格流程（規格 §4.2）：
 1 網路兩次 -> x0_q, x0_u
 2 CFG -> x0_c
 3 L_inf 有限差分梯度 G（Stab-1 步長, Stab-2 獨立201次）
 4 Stab-3 穩定化
 5 Stab-5 ramp Ψ
 6 Stab-6 對齊閘 s_a, λ_i = λ0·Ψ·s_a
 7 physics-guided: x0_g = x0_q - λ_i·σ_t·G̃/‖G̃‖_F
 8 Stab-4 投影 -> x0_p
 9 代入 DPM-Solver++ 更新
"""
from __future__ import annotations
import numpy as np
import torch

from .geometry import cosine_x
from . import aero, stabilization as st


class PhysicsGuidedSampler:
    def __init__(self, model, sched, cfg, device="cpu", v_range=None):
        self.model = model.eval()
        self.sched = sched
        self.cfg = cfg
        self.device = device
        self.N = cfg["dataset"]["N"]
        self.xs = cosine_x(self.N)
        self.T = cfg["diffusion"]["T"]
        self.mu_d = cfg["dataset"]["mu_d"]
        self.sigma_d = cfg["dataset"]["sigma_d"]
        self.s = cfg["stabilization"]
        self.omega = cfg["cfg"]["omega"]
        # 引導步長規則：normalized = 原論文（固定長度正規化梯度步）；secant = 依 C_L 殘差縮放
        self.gstep = cfg["sampler"].get("guidance_step", "normalized")
        assert self.gstep in ("normalized", "secant"), self.gstep
        # 條件正規化範圍 (v_min, v_max)，v=[log10Re, CL*, alpha]。模型訓練時吃的是
        # 正規化到 0–1 的條件，取樣時務必用同一組範圍把 v 正規化後再餵模型，否則
        # 條件錯配、生成不受控。來源：checkpoint 的 v_range（run_experiments 載入後傳入）。
        self.v_range = v_range
        # 六層穩定化開關（消融用）。預設全開。
        # stab1 自適應步長、stab3 梯度穩定化、stab4 幾何投影、
        # stab5 ramp、stab6 動態對齊。(stab2 上下獨立梯度恆內建於梯度計算)
        self.enabled = {"stab1": True, "stab3": True, "stab4": True,
                        "stab5": True, "stab6": True}

    # ---- 座標 <-> 標準化空間 ----
    def destd(self, Xstd):
        return Xstd * self.sigma_d + self.mu_d

    def std(self, X):
        return (X - self.mu_d) / self.sigma_d

    # ---- 網路預測（x0）----
    @torch.no_grad()
    def _predict_x0(self, xt, t_scalar, v):
        t = torch.full((xt.shape[0],), t_scalar, device=self.device, dtype=torch.long)
        return self.model(xt, t, v)

    # ---- L_inf 與 physics 梯度（Stab-1,2 + 式3.13-3.14）----
    def _physics_gradient(self, x0q_std, Re, alpha, CL_star):
        """在物理座標上以有限差分估 dL_inf/dX，L_inf=w_L(C_L-C_L*)^2。"""
        X = self.destd(x0q_std)                        # 2×N 物理座標
        if self.enabled["stab1"]:
            eps = st.stab1_eps(X, self.xs, self.s["s1_sf"], self.s["s1_eps_bounds"])
        else:
            # 停用自適應步長 -> 用固定步長（取邊界下限）
            eps = np.full(self.N, self.s["s1_eps_bounds"][0])
        base = aero.evaluate(X, self.xs, Re, alpha)
        if not base["converged"]:
            return None, base
        L0 = (base["CL"] - CL_star) ** 2
        G = np.zeros_like(X)
        for srf in (0, 1):                             # Stab-2：上下面獨立
            for n in range(self.N):
                Xp = X.copy(); Xp[srf, n] += eps[n]
                r = aero.evaluate(Xp, self.xs, Re, alpha)
                Lp = (r["CL"] - CL_star) ** 2 if r["converged"] else L0
                G[srf, n] = (Lp - L0) / eps[n]
        if self.enabled["stab3"]:
            Gt = st.stab3_stabilize(G, self.s["s3_lowpass_sigma"], self.s["s3_trust_clip"])
        else:
            Gt = G                                     # 停用低通+trust-region
        return Gt, base

    # ---- 主取樣（冷啟動或熱啟動；回傳物理座標翼型）----
    def sample(self, v_raw, n_samples=1, x_init=None, t_start=None, guide=True,
               seed=None, verbose=False, solver=None):
        """
        v_raw: (log10Re, CL*, alpha) 物理條件
        x_init: SDEdit 起點（標準化 2×N），None 則冷啟動純噪聲
        t_start: 熱啟動注入 timestep（None 則 T）
        """
        g = torch.Generator(device=self.device)
        if seed is not None:
            g.manual_seed(seed)
        logRe, CL_star, alpha = v_raw
        Re = 10 ** logRe
        # 物理條件 -> 正規化條件（與訓練一致）。有 v_range 才正規化；
        # 沒有則退回原始量（僅在無統計可用時，會有訓練/取樣錯配風險，發警告）。
        v_phys = torch.tensor([[logRe, CL_star, alpha]], dtype=torch.float32,
                              device=self.device)
        if self.v_range is not None:
            vmin = torch.as_tensor(self.v_range[0], dtype=torch.float32, device=self.device)
            vmax = torch.as_tensor(self.v_range[1], dtype=torch.float32, device=self.device)
            v_model = (v_phys - vmin) / (vmax - vmin + 1e-8)
        else:
            import warnings
            warnings.warn("[sampler] 無 v_range，條件未正規化，可能與訓練錯配；"
                          "請用含 v_range 的 checkpoint。")
            v_model = v_phys
        v = v_model.repeat(n_samples, 1)
        null_v = torch.zeros_like(v)

        # 步程：t 從 t_start 線性遞減到 ~0，取 S 步
        S = self.cfg["sampler"]["steps"]
        t_hi = self.T - 1 if t_start is None else int(t_start)
        ts = np.linspace(t_hi, 0, S + 1).astype(int)

        # 初始 x_T
        if x_init is None:
            xt = torch.randn(n_samples, 2, self.N, generator=g, device=self.device)
        else:
            xt = x_init.to(self.device)

        r_clip = self.cfg["sampler"]["r_clip"]
        # 更新公式：dpmpp2m（預設，論文方法）/ ddim（確定性）/ ddpm（祖先取樣）。
        # 三者共用同一個 x0 預測（含 CFG、物理引導與穩定層），只差在 x_t -> x_{t'} 的更新。
        solver = solver or self.cfg["sampler"].get("solver", "dpmpp2m")
        assert solver in ("dpmpp2m", "ddim", "ddpm"), solver
        lam0 = self.s["lambda0"]
        prev_D = None; prev_h = None

        for i in range(S):
            t_i, t_n = int(ts[i]), int(ts[i + 1])
            # 1 條件/無條件
            x0q = self._predict_x0(xt, t_i, v)
            x0u = self._predict_x0(xt, t_i, null_v)
            # 2 CFG
            x0c = x0u + self.omega * (x0q - x0u)
            x0_use = x0c

            # 3-8 physics guidance（逐樣本，numpy）
            if guide:
                outs = []
                for b in range(n_samples):
                    x0q_np = x0c[b].cpu().numpy()
                    Gt, base = self._physics_gradient(x0q_np, Re, alpha, CL_star)
                    if Gt is None:
                        outs.append(x0c[b].cpu().numpy()); continue
                    psi = st.stab5_psi(t_i, self.T, self.s["s5_kr"], self.s["s5_cr"]) \
                        if self.enabled["stab5"] else 1.0
                    if self.enabled["stab6"]:
                        sa, _ = st.stab6_scale(x0u[b].cpu().numpy(), x0q_np, Gt, self.s)
                    else:
                        sa = 1.0
                    lam_i = lam0 * psi * sa
                    sigma_t = float((1 - self.sched.abar(
                        torch.tensor(t_i))).sqrt())
                    gnorm = np.linalg.norm(Gt) + self.s["eps_div"]
                    proj = (lambda Xp: st.stab4_project(Xp, self.s)) if self.enabled["stab4"] \
                        else (lambda Xp: Xp)
                    step = lam_i * sigma_t * Gt / gnorm          # 正規化梯度步，長度 lam_i*sigma_t
                    x0p = proj(self.destd(x0q_np - step))
                    if self.gstep == "secant":
                        # 依殘差縮放步長：沿同一方向，用割線估計剛好讓 C_L 到 C_L* 的比例 f∈[0,1]。
                        # f=0 等於不引導；f=1 等於原本的正規化步。避免接近目標時仍走滿步而越過。
                        c0 = aero.evaluate(proj(self.destd(x0q_np)), self.xs, Re, alpha)
                        c1 = aero.evaluate(x0p, self.xs, Re, alpha)
                        f = 0.0
                        if c0["converged"] and c1["converged"] and abs(c1["CL"] - c0["CL"]) > 1e-9:
                            f = float(np.clip((CL_star - c0["CL"]) / (c1["CL"] - c0["CL"]), 0.0, 1.0))
                        x0p = proj(self.destd(x0q_np - f * step))
                    outs.append(self.std(x0p))
                x0_use = torch.tensor(np.stack(outs), dtype=torch.float32,
                                      device=self.device)
            else:
                # 不引導也投影（除非消融停用 stab4）
                def _proj(xn):
                    Xp = self.destd(xn)
                    Xp = st.stab4_project(Xp, self.s) if self.enabled["stab4"] else Xp
                    return self.std(Xp)
                outs = [_proj(x0c[b].cpu().numpy()) for b in range(n_samples)]
                x0_use = torch.tensor(np.stack(outs), dtype=torch.float32,
                                      device=self.device)

            # 9 DPM-Solver++ 2M 更新（log-SNR 空間）
            if solver == "dpmpp2m":
                xt = self._dpmpp_update(xt, x0_use, t_i, t_n, i, r_clip,
                                        prev_D_box=lambda: prev_D)
            elif solver == "ddim":
                xt = self._ddim_update(xt, x0_use, t_i, t_n)
            else:
                xt = self._ddpm_update(xt, x0_use, t_i, t_n, g)
            # 更新多步記憶
            ab_i = float(self.sched.abar(torch.tensor(t_i)))
            ab_n = float(self.sched.abar(torch.tensor(max(t_n, 0))))
            lam_cur = np.log(np.sqrt(ab_n) / np.sqrt(1 - ab_n + 1e-12) + 1e-12) - \
                      np.log(np.sqrt(ab_i) / np.sqrt(1 - ab_i + 1e-12) + 1e-12)
            prev_D = x0_use.clone(); prev_h = lam_cur
            self._prev_h = prev_h
            last_x0 = x0_use                       # 記住最後一步的乾淨投影預測
            if verbose:
                print(f"  step {i+1}/{S}  t {t_i}->{t_n}")

        # 最終輸出為最後一步的乾淨 x0 預測（非帶噪的 xt）。正常情況再過一次
        # Stab-4 幾何投影，確保交付翼型 100% 幾何有效（對應論文宣稱）；若消融
        # 停用 Stab-4，則不投影，讓無效幾何如實呈現，消融才有意義。
        final = []
        for b in range(n_samples):
            Xp = self.destd(last_x0[b].cpu().numpy())
            if self.enabled["stab4"]:
                Xp = st.stab4_project(Xp, self.s)
            final.append(Xp)
        return np.stack(final)

    # ---- DDIM 單步（eta=0，確定性）----
    def _ddim_update(self, xt, x0, t_i, t_n):
        ab_i = self.sched.abar(torch.tensor(t_i)).to(self.device)
        ab_n = self.sched.abar(torch.tensor(max(t_n, 0))).to(self.device)
        eps = (xt - ab_i.sqrt() * x0) / (1 - ab_i).clamp_min(1e-12).sqrt()
        return ab_n.sqrt() * x0 + (1 - ab_n).clamp_min(0).sqrt() * eps

    # ---- DDPM 祖先取樣單步：後驗 q(x_{t'} | x_t, x0) 取樣 ----
    def _ddpm_update(self, xt, x0, t_i, t_n, g):
        ab_i = self.sched.abar(torch.tensor(t_i)).to(self.device)
        ab_n = self.sched.abar(torch.tensor(max(t_n, 0))).to(self.device)
        beta = (1 - ab_i / ab_n).clamp(0, 1)
        denom = (1 - ab_i).clamp_min(1e-12)
        mean = ab_n.sqrt() * beta / denom * x0 + (ab_i / ab_n).sqrt() * (1 - ab_n) / denom * xt
        if t_n <= 0:
            return mean
        var = beta * (1 - ab_n) / denom
        noise = torch.randn(xt.shape, generator=g, device=self.device)
        return mean + var.clamp_min(0).sqrt() * noise

    # ---- DPM-Solver++ 2M 單步（式3.2-3.5）----
    def _dpmpp_update(self, xt, x0, t_i, t_n, i, r_clip, prev_D_box):
        ab_i = self.sched.abar(torch.tensor(t_i)).to(self.device)
        ab_n = self.sched.abar(torch.tensor(max(t_n, 0))).to(self.device)
        sig_i = (1 - ab_i).sqrt(); sig_n = (1 - ab_n).sqrt()
        alpha_n = ab_n.sqrt()
        lam_i = torch.log(ab_i.sqrt() / sig_i)
        lam_n = torch.log(alpha_n / (sig_n + 1e-12))
        h = lam_n - lam_i
        prev_D = prev_D_box()
        if i == 0 or prev_D is None:
            # 一階（式3.2）
            x_next = (sig_n / sig_i) * xt - alpha_n * (torch.exp(-h) - 1) * x0
        else:
            # 二階（式3.3-3.5）
            h_prev = torch.tensor(getattr(self, "_prev_h", float(h)),
                                  device=self.device)
            r = torch.clamp(h_prev / (h + 1e-12), r_clip[0], r_clip[1])
            D = (1 + 1 / (2 * r)) * x0 - (1 / (2 * r)) * prev_D
            x_next = (sig_n / sig_i) * xt - alpha_n * (torch.exp(-h) - 1) * D
        return x_next

    # ---- SDEdit 熱啟動注入 timestep（固定或自適應，式3.16-3.17）----
    def warmstart_t0(self, X_ref_phys, Re, alpha, adaptive=True):
        wc = self.cfg["warmstart"]
        if not adaptive:
            return int(wc["fixed_t0_frac"] * self.T)
        a = wc["adaptive"]
        r = aero.evaluate(X_ref_phys, self.xs, Re, alpha)
        CDr = r["CD"] if r["converged"] else a["cd_hi"]
        t_o = a["t_lo_frac"] * self.T; t_h = a["t_hi_frac"] * self.T
        frac = (CDr - a["cd_lo"]) / (a["cd_hi"] - a["cd_lo"])
        t_a = t_o + np.clip(frac, 0, 1) * (t_h - t_o)
        lo, hi = a["t_clip_frac"][0] * self.T, a["t_clip_frac"][1] * self.T
        return int(np.clip(t_a, lo, hi))
