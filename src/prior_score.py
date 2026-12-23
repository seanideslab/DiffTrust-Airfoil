"""
prior_score.py — 以條件擴散模型的去噪重建誤差衡量「設計是否落在訓練分佈內」
放置位置：src/prior_score.py

分數 s(X) = 平均_{t∈ts, k=1..K} ‖x̂₀(√ᾱ_t·x₀ + √(1−ᾱ_t)·ε_k, t, v) − x₀‖² / (2N)
  x₀ 為標準化座標，v 為設計條件（與取樣相同的正規化）；ε_k 固定（共用隨機數），所以分數是確定的。
分數越大，表示模型越難從加噪版本還原這個形狀，即越偏離訓練分佈。
"""
import os, sys
import numpy as np
import torch


class PriorScore:
    def __init__(self, config, ckpt, Re, CL_star, alpha=5.0, ts=(100, 300), K=4, seed=0):
        root = os.getcwd()
        if root not in sys.path:
            sys.path.insert(0, root)
        import scripts.run_experiments as RE
        self.cfg, self.smp, self.sched, self.dev = RE.load(config, ckpt)
        smp = self.smp
        v_phys = torch.tensor([[np.log10(Re), CL_star, alpha]], dtype=torch.float32, device=self.dev)
        if smp.v_range is not None:
            vmin = torch.as_tensor(smp.v_range[0], dtype=torch.float32, device=self.dev)
            vmax = torch.as_tensor(smp.v_range[1], dtype=torch.float32, device=self.dev)
            v_phys = (v_phys - vmin) / (vmax - vmin + 1e-8)
        self.v = v_phys.repeat(K, 1)
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.eps = torch.randn(len(ts), K, 2, smp.N, generator=g).to(self.dev)
        self.ts = list(ts)
        self.ab = [float(self.sched.abar(torch.tensor(t))) for t in self.ts]

    @torch.no_grad()
    def __call__(self, X):
        x0 = torch.as_tensor(self.smp.std(np.asarray(X)), dtype=torch.float32, device=self.dev)[None]
        err = 0.0
        for j, (t, ab) in enumerate(zip(self.ts, self.ab)):
            xt = ab ** 0.5 * x0 + (1 - ab) ** 0.5 * self.eps[j]
            x0h = self.smp._predict_x0(xt, t, self.v)
            err += float(((x0h - x0) ** 2).mean())
        return err / len(self.ts)
