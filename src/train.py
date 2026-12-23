"""
兩階段訓練（0729 稿 §2.4）。可真續訓、固定 seed、每 epoch 記 log、定期存 checkpoint。

用法：
  # 一鍵跑完兩階段（跑完 Phase1 自動接 Phase2，最常用）
  python -m src.train --config configs/config.yaml --phase all
  # 只跑 Phase1（幾何）
  python -m src.train --config configs/config.yaml --phase 1
  # 只跑 Phase2（接 Phase1 的 ema 權重，加氣動）
  python -m src.train --config configs/config.yaml --phase 2
  # 斷點續訓（會自動從 checkpoints/phaseX_last.pt 的下一個 epoch 接續，CSV 不覆寫）
  python -m src.train --config configs/config.yaml --phase all --resume

產出：checkpoints/phaseX_last.pt、checkpoints/phaseX_ema.pt、logs/trainX.csv

續訓說明：
  --resume 會自動尋找該階段的 checkpoints/phaseX_last.pt，連同 optimizer / EMA /
  epoch 一起載回，從「下一個 epoch」接著跑，CSV 以 append 方式續寫（不覆蓋舊紀錄）。
  若該階段的 last.pt 不存在，則視為全新開始。Phase2 全新開始時會自動載入
  Phase1 的 ema 權重作為初始化。
"""
from __future__ import annotations
import argparse, copy, csv, os, time
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from .model import build_model
from .diffusion import DDPMSchedule, denoising_loss
from .geometry import cosine_x
from . import losses as L

CKPT_DIR = "checkpoints"
LOG_DIR = "logs"


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, m in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(m, alpha=1 - self.decay)
        for s, m in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(m)

    def load_shadow(self, state_dict):
        self.shadow.load_state_dict(state_dict)


def load_dataset(cfg, device):
    d = np.load(os.path.join(cfg["dataset"]["out_dir"], "dataset.npz"), allow_pickle=True)
    X = torch.tensor(d["X"], dtype=torch.float32)
    v = torch.tensor(d["v"], dtype=torch.float32)
    mu, sig = float(d["mu_d"]), float(d["sigma_d"])
    Xstd = (X - mu) / sig                     # 標準化
    # 條件正規化（component-wise）。優先用資料集存的 v_min/v_max（S6 寫入），
    # 舊資料集沒有則就地由 v 推得，兩者數值一致。
    if "v_min" in d.files and "v_max" in d.files:
        vmin = torch.tensor(d["v_min"], dtype=torch.float32)
        vmax = torch.tensor(d["v_max"], dtype=torch.float32)
    else:
        vmin, vmax = v.amin(0), v.amax(0)
    vn = (v - vmin) / (vmax - vmin + 1e-8)
    return TensorDataset(Xstd, vn), (mu, sig), (vmin, vmax)


def cosine_lr(step, total, base):
    return 0.5 * base * (1 + np.cos(np.pi * step / max(1, total)))


def _ckpt_path(phase, tag):
    return os.path.join(CKPT_DIR, f"phase{phase}_{tag}.pt")


def _save_ckpt(phase, model, ema, opt, epoch, cfg, v_range=None, norm=None):
    """存完整訓練狀態，供真續訓用。v_range 一併存入，供取樣時還原條件正規化。"""
    vr = None
    if v_range is not None:
        vr = [v_range[0].detach().cpu().tolist(), v_range[1].detach().cpu().tolist()]
    payload = {"model": model.state_dict(),
               "ema": ema.shadow.state_dict(),
               "opt": opt.state_dict(),
               "epoch": epoch, "cfg": cfg, "v_range": vr, "norm": norm}
    torch.save(payload, _ckpt_path(phase, "last"))
    # ema 單獨再存一份（取樣/實驗只需要這個）
    torch.save({"model": ema.shadow.state_dict(), "epoch": epoch, "cfg": cfg,
                "v_range": vr, "norm": norm}, _ckpt_path(phase, "ema"))


def run(cfg, phase, resume):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(cfg["seed"])
    ds, (mu, sig), (vmin, vmax) = load_dataset(cfg, dev)
    v_range = (vmin.to(dev), vmax.to(dev))        # 供 aero_losses 反正規化條件向量
    pc = cfg["train"][f"phase{phase}"]
    e0, e1 = pc["epochs"]
    bs = pc["batch_size"]
    dl = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True,
                    num_workers=2, pin_memory=(dev == "cuda"))

    model = build_model(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=pc["lr"])
    ema = EMA(model, cfg["train"]["ema_decay"])
    sched = DDPMSchedule(cfg["diffusion"]["T"], device=dev)
    null_v = torch.zeros(cfg["condition"]["dim"], device=dev)
    gamma = cfg["diffusion"]["min_snr_gamma"]
    p_drop = cfg["cfg"]["p_drop"]

    os.makedirs(CKPT_DIR, exist_ok=True); os.makedirs(LOG_DIR, exist_ok=True)

    # ---- 決定起始 epoch 與初始權重 ----
    start_epoch = e0
    last_path = _ckpt_path(phase, "last")
    resumed = False
    if resume and os.path.exists(last_path):
        # weights_only=False：checkpoint 內嵌 cfg（含 numpy 純量），且為本程式自存、可信
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        if "ema" in ck: ema.load_shadow(ck["ema"])
        if "opt" in ck:
            try: opt.load_state_dict(ck["opt"])
            except Exception: print("[train] optimizer state 不相容，改用新 optimizer")
        start_epoch = int(ck["epoch"]) + 1      # 從下一個 epoch 接續
        resumed = True
        print(f"[train] 續訓 Phase{phase}：從 epoch {start_epoch} 接續（checkpoint 停在 {ck['epoch']}）")
        if start_epoch > e1:
            print(f"[train] Phase{phase} 已完成（{ck['epoch']} >= {e1}），略過。")
            return
    elif phase == 2:
        # Phase2 全新開始 -> 以 Phase1 的 ema 權重初始化
        p1_ema = _ckpt_path(1, "ema")
        if os.path.exists(p1_ema):
            model.load_state_dict(torch.load(p1_ema, map_location=dev, weights_only=False)["model"])
            ema.shadow.load_state_dict(model.state_dict())
            print(f"[train] Phase2 以 Phase1 ema 權重初始化（{p1_ema}）")
        else:
            print("[train][警告] 找不到 Phase1 ema checkpoint，Phase2 將從隨機權重開始。")

    # ---- CSV：續訓用 append，不覆寫 ----
    log_path = os.path.join(LOG_DIR, f"train{phase}.csv")
    new_log = not (resumed and os.path.exists(log_path))
    logf = open(log_path, "a" if resumed else "w", newline="")
    wr = csv.writer(logf)
    if new_log:
        header = ["epoch", "loss", "L_dn", "L_geo", "lr", "sec"]
        if phase == 2:
            header += ["L_aero", "conv_rate", "CL_err"]
        wr.writerow(header); logf.flush()

    total_epochs = e1 - e0 + 1
    for epoch in range(start_epoch, e1 + 1):
        ei = epoch - e0                          # 以階段起始為基準算 lr/ramp
        model.train()
        lr = cosine_lr(ei, total_epochs, pc["lr"])
        for pg in opt.param_groups:
            pg["lr"] = lr
        t0 = time.time()
        agg = {"loss": 0, "L_dn": 0, "L_geo": 0, "L_aero": 0,
               "conv": 0, "clerr": 0, "nb": 0}
        for Xstd, vn in dl:
            Xstd, vn = Xstd.to(dev), vn.to(dev)
            l_dn = denoising_loss(model, sched, Xstd, vn, gamma, p_drop, null_v)
            with torch.no_grad():
                t_small = torch.ones(Xstd.shape[0], device=dev, dtype=torch.long)
                xt = sched.q_sample(Xstd, t_small, torch.randn_like(Xstd))
            x0_pred = model(xt, t_small, vn)
            X_phys = x0_pred * sig + mu
            gl = L.geo_losses(X_phys, cfg)
            if phase == 1:
                pg_ = L.psi_g(epoch, pc["geo_ramp_epochs"])
                L_geo = pg_ * (pc["w_g"] * gl["L_g"] + pc["w_t"] * gl["L_t"]
                               + pc["w_l"] * gl["L_l"] + pc["w_c"] * gl["L_c"])
                loss = l_dn + L_geo
                L_aero_v = 0.0; info = {}
            else:
                L_geo = (pc["w_g"] * gl["L_g"] + pc["w_t"] * gl["L_t"]
                         + pc["w_l"] * gl["L_l"] + pc["w_c"] * gl["L_c"])
                if epoch > e0 + pc["warmup_epochs"]:
                    L_aero, info = L.aero_losses(X_phys, vn, cfg, v_range=v_range)
                    psi = L.psi_p(epoch, cfg, info["CL_err_mean"])
                    loss = l_dn + L_geo + psi * pc["w_q"] * L_aero
                    L_aero_v = float(L_aero)
                else:
                    loss = l_dn + L_geo; L_aero_v = 0.0; info = {"conv_rate": 0, "CL_err_mean": 0}
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); ema.update(model)
            agg["loss"] += float(loss); agg["L_dn"] += float(l_dn)
            agg["L_geo"] += float(L_geo); agg["L_aero"] += L_aero_v
            agg["conv"] += info.get("conv_rate", 0); agg["clerr"] += info.get("CL_err_mean", 0)
            agg["nb"] += 1
        nb = max(1, agg["nb"]); sec = time.time() - t0
        row = [epoch, agg["loss"]/nb, agg["L_dn"]/nb, agg["L_geo"]/nb, lr, round(sec, 1)]
        if phase == 2:
            row += [agg["L_aero"]/nb, agg["conv"]/nb, agg["clerr"]/nb]
        wr.writerow(row); logf.flush()
        if epoch % 50 == 0 or epoch == e1:
            print(f"[P{phase}] epoch {epoch}/{e1} loss={agg['loss']/nb:.4f} "
                  f"L_dn={agg['L_dn']/nb:.4f} L_geo={agg['L_geo']/nb:.4f} "
                  + (f"L_aero={agg['L_aero']/nb:.4f} conv={agg['conv']/nb:.2f} " if phase==2 else "")
                  + f"lr={lr:.2e} {sec:.0f}s")
            _save_ckpt(phase, model, ema, opt, epoch, cfg, v_range, {"mu_d": mu, "sigma_d": sig})
    _save_ckpt(phase, model, ema, opt, e1, cfg, v_range, {"mu_d": mu, "sigma_d": sig})
    logf.close()
    print(f"[P{phase}] done -> {_ckpt_path(phase, 'ema')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", default="all", choices=["1", "2", "all"],
                    help="1 / 2 / all（跑完 Phase1 自動接 Phase2）")
    ap.add_argument("--resume", action="store_true",
                    help="從該階段 checkpoints/phaseX_last.pt 的下一個 epoch 續訓，CSV 不覆寫")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    assert cfg["dataset"]["mu_d"] is not None, "請先回填 mu_d/sigma_d（跑完 stage6）"
    phases = [1, 2] if args.phase == "all" else [int(args.phase)]
    for ph in phases:
        run(cfg, ph, args.resume)


if __name__ == "__main__":
    main()
