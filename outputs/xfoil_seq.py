"""
xfoil_seq.py — 第四章 XFoil 驗證：連續掃角（continuation）程序
放置位置：outputs/xfoil_seq.py（與 xfoil_stab6/ 同層），從專案根目錄執行。

與 xfoil_stab6/rerunxf.py（各角度獨立求解）的唯一差別：改為連續掃角。
其餘條件不變：XFoil 6.99、Re 5e4、Ncrit 9（預設）、ITER 200、Mach 0、自由轉捩。
BL/Cp 解析沿用 rerunxf.py 的做法（H 取表面 DUMP 峰值排除尾流；LSB 取 H>=4 連續區段）。

程序（事先固定，全部 74 個翼型含兩個參考翼型一律套用）：
  A 段（主程序）：同一個 XFoil 階段，alpha 0 -> 11 deg，步距 0.5，每步以前一步解為初值；
                   到 5/7/9/11 deg 時 dump BL 與 Cp。
  B 段（補救）  ：A 段未收斂的目標角，另開新 XFoil 階段，alpha (t-2) -> t，步距 0.25。
  收斂判定      ：該角度出現在 PACC 極曲線檔（XFoil 只寫入收斂點）且數值有限，才算收斂。
  逾時          ：A 段 180 s、B 段 90 s；逾時前已寫入極曲線的收斂點仍採用。

用法（專案根目錄）：
  python outputs/xfoil_seq.py run    --nodes 279      # 主結果
  python outputs/xfoil_seq.py run    --nodes 160      # 敏感度檢查
  python outputs/xfoil_seq.py tables --nodes 279
  python outputs/xfoil_seq.py tables --nodes 160
輸入：outputs/xfoil_stab6/manifest.json（同一批 74 個 .dat，會重新核對 SHA-256）
輸出：outputs/xfoil_seq_N{nodes}/ 底下 raw/ main_profiles/ main_plots/ tables/ settings.json
"""
from pathlib import Path
import sys, os, subprocess, shutil, json, io, hashlib, argparse
import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from src import run_xfoil as xf

HERE = Path(__file__).resolve().parent            # outputs/
SRC_MANIFEST = HERE / 'xfoil_stab6' / 'manifest.json'
IND_PROFILES = HERE / 'xfoil_stab6' / 'main_profiles'   # 各角度獨立求解的結果（對照用）
TARGETS = [5.0, 7.0, 9.0, 11.0]
RE, ITER = 50000, 200
SWEEP_A = [round(a, 3) for a in np.arange(0.0, 11.0 + 1e-9, 0.5)]
def sweep_B(t): return [round(a, 3) for a in np.arange(t - 2.0, t + 1e-9, 0.25)]
TIMEOUT_A, TIMEOUT_B = 180, 90
XFOIL = [str(HERE / 'xfoil_ch4' / 'bin' / 'xfoil.exe')]   # 可用 --xfoil 覆寫
MANIFESTS = [SRC_MANIFEST]   # 可用 --manifest 換成其他批次（如傳統最佳化基準）
OUT_TAG = ''                 # 非主批次時輸出到 xfoil_seq_N<nodes>_<tag>，不覆蓋主結果


def resolve(item):
    """manifest 所列座標檔：先用 file 欄位路徑，找不到才依檔名搜尋；一律核對 SHA-256。"""
    f = Path(item['file'])
    cands = [f if f.is_absolute() else ROOT / f, HERE / 'candidates' / f.name]
    cands += list((HERE / 'candidates').rglob(f.name))
    for p in cands:
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == item['sha256']:
            return p
    raise FileNotFoundError(f"找不到 SHA-256 相符的座標檔：{item['file']}")


def load_manifests():
    m = {}
    for p in MANIFESTS:
        for k, v in json.loads(Path(p).read_text(encoding='utf8')).items():
            assert k not in m, f'manifest 名稱重複：{k}'
            m[k] = v
    return m


def dump(path, v):
    path.write_text(json.dumps(v, ensure_ascii=False, indent=1, allow_nan=False), encoding='utf8')


def tname(t):  # 目標角檔名用整數：bl5 / cp5
    return str(int(round(t)))


def run_session(path, alphas, d, nodes, timeout):
    """跑一個 XFoil 階段（連續掃 alphas），回傳 'ok' / 'timeout' / 'NaN_timeout'。"""
    d.mkdir(parents=True, exist_ok=True)
    if (d / 'done').exists():
        assert (d / 'af.dat').read_bytes() == path.read_bytes(), f'快取座標不符：{d}'
        return (d / 'status').read_text().strip()
    shutil.copyfile(path, d / 'af.dat')
    cmds = ['plop', 'g', '', 'load af.dat', 'ppar', f'n {nodes}', '', '',
            'oper', f'iter {ITER}', f'visc {RE}', 'pacc', 'pol', '']
    for a in alphas:
        cmds.append(f'alfa {a:g}')
        if any(abs(a - t) < 1e-9 for t in TARGETS):
            cmds += [f'dump bl{tname(a)}', f'cpwr cp{tname(a)}']
    cmds += ['pacc', '', 'quit']
    text = '\n'.join(cmds) + '\n'
    (d / 'input').write_text(text)
    kw = {}
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(3)
        kw['creationflags'] = subprocess.CREATE_NO_WINDOW
    status = 'ok'
    with (d / 'log').open('wb') as log:
        try:
            r = subprocess.run(XFOIL, cwd=d, input=text.encode(), stdout=log,
                               stderr=subprocess.STDOUT, timeout=timeout, **kw)
            if r.returncode:
                raise RuntimeError((str(d), r.returncode))
        except subprocess.TimeoutExpired:
            status = 'NaN_timeout' if b'NaN' in (d / 'log').read_bytes() else 'timeout'
    (d / 'status').write_text(status)
    (d / 'done').touch()
    return status


def read_polar(d):
    """回傳 {alpha: (CL, CD, CM)}，只含有限值的收斂點。"""
    p = d / 'pol'
    out = {}
    if not p.exists():
        return out
    for ln in p.read_text(errors='replace').splitlines()[12:]:
        parts = ln.split()
        if len(parts) < 5:
            continue
        try:
            a, cl, cd, _, cm = map(float, parts[:5])
        except ValueError:
            continue
        if np.isfinite([a, cl, cd, cm]).all() and cd > 0:
            out[round(a, 3)] = (cl, cd, cm)
    return out


def parse_target(d, t, nodes, polar):
    """沿用 rerunxf.py 的 BL/Cp 解析。t 不在極曲線或檔案缺 -> None。"""
    key = round(t, 3)
    if key not in polar:
        return None
    blf, cpf = d / f'bl{tname(t)}', d / f'cp{tname(t)}'
    if not (blf.exists() and cpf.exists()):
        return None
    cl, cd, cm = polar[key]
    cp = np.loadtxt(cpf, skiprows=3)
    bl = np.loadtxt(io.StringIO('\n'.join(blf.read_text().splitlines()[1:1 + len(cp)])))
    assert len(cp) == nodes and np.allclose(cp[:, 0], bl[:, 1], atol=.00002), str(d)
    if not (np.isfinite(cp).all() and np.isfinite(bl).all()):
        return None
    x, h = bl[:, 1], bl[:, 7]
    keep = x <= 1
    m = int(np.argmax(np.where(keep, h, -1)))
    le = int(np.argmin(x))
    ends = []; data = {}
    for side, sl in [('upper', slice(le, None, -1)), ('lower', slice(le, None))]:
        xx, hh = x[sl], h[sl]
        data['x_' + side] = xx.tolist()
        data['cp_' + side] = cp[sl, 2].tolist()
        ids = np.flatnonzero((xx <= 1) & (hh >= 4))
        for part in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
            if len(part):
                ends.append(dict(surface=side, start=float(xx[part[0]]), end=float(xx[part[-1]]),
                                 peak=float(max(hh[part])), open_TE=bool(part[-1] == len(xx) - 1)))
    best = max(ends, key=lambda p: p['peak']) if ends else {}
    return dict(converged=True, CL=cl, CD=cd, CM=cm, LD=cl / cd, H_max=float(h[m]),
                x_sep=best.get('start'),
                x_reattach=None if best.get('open_TE') else best.get('end'),
                H_intervals=ends, cp=data,
                Hx=dict(x=x[keep].tolist(), H=h[keep].tolist(), Cf=bl[keep, 6].tolist()))


FAIL = dict(converged=False, H_max=None, x_sep=None, x_reattach=None, cp=None, Hx=None)


def one(path, out, nodes):
    name = path.stem
    raw = out / 'raw' / name
    stA = run_session(path, SWEEP_A, raw / 'A', nodes, TIMEOUT_A)
    polA = read_polar(raw / 'A')
    per = {}
    for t in TARGETS:
        r = parse_target(raw / 'A', t, nodes, polA)
        if r is not None:
            r.update(pass_='A', reason='ok'); per[t] = r; continue
        dB = raw / f'B{tname(t)}'
        stB = run_session(path, sweep_B(t), dB, nodes, TIMEOUT_B)
        r = parse_target(dB, t, nodes, read_polar(dB))
        if r is not None:
            r.update(pass_='B', reason='ok'); per[t] = r; continue
        reason = stB if stB != 'ok' else 'iteration_limit'
        per[t] = dict(FAIL, pass_=None, reason=reason, reason_A=stA)
    valid = [a for a, r in per.items() if r['converged']]
    best = max(valid, key=lambda a: per[a]['LD']) if valid else None
    rec = dict(name=name, protocol='continuation', nodes=nodes,
               xfoil_ok=f'{len(valid)}/4', conv_count=len(valid), best_alpha=best,
               best_LD=per[best]['LD'] if valid else None,
               H_max={a: r['H_max'] for a, r in per.items()},
               H_zone={a: xf.classify(r['H_max']) for a, r in per.items()},
               LSB_xc={a: ([r['x_sep'], r['x_reattach']] if r['x_sep'] is not None else None)
                       for a, r in per.items()},
               pass_by_alpha={a: r['pass_'] for a, r in per.items()},
               sweepA_status=stA,
               polarA=[dict(alpha=a, CL=v[0], CD=v[1], CM=v[2], LD=v[0] / v[1])
                       for a, v in sorted(polA.items())])
    print(f'{name:45s} {rec["xfoil_ok"]}  A={stA:11s} passes={list(rec["pass_by_alpha"].values())}', flush=True)
    if valid:
        xf._plot_airfoil(name, per, str(out / 'main_plots'))
    (out / 'main_profiles').mkdir(exist_ok=True, parents=True)
    dump(out / 'main_profiles' / (name + '.json'), dict(summary=rec, angles=per))


def cmd_run(nodes, workers):
    out = HERE / f'xfoil_seq_N{nodes}{OUT_TAG}'
    out.mkdir(exist_ok=True)
    manifest = load_manifests()
    paths = []
    for name, item in manifest.items():
        paths.append(resolve(item))
    dump(out / 'manifest.json', manifest)
    dump(out / 'settings.json', dict(
        XFoil='6.99 Windows', Re=RE, Ncrit=9, PPAR_N=nodes, ITER=ITER, Mach=0, xtr=[1, 1],
        protocol='continuation', sweepA=dict(start=0.0, end=11.0, step=0.5, timeout_s=TIMEOUT_A),
        sweepB=dict(start='t-2', end='t', step=0.25, timeout_s=TIMEOUT_B),
        targets=TARGETS, convergence='alpha present in PACC polar with finite values'))
    print(f'已核對 {len(paths)} 個輸入（SHA-256 相符），nodes={nodes}', flush=True)
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(workers) as pool:
        for f in [pool.submit(one, p, out, nodes) for p in paths]:
            f.result()


def cmd_tables(nodes):
    """依 xfoil_stab6/reruntables.py 的欄位與表號產表，另加 pass 欄與獨立求解對照表。"""
    import pandas as pd, neuralfoil as nf, aerosandbox as asb
    out = HERE / f'xfoil_seq_N{nodes}{OUT_TAG}'
    T = out / 'tables'; T.mkdir(exist_ok=True)
    keys = ['CL', 'CD', 'CM', 'LD']
    read = lambda p: json.loads(p.read_text(encoding='utf8'))
    manifest = read(out / 'manifest.json')
    rows, groups, summary, compare = [], {}, [], []
    for name, item in manifest.items():
        g = item['group']
        raw = read(out / 'main_profiles' / (name + '.json'))
        rec = raw['summary']; rec['angles'] = {}; rec['selection'] = item
        _, coords = xf.load_dat(resolve(item))
        af = asb.Airfoil(coordinates=coords)
        ind = IND_PROFILES / (name + '.json')
        ind_ok = read(ind)['summary']['conv_count'] if ind.exists() else None
        compare.append(dict(group=g, name=name, independent_ok=ind_ok, continuation_ok=rec['conv_count']))
        for a, r in raw['angles'].items():
            q = nf.get_aero_from_airfoil(airfoil=af, alpha=float(a), Re=RE, model_size='medium')
            n = {k: float(q[k].ravel()[0]) for k in ['CL', 'CD', 'CM', 'analysis_confidence']}
            n['LD'] = n['CL'] / n['CD']
            ok = n['analysis_confidence'] > .3 and n['CD'] > 1e-6
            z = {k: v for k, v in r.items() if k not in ['cp', 'Hx']}
            z.update(NF=n, NF_ok=ok); rec['angles'][a] = z
            row = dict(group=g, name=name, alpha=int(float(a)), ok=r['converged'], pass_=r.get('pass_'),
                       reason=r.get('reason', 'ok'), H_max=r['H_max'], zone=rec['H_zone'][a],
                       sep=r['x_sep'], reattach=r['x_reattach'], NF_ok=ok,
                       confidence=n['analysis_confidence'])
            for k in keys:
                row['XF_' + k] = r.get(k); row['NF_' + k] = n[k]
                row['abs_err_' + k] = abs(n[k] - r[k]) if ok and r['converged'] else None
            rows.append(row)
        groups.setdefault(g, []).append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(T / 'all_angles.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(compare).to_csv(T / 'protocol_comparison.csv', index=False, encoding='utf-8-sig')
    stats = {}
    for g, recs in groups.items():
        d = df[df.group == g]
        info = dict(n=len(recs), total=len(d), converged=int(d.ok.sum()), rate=float(d.ok.mean()),
                    via_A=int((d.pass_ == 'A').sum()), via_B=int((d.pass_ == 'B').sum()),
                    NaN_timeout=int((d.reason == 'NaN_timeout').sum()),
                    timeout=int((d.reason == 'timeout').sum()),
                    iteration_limit=int((d.reason == 'iteration_limit').sum()),
                    pairs=int((d.ok & d.NF_ok).sum()))
        info.update({'ok_' + str(i): sum(r['conv_count'] == i for r in recs) for i in range(5)})
        c = [x for x in compare if x['group'] == g and x['independent_ok'] is not None]
        info['independent_converged'] = sum(x['independent_ok'] for x in c)
        for k in keys:
            v = d['abs_err_' + k].dropna()
            info['MAE_' + k] = float(v.mean()) if len(v) else None
        stats[g] = info; summary.append(dict(group=g, **info))
        recs.sort(key=lambda r: r.get('selection', {}).get('rank', -1))
        print(g, info)
    pd.DataFrame(summary).to_csv(T / 'summary.csv', index=False, encoding='utf-8-sig')
    for g in groups:
        dump(T / (g + '_xfoil.json'), dict(settings=read(out / 'settings.json'), stats=stats[g], airfoils=groups[g]))
    for tab, group, mode in [(11, 'warm_SD7037', 'H'), (12, 'warm_SD7037_fixed', 'LSB'),
                             (13, 'warm_SD7037_adaptive', 'LSB'), (14, 'warm_S1223', 'aero'),
                             (15, 'warm_S1223', 'H'), (17, 'coldstart_stab6off', 'H'),
                             (18, 'coldstart_stab6off', 'LSB'), (22, 'coldstart_stab6on', 'H'),
                             (23, 'coldstart_stab6on', 'LSB')]:
        res = []
        for g in groups:
            if not g.startswith(group) and not (tab in [11, 14, 15] and g == group[5:] + '_reference'):
                continue
            for r in groups[g]:
                b = {k: r[k] for k in ['name', 'xfoil_ok', 'best_LD', 'best_alpha']}
                for a, z in r['angles'].items():
                    b['pass_' + a] = z.get('pass_')
                    if mode == 'H':
                        b['H_' + a] = z['H_max']; b['zone_' + a] = r['H_zone'][a]
                    if mode == 'LSB':
                        for k in ['x_sep', 'x_reattach']:
                            b[k + '_' + a] = z[k]
                        h = max(z.get('H_intervals', []), key=lambda h: h['peak'], default={})
                        b['surface_' + a] = h.get('surface'); b['open_TE_' + a] = h.get('open_TE')
                res.append(b)
        if res:
            t = df[df.group.str.startswith(group) | (df.group == 'S1223_reference')] if mode == 'aero' else pd.DataFrame(res)
            t.to_csv(T / f'Table_4_{tab}.csv', index=False, encoding='utf-8-sig')
    print('->', T)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'tables'])
    ap.add_argument('--nodes', type=int, required=True, choices=[160, 279])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--xfoil', default=None, help='XFoil 執行檔路徑（預設 outputs/xfoil_ch4/bin/xfoil.exe）')
    ap.add_argument('--manifest', nargs='+', default=None,
                    help='改用其他批次的 manifest.json（可多個）；預設為主批次 xfoil_stab6/manifest.json')
    ap.add_argument('--tag', default=None, help='搭配 --manifest：輸出到 xfoil_seq_N<nodes>_<tag>')
    ap.add_argument('--re', type=float, default=None, help='雷諾數（預設 5e4；改變時須搭配 --manifest/--tag）')
    a = ap.parse_args()
    if a.manifest:
        assert a.tag, '用 --manifest 時請給 --tag，避免覆蓋主結果'
        MANIFESTS[:] = [Path(p).resolve() for p in a.manifest]
        OUT_TAG = '_' + a.tag
    if a.re is not None and a.re != RE:
        assert a.manifest, '改 --re 時請搭配 --manifest 與 --tag'
        RE = int(round(a.re))
    if a.xfoil:
        XFOIL[:] = a.xfoil.split()
    cmd_run(a.nodes, a.workers) if a.cmd == 'run' else cmd_tables(a.nodes)
