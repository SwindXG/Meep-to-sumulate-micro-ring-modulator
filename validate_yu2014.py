#!/usr/bin/env python3
"""
validate_yu2014.py —— 用 Yu et al., Opt. Express 22(12), 15178 (2014) 的微環量測值檢驗載子模型。

  python3 validate_yu2014.py ring2d    本專案的 2D 模型：Meep 只有環的共振場 + effective_from_field（細網格）
  python3 validate_yu2014.py dynamics  dyn_eval 的時域積分 + 論文量到的參數 → 小訊號頻寬，和圖 4 比
  python3 validate_yu2014.py doping    有效摻雜 7e17–1.5e18 的掃描（真實肋形截面）
  python3 validate_yu2014.py design    目前最佳設計（500×220 nm、5e17、0 到 −2 V）換成真實肋形截面的位移
  python3 validate_yu2014.py rib       真實肋形截面（450×220 nm、slab 150 nm）：MPB 向量模態 + 一階微擾
結果寫到 data/validation_yu2014/*.json。兩者的載子模型（空乏寬度、Δn、Δα）都取自主程式。

論文表 1 給的是 λ0（以及較多位數的 ω0）與本徵振幅衰減率 1/τ_l。
半徑：論文 R = 40 µm；位移 Δλ 與 1/τ_l 在彎曲影響小時和半徑無關，所以 2D 用小環。
摻雜：論文只給一個標稱值 1.5e18 cm^-3，這裡假設 NA = ND、接面在波導正中央（論文沒有寫接面位置）。
"""
import contextlib
import io
import json
import os
import sys

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import micro_ring_modulator_meep as M

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "validation_yu2014")
C = 2.99792458e8
N_DOP = 1.5e18
# 偏壓：+ 為逆偏。論文表 1 的 +0.5 V / 0 V / −0.5 V 對應這裡的 −0.5 / 0 / +0.5
TABLE = {-0.5: dict(w0=1219.3671e12, g=26.63e9), 0.0: dict(w0=1219.3565e12, g=25.273e9),
         0.5: dict(w0=1219.3497e12, g=24.198e9)}


def measured(v1, v2):
    """v1 → v2（逆偏增加）的共振位移 (pm) 與 1/τ_l 變化 (1e9/s)。"""
    a, b = TABLE[v1], TABLE[v2]
    lam = 2 * np.pi * C / a["w0"]
    return lam * (a["w0"] - b["w0"]) / a["w0"] * 1e12, (b["g"] - a["g"]) / 1e9


def phys_between(v1, v2, model, n=N_DOP, w=0.45):
    """主程式的載子物理，改成從偏壓 v1 到 v2 的新增空乏層（v1 可為小的順偏，仍用空乏近似）。"""
    r = dict(M.pn_carrier_physics(dict(M.PARAMS, NA=n, ND=n, V_REV=max(v2, 0.0), W=w, INDEX_MODEL=model)))
    for tag, v in (("off", v1), ("on", v2)):
        s = np.sqrt((r["vbi_V"] + v) / r["vbi_V"])
        r[f"xp_{tag}_um"] = r[f"xn_{tag}_um"] = float(0.5 * r["w_off_um"] * s)
    return r


def ring2d(R=4.0, res=20):
    import fast_eval as F
    p = dict(M.PARAMS, R=R, W=0.45, W_BUS=0.30, GAP=0.5, NA=N_DOP, ND=N_DOP, V_REV=0.5, RESOLUTION=res,
             WVL_MIN=1.525, WVL_MAX=1.565)
    p = M.resolve_pn_params(p)
    f1, f2 = 1 / p["WVL_MAX"], 1 / p["WVL_MIN"]
    fc, fw = (f1 + f2) / 2, f2 - f1
    off = M.si_medium(p["N_SI"], 0.0, p["ALPHA_DOPE"])
    m0 = F._measure(p, off, False, fc, fw)[0]
    lam, Q = m0[0], m0[1]
    main, _, note, fields, _ = F._measure(p, off, False, fc, fw, lam_hint_um=lam, field_wvl_um=lam)
    # 程式把 Δn_eff 加到整個環上再量位移；量一次換算係數 dλ/dΔn_eff
    dn = 2e-4
    m1 = F._measure(p, M.si_medium(p["N_SI"], dn, p["ALPHA_DOPE"]), False, fc, fw, lam_hint_um=lam)[0]
    slope = (m1[0] - lam) / dn * 1e6                     # pm 每單位 Δn_eff
    bus_y = M.cell_geometry(p)[0]
    w0 = 2 * np.pi * C / (lam * 1e-6)
    out = dict(kind="ring2d", R=R, res=res, lam0_nm=lam * 1e3, Q_i=Q, g_l=w0 / (2 * Q) / 1e9,
               alpha_cm=p["ALPHA_DOPE"], slope_pm=slope, note=note)
    for sub in (False, True):
        for model in ("drude", "soref"):
            for v1, v2 in ((-0.5, 0.0), (0.0, 0.5)):
                q = dict(p, EFF_SUBGRID=sub)
                e = M.effective_from_field(q, *fields, lam, phys_between(v1, v2, model), bus_y)
                # α 每變 1，Q_i 的倒數等比例變（Q_i 完全由 α 決定，彎曲輻射另計）
                out[f"{model}_{'fine' if sub else 'grid'}_{v1:+.1f}to{v2:+.1f}"] = dict(
                    dn_eff=e["dn_eff"], shift_pm=e["dn_eff"] * slope,
                    dg=e["dalpha_eff_cm"] / p["ALPHA_DOPE"] * out["g_l"])
    return out


def rib(res=64, h=0.22, slab=0.15, w=0.45, d_contact=0.5, n_dop=N_DOP, pairs=((-0.5, 0.0), (0.0, 0.5))):
    import meep as mp
    from meep import mpb
    n_si, n_ox, lam = 3.476, 1.444, 1.545861
    sx, sy = 5.0, 2.0
    ms = mpb.ModeSolver(
        geometry_lattice=mp.Lattice(size=mp.Vector3(sx, sy)), resolution=res, num_bands=1,
        default_material=mp.Medium(index=n_ox),
        geometry=[mp.Block(size=mp.Vector3(mp.inf, slab), center=mp.Vector3(0, -h / 2 + slab / 2),
                           material=mp.Medium(index=n_si)),
                  mp.Block(size=mp.Vector3(w, h), center=mp.Vector3(), material=mp.Medium(index=n_si))])
    k = ms.find_k(mp.NO_PARITY, 1 / lam, 1, 1, mp.Vector3(0, 0, 1), 1e-5, 2.7 / lam, 1.5 / lam, 3.4 / lam)[0]
    ng = 1 / ms.compute_one_group_velocity_component(mp.Vector3(0, 0, 1), 1)
    e = np.squeeze(np.asarray(ms.get_efield(1, bloch_phase=False)))
    eps = np.squeeze(np.asarray(ms.get_epsilon()))
    e2 = (np.abs(e) ** 2).sum(-1)
    nx, ny = eps.shape
    x = (np.arange(nx) - nx / 2) * sx / nx
    y = (np.arange(ny) - ny / 2) * sy / ny
    si = eps > (n_si ** 2 + n_ox ** 2) / 2
    tot = (eps * e2).sum() * (x[1] - x[0])
    prof = (n_si * e2 * si).sum(1) / tot                 # 每 µm：n|E|²（矽內）/ ∬ε|E|²
    xf = np.arange(-2.0, 2.0, 1e-4) + 5e-5
    pf = np.interp(xf, x, prof) * 1e-4
    ex = (np.abs(e[..., 0]) ** 2).sum() / e2.sum()
    # 檢查微擾式：∑ n|E|²/∬ε|E|² 應等於 (dn_eff/dn_si)/n_g（直接改矽折射率重算 n_eff）
    d = 1e-2
    for g in ms.geometry:
        g.material = mp.Medium(index=n_si + d)
    k2 = ms.find_k(mp.NO_PARITY, 1 / lam, 1, 1, mp.Vector3(0, 0, 1), 1e-6, k, 1.5 / lam, 3.4 / lam)[0]
    out = dict(kind="rib", res=res, w=w, slab=slab, n_eff=k * lam, n_g=ng, frac_Ex=float(ex), n_dop=n_dop,
               check_perturb=float(prof.sum() * (x[1] - x[0])), check_direct=float((k2 - k) * lam / d / ng))
    for model in ("drude", "soref"):
        base = phys_between(0.0, pairs[-1][1], model, n_dop, w)
        # 0 V 的本徵損耗：肋 + 兩側 slab（到接觸區為止）的載子，扣掉空乏區，再加 2 dB/cm 側壁散射
        car = np.abs(xf) < w / 2 + d_contact
        ac = np.where(xf < -base["xp_off_um"], base["a_h_full_cm"], 0) + np.where(xf > base["xn_off_um"], base["a_e_full_cm"], 0)
        g = C / 2 * ((ac * car * pf).sum() + M.PARAMS["ALPHA_SIDEWALL_DBCM"] / 4.343 / ng) * 100 / 1e9
        out[f"{model}_g_l"] = float(g)
        for v1, v2 in pairs:
            r = phys_between(v1, v2, model, n_dop, w)
            P = (xf < -r["xp_off_um"]) & (xf >= -r["xp_on_um"])
            N = (xf > r["xn_off_um"]) & (xf <= r["xn_on_um"])
            out[f"{model}_{v1:+.1f}to{v2:+.1f}"] = dict(
                shift_pm=float(lam * 1e6 * ((P * r["dn_h_layer"] + N * r["dn_e_layer"]) * pf).sum()),
                dg=float(C / 2 * ((P * r["dalpha_h_layer_cm"] + N * r["dalpha_e_layer_cm"]) * pf).sum() * 100 / 1e9))
    return out



def dynamics():
    """把論文量到的 Q、調變係數與等效電路代入 dyn_eval 的時域積分，算小訊號 3 dB 頻寬，和圖 4 的量測比。"""
    import dyn_eval as D
    w0, g_l, g_e = 1219.3565, 25.273e-3, 21.989e-3              # rad/ps、1/ps

    class PaperRing:                                            # 介面同 dyn_eval.Ring，電壓相依取論文的線性係數
        gam_e = g_e

        def lam_res(self, v):
            return 2 * np.pi * D.C_NM_PS / (w0 - 17.35e-3 * np.asarray(v))

        def gam_i(self, v):
            return g_l - 2.432e-3 * np.asarray(v)

    def h_el(f):                                                # 接面電壓 / 訊號源電壓（論文式 2–4）
        jw = 2j * np.pi * f * 1e9
        c0, c1, c2, r1, r2 = 20e-15, 170e-15, 400e-15, 75.0, 1500.0
        z = 1 / (jw * c0 + 1 / (r1 + 1 / (jw * c1)) + 1 / (r2 + 1 / (jw * c2)))
        return abs(z / (z + 50) / (1 + jw * r1 * c1))

    paper = {-95: (15.1, 13), -35: (6.2, 6.1), -15: (5, 5.6), 35: (6.9, 6.4), 75: (14.2, 14.4), 105: (21, 19.5)}
    dl = np.array(sorted(paper), float)
    lam_L = 2 * np.pi * D.C_NM_PS / w0 + dl * 1e-3
    fs = np.geomspace(0.3, 50, 45)
    amp = []
    for f in fs:
        per = 1e3 / f
        n = int(max(400, np.ceil(per / 0.25)))
        dt = per / n
        settle = int(np.ceil(400 / per))
        t = np.arange((settle + 1) * n) * dt
        T = D.simulate(PaperRing(), lam_L, 0.02 * np.cos(2 * np.pi * t / per), dt)[-n:]
        c = (T * np.exp(-2j * np.pi * np.arange(n) / n)[:, None]).mean(0)
        amp.append(np.abs(c) * h_el(f))
    db = 20 * np.log10(np.array(amp) / amp[0])
    out = {}
    for i, d in enumerate(dl):
        k = int(np.argmax(db[:, i] < -3))
        f3 = np.interp(3, -db[k - 1:k + 1, i], fs[k - 1:k + 1])
        out[f"{d:+.0f}pm"] = dict(ours=float(f3), paper_model=paper[int(d)][0], paper_measured=paper[int(d)][1],
                                  peak_dB=float(db[:, i].max()))
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    step = sys.argv[1]
    res = int(sys.argv[2]) if len(sys.argv) > 2 else (20 if step == "ring2d" else 64)
    if step == "dynamics":
        r = dynamics()
        print(json.dumps(r, indent=1))
        json.dump(r, open(os.path.join(OUT, "dynamics.json"), "w"), indent=1)
        sys.exit()
    if step == "doping":                                        # 有效摻雜低於標稱值時的結果（含接觸區距離的影響）
        r = {}
        for n in (7e17, 8e17, 9e17, 1e18, 1.2e18, 1.5e18):
            for dc in (0.2, 0.5, 1.0):
                o = rib(res=32, n_dop=n, d_contact=dc, pairs=((-0.5, 0.5),))
                r[f"{n:.1e}_{dc}"] = dict(g_l=o["drude_g_l"], dg=o["drude_-0.5to+0.5"]["dg"],
                                          drude_pm=o["drude_-0.5to+0.5"]["shift_pm"], soref_pm=o["soref_-0.5to+0.5"]["shift_pm"])
        json.dump(r, open(os.path.join(OUT, "rib_doping_scan.json"), "w"), indent=1)
        sys.exit()
    if step == "design":                                        # 目前最佳設計換成真實肋形（slab 90 nm）
        r = rib(res=res, slab=0.09, w=0.5, d_contact=1.0, n_dop=5e17, pairs=((0.0, 2.0),))
        print(json.dumps(r, indent=1))
        json.dump(r, open(os.path.join(OUT, "design_rib.json"), "w"), indent=1)
        sys.exit()
    r = ring2d(res=res) if step == "ring2d" else rib(res=res)
    r["measured"] = {f"{a:+.1f}to{b:+.1f}": dict(zip(("shift_pm", "dg"), measured(a, b)))
                     for a, b in ((-0.5, 0.0), (0.0, 0.5))}
    with open(os.path.join(OUT, f"{step}_res{res}.json"), "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=1)
    print(json.dumps(r, ensure_ascii=False, indent=1))
