#!/usr/bin/env python3
"""
rib_correct.py —— 用真實肋形截面修正 2D 模型的共振位移與環損耗。

為什麼要修正：2D 俯視模型用有效折射率 2.8 代替矽，看不到光場往上下與 slab 擴散，會高估共振位移
（見 data/validation_yu2014/README.md）；它也沒有 slab，所以看不到小半徑時光從 slab 漏掉的彎曲損耗。

做法
  1. bent_mode.solve 解真實肋形環（含彎曲）的向量模態，得到徑向分布 P(x) = ∫矽 n|E|² dz / ∬ε|E|² dA 與彎曲漏光 Q_bend
     （每種幾何算一次，約 15 秒，存在 data/rib_correct/）。
  2. 載子分布與 Δn、Δα 取自主程式 pn_carrier_physics（INDEX_MODEL、Soref 吸收都沿用），一階微擾：
         Δλ/λ = ∫ Δn(x) P(x) dx          1/τ_l = (c/2)·[ ∫ α(x) P(x) dx + α側壁/n_g ]      Q_i = ω0·τ_l/2
  3. 1/Q_i,總 = 1/Q_i + 1/Q_bend
修正的欄位：shift_nm、Q_i、Q_i_on（與 Q_L、Q_L_on）。Q_e（耦合）仍是 2D 的值，沒有修正。

限制：slab 到接觸區為止與接面同摻雜；接觸區的重摻雜吸收、直波導造成的額外散射都沒有算。

用法
  python3 rib_correct.py bend --R 5 7 --slab 0.09            印出各半徑的彎曲漏光 Q_bend
  python3 rib_correct.py optimize --R 4                      以 Q_e 與摻雜為變數，直接找眼高最大的設計（不需 Meep）
程式中：correct_row(row, geom) 回傳修正後的 row，可直接給 dyn_eval.dynamic_metrics。
"""
import argparse
import contextlib
import csv
import functools
import io
import math
import os

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import micro_ring_modulator_meep as M

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "rib_correct")
C = 2.99792458e8
GEOM = dict(w=0.5, h=0.22, slab=0.05, d_contact=1.0)       # µm；slab 預設 50 nm，要看 90 nm 就傳 0.09


@functools.lru_cache(maxsize=None)
def profile(R, w, h, slab, lam=1.532):
    """肋形環的徑向分布，回傳 (x = r − R, P(x) 每 µm, n_g, Q_bend)。有存檔就直接讀。"""
    path = os.path.join(DIR, f"mode_R{R:g}_w{w:g}_h{h:g}_s{slab:g}_l{lam:g}.npz")
    if not os.path.exists(path):
        import bent_mode
        o = bent_mode.solve(R, w, h, slab, lam)
        os.makedirs(DIR, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, x=o["x"], P=o["P"], ng=o["n_g"], Q=o["Q"], n_eff=o["n_eff"])
        os.replace(tmp, path)
    d = np.load(path)
    return d["x"], d["P"], float(d["ng"]), float(d["Q"])


def rib_values(R, na, nd, vrev, xj=0.0, index_model="drude", lam0_nm=1532.0, w=GEOM["w"], h=GEOM["h"], slab=GEOM["slab"], d_contact=GEOM["d_contact"]):
    """肋形截面在 0 V → vrev 的位移 (nm) 與本徵 Q（不含彎曲）。"""
    x0, P0, ng, qb = profile(R, w, h, slab)
    dx = 1e-4
    x = np.arange(x0[0], x0[-1], dx) + dx / 2
    P = np.interp(x, x0, P0) * dx
    r = M.pn_carrier_physics(dict(M.PARAMS, NA=na, ND=nd, V_REV=vrev, W=w, X_JUNC=xj, INDEX_MODEL=index_model))
    s, inside = x - xj, np.abs(x) < w / 2 + d_contact
    p_lay = inside & (s < -r["xp_off_um"]) & (s >= -r["xp_on_um"])
    n_lay = inside & (s > r["xn_off_um"]) & (s <= r["xn_on_um"])
    a0 = np.where(s < -r["xp_off_um"], r["a_h_full_cm"], 0.0) + np.where(s > r["xn_off_um"], r["a_e_full_cm"], 0.0)
    side = (r["alpha_sidewall_cm"] + M.PARAMS.get("ALPHA_EXTRA", 0.0)) / ng
    w0 = 2 * math.pi * C / (lam0_nm * 1e-9)
    g0 = C / 2 * 100 * ((a0 * inside * P).sum() + side)
    g1 = g0 + C / 2 * 100 * ((p_lay * r["dalpha_h_layer_cm"] + n_lay * r["dalpha_e_layer_cm"]) * P).sum()
    return dict(shift_nm=float(lam0_nm * ((p_lay * r["dn_h_layer"] + n_lay * r["dn_e_layer"]) * P).sum()),
                Q_i=float(w0 / (2 * g0)), Q_i_on=float(w0 / (2 * g1)), n_g=ng, Q_bend=qb)


def correct_row(row, geom=None, bend=True):
    """回傳修正後的新 row；原本的 2D 值留在 *_2d。bend=False 時不計彎曲漏光（只供比較）。"""
    g = dict(GEOM, **(geom or {}))
    if abs(M.PARAMS["W"] - g["w"]) > 1e-9:
        raise ValueError("肋寬與 2D 模擬的 W 不同")
    v = rib_values(float(row["R"]), float(row["NA"]), float(row["ND"]), float(row["V_REV"]), float(row.get("X_JUNC") or 0.0),
                   row.get("INDEX_MODEL") or "drude", float(row["lam0_off_nm"]), **g)
    out = dict(row, shift_nm_2d=row.get("shift_nm"), Q_i_2d=row.get("Q_i"), Q_i_on_2d=row.get("Q_i_on"), Q_bend=v["Q_bend"])
    inv = 1 / v["Q_bend"] if bend else 0.0
    out.update(shift_nm=v["shift_nm"], Q_i=1 / (1 / v["Q_i"] + inv), Q_i_on=1 / (1 / v["Q_i_on"] + inv))
    qe = float(row["Q_e"])
    out.update(Q_L=1 / (1 / out["Q_i"] + 1 / qe), Q_L_on=1 / (1 / out["Q_i_on"] + 1 / qe))
    return out


def static_metrics(row):
    """穩態 ER、IL、OMA（雷射在 |ΔT| 最大處，定義同主程式）。"""
    import dyn_eval as D
    r = D.Ring(row)
    v = float(row["V_REV"])
    fw = r.lam0 / r.QL(0.0)
    lam = np.linspace(r.lam0 - 3 * fw, r.lam_res(v) + 3 * fw, 40001)
    a, b = r.T_static(lam, 0.0), r.T_static(lam, v)
    k = int(np.argmax(np.abs(a - b)))
    hi, lo = max(a[k], b[k]), min(a[k], b[k])
    return 10 * math.log10(hi / lo), -10 * math.log10(hi), hi - lo


def optimize(R, geom=None, vpp=2.0, index_model="drude", dopings=None, ratios=None, **dyn):
    """掃摻雜（NA = ND）與 Q_e/Q_i，回傳每種摻雜 score 最大的設計。Q_e 由 gap 決定，這裡當成自由變數。"""
    import dyn_eval as D
    g = dict(GEOM, **(geom or {}))
    res = []
    for n in dopings or (2e17, 3e17, 4e17, 5e17, 7e17, 1e18, 1.4e18, 2e18):
        base = dict(R=R, NA=n, ND=n, V_REV=vpp, X_JUNC=0.0, lam0_off_nm=1532.0, Q_e=1e4, INDEX_MODEL=index_model)
        c = correct_row(base, g)
        top = None
        for k in ratios or np.geomspace(0.2, 1.6, 13):
            r = dict(c, Q_e=c["Q_i"] * k)
            m = D.dynamic_metrics(r, vpp=vpp, n_laser=161,
                                  rc_params=dict(t_slab_um=g["slab"], h_rib_um=g["h"], w_rib_um=g["w"], d_contact_um=g["d_contact"]), **dyn)
            if m["cons_ok"] and (top is None or m["score"] > top["score"]):
                top = dict(R=R, slab=g["slab"], NA=n, ND=n, shift_pm=c["shift_nm"] * 1e3, Q_bend=c["Q_bend"], Q_i=c["Q_i"], Q_e=r["Q_e"], Q_L=m["QL0"],
                           score=m["score"], ER_dyn_dB=m["ER_dyn_cons_dB"], OMA_dyn=m["OMA_dyn_cons"], IL_dB=m["IL_dyn_cons_dB"],
                           f_RC_ghz=m.get("f_RC_ghz", ""), E_fJ_bit=m.get("E_fJ_bit", ""))
        res.append(top or dict(R=R, slab=g["slab"], NA=n, ND=n, shift_pm=c["shift_nm"] * 1e3, Q_bend=c["Q_bend"], Q_i=c["Q_i"], score=float("nan")))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("bend", "optimize"))
    ap.add_argument("--R", type=float, nargs="+", required=True)
    ap.add_argument("--slab", type=float, default=GEOM["slab"])
    ap.add_argument("--index-model", choices=("drude", "soref"), default="drude")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    for R in a.R:
        if a.step == "bend":
            print(f"R={R:g} slab={a.slab:g}: Q_bend={profile(R, GEOM['w'], GEOM['h'], a.slab)[3]:.3g}", flush=True)
            continue
        for r in optimize(R, dict(slab=a.slab), index_model=a.index_model):
            rows.append(r)
            print(" ".join(f"{k}={v:.4g}" for k, v in r.items() if v != ""), flush=True)
    if a.out and rows:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(max(rows, key=len)))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
