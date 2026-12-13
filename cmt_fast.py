#!/usr/bin/env python3
"""
cmt_fast.py —— 微環調變器「理論快算」：Meep 校準 + 耦合模態理論（CMT）+ 載子物理，毫秒內算出一個設計的 ER 等指標
=====================================================================================================
用途：Meep 完整評估一個點要 30~50 分鐘，無法產生機器學習需要的大量資料。這個模組用少量 Meep 點校準後，
      用理論公式算大量設計點；Meep 的完整點留作真值與測試集。

模型（全部是 2D 代理模型的結果，W_BUS = 0.30 單模直波導）：
  1. 耦合：K(R, gap) = A(R)·exp(-gap/d(R))，A、d 由 run_kgap / run_kgap_R 的實測擬合（指數衰減，R=2.5 已驗證）。
  2. 損耗：環的總基線吸收 α = 摻雜吸收（平板模態場加權）+ 側壁 + 額外，直接用主程式的 pn_carrier_physics，
           ε_OFF = α·L，L = 2πR；ON 的吸收是 α + Δα_eff（下限 0），ε_ON = (α + Δα_eff)·L。
  3. 調變：Δn_eff、Δα_eff 以平板模態做場加權（不需要 Meep 場），再乘「Meep 實場 / 平板估計」的校準比值；
           共振位移 Δλ = λ0·Δn_eff/ng。
  4. 光譜：單通道 all-pass 環 T = (a² - 2at·cosδ + t²)/(1 - 2at·cosδ + a²t²)，δ = 2π·Δλ/FSR，FSR = λ0²/(ng·L)，
           a = exp(-ε/2)，t = sqrt(1-K)；ON 曲線 = 損耗改成 ε_ON 並平移 Δλ。
  5. 指標：雷射放在 |T_on - T_off| 最大處（與主程式 modulator_metrics 相同），ER = 10log10(亮/暗)，IL = -10log10(亮)；
           另有 tuning pm/V、相位效率 rad/V、VπL（與主程式 phase_efficiency 相同定義）。

子命令（用法）：
  python cmt_fast.py selftest                       用 R=2.5 已有的 Meep 點檢驗快算，並印出載子物理校準比值
  python cmt_fast.py fit LOG...                     由 check_eigenmode_ring 的 log 擬合 K(R,gap) 與 ng，寫入 cmt_calib.json
  python cmt_fast.py predict --R 2.5 --gap 0.4      預測單點（可加 --na --nd --vrev --xjunc --sidewall --alpha-extra）
  python cmt_fast.py best --R 2.5 3 4 5             各 R 找 ER 最大的 gap
  python cmt_fast.py validate CSV...                拿 sweep_resolution_gap 的 CSV（Meep 完整點）與預測比對

限制（很重要）：
  - K(R, gap) 只在有校準的 R 上可信；R 在校準範圍外只做外插並印警告。目前只有 R=2.5 有實測。
  - 載子物理用平板模態近似，校準比值只在預設摻雜、R=2.5 驗證過；改摻雜或 R 很小時要用 Meep 完整點重新驗證。
  - 群折射率 ng=2.9 是假設值（R=2.5）；fit 會用 run_kgap_R 量到的 FSR 更新。
  - 沒有考慮第二組共振、耦合器額外損耗、色散；只有一個共振附近的單通道 CMT。
需要的環境：numpy。selftest/predict/best 要用主程式的載子物理，會匯入 micro_ring_modulator_meep（需要 meep；沒有 meep 時
            程式會用空殼模組代替，因為載子物理只用 numpy）。
"""
import argparse
import json
import os
import re
import sys
import types
import numpy as np

CALIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmt_calib.json")

# ---- 預設校準（R = 2.5，W_BUS = 0.30，解析度 20；來源：scripts/run_kgap.sh 與 scripts/run_gap_er.sh 的實測，2026-12-12）----
DEFAULT_CALIB = {
    "lam0_nm": {"2.5": 1531.9, "4": 1531.25},         # 各 R 的共振位置 (nm)
    "ng": {"2.5": 2.9, "4": 2.9},                     # 各 R 的群折射率；2.9 為假設值（R=4 的 ng 沒有實測，窗口放不下兩個共振）
    # K = A·exp(-gap/d)；由 gap 0.25~0.55 七點的「半高寬 + 最低穿透率」聯合擬合（2026-12-12，cmt 聯合擬合，殘差均方根 0.008）。
    # 只用半高寬扣損耗得到的 A=1.398、d=0.068 會讓接近臨界耦合的 Tmin 偏深（預測 0.0157，Meep 實測 0.021），ER 因此高估約 2 dB。
    # R=4（run_kgap_R，2026-12-12，5 個 gap 聯合擬合，殘差 0.4%）：A=2.223、d=0.0652；A 比 R=2.5 大 1.30 倍 ≈ √(4/2.5)=1.26（K ∝ √R）。
    # R=3（殘差 0.14，A=2.54 比 R=4 還大）與 R=5（殘差 0.40）單通道模型對不上，原因未明，故不納入校準；R=3 只能由 2.5~4 內插，不可信。
    "K": {"2.5": {"A": 1.717, "d": 0.0654}, "4": {"A": 2.223, "d": 0.0652}},
    "alpha_cal_cm": 0.061,                            # 聯合擬合得到的額外有效損耗 (cm^-1)，吸收「半高寬法 K」與 Tmin 的小不一致；
                                                      # 只有 R=2.5 一組資料，不是物理損耗；R=3/4/5 的資料來了要重擬
    "pn_ratio": {"dn": 0.946, "da": 0.945},           # Meep 實場 / 平板估計（selftest 算出：6.77e-5/7.155e-5、-0.483/-0.511）
}


# ============================================================
# 1. 校準檔的讀寫與內插
# ============================================================
def load_calib():
    """讀 cmt_calib.json；不存在就用 DEFAULT_CALIB。"""
    if os.path.exists(CALIB_PATH):
        with open(CALIB_PATH, encoding="utf-8") as f:
            return json.load(f)
    return json.loads(json.dumps(DEFAULT_CALIB))      # 深拷貝


def _interp(table, R, key=None):
    """
    在有校準的半徑之間線性內插（table 是 {"2.5": 值或 dict}）；超出範圍就取最近端並印警告。
    key 不是 None 時，值是 dict，取 dict[key]。
    """
    Rs = np.array(sorted(float(k) for k in table))
    vals = np.array([table[f"{r:g}"][key] if key else table[f"{r:g}"] for r in Rs], float)
    if R < Rs.min() - 1e-9 or R > Rs.max() + 1e-9:
        print(f"[警告] R = {R} 超出已校準範圍 {Rs.min():g}~{Rs.max():g} µm，取最近端的值（結果不可信）", file=sys.stderr)
    return float(np.interp(R, Rs, vals))


# ============================================================
# 2. 載子物理（沿用主程式；平板模態場加權）
# ============================================================
def _import_main():
    """匯入主程式；沒有 meep 時放一個空殼（載子物理只用 numpy，不會呼叫 Meep）。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import meep  # noqa: F401
    except ImportError:
        sys.modules["meep"] = types.ModuleType("meep")
    import matplotlib
    matplotlib.use("Agg")
    import micro_ring_modulator_meep as mrm
    return mrm


def pn_effective(R, over=None, with_ratio=True):
    """
    回傳 dict：alpha_total_cm（OFF 總基線吸收）、dn_eff、dalpha_eff_cm（平板估計 × 校準比值）。
    over = 覆寫主程式 PARAMS 的參數（NA、ND、V_REV、X_JUNC、ALPHA_SIDEWALL_DBCM、ALPHA_EXTRA、W、GAMMA_Y…）。
    """
    mrm = _import_main()
    p = dict(mrm.PARAMS, R=R, **(over or {}))
    p = mrm.resolve_pn_params(p)                       # ALPHA_DOPE = 摻雜（場加權）+ 側壁 + 額外
    phys = mrm.pn_carrier_physics(p)
    half = p["W"] / 2
    xs = np.linspace(-(half + p.get("EFF_MARGIN", 0.3)), half + p.get("EFF_MARGIN", 0.3), 4001)   # 徑向位置 (µm)
    e2 = mrm.slab_te_profile(p["W"], p["N_SI"], p["N_CLAD"], p["LAMBDA_PHYS_UM"], xs)             # 平板模態 |E|²
    r = R + xs
    rj = R + p.get("X_JUNC", 0.0)
    in_si = np.abs(xs) <= half                         # 只有矽內有載子
    p_layer = (r >= rj - phys["xp_on_um"]) & (r < rj - phys["xp_off_um"]) & in_si   # p 側新增空乏層
    n_layer = (r > rj + phys["xn_off_um"]) & (r <= rj + phys["xn_on_um"]) & in_si    # n 側新增空乏層
    gy = p.get("GAMMA_Y", 1.0)
    dn_c = gy * (np.where(p_layer, phys["dn_h_layer"], 0.0) + np.where(n_layer, phys["dn_e_layer"], 0.0))
    da_c = gy * (np.where(p_layer, phys["dalpha_h_layer_cm"], 0.0) + np.where(n_layer, phys["dalpha_e_layer_cm"], 0.0))
    dn_eff, da_eff = float(np.sum(dn_c * e2) / np.sum(e2)), float(np.sum(da_c * e2) / np.sum(e2))
    ratio = load_calib().get("pn_ratio", {"dn": 1.0, "da": 1.0}) if with_ratio else {"dn": 1.0, "da": 1.0}
    return dict(alpha_total_cm=float(p["ALPHA_DOPE"]), dn_eff=dn_eff * ratio["dn"], dalpha_eff_cm=da_eff * ratio["da"],
                dn_eff_slab=dn_eff, dalpha_eff_slab=da_eff, V_REV=p["V_REV"])


# ============================================================
# 3. 單通道 all-pass 環與調變指標
# ============================================================
def transmission(dev_nm, K, eps, fsr_nm):
    """離共振 dev_nm（nm）處的功率穿透率；K = 功率耦合係數，eps = α·L 單圈功率損耗。"""
    d = 2 * np.pi * np.asarray(dev_nm, float) / fsr_nm
    a, t = np.exp(-eps / 2), np.sqrt(1 - K)
    return (a * a - 2 * a * t * np.cos(d) + t * t) / (1 - 2 * a * t * np.cos(d) + a * a * t * t)


def predict(R, gap, over=None, calib=None, pn=None):
    """
    預測一個設計點，回傳 dict（ER_dB、IL_dB、Q、fwhm_nm、shift_nm、tuning_pm_per_V、phase_eff_rad_per_V、VpiL_Vcm …）。
    over = 覆寫主程式參數（見 pn_effective）；pn = 事先算好的 pn_effective 結果（掃描很多 gap 時重用，省時間）。
    """
    calib = calib or load_calib()
    A, d = _interp(calib["K"], R, "A"), _interp(calib["K"], R, "d")
    ng, lam0 = _interp(calib["ng"], R), _interp(calib["lam0_nm"], R)
    K = A * np.exp(-gap / d)                                        # 功率耦合係數
    pn = pn or pn_effective(R, over)
    L_um = 2 * np.pi * R
    fsr = lam0 ** 2 / (ng * L_um * 1e3)                             # FSR (nm)
    a_cal = calib.get("alpha_cal_cm", 0.0)                          # 校準用的額外有效損耗 (cm^-1)
    eps_off = (pn["alpha_total_cm"] + a_cal) * L_um * 1e-4          # OFF 單圈損耗
    eps_on = max(pn["alpha_total_cm"] + a_cal + pn["dalpha_eff_cm"], 0.0) * L_um * 1e-4   # ON（吸收下限 0）
    shift = lam0 * pn["dn_eff"] / ng                                # 共振位移 (nm)
    fwhm = (K + eps_off) * fsr / (2 * np.pi)                        # 半高寬 (nm)（小 K、小 ε 的近似）
    span = max(10 * fwhm, 4 * abs(shift), 0.2)
    x = np.linspace(-span, span, 40001)                             # 偏離 OFF 共振的波長 (nm)
    t_off, t_on = transmission(x, K, eps_off, fsr), transmission(x - shift, K, eps_on, fsr)
    k = int(np.argmax(np.abs(t_on - t_off)))                        # 雷射放在 |T_on-T_off| 最大處
    bright, dark = max(t_on[k], t_off[k]), min(t_on[k], t_off[k])
    dphi = 2 * np.pi * shift / fsr                                  # 單圈相位變化 (rad)
    v = pn["V_REV"]
    return dict(R=R, gap=gap, K=float(K), fsr_nm=float(fsr), eps_off=float(eps_off), fwhm_nm=float(fwhm),
                Q=float(lam0 / fwhm), Tmin_off=float(transmission(0.0, K, eps_off, fsr)),
                shift_nm=float(shift), tuning_pm_per_V=float(shift * 1e3 / v) if v > 0 else float("nan"),
                phase_eff_rad_per_V=float(dphi / v) if v > 0 else float("nan"),
                VpiL_Vcm=float(v * L_um * 1e-4 * np.pi / abs(dphi)) if (v > 0 and dphi != 0) else float("nan"),
                ER_dB=float(10 * np.log10(bright / max(dark, 1e-12))), IL_dB=float(-10 * np.log10(max(bright, 1e-12))),
                lam_L_offset_nm=float(x[k]))


# ============================================================
# 4. 由 Meep 的 log 擬合 K(R, gap) 與 ng
# ============================================================
def parse_log(path):
    """
    解析 check_eigenmode_ring 的 log。回傳 dict(R, gap, K, lam0, fwhm, tmin, alpha, ng) 或 None（缺必要欄位）。
    K 是「半高寬 − 施加損耗」那一行（用假設 ng=2.9 算的，僅供參考）；fit 用 fwhm、tmin、alpha 重新聯合擬合。
    ng 取「ng（由 FSR 實測）」（沒有就 None）。
    """
    txt = open(path, encoding="utf-8", errors="ignore").read()
    m = re.search(r"R=([0-9.]+), gap=([0-9.]+).*?總吸收 ([0-9.]+) cm\^-1", txt)
    k = re.search(r"K（半高寬 − 施加損耗）= (-?[0-9.]+)；λ0 = ([0-9.]+) nm；半高寬 = ([0-9.]+) nm；共振點最低穿透率 = ([0-9.]+)", txt)
    if not (m and k):
        return None
    g = re.search(r"ng（由 FSR 實測）= ([0-9.]+)", txt)
    return dict(R=float(m.group(1)), gap=float(m.group(2)), alpha=float(m.group(3)), K=float(k.group(1)),
                lam0=float(k.group(2)), fwhm=float(k.group(3)), tmin=float(k.group(4)),
                ng=float(g.group(1)) if g else None)


def fit_logs(paths):
    """
    把 log 依 R 分組，對每個 R 聯合擬合 K = A·exp(-gap/d)：同時要求「半高寬」與「共振點最低穿透率」吻合
    （殘差都用相對誤差；Tmin 的分母下限 0.05，避免太深的點主導）。
    FSR 用該 R 實測的 ng（沒有實測就沿用校準檔的 ng）。額外損耗用校準檔的 alpha_cal_cm（固定，不重擬）。
    每個 R 至少 3 個 gap 才擬合；寫入 cmt_calib.json。
    """
    from scipy.optimize import least_squares
    rows = [r for r in (parse_log(p) for p in paths) if r]
    calib = load_calib()
    a_cal = calib.get("alpha_cal_cm", 0.0)
    for R in sorted({r["R"] for r in rows}):
        pts = [r for r in rows if r["R"] == R]
        key = f"{R:g}"
        ngs = [r["ng"] for r in pts if r["ng"]]
        if ngs:
            calib["ng"][key] = float(np.mean(ngs))                  # 實測 ng 的平均
        ng = calib["ng"].get(key, 2.9)
        lam0 = float(np.mean([r["lam0"] for r in pts]))
        calib["lam0_nm"][key] = lam0
        if len(pts) < 3:
            print(f"R = {R:g}：只有 {len(pts)} 個 gap，K(gap) 不擬合（至少 3 個）；已更新 λ0 = {lam0:.2f}、ng = {ng:.3f}")
            continue
        L_cm = 2 * np.pi * R * 1e-4
        fsr = lam0 ** 2 / (ng * 2 * np.pi * R * 1e3)                # FSR (nm)
        g = np.array([r["gap"] for r in pts]); fw = np.array([r["fwhm"] for r in pts]); tm = np.array([r["tmin"] for r in pts])
        eps = np.array([(r["alpha"] + a_cal) * L_cm for r in pts])  # 各點單圈損耗

        def resid(th):
            K = np.exp(th[0] - g / th[1])
            a_, t_ = np.exp(-eps / 2), np.sqrt(1 - K)
            f_pred = (K + eps) * fsr / (2 * np.pi)
            t_pred = (a_ - t_) ** 2 / (1 - a_ * t_) ** 2
            return np.r_[(f_pred - fw) / fw, (t_pred - tm) / np.maximum(tm, 0.05)]

        k0 = np.array([max(r["K"], 1e-4) for r in pts])
        sl, ic = np.polyfit(g, np.log(k0), 1)                       # 初值：用 log 裡的 K 做線性擬合
        x0 = [ic, -1 / sl] if (sl < 0 and 0.02 < -1 / sl < 0.3) else [np.log(1.5), 0.066]   # 初值不合理就用 R=2.5 的典型值
        sol = least_squares(resid, x0, bounds=([-5, 0.02], [5, 0.3]))   # d 限制在 0.02~0.3 µm，避免發散
        calib["K"][key] = {"A": float(np.exp(sol.x[0])), "d": float(sol.x[1])}
        print(f"R = {R:g}：K ≈ {np.exp(sol.x[0]):.3f}·exp(-gap/{sol.x[1]:.4f})，ng = {ng:.3f}，λ0 = {lam0:.2f} nm，"
              f"殘差均方根 {np.sqrt(np.mean(sol.fun ** 2)):.3f}（{len(pts)} 點）")
    with open(CALIB_PATH, "w", encoding="utf-8") as f:
        json.dump(calib, f, ensure_ascii=False, indent=2)
    print("已寫入", CALIB_PATH)


# ============================================================
# 5. 子命令
# ============================================================
def overrides(a):
    """把命令列的設計參數轉成主程式 PARAMS 的覆寫 dict（沒給的不覆寫）。"""
    m = dict(na="NA", nd="ND", vrev="V_REV", xjunc="X_JUNC", sidewall="ALPHA_SIDEWALL_DBCM", alpha_extra="ALPHA_EXTRA")
    return {m[k]: getattr(a, k) for k in m if getattr(a, k, None) is not None}


def cmd_selftest(_):
    """R=2.5 的三個 Meep 完整點（gap 0.35/0.40/0.45）與載子物理校準比值。"""
    meep_pts = [(0.35, 6.821, 14126), (0.40, 8.882, 21133), (0.45, 5.510, 27362)]   # (gap, ER_dB, Q)，run_gap_er 實測
    pn = pn_effective(2.5, with_ratio=False)
    print(f"載子物理（預設摻雜，平板估計）：α_total = {pn['alpha_total_cm']:.3f} cm^-1，Δn_eff = {pn['dn_eff_slab']:.3e}，"
          f"Δα_eff = {pn['dalpha_eff_slab']:+.3f} cm^-1")
    print(f"Meep 實場（run_gap_er）：Δn_eff = +6.77e-05，Δα_eff = -0.483 cm^-1；"
          f"建議比值 dn = {6.77e-5 / pn['dn_eff_slab']:.3f}，da = {-0.483 / pn['dalpha_eff_slab']:.3f}"
          f"（目前校準檔使用 dn = {load_calib()['pn_ratio']['dn']:.3f}，da = {load_calib()['pn_ratio']['da']:.3f}）")
    pn = pn_effective(2.5)
    print("\ngap   ER 預測   ER Meep   差(dB)   Q 預測   Q Meep   位移 pm/V（預測；Meep 18.1）   VπL（預測；Meep 2.24）")
    for g, er, q in meep_pts:
        r = predict(2.5, g, pn=pn)
        print(f"{g:4.2f}  {r['ER_dB']:7.2f}  {er:8.2f}  {r['ER_dB'] - er:+6.2f}  {r['Q']:8.0f} {q:8d}   "
              f"{r['tuning_pm_per_V']:6.1f}                      {r['VpiL_Vcm']:.2f}")


def cmd_predict(a):
    r = predict(a.R, a.gap, overrides(a))
    for k, v in r.items():
        print(f"{k:22s} {v:.6g}")


def cmd_best(a):
    """各 R 掃 gap 0.20~0.70（間隔 0.005），印出 ER 最大的 gap。"""
    gaps = np.arange(0.20, 0.7001, 0.005)
    for R in a.R:
        pn = pn_effective(R, overrides(a))                    # 載子物理與 gap 無關，只算一次
        rs = [predict(R, g, pn=pn) for g in gaps]
        i = int(np.argmax([r["ER_dB"] for r in rs]))
        r = rs[i]
        print(f"R = {R:g}：最佳 gap ≈ {r['gap']:.3f} µm，ER = {r['ER_dB']:.2f} dB，IL = {r['IL_dB']:.2f} dB，"
              f"Q = {r['Q']:.0f}，位移 {r['tuning_pm_per_V']:.1f} pm/V，VπL = {r['VpiL_Vcm']:.2f} V·cm（K = {r['K']:.4f}）")


def cmd_validate(a):
    """拿 sweep_resolution_gap 的 CSV（欄位 R、gap、ER_dB、tuning_pm_per_V、VpiL_Vcm、valid）與預測比對。"""
    import csv
    pn_cache = {}
    print("R     gap    ER 預測  ER Meep  差(dB)   pm/V 預測  pm/V Meep   VπL 預測  VπL Meep")
    errs = []
    for path in a.csv:
        for row in csv.DictReader(open(path, encoding="utf-8")):
            if row["valid"] not in ("True", "true", "1"):
                continue
            R, g = float(row["R"]), float(row["gap"])
            pn_cache.setdefault(R, pn_effective(R))
            r = predict(R, g, pn=pn_cache[R])
            er = float(row["ER_dB"])
            errs.append(r["ER_dB"] - er)
            print(f"{R:4.2f}  {g:5.3f}  {r['ER_dB']:7.2f}  {er:7.2f}  {r['ER_dB'] - er:+6.2f}   "
                  f"{r['tuning_pm_per_V']:8.1f}  {float(row['tuning_pm_per_V']):9.1f}   "
                  f"{r['VpiL_Vcm']:7.2f}  {float(row['VpiL_Vcm']):8.2f}")
    if errs:
        print(f"\nER 誤差：平均 {np.mean(errs):+.2f} dB，均方根 {np.sqrt(np.mean(np.square(errs))):.2f} dB，共 {len(errs)} 點")


def main():
    ap = argparse.ArgumentParser(description="微環調變器理論快算（CMT + Meep 校準）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    f = sub.add_parser("fit"); f.add_argument("logs", nargs="+")
    for name in ("predict", "best"):
        s = sub.add_parser(name)
        if name == "predict":
            s.add_argument("--R", type=float, required=True); s.add_argument("--gap", type=float, required=True)
        else:
            s.add_argument("--R", type=float, nargs="+", required=True)
        s.add_argument("--na", type=float); s.add_argument("--nd", type=float); s.add_argument("--vrev", type=float)
        s.add_argument("--xjunc", type=float); s.add_argument("--sidewall", type=float); s.add_argument("--alpha-extra", type=float, dest="alpha_extra")
    v = sub.add_parser("validate"); v.add_argument("csv", nargs="+")
    a = ap.parse_args()
    {"selftest": cmd_selftest, "fit": lambda x: fit_logs(x.logs), "predict": cmd_predict,
     "best": cmd_best, "validate": cmd_validate}[a.cmd](a)


if __name__ == "__main__":
    main()
