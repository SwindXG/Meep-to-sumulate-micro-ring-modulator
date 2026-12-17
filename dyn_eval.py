#!/usr/bin/env python3
"""
dyn_eval.py —— 微環調變器的「動態」評估：時域耦合模方程（time-domain CMT）+ NRZ PRBS 驅動 → 眼圖指標。

不跑 Meep。每個設計需要的參數都來自 fast_eval 的結果（CSV 一列，或 fast_evaluate 回傳的 dict）：
  lam0_off_nm（0 V 共振波長）、shift_nm（偏壓 V_REV 下的共振位移）、Q_i（0 V 本徵 Q）、Q_i_on（V_REV 下本徵 Q）、
  Q_e（耦合 Q）、V_REV、NA、ND。

模型
  環內場振幅 a（|a|² = 環內能量），以雷射頻率 ω_L 為旋轉座標：
      da/dt = ( jδ(t) − γ_i(t) − γ_e ) a + √(2γ_e) · s ，   透射 t = s − √(2γ_e) · a ， T = |t/s|²
      δ = ω0(V) − ω_L，γ = ω0/(2Q)（振幅衰減率；能量衰減率 = 2γ，光子壽命 τ_p = 1/(2γ_total) = Q_L/ω0）
  穩態時就是 fast_eval 用的全通（all-pass）CMT 透射式，所以低速時動態 = 靜態（見 selftest）。
  電壓相依（突變 PN 接面、空乏近似）：共振位移與 Δα 都正比於空乏寬度變化
      g(V) = √(Vbi + V) − √Vbi       （以 CSV 的 V_REV 那一點校準；fast_bias_doping 的 1–4 V 資料在 ±10% 內符合，
                                        偏差主要來自 Δn_eff 的網格量化）
  驅動：PRBS7 NRZ，0 V ↔ −Vpp（逆偏 0 到 Vpp），先經解析 RC 低通（rc_estimate；--no-rc 關閉），
        可再串接驅動器頻寬（--f-el-ghz）。另輸出接面電容、串聯電阻、f_RC 與每位元能耗。
  取樣：每個位元在眼睛中央取值（內側眼高接近最大的那段相位的中心；切換瞬間的過衝不算）；「1」「0」的平均準位算動態 ER、OMA，
        最內側的兩條軌跡算眼高。

輸出指標（皆以雷射功率正規化）
  ER_dyn_dB  = 10·log10(P_亮平均 / P_暗平均)
  OMA_dyn    = P_亮平均 − P_暗平均
  IL_dyn_dB  = −10·log10(P_亮平均)
  eye_dyn    = 亮的最低值 − 暗的最高值（內側眼高；< 0 代表眼睛閉合）
  另附同一雷射波長下的靜態值（ER_static_dB、OMA_static）方便對照衰減程度。
  雷射波長在共振附近掃描。優化目標預設為「內側眼高最大」（--objective eye；也可用 oma），
  在「動態 ER ≥ er_min、IL ≤ il_max、眼睛張開」的限制下挑雷射波長，該點的目標值即 score（逆向設計直接用它）。
  另附無限制下「OMA 最大」「眼高最大」兩個點的指標供參考。

  csv 指令預設先用 rib_correct 把位移與環損耗換成真實肋形截面的值（含彎曲漏光）；--raw-2d 用 2D 原值。
  直接呼叫 dynamic_metrics(row) 不會自動修正，要先呼叫 rib_correct.correct_row。

用法
  python3 dyn_eval.py csv data/fast_eval/fast_bias_doping.csv                 25 Gb/s、2 Vpp（預設）
  python3 dyn_eval.py csv data/fast_eval/fast_bias_doping.csv --bitrate 25 --vpp 2 --f-el-ghz 50
  python3 dyn_eval.py csv ... --out data/dyn_eval/dyn_25G_2Vpp.csv           結果寫成 CSV
  python3 dyn_eval.py selftest                                                 驗證：低速→靜態、能量衰減率→Q_L
程式中呼叫：dynamic_metrics(row, bitrate_gbps=25, vpp=2.0) 回傳 dict。
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

C_NM_PS = 2.99792458e5           # 光速 (nm/ps)
KT_Q = 0.025852                  # 300 K 的 kT/q (V)；與主程式 KT_Q_300K 一致
NI = 1.0e10                      # 矽本徵載子濃度 (cm^-3)；與主程式 NI_SI_CM3 一致
Q_E = 1.602176634e-19            # 電子電荷 (C)
EPS_SI = 11.7 * 8.8541878128e-12 # 矽的介電常數 (F/m)；與主程式 EPS_SI_REL 一致

# 解析 RC 的預設值（真實 3D 截面的假設；2D Meep 模型裡沒有這些尺寸）
RC_DEFAULTS = dict(
    h_rib_um=0.22,      # 肋形波導高度 = 垂直接面的高度 (µm)，220 nm SOI
    t_slab_um=0.05,     # 兩側 slab（平板）厚度 (µm)；2026-12-16 起用 50 nm，舊結果是 90 nm（0.09）
    w_rib_um=0.5,       # 肋寬 (µm)，與主程式 W 相同
    d_contact_um=1.0,   # 肋邊緣到重摻雜接觸區的距離 (µm)；這段 slab 用接面同樣的摻雜（保守）
    r_contact_ohm=0.0,  # 每一側的接觸電阻 + 重摻雜區電阻 (Ω)；預設不計
    r_driver_ohm=50.0,  # 驅動器輸出阻抗 (Ω)
    c_par_ff=0.0,       # 寄生電容（焊墊、走線）(fF)；接在驅動器端，只經過 R_driver 充電
)

DEFAULTS = dict(bitrate_gbps=25.0, vpp=2.0, f_el_ghz=None, samples_per_bit=32, prbs_order=7,
                n_laser=241, laser_span_fwhm=3.0, er_min_db=4.5, il_max_db=3.0, objective="eye")


# ---------------------------------------------------------------- 物理小工具
def vbi(na, nd):
    """內建電位 (V)。"""
    return KT_Q * math.log(na * nd / NI ** 2)


def g_depl(v, vb):
    """空乏寬度變化的形狀函數 √(Vbi+V) − √Vbi（V 為逆偏大小，≥ 0）。"""
    return np.sqrt(vb + np.maximum(v, 0.0)) - math.sqrt(vb)


def mobility(na, nd):
    """遷移率 (cm²/V·s)，與主程式 pn_carrier_physics 的經驗式相同（以 Na + Nd 代入）。"""
    n_tot = na + nd
    mu_p = 420.0 / (1.0 + (n_tot / 1.6e17) ** 0.7) + 50.0
    mu_n = 1318.0 / (1.0 + (n_tot / 1.0e17) ** 0.85) + 92.0
    return mu_p, mu_n


def rc_estimate(row, vpp, **kw):
    """
    解析估計環形 PN 接面的電容、串聯電阻、RC 頻寬與每位元能耗（突變接面、空乏近似）。
    row 需要 R、NA、ND（X_JUNC 可省略）。回傳 dict，單位寫在鍵名。
    """
    p = dict(RC_DEFAULTS, **{k: v for k, v in kw.items() if v is not None})
    na, nd = float(row["NA"]), float(row["ND"])
    R_um = float(row["R"]) + float(row.get("X_JUNC", 0.0) or 0.0)
    vb = vbi(na, nd)
    na_m, nd_m = na * 1e6, nd * 1e6                           # m^-3
    n_eff = na_m * nd_m / (na_m + nd_m)                       # 等效摻雜 Na·Nd/(Na+Nd)
    L = 2 * math.pi * R_um * 1e-6                             # 接面沿環的長度 (m)
    A = L * p["h_rib_um"] * 1e-6                              # 接面面積 (m²)

    def W(v):                                                 # 空乏寬度 (m)
        return math.sqrt(2 * EPS_SI * (vb + v) / Q_E * (1 / na_m + 1 / nd_m))

    def Qd(v):                                                # 空乏區單側電荷 (C) = q·N_eff·W·A
        return Q_E * n_eff * W(v) * A

    c0 = EPS_SI * A / W(0.0)                                  # 0 V 小訊號電容
    c1 = EPS_SI * A / W(vpp)                                  # Vpp 小訊號電容
    c_avg = (Qd(vpp) - Qd(0.0)) / vpp                         # 大訊號平均電容 = ΔQ / ΔV
    # 串聯電阻：電流沿徑向橫越環（截面 = 周長 × 厚度），每側 = 肋內剩下的未空乏段 + slab 段
    mu_p, mu_n = mobility(na, nd)
    rho_p = 1 / (Q_E * mu_p * 1e-4 * na_m)                    # Ω·m
    rho_n = 1 / (Q_E * mu_n * 1e-4 * nd_m)
    w0 = W(0.0)
    xp, xn = w0 * nd_m / (na_m + nd_m), w0 * na_m / (na_m + nd_m)
    half = p["w_rib_um"] * 1e-6 / 2
    h, t, d = p["h_rib_um"] * 1e-6, p["t_slab_um"] * 1e-6, p["d_contact_um"] * 1e-6
    r_p = rho_p * (max(half - xp, 0) / (L * h) + d / (L * t)) + p["r_contact_ohm"]
    r_n = rho_n * (max(half - xn, 0) / (L * h) + d / (L * t)) + p["r_contact_ohm"]
    r_s = r_p + r_n
    c_par = p["c_par_ff"] * 1e-15
    # 一階近似：接面經 (R_driver + R_s) 充電，寄生電容只經 R_driver 充電；時間常數相加（開路時間常數法）
    tau_s = (p["r_driver_ohm"] + r_s) * c_avg + p["r_driver_ohm"] * c_par
    f_rc = 1 / (2 * math.pi * tau_s)
    # NRZ 隨機資料：1/4 的位元是 0→1 充電，每次從電源取 ΔQ·Vpp → 每位元 E = (ΔQ_j + C_par·Vpp)·Vpp / 4
    e_bit = ((Qd(vpp) - Qd(0.0)) + c_par * vpp) * vpp / 4
    return dict(C0_fF=c0 * 1e15, Cvpp_fF=c1 * 1e15, Cavg_fF=c_avg * 1e15, Cpar_fF=p["c_par_ff"],
                Rp_ohm=r_p, Rn_ohm=r_n, Rs_ohm=r_s, Rdrv_ohm=p["r_driver_ohm"],
                tau_RC_ps=tau_s * 1e12, f_RC_ghz=f_rc * 1e-9, E_fJ_bit=e_bit * 1e15,
                W0_nm=w0 * 1e9, Wvpp_nm=W(vpp) * 1e9, rho_p_ohm_cm=rho_p * 100, rho_n_ohm_cm=rho_n * 100)


def prbs(order=7):
    """最長序列 PRBS（PRBS7：x^7 + x^6 + 1；PRBS9：x^9 + x^5 + 1），回傳 0/1 陣列，長度 2^order − 1。"""
    taps = {7: (7, 6), 9: (9, 5), 11: (11, 9)}[order]
    state = [1] * order
    out = []
    for _ in range(2 ** order - 1):
        new = state[taps[0] - 1] ^ state[taps[1] - 1]
        out.append(state[-1])
        state = [new] + state[:-1]
    return np.array(out, dtype=int)


class Ring:
    """由 fast_eval 的結果建出電壓相依的 CMT 參數。row 可以是 CSV 的一列（字串）或 dict（數字）。"""

    def __init__(self, row):
        f = lambda k: float(row[k])
        self.lam0 = f("lam0_off_nm")
        self.shift = f("shift_nm")               # V_REV 下的位移 (nm)，紅移為正
        self.v_anchor = f("V_REV")
        self.Qi0, self.Qi1, self.Qe = f("Q_i"), f("Q_i_on"), f("Q_e")
        self.vb = vbi(f("NA"), f("ND"))
        self.ga = float(g_depl(self.v_anchor, self.vb))
        self.w0 = 2 * math.pi * C_NM_PS / self.lam0                      # rad/ps
        self.gam_e = self.w0 / (2 * self.Qe)

    def lam_res(self, v):
        return self.lam0 + self.shift * g_depl(v, self.vb) / self.ga

    def gam_i(self, v):
        inv_q = 1 / self.Qi0 + (1 / self.Qi1 - 1 / self.Qi0) * g_depl(v, self.vb) / self.ga
        return self.w0 * inv_q / 2

    def QL(self, v=0.0):
        return self.w0 / (2 * (self.gam_i(v) + self.gam_e))

    def T_static(self, lam_L, v):
        """穩態透射（全通 CMT），lam_L 可為陣列。"""
        dlt = 2 * math.pi * C_NM_PS * (1 / self.lam_res(v) - 1 / np.asarray(lam_L))
        gt = self.gam_i(v) + self.gam_e
        return np.abs(1 - 2 * self.gam_e / (gt - 1j * dlt)) ** 2


# ---------------------------------------------------------------- 時域模擬
def simulate(ring, lam_L, v_t, dt):
    """
    逐步積分（每一步係數視為常數，用指數解，數值上無條件穩定）。
    lam_L：雷射波長陣列 (nm)；v_t：每一步的接面逆偏 (V)；dt (ps)。回傳 T[步, 雷射波長]。
    """
    lam_L = np.asarray(lam_L, dtype=float)
    wL = 2 * math.pi * C_NM_PS / lam_L
    lam_r = ring.lam_res(v_t)                       # 每一步的共振波長
    gi = ring.gam_i(v_t)
    kap = math.sqrt(2 * ring.gam_e)
    T = np.empty((len(v_t), len(lam_L)))
    # 初始：第一個電壓的穩態
    lam0 = 2 * math.pi * C_NM_PS / lam_r[0]
    a = kap / (gi[0] + ring.gam_e - 1j * (lam0 - wL))
    for n in range(len(v_t)):
        lam_c = 2 * math.pi * C_NM_PS / lam_r[n]
        L = 1j * (lam_c - wL) - (gi[n] + ring.gam_e)
        e = np.exp(L * dt)
        a = a * e + kap * (e - 1) / L               # s = 1
        T[n] = np.abs(1 - kap * a) ** 2
    return T


def drive_waveform(bits, spb, vpp, dt, f_el_ghz=None):
    """NRZ：bit=1 → 逆偏 Vpp，bit=0 → 0 V；可選一階低通。f_el_ghz 可為單一頻寬或多個（串接多個一階低通）。"""
    v = np.repeat(bits.astype(float) * vpp, spb)
    fs = [f for f in (f_el_ghz if isinstance(f_el_ghz, (list, tuple)) else [f_el_ghz]) if f]
    for f in fs:
        v = _lowpass(v, f, dt)
    return v


def _lowpass(v, f_ghz, dt):
    """一階低通（3 dB 頻寬 f_ghz），週期性邊界：跑兩輪讓起始狀態收斂。"""
    tau = 1.0 / (2 * math.pi * f_ghz * 1e-3)              # ps
    k = 1 - math.exp(-dt / tau)
    out = np.empty_like(v)
    x = v[-1]
    for _ in range(2):
        for i in range(len(v)):
            x += k * (v[i] - x)
            out[i] = x
    return out


def eye_metrics(T, bits, spb):
    """T[步, 雷射]（一個 PRBS 週期）→ 每個雷射波長在最佳取樣相位的眼圖指標。"""
    nb = len(bits)
    Tb = T.reshape(nb, spb, -1)                          # [位元, 相位, 雷射]
    one, zero = bits == 1, bits == 0
    m1 = Tb[one].mean(axis=0)                            # [相位, 雷射]
    m0 = Tb[zero].mean(axis=0)
    up = m1 >= m0                                        # 「1」是亮的一邊？
    inner_ph = np.where(up, Tb[one].min(axis=0) - Tb[zero].max(axis=0),
                        Tb[zero].min(axis=0) - Tb[one].max(axis=0))
    # 取樣相位 = 內側眼高最大處（接收端在眼睛最開的地方取樣）。
    # 不用「平均差最大」：偏離共振的雷射在切換瞬間會有過衝，平均差會挑到過衝，高估 OMA。
    # 低速時很多相位的眼高幾乎一樣（都已穩定），argmax 會挑到最前面、可能還在過衝的相位；
    # 所以取「眼高 ≥ 最大值 − 2%」那段相位的中心（相位是循環的，用圓形平均），也就是眼睛的中央。
    best = inner_ph.max(axis=0)
    tol = 0.02 * np.abs(best) + 1e-9
    near = inner_ph >= best - tol                        # [相位, 雷射]
    ang = 2 * np.pi * np.arange(spb)[:, None] / spb
    cen = np.arctan2((near * np.sin(ang)).sum(0), (near * np.cos(ang)).sum(0)) % (2 * np.pi)
    ph = np.rint(cen / (2 * np.pi) * spb).astype(int) % spb
    ph = np.where(near[ph, np.arange(near.shape[1])], ph, np.argmax(inner_ph, axis=0))   # 中心不在區段內就退回 argmax
    idx = np.arange(Tb.shape[2])
    s = Tb[:, ph, idx]                                   # [位元, 雷射]
    p1, p0 = s[one].mean(axis=0), s[zero].mean(axis=0)
    bright_is_one = p1 >= p0
    hi = np.where(bright_is_one, p1, p0)
    lo = np.maximum(np.where(bright_is_one, p0, p1), 1e-12)
    inner = np.where(bright_is_one, s[one].min(axis=0) - s[zero].max(axis=0),
                     s[zero].min(axis=0) - s[one].max(axis=0))
    return dict(ER=10 * np.log10(hi / lo), OMA=hi - lo, IL=-10 * np.log10(np.maximum(hi, 1e-12)),
                eye=inner, phase=ph / spb)


def dynamic_metrics(row, bitrate_gbps=25.0, vpp=2.0, f_el_ghz=None, samples_per_bit=32, prbs_order=7,
                    n_laser=241, laser_span_fwhm=3.0, er_min_db=4.5, il_max_db=3.0, objective="eye",
                    rc=True, rc_params=None, return_curves=False):
    """
    objective：'eye'（預設，內側眼高最大）或 'oma'（動態 OMA 最大），用來挑雷射波長。
    rc：True（預設）= 依摻雜與幾何解析估算 RC 頻寬（見 rc_estimate），與 f_el_ghz（驅動器頻寬）串接；
        False = 不算 RC。rc_params：覆寫 RC_DEFAULTS 的 dict。
    回傳的 score = 限制（動態 ER ≥ er_min、IL ≤ il_max、眼睛張開）下的最佳目標值；沒有任何雷射波長符合時為 nan。
    """
    if objective not in ("eye", "oma"):
        raise ValueError("objective 只能是 'eye' 或 'oma'")
    ring = Ring(row)
    tb = 1e3 / bitrate_gbps                              # 位元時間 (ps)
    dt = tb / samples_per_bit
    bits = prbs(prbs_order)
    rcd = rc_estimate(row, vpp, **(rc_params or {})) if rc else {}
    filters = [f_el_ghz] + ([rcd["f_RC_ghz"]] if rc else [])
    v_one = drive_waveform(bits, samples_per_bit, vpp, dt, filters)
    v_t = np.concatenate([v_one, v_one])                 # 第一輪暖機，第二輪取值
    # 雷射波長：涵蓋 0 V 與 Vpp 兩個共振，各往外 laser_span_fwhm 個半高寬
    fwhm = ring.lam0 / ring.QL(0.0)
    lo = min(ring.lam_res(0.0), ring.lam_res(vpp)) - laser_span_fwhm * fwhm
    hi = max(ring.lam_res(0.0), ring.lam_res(vpp)) + laser_span_fwhm * fwhm
    lam_L = np.linspace(lo, hi, n_laser)
    T = simulate(ring, lam_L, v_t, dt)[len(v_one):]
    em = eye_metrics(T, bits, samples_per_bit)
    T0, T1 = ring.T_static(lam_L, 0.0), ring.T_static(lam_L, vpp)
    st_hi, st_lo = np.maximum(T0, T1), np.maximum(np.minimum(T0, T1), 1e-12)
    st_er, st_oma = 10 * np.log10(st_hi / st_lo), st_hi - st_lo

    def pick(k, tag):
        return {f"lamL_{tag}_nm": lam_L[k], f"ER_dyn_{tag}_dB": em["ER"][k], f"OMA_dyn_{tag}": em["OMA"][k],
                f"IL_dyn_{tag}_dB": em["IL"][k], f"eye_dyn_{tag}": em["eye"][k],
                f"ER_static_{tag}_dB": st_er[k], f"OMA_static_{tag}": st_oma[k]}

    out = dict(bitrate_gbps=bitrate_gbps, vpp=vpp, f_el_ghz=f_el_ghz or "",
               QL0=ring.QL(0.0), tau_p_ps=ring.QL(0.0) / ring.w0, f_opt_ghz=C_NM_PS / ring.lam0 / ring.QL(0.0) * 1e3,
               shift_vpp_nm=ring.lam_res(vpp) - ring.lam0, vbi_V=ring.vb, rc=rc)
    out.update(rcd)
    out.update(pick(int(np.argmax(em["OMA"])), "maxOMA"))
    out.update(pick(int(np.argmax(em["eye"])), "maxEye"))
    obj = em["eye"] if objective == "eye" else em["OMA"]
    ok = (em["ER"] >= er_min_db) & (em["IL"] <= il_max_db) & (em["eye"] > 0)   # 眼睛必須張開
    out["objective"] = objective
    if ok.any():
        k = int(np.flatnonzero(ok)[np.argmax(obj[ok])])
        out.update(pick(k, "cons"))
        out["cons_ok"] = True
        out["score"] = float(obj[k])
    else:
        out["cons_ok"] = False
        out["score"] = float("nan")
    out["ER_dyn_max_dB"] = float(em["ER"][em["IL"] <= il_max_db].max()) if (em["IL"] <= il_max_db).any() else float("nan")
    if return_curves:
        out["_curves"] = dict(lam_L=lam_L, T=T, bits=bits, spb=samples_per_bit, dt=dt, em=em, v=v_one)
    return out


# ---------------------------------------------------------------- 自我測試
def selftest():
    row = dict(lam0_off_nm=1531.95, shift_nm=0.0362, V_REV=2.0, Q_i=37163, Q_i_on=43790, Q_e=40803, NA=5e17, ND=5e17,
               R=2.5)
    ring = Ring(row)
    ok = True
    # (1) 能量衰減率 = ω0/Q_L：關掉輸入後 |a|² 的衰減
    gt = ring.gam_i(0.0) + ring.gam_e
    dt = 0.1
    a, e = 1.0 + 0j, []
    for _ in range(400):
        a *= np.exp((-gt) * dt)
        e.append(abs(a) ** 2)
    rate = -np.polyfit(np.arange(400) * dt, np.log(e), 1)[0]
    err1 = abs(rate - ring.w0 / ring.QL(0.0)) / (ring.w0 / ring.QL(0.0))
    print(f"(1) 能量衰減率 {rate:.5f} /ps vs ω0/Q_L {ring.w0 / ring.QL(0.0):.5f}（相對誤差 {err1:.1e}）；τ_p = {ring.QL(0.0) / ring.w0:.2f} ps")
    ok &= err1 < 1e-6
    # (2) 低速（0.1 Gb/s）：動態 ER/OMA 應等於同雷射波長的靜態值
    m = dynamic_metrics(row, bitrate_gbps=0.1, vpp=2.0)
    d_er = abs(m["ER_dyn_maxOMA_dB"] - m["ER_static_maxOMA_dB"])
    d_oma = abs(m["OMA_dyn_maxOMA"] - m["OMA_static_maxOMA"])
    print(f"(2) 0.1 Gb/s：動態 ER {m['ER_dyn_maxOMA_dB']:.3f} vs 靜態 {m['ER_static_maxOMA_dB']:.3f} dB；"
          f"OMA {m['OMA_dyn_maxOMA']:.4f} vs {m['OMA_static_maxOMA']:.4f}")
    ok &= d_er < 0.05 and d_oma < 1e-3
    # (3) 靜態透射式與 fast_eval 的全通式一致（共振點的最低透射）
    Tmin = ring.T_static(ring.lam0, 0.0)
    gi, ge = ring.gam_i(0.0), ring.gam_e
    print(f"(3) 共振點 T = {Tmin:.5f} vs ((γi−γe)/(γi+γe))² = {((gi - ge) / (gi + ge)) ** 2:.5f}")
    ok &= abs(Tmin - ((gi - ge) / (gi + ge)) ** 2) < 1e-9
    # (4) 1 Gb/s ≈ 靜態；25 Gb/s 以上（位元時間 < 3 τ_p）速率越高動態 OMA 越低。
    #     5–10 Gb/s 可能略高於靜態：雷射偏離共振時，切換後環內殘留的光會和直通光干涉，造成過衝（真實現象），
    #     所以中間速率不要求單調。
    rates = (1, 5, 10, 25, 50, 100)
    omas = [dynamic_metrics(row, bitrate_gbps=b)["OMA_dyn_maxOMA"] for b in rates]
    print("(4) " + "/".join(map(str, rates)) + " Gb/s 的動態 OMA：" + " / ".join(f"{o:.4f}" for o in omas)
          + f"（靜態最大 {m['OMA_static_maxOMA']:.4f}）")
    ok &= abs(omas[0] - m["OMA_static_maxOMA"]) < 0.01 and omas[3] > omas[4] > omas[5]
    # (5) RC：大訊號平均電容 = 小訊號電容 C(V) = εA/W(V) 對電壓的平均（數值積分）
    r = rc_estimate(row, 2.0, t_slab_um=0.09)                 # README 7.3 的手算範例用 90 nm slab
    vb = vbi(5e17, 5e17)
    A = 2 * math.pi * 2.5e-6 * 0.22e-6
    vs = np.linspace(0, 2, 20001)
    Wv = np.sqrt(2 * EPS_SI * (vb + vs) / Q_E * (2 / 5e23))
    c_int = np.trapezoid(EPS_SI * A / Wv, vs) / 2 * 1e15
    print(f"(5) 平均電容 {r['Cavg_fF']:.4f} fF vs ∫C(V)dV/Vpp {c_int:.4f} fF；C(0) {r['C0_fF']:.3f}、C(2V) {r['Cvpp_fF']:.3f} fF；"
          f"R_s {r['Rs_ohm']:.0f} Ω、f_RC {r['f_RC_ghz']:.1f} GHz、{r['E_fJ_bit']:.2f} fJ/bit")
    ok &= abs(r["Cavg_fF"] - c_int) / c_int < 1e-4 and r["Cvpp_fF"] < r["Cavg_fF"] < r["C0_fF"]
    print("selftest", "通過" if ok else "失敗")
    return 0 if ok else 1


# ---------------------------------------------------------------- CLI
OUT_KEYS = ["model", "Q_bend", "Q_i", "Q_e", "R", "gap", "NA", "ND", "V_REV", "ER_dB", "QL0", "tau_p_ps", "f_opt_ghz", "shift_vpp_nm",
            "bitrate_gbps", "vpp", "f_el_ghz", "rc", "C0_fF", "Cavg_fF", "Cpar_fF", "Rs_ohm", "Rdrv_ohm",
            "tau_RC_ps", "f_RC_ghz", "E_fJ_bit",
            "lamL_maxOMA_nm", "ER_dyn_maxOMA_dB", "OMA_dyn_maxOMA", "IL_dyn_maxOMA_dB", "eye_dyn_maxOMA",
            "ER_static_maxOMA_dB", "OMA_static_maxOMA",
            "lamL_maxEye_nm", "ER_dyn_maxEye_dB", "OMA_dyn_maxEye", "IL_dyn_maxEye_dB", "eye_dyn_maxEye",
            "objective", "score", "cons_ok", "lamL_cons_nm", "ER_dyn_cons_dB", "OMA_dyn_cons", "IL_dyn_cons_dB", "eye_dyn_cons",
            "ER_dyn_max_dB"]


def run_csv(a):
    with open(a.csv, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("valid", "True") == "True"]
    # 每個設計（R、gap、摻雜、接面位置）只用一列：偏壓最接近 Vpp 的那列當校準點
    best = {}
    for r in rows:
        key = (r["R"], r["gap"], r["NA"], r["ND"], r.get("X_JUNC", ""))
        if key not in best or abs(float(r["V_REV"]) - a.vpp) < abs(float(best[key]["V_REV"]) - a.vpp):
            best[key] = r
    res = []
    for key, r in sorted(best.items(), key=lambda kv: (float(kv[0][2]), float(kv[0][1]))):
        if not a.raw_2d:
            import rib_correct
            r = rib_correct.correct_row(r, dict(w=a.w_rib, h=a.h_rib, slab=a.t_slab, d_contact=a.d_contact), bend=not a.no_bend)
            r["ER_dB"] = rib_correct.static_metrics(r)[0]
        m = dynamic_metrics(r, bitrate_gbps=a.bitrate, vpp=a.vpp, f_el_ghz=a.f_el_ghz,
                            er_min_db=a.er_min, il_max_db=a.il_max, objective=a.objective,
                            rc=not a.no_rc, rc_params=dict(h_rib_um=a.h_rib, t_slab_um=a.t_slab, w_rib_um=a.w_rib,
                                                           d_contact_um=a.d_contact, r_contact_ohm=a.r_contact,
                                                           r_driver_ohm=a.r_driver, c_par_ff=a.c_par))
        m.update({k: r[k] for k in ("R", "gap", "NA", "ND", "V_REV", "ER_dB")})
        m["_lam0"] = r["lam0_off_nm"]
        m.update(model="2d" if a.raw_2d else ("rib_nobend" if a.no_bend else "rib"), Q_bend=r.get("Q_bend", ""),
                 Q_i=r["Q_i"], Q_e=r["Q_e"])
        res.append(m)
    name = "內側眼高" if a.objective == "eye" else "動態 OMA"
    print(f"=== {a.bitrate:g} Gb/s NRZ，0 到 −{a.vpp:g} V，驅動器頻寬 {a.f_el_ghz or '∞'} GHz，RC {'不計' if a.no_rc else '解析估算'}；目標：{name}最大；"
          f"限制：動態 ER ≥ {a.er_min:g} dB、IL ≤ {a.il_max:g} dB、眼睛張開 ===")
    print("位移與環損耗：" + ("2D 模擬原值（未修正）" if a.raw_2d else
                         f"已用真實肋形截面修正，slab {a.t_slab} µm" + ("，未計彎曲漏光" if a.no_bend else
                         f"，彎曲漏光 Q_bend = {min(m['Q_bend'] for m in res):.3g} 起")))
    if not a.no_rc:
        print(f"RC 假設：肋高 {a.h_rib} µm、slab {a.t_slab} µm、接觸距離 {a.d_contact} µm、驅動器 {a.r_driver} Ω、"
              f"寄生電容 {a.c_par} fF、每側接觸電阻 {a.r_contact} Ω")
        print(f"{'NA':>6} {'gap':>6} {'C平均(fF)':>9} {'R_s(Ω)':>7} {'f_RC(GHz)':>9} {'能耗(fJ/bit)':>11}")
        for m in res:
            print(f"{float(m['NA']):6.0e} {float(m['gap']):6.3f} {m['Cavg_fF']:9.2f} {m['Rs_ohm']:7.0f} "
                  f"{m['f_RC_ghz']:9.1f} {m['E_fJ_bit']:11.2f}")
    print(f"{'NA':>6} {'gap':>6} {'Q_L':>6} {'τp(ps)':>6} {'靜態ER':>6} │ {'目標分數':>7} {'ER動':>6} {'眼高':>6} {'OMA動':>6} {'IL':>5} {'λL−λ0(pm)':>9} │ {'(參考) 最大OMA點的眼高':>8}")
    for m in sorted(res, key=lambda m: -(m["score"] if m["cons_ok"] else -9)):
        if m["cons_ok"]:
            body = (f"{m['score']:7.3f} {m['ER_dyn_cons_dB']:6.2f} {m['eye_dyn_cons']:6.3f} {m['OMA_dyn_cons']:6.3f} "
                    f"{m['IL_dyn_cons_dB']:5.2f} {(m['lamL_cons_nm'] - float(m['_lam0'])) * 1e3:9.1f}")
        else:
            body = f"{'不符限制':>7} {'':>6} {'':>6} {'':>6} {'':>5} {'':>9}"
        print(f"{float(m['NA']):6.0e} {float(m['gap']):6.3f} {m['QL0']:6.0f} {m['tau_p_ps']:6.1f} {float(m['ER_dB']):6.2f} │ "
              f"{body} │ {m['eye_dyn_maxOMA']:8.3f}")
    print("（依目標分數排序。靜態ER = fast_eval 的 ER_dB；λL−λ0 = 雷射相對 0 V 共振的位置；OMA、眼高以雷射功率為 1）")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=OUT_KEYS, extrasaction="ignore")
            w.writeheader()
            for m in res:
                w.writerow(m)
        print(f"已寫入 {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("csv", help="對 fast_eval 的 CSV 每個設計算動態指標")
    c.add_argument("csv")
    c.add_argument("--bitrate", type=float, default=DEFAULTS["bitrate_gbps"], help="位元速率 (Gb/s)")
    c.add_argument("--vpp", type=float, default=DEFAULTS["vpp"], help="驅動擺幅 (V)，逆偏 0 到 Vpp")
    c.add_argument("--f-el-ghz", type=float, default=None, help="驅動器 3 dB 頻寬（另外串接在解析 RC 之前）；不給 = 理想驅動器")
    c.add_argument("--er-min", type=float, default=DEFAULTS["er_min_db"])
    c.add_argument("--il-max", type=float, default=DEFAULTS["il_max_db"])
    c.add_argument("--objective", choices=("eye", "oma"), default=DEFAULTS["objective"], help="挑雷射波長與排序的目標")
    c.add_argument("--raw-2d", action="store_true", help="不做真實肋形截面修正，直接用 2D 模擬的位移與 Q（舊行為）")
    c.add_argument("--no-bend", action="store_true", help="做截面修正但不計 slab 的彎曲漏光（只供比較）")
    c.add_argument("--no-rc", action="store_true", help="不算解析 RC（只剩光子壽命與 --f-el-ghz）")
    for k, h in (("h_rib", "肋高 = 接面高度 (µm)"), ("t_slab", "slab 厚度 (µm)"), ("w_rib", "肋寬 (µm)"),
                 ("d_contact", "肋邊緣到接觸區距離 (µm)"), ("r_contact", "每側接觸電阻 (Ω)"),
                 ("r_driver", "驅動器輸出阻抗 (Ω)"), ("c_par", "寄生電容 (fF)")):
        unit = "_ohm" if k.startswith("r_") else ("_ff" if k == "c_par" else "_um")
        c.add_argument("--" + k.replace("_", "-"), type=float, default=RC_DEFAULTS[k + unit], help=h)
    c.add_argument("--out", help="結果 CSV")
    sub.add_parser("selftest", help="驗證模型")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    run_csv(a)


if __name__ == "__main__":
    main()
