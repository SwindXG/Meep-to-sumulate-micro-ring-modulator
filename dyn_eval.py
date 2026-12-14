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
  驅動：PRBS7 NRZ，0 V ↔ −Vpp（逆偏 0 到 Vpp），可選一階電學低通（驅動器 + RC，--f-el-ghz）。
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

DEFAULTS = dict(bitrate_gbps=25.0, vpp=2.0, f_el_ghz=None, samples_per_bit=32, prbs_order=7,
                n_laser=241, laser_span_fwhm=3.0, er_min_db=4.5, il_max_db=3.0, objective="eye")


# ---------------------------------------------------------------- 物理小工具
def vbi(na, nd):
    """內建電位 (V)。"""
    return KT_Q * math.log(na * nd / NI ** 2)


def g_depl(v, vb):
    """空乏寬度變化的形狀函數 √(Vbi+V) − √Vbi（V 為逆偏大小，≥ 0）。"""
    return np.sqrt(vb + np.maximum(v, 0.0)) - math.sqrt(vb)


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
    """NRZ：bit=1 → 逆偏 Vpp，bit=0 → 0 V；可選一階低通（電學頻寬 f_el）。"""
    v = np.repeat(bits.astype(float) * vpp, spb)
    if f_el_ghz:
        tau = 1.0 / (2 * math.pi * f_el_ghz * 1e-3)       # ps
        k = 1 - math.exp(-dt / tau)
        out = np.empty_like(v)
        x = v[-1]                                         # 週期性起始，接上一輪尾端
        for _ in range(2):                                # 跑兩輪讓起始狀態收斂
            for i in range(len(v)):
                x += k * (v[i] - x)
                out[i] = x
        v = out
    return v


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
                    return_curves=False):
    """
    objective：'eye'（預設，內側眼高最大）或 'oma'（動態 OMA 最大），用來挑雷射波長。
    回傳的 score = 限制（動態 ER ≥ er_min、IL ≤ il_max、眼睛張開）下的最佳目標值；沒有任何雷射波長符合時為 nan。
    """
    if objective not in ("eye", "oma"):
        raise ValueError("objective 只能是 'eye' 或 'oma'")
    ring = Ring(row)
    tb = 1e3 / bitrate_gbps                              # 位元時間 (ps)
    dt = tb / samples_per_bit
    bits = prbs(prbs_order)
    v_one = drive_waveform(bits, samples_per_bit, vpp, dt, f_el_ghz)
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
               shift_vpp_nm=ring.lam_res(vpp) - ring.lam0, vbi_V=ring.vb)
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
    row = dict(lam0_off_nm=1531.95, shift_nm=0.0362, V_REV=2.0, Q_i=37163, Q_i_on=43790, Q_e=40803, NA=5e17, ND=5e17)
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
    print("selftest", "通過" if ok else "失敗")
    return 0 if ok else 1


# ---------------------------------------------------------------- CLI
OUT_KEYS = ["R", "gap", "NA", "ND", "V_REV", "ER_dB", "QL0", "tau_p_ps", "f_opt_ghz", "shift_vpp_nm",
            "bitrate_gbps", "vpp", "f_el_ghz",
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
        m = dynamic_metrics(r, bitrate_gbps=a.bitrate, vpp=a.vpp, f_el_ghz=a.f_el_ghz,
                            er_min_db=a.er_min, il_max_db=a.il_max, objective=a.objective)
        m.update({k: r[k] for k in ("R", "gap", "NA", "ND", "V_REV", "ER_dB")})
        m["_lam0"] = r["lam0_off_nm"]
        res.append(m)
    name = "內側眼高" if a.objective == "eye" else "動態 OMA"
    print(f"=== {a.bitrate:g} Gb/s NRZ，0 到 −{a.vpp:g} V，電學頻寬 {a.f_el_ghz or '∞'} GHz；目標：{name}最大；"
          f"限制：動態 ER ≥ {a.er_min:g} dB、IL ≤ {a.il_max:g} dB、眼睛張開 ===")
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
    c.add_argument("--f-el-ghz", type=float, default=None, help="電學 3 dB 頻寬（驅動器 + RC）；不給 = 理想方波")
    c.add_argument("--er-min", type=float, default=DEFAULTS["er_min_db"])
    c.add_argument("--il-max", type=float, default=DEFAULTS["il_max_db"])
    c.add_argument("--objective", choices=("eye", "oma"), default=DEFAULTS["objective"], help="挑雷射波長與排序的目標")
    c.add_argument("--out", help="結果 CSV")
    sub.add_parser("selftest", help="驗證模型")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    run_csv(a)


if __name__ == "__main__":
    main()
