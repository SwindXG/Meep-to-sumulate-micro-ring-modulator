"""
cmt_er_estimate.py —— 用「耦合模態理論 (all-pass 環)」快速估計：環的總損耗多大，ER 才會有幾 dB。
不需要 Meep，幾秒鐘跑完。用途：決定掃描時要加多少額外損耗 (ALPHA_EXTRA)、gap 大概落在哪、頻率取樣要多細。

模型（單一匯流波導 + 環，與本專題的 2D 結構同類型）：
    T(δ) = (a² - 2·a·t·cosδ + t²) / (1 - 2·a·t·cosδ + a²·t²)
    δ  = 2π·(λ-λ0)/FSR     環一圈的相位偏離共振的量
    a  = exp(-α·L/2)       環一圈的振幅透過率（α 為功率吸收係數）
    t  = sqrt(1-K)         耦合器的振幅透過率，K = κ² 為功率耦合比（gap 越大 K 越小）
ON 狀態：共振移動 shift_nm，損耗改變 dalpha（Δα_eff，負值＝損耗變少）。
ER 的算法與主程式 modulator_metrics 相同：在 |T_on-T_off| 最大的取樣點取 10log10(亮/暗)。
"""
import numpy as np

# ---------- 參數（與目前的 2D 掃描一致；可自行修改）----------
R_UM = 2.5            # 環半徑 (µm)
N_G = 2.9             # 群折射率估計
LAM_NM = 1524.4       # 共振波長 (nm)，取自 scan2 的 lam0_off
SHIFT_NM = 0.0375     # 2 V 的共振位移 (nm)，取自 scan2 的 shift_nm
DALPHA_CM = -0.53     # ON 的 Δα_eff (cm^-1)：Soref 吸收下的預設值（舊 Drude 實跑為 -0.13）；請依你實跑的值修改
SAMPLE_NM = 0.02      # 掃描用的頻率取樣間隔 (nm)
ALPHAS = [1.2, 3.17, 6.0, 10.0, 20.0]   # 要試的環總損耗 α (cm^-1)；1.2 = 舊 Drude 預設、3.17 = Soref 預設（含 2 dB/cm 側壁）


def transmission(wvl_nm, lam0_nm, alpha_cm, K, fsr_nm, L_cm):
    """all-pass 環的功率穿透率 T(λ)。wvl_nm 為波長陣列，alpha_cm 為功率吸收 (cm^-1)，K 為功率耦合比。"""
    delta = 2 * np.pi * (wvl_nm - lam0_nm) / fsr_nm        # 偏離共振的相位
    a = np.exp(-max(alpha_cm, 0.0) * L_cm / 2)             # 振幅透過率（吸收不能為負）
    t = np.sqrt(1.0 - K)                                   # 耦合器振幅透過率
    c = np.cos(delta)
    return (a * a - 2 * a * t * c + t * t) / (1 - 2 * a * t * c + (a * t) ** 2)


def er_for(alpha_cm, K, fsr_nm, L_cm, step_nm, dalpha_cm=None):
    """在取樣間隔 step_nm 下，算 OFF/ON 的 ER (dB)，同時回傳 OFF 的凹谷深度與半高寬 (nm)。dalpha_cm 不給就用 DALPHA_CM。"""
    dal = DALPHA_CM if dalpha_cm is None else dalpha_cm            # ON 的損耗變化 (cm^-1)
    span = 6.0                                             # 只看共振附近 ±6 nm（遠大於線寬）
    # 取樣格點故意不對準共振中心（偏 0.37 個間隔），模擬實際掃描「剛好對不準」的情形
    wvl = LAM_NM + (np.arange(-span / step_nm, span / step_nm + 1) + 0.37) * step_nm
    t_off = transmission(wvl, LAM_NM, alpha_cm, K, fsr_nm, L_cm)
    t_on = transmission(wvl, LAM_NM + SHIFT_NM, alpha_cm + dal, K, fsr_nm, L_cm)
    k = int(np.argmax(np.abs(t_on - t_off)))
    bright, dark = max(t_on[k], t_off[k]), min(t_on[k], t_off[k])
    er = 10 * np.log10(bright / max(dark, 1e-12))
    # 用很細的格點量 OFF 的深度與半高寬（不受取樣影響）
    fine = LAM_NM + np.linspace(-2.0, 2.0, 400001)
    tf = transmission(fine, LAM_NM, alpha_cm, K, fsr_nm, L_cm)
    depth = 1.0 - tf.min()
    half = 1.0 - depth / 2                                 # 半深度的穿透率
    below = fine[tf < half]
    fwhm = (below.max() - below.min()) if below.size else np.nan
    return er, depth, fwhm


def main():
    L_cm = 2 * np.pi * R_UM * 1e-4                         # 環周長 (cm)
    fsr_nm = (LAM_NM * 1e-3) ** 2 / (N_G * 2 * np.pi * R_UM) * 1e3   # FSR (nm)
    print(f"R={R_UM} µm  FSR≈{fsr_nm:.1f} nm  位移={SHIFT_NM} nm  取樣={SAMPLE_NM} nm（格點故意不對準共振）")
    print("每組損耗：掃 K（耦合比，gap 越大 K 越小），列出 ER 最大的 K 與當時的線寬\n")
    print(f"{'α(cm^-1)':>9} {'dB/cm':>6} | {'臨界K':>8} {'ER峰值dB':>9} {'峰值K':>8} {'凹谷深':>6} "
          f"{'半高寬nm':>8} {'Q_L':>7} {'點/FWHM':>8}")
    ks = np.logspace(-4.5, -0.5, 400)                      # K 從 3e-5 到 0.3
    for al in ALPHAS:
        res = np.array([er_for(al, K, fsr_nm, L_cm, SAMPLE_NM) for K in ks])
        i = int(np.argmax(res[:, 0]))                      # ER 最大的那個 K
        k_crit = al * L_cm                                 # 臨界耦合：K = α·L（小損耗近似）
        q_l = LAM_NM / res[i, 2] if res[i, 2] > 0 else np.nan
        print(f"{al:9.1f} {4.343 * al:6.1f} | {k_crit:8.4f} {res[i, 0]:9.2f} {ks[i]:8.4f} {res[i, 1]:6.2f} "
              f"{res[i, 2]:8.3f} {q_l:7.0f} {res[i, 2] / SAMPLE_NM:8.1f}")
    # 目前的觀察：ER≈0.1 dB（舊 Drude 結果）。假設 α=1.2 cm^-1，反推這是在多大的 K、線寬（過耦合那一側）
    print("\n【對照舊結果】α=1.2 cm^-1 時，ER≈0.1 dB 對應的 K 與線寬（只看比峰值更過耦合的那一側）：")
    res = np.array([er_for(1.2, K, fsr_nm, L_cm, SAMPLE_NM, dalpha_cm=-0.13) for K in ks])   # 舊 Drude 實跑的 Δα = -0.13
    i_pk = int(np.argmax(res[:, 0]))
    cand = [j for j in range(i_pk, len(ks)) if res[j, 0] <= 0.1]
    if cand:
        j = cand[0]
        print(f"  K≈{ks[j]:.4f}，凹谷深 {res[j, 1]:.2f}，半高寬 {res[j, 2]:.3f} nm（{res[j, 2] / SAMPLE_NM:.0f} 點/FWHM）")


if __name__ == "__main__":
    main()
