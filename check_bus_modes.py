"""
check_bus_modes.py —— 診斷步驟 1：只有直波導（沒有環）時，光源與監測器到底量到什麼
===============================================================================
目的：回答「監測器收到的功率，有多少是真正的基模？」
  - 用與主程式完全相同的 Ez 線源與 3W 通量線（方法 A），再加一個模態監測器；
  - 比較：基模功率 / 總通量、奇模功率 / 總通量；
  - 比較不同監測線長（1W、2W、3W）與不同位置（往光源方向 3 µm）的通量，看有沒有雜散輻射被收進來。
判讀：
  - 基模比例 >= 約 0.9，而且不同線長、位置的通量幾乎一樣 -> 監測器沒有稀釋凹谷，原因要往環或模擬時間找；
  - 基模比例明顯偏低，或通量隨線長／位置變動 -> 光源與監測器要改成本徵模式（見 check_eigenmode_ring.py）。
用法（尚未在真實 Meep 上驗證）：
    mpirun -np 4 python check_bus_modes.py --resolution 20
只有直波導，跑得很快（預計幾分鐘內，這是估計）。
"""
import argparse
import os
import numpy as np
import meep as mp
import micro_ring_modulator_meep as mrm        # 重用主程式的參數與幾何
import mode_check_common as mcc


def main():
    ap = argparse.ArgumentParser(description="直波導模態診斷（不含環）")
    ap.add_argument("--resolution", type=int, default=20, help="解析度（每 µm 像素數）")
    ap.add_argument("--R", type=float, default=2.5, help="環半徑 (µm)；沒有環，但計算區域大小由它決定")
    ap.add_argument("--gap", type=float, default=0.25, help="gap (µm)；同上，只影響計算區域大小")
    ap.add_argument("--center-nm", type=float, default=1532.0, help="窗口中心 (nm)")
    ap.add_argument("--half-window-nm", type=float, default=10.0, help="窗口半寬 (nm)")
    ap.add_argument("--spacing-nm", type=float, default=0.05, help="取樣間隔 (nm)；沒有凹谷，不用很細")
    ap.add_argument("--w-bus", type=float, default=None, help="直波導寬度 (µm)；不給 = 與環相同（0.5）")
    ap.add_argument("--out", default="data/mode_check/bus_modes.npz", help="結果存檔")
    a = ap.parse_args()

    p = mcc.make_params(mrm, a.resolution, a.R, a.gap, a.center_nm, a.half_window_nm, a.spacing_nm, w_bus=a.w_bus)
    master = mp.am_master()
    if master:
        print(f"[直波導診斷] 解析度 {a.resolution}，窗口 {a.center_nm - a.half_window_nm:.1f}~"
              f"{a.center_nm + a.half_window_nm:.1f} nm，{p['NFREQ']} 點；Ez 線源（與主程式相同）")

    # --- 直波導的有效折射率：解析公式 vs Meep 實解（確認 W_BUS 是否真的單模，以及網格是否影響）---
    wb = mrm.bus_width(p)
    V, modes = mcc.slab_modes(p["N_SI"], p["N_CLAD"], wb, a.center_nm / 1e3)
    neff_meep = mcc.meep_bus_neff(mrm, mp, p)
    if master:
        print(f"直波導寬 {wb} µm：V = {V:.3f}（單模條件 V < {np.pi / 2:.3f}）-> {'單模' if V < np.pi / 2 else '雙模（或更多）'}")
        print("  解析公式導模：" + "，".join(f"{par} n_eff={ne:.3f}" for par, ne in modes))
        print("  Meep(MPB) 實解：" + "，".join(f"{k} n_eff={v:.3f}" if v else f"{k} 無（截止或求解失敗）"
                                          for k, v in neff_meep.items()))
    r = mcc.run_case(mrm, mp, p, with_ring=False, source_kind="gauss", extra_flux=True)
    flux, pe, po = r["flux"], r["p_even"], r["p_odd"]
    n = len(flux)
    idx = [0, n // 2, n - 1]                              # 窗口兩端與中心
    if master:
        print(f"\n模擬結束時間 {r['t_end']:.0f}（Meep 時間單位）")
        print("波長(nm)   總通量(3W)   基模功率    基模/總通量   奇模/總通量")
        for i in idx:
            print(f"{r['wvl_nm'][i]:8.2f}  {flux[i]:11.4g}  {pe[i]:10.4g}  {pe[i]/flux[i]:11.3f}  "
                  f"{po[i]/flux[i]:11.3f}")
        print(f"全窗口平均：基模/總通量 = {np.mean(pe/flux):.3f}，奇模/總通量 = {np.nanmean(po/flux):.3f}")
        print("\n不同監測線／位置的通量（相對於 3W 線，窗口平均）：")
        for key, label in (("L1", "1W 線"), ("L2", "2W 線"), ("far", "往光源方向 3 µm 的 3W 線")):
            length, f = r["extra"][key]
            print(f"  {label}（長 {length:.2f} µm）：{np.mean(f/flux):.3f}")
        print("\n判讀：基模/總通量 >= 0.9 且上面三個比值接近 1 -> 監測器沒有稀釋凹谷；否則光源/監測器要改成本徵模式。")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        np.savez(a.out, wvl_nm=r["wvl_nm"], flux=flux, p_even=pe, p_odd=po)
        print(f"已存 {a.out}")


if __name__ == "__main__":
    main()
