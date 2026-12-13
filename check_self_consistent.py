# -*- coding: utf-8 -*-
"""
自洽性檢查：只對「一組參數」驗證「用 OFF 共振場算 Δn_eff」的近似夠不夠好。

做法（迭代一次）：
  0. 參考、OFF 模擬，找到 OFF 共振波長 λ_off。
  1. 在 λ_off 取 OFF 場 -> Δn_eff⁽⁰⁾、Δα_eff⁽⁰⁾（這就是主程式 evaluate 用的值）。
  2. 用 Δn_eff⁽⁰⁾ 建 ON 的環，跑 ON，找到 ON 共振波長 λ_on。
  3. 在 λ_on 對「ON 的環」取場 -> Δn_eff⁽¹⁾、Δα_eff⁽¹⁾。
  4. 印出兩者的相對差。差遠小於 1% 就表示 OFF 取場夠用，不需要每個設計都迭代。
  （要更嚴謹可再用 Δn_eff⁽¹⁾ 重跑 ON，但差已經很小時沒有必要。）
執行：python check_self_consistent.py          （或 mpirun -np 4 python check_self_consistent.py）
結果與 evaluate 一樣用 PARAMS；PN_FROM_PHYSICS 必須為 True（要有新增層位置才能取場）。
"""
import numpy as np
import meep as mp
import micro_ring_modulator_meep as M


def field_eff(p, medium, lam_um, phys):
    """在波長 lam_um、環材料 medium 的結構上取 Ez 頻域場，回傳場加權的 Δn_eff 等（呼叫的是主程式的函式）。"""
    fields = {}
    M.run_spectrum(p, True, medium, field_wvl_um=lam_um, fields_out=fields)   # 取場（所有 MPI rank 都要呼叫）
    bus_y, _, _ = M.cell_geometry(p)
    return M.effective_from_field(p, fields["x"], fields["y"], fields["w"], fields["Ez"], lam_um, phys, bus_y)


def main(p=None):
    p = M.resolve_pn_params(dict(p or M.PARAMS))         # 由摻雜算出 ALPHA_DOPE
    if not p.get("PN_FROM_PHYSICS", False):
        raise ValueError("需要 PN_FROM_PHYSICS=True")
    phys = M.pn_carrier_physics(p)

    # --- 0. 參考與 OFF 光譜 ---
    freqs, ref_flux, _, _ = M.run_spectrum(p, with_ring=False)
    off_medium = M.si_medium(p["N_SI"], 0.0, p["ALPHA_DOPE"])
    _, off_flux, _, _ = M.run_spectrum(p, True, off_medium)
    wvl = 1 / freqs
    order = np.argsort(wvl)                              # 波長由短到長
    wvl, T_off = wvl[order], (off_flux / ref_flux)[order]
    lam_off = M.analyze_dip(wvl, T_off)["lam0"]          # OFF 共振波長 (µm)

    # --- 1. OFF 取場（主程式的做法）---
    eff0 = field_eff(p, off_medium, lam_off, phys)

    # --- 2. 用 eff0 跑 ON，找 ON 的共振波長 ---
    on_medium = M.si_medium(p["N_SI"], eff0["dn_eff"], max(p["ALPHA_DOPE"] + eff0["dalpha_eff_cm"], 0.0))
    _, on_flux, _, _ = M.run_spectrum(p, True, on_medium)
    T_on = (on_flux / ref_flux)[order]
    lam_on = M.analyze_dip(wvl, T_on)["lam0"]

    # --- 3. 在 ON 的結構、ON 的共振波長取場 ---
    eff1 = field_eff(p, on_medium, lam_on, phys)

    # --- 4. 比較 ---
    if mp.am_master():
        for key, name in (("dn_eff", "Δn_eff"), ("dalpha_eff_cm", "Δα_eff (cm^-1)"), ("gamma_p", "Γ_p"), ("gamma_n", "Γ_n")):
            a, b = eff0[key], eff1[key]
            print(f"{name:>14s}: OFF 場 = {a:+.4e}   ON 場 = {b:+.4e}   相對差 = {(b - a) / a * 100:+.2f}%")
        print(f"共振波長：OFF {lam_off * 1e3:.4f} nm，ON {lam_on * 1e3:.4f} nm（位移 {(lam_on - lam_off) * 1e3:+.4f} nm）")


if __name__ == "__main__":
    main()
