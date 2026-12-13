"""
check_eigenmode_ring.py —— 診斷步驟 2：同一個點，換光源／換監測方式，看凹谷深度會不會變
===============================================================================
目的：找出凹谷深度被壓在 0.18 以下的原因。同一個點（預設 R 2.5、gap 0.25、解析度 20、OFF 狀態）跑 4 次模擬：
    1. 直波導參考 + Ez 線源（與主程式相同）
    2. 有環 + Ez 線源（與主程式相同）
    3. 直波導參考 + 本徵模式光源（只激發基模）
    4. 有環 + 本徵模式光源
每次同時記錄兩種穿透率：
    T_flux = 有環通量 / 參考通量     （主程式的算法）
    T_mode = 有環基模功率 / 參考基模功率   （只看基模）
共 4 條曲線，各量凹谷深度與半高寬。
判讀（耦合模態理論預測：總吸收 3.175 cm^-1 時深度約 0.41；半高寬約 0.35 nm）：
  - T_mode 的深度接近 0.4，T_flux 仍很淺   -> 元兇是監測器（通量線混進了其他成分）；
  - 只有「本徵光源 + T_mode」變深          -> 光源與監測器兩者都有問題；
  - 4 條曲線深度都差不多、都很淺           -> 與光源／監測器無關，要查環（多模、第二組共振）或模擬時間。
另外會印出「有環時通量中基模／奇模的比例」與模擬結束時間，用來檢查是否跑得夠久
（環內光衰減時間約 Q·λ/(2π) ≈ 1000 個 Meep 時間單位）。
用法（尚未在真實 Meep 上驗證；有環的模擬每次約 3~5 分鐘，共兩次，這是依先前結果的估計）：
    mpirun -np 4 python check_eigenmode_ring.py --resolution 20 --center-nm 1532.04
注意：模態監測器要在每個頻率點解一次波導截面的模態；點數 2000 時這一步可能要多花幾分鐘，
      嫌慢可把 --spacing-nm 調大（但太粗會低估深度，建議不要大於 0.02）。
"""
import argparse
import os
import numpy as np
import meep as mp
import micro_ring_modulator_meep as mrm
import mode_check_common as mcc


def main():
    ap = argparse.ArgumentParser(description="同一點比較光源與監測方式對凹谷深度的影響")
    ap.add_argument("--resolution", type=int, default=20, help="解析度")
    ap.add_argument("--R", type=float, default=2.5, help="環半徑 (µm)")
    ap.add_argument("--gap", type=float, default=0.25, help="gap (µm)")
    ap.add_argument("--center-nm", type=float, default=1532.04,
                    help="窗口中心 (nm)；請用同一解析度下量到的 lam0_off_nm（解析度 20 為 1532.04）")
    ap.add_argument("--half-window-nm", type=float, default=10.0, help="窗口半寬 (nm)")
    ap.add_argument("--spacing-nm", type=float, default=0.01, help="取樣間隔 (nm)；半高寬約 0.35 nm 時有 35 點")
    ap.add_argument("--alpha-extra", type=float, default=0.0, help="額外損耗 (cm^-1)")
    ap.add_argument("--w-bus", type=float, default=None,
                    help="直波導寬度 (µm)；不給 = 與環相同（0.5，雙模）；建議 0.30（單模）")
    ap.add_argument("--ring-dx-px", type=float, default=0.0,
                    help="環心沿 x 平移幾個像素（診斷格點假象用，例如 0.5）；不改變 gap")
    ap.add_argument("--out", default="data/mode_check/eigcheck.npz", help="結果存檔")
    ap.add_argument("--sources", nargs="+", default=["gauss"], choices=["gauss", "eigen"],
                    help="要比較的光源；上一輪已證明 gauss 與 eigen 結果相同，預設只跑 gauss 省一半時間")
    a = ap.parse_args()

    p = mcc.make_params(mrm, a.resolution, a.R, a.gap, a.center_nm, a.half_window_nm, a.spacing_nm,
                        a.alpha_extra, w_bus=a.w_bus)
    p["RING_DX"] = a.ring_dx_px / a.resolution          # 像素 -> µm
    master = mp.am_master()
    if master:
        print(f"[環診斷] R={a.R}, gap={a.gap}, 直波導寬 {mrm.bus_width(p)}, 解析度 {a.resolution}, 總吸收 {p['ALPHA_DOPE']:.3f} cm^-1, "
              f"窗口 {a.center_nm - a.half_window_nm:.1f}~{a.center_nm + a.half_window_nm:.1f} nm, {p['NFREQ']} 點")

    # --- 跑 4 次（兩種光源 × 有無環）---
    runs = {}
    for kind in a.sources:
        for ring in (False, True):
            if master:
                print(f"  跑：光源={kind}，{'有環' if ring else '參考（無環）'} ...", flush=True)
            runs[(kind, ring)] = mcc.run_case(mrm, mp, p, with_ring=ring, source_kind=kind)

    if not master:
        return
    # --- 算兩種穿透率並量凹谷 ---
    rows, save = [], {}
    for kind in a.sources:
        ref, rng = runs[(kind, False)], runs[(kind, True)]
        wvl = rng["wvl_nm"]
        for name, T in (("T_flux", rng["flux"] / ref["flux"]), ("T_mode", rng["p_even"] / ref["p_even"])):
            s = mcc.dip_stats(wvl, T)
            rows.append((kind, name, s))
            save[f"{kind}_{name}"] = T
    print("\n光源      量法     基線    最低點   深度    λ0(nm)    半高寬(nm)  點數/FWHM")
    for kind, name, s in rows:
        print(f"{kind:<8}  {name:<7}  {s['base']:.3f}   {s['tmin']:.3f}   {s['depth']:.3f}   "
              f"{s['lam0']:.2f}   {s['fwhm']:9.3f}   {s['pts']:8.1f}")

    # --- 有環時，通量裡基模與奇模各占多少（窗口兩端 = 離共振遠；共振點 = 基模最低的那個頻率）---
    for kind in a.sources:
        ref, r = runs[(kind, False)], runs[(kind, True)]
        off = np.r_[0:len(r["flux"]) // 10, -(len(r["flux"]) // 10):0]   # 兩端（遠離共振）的點
        print(f"\n光源 {kind}：窗口兩端（離共振遠）基模/總通量 = {np.mean(r['p_even'][off] / r['flux'][off]):.3f}，"
              f"奇模/總通量 = {np.nanmean(r['p_odd'][off] / r['flux'][off]):.3f}；有環模擬結束於 t = {r['t_end']:.0f}")
        k = int(np.argmin(r["p_even"] / ref["p_even"]))           # 共振點
        n0 = ref["flux"][k]                                       # 以參考通量為 1（入射功率）
        f, e, o = r["flux"][k] / n0, r["p_even"][k] / n0, r["p_odd"][k] / n0
        eb, ob = r["p_even_bwd"][k] / n0, r["p_odd_bwd"][k] / n0
        print(f"  共振點（{r['wvl_nm'][k]:.2f} nm）功率分配（入射 = 1）：總通量 {f:.3f}；前進基模 {e:.3f}；前進奇模 {o:.3f}；"
              f"其餘（非導模，如輻射）{f - e - o:.3f}；反向基模 {eb:.3f}、反向奇模 {ob:.3f}")
        # 用耦合模態理論反推：以基模功率比的深度與半高寬 -> K 與等效總吸收
        s_m = mcc.dip_stats(r["wvl_nm"], r["p_even"] / ref["p_even"])
        K, eps, a_eff = mcc.cmt_invert(s_m["depth"], s_m["fwhm"], s_m["lam0"], a.R)
        # K 另一種求法：半高寬扣掉施加損耗（不依賴深度；ng=2.9 是假設值）
        k_fw = mcc.k_from_fwhm(s_m["fwhm"], s_m["lam0"], a.R, p["ALPHA_DOPE"])
        print(f"  K（半高寬 − 施加損耗）= {k_fw:.4f}；λ0 = {s_m['lam0']:.2f} nm；半高寬 = {s_m['fwhm']:.3f} nm；"
              f"共振點最低穿透率 = {s_m['tmin']:.3f}")
        dips = mcc.find_dips(r["wvl_nm"], r["p_even"] / ref["p_even"])    # 窗口內完整的共振
        fsr_m, ng_m = mcc.ng_from_dips(dips, a.R)
        if ng_m is not None:                                              # 窗口含 2 個以上完整共振時才量得到
            print(f"  共振列表：{', '.join(f'{d[0]:.2f}' for d in dips)} nm；FSR 實測 = {fsr_m:.2f} nm；"
                  f"ng（由 FSR 實測）= {ng_m:.3f}")
        print(f"  CMT 反推（基模功率比，群折射率假設 2.9）：K = {K:.4f}，等效總吸收 α_eff = {a_eff:.2f} cm^-1"
              f"（施加 {p['ALPHA_DOPE']:.2f}）。此反推只在奇模功率≈0（單通道）時成立；奇模功率明顯不為 0 時請忽略")
    print("\n對照：耦合模態理論預測（總吸收 3.175 cm^-1）深度約 0.41、半高寬約 0.35 nm；先前通量法實測深度 0.087。")
    # 反射：有環時光源與環之間的反向基模功率 / 參考（無環）的前進基模功率
    for kind in a.sources:
        ref, r = runs[(kind, False)], runs[(kind, True)]
        Rr = r["refl_bwd"] / ref["refl_fwd"]
        Rref = ref["refl_bwd"] / ref["refl_fwd"]
        k = int(np.argmax(Rr))
        print(f"\n光源 {kind}：反射（環 -> 光源方向，基模）最大 {Rr[k]:.4f} @ {r['wvl_nm'][k]:.3f} nm；"
              f"無環參考的反射最大 {np.max(Rref):.2e}（應≈0）；環心平移 {a.ring_dx_px} 像素")
        save[f"{kind}_R_refl"] = Rr
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, wvl_nm=runs[(a.sources[0], True)]["wvl_nm"], **save)
    print(f"已存 {a.out}")


if __name__ == "__main__":
    main()
