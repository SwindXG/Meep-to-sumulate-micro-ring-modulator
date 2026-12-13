# -*- coding: utf-8 -*-
"""
離線分析掃描存下來的光譜（.npz），不用重跑 Meep，也不需要安裝 Meep。
對每個檔案印出：OFF 凹谷的深度、半高寬 FWHM、Q、頻率取樣是否夠細、凹谷附近的 ER。
用途：判斷環是「過度耦合」還是「耦合不足」，以及 ER 偏低是因為凹谷淺還是取樣太粗。
用法：python analyze_spectra.py data/scan_v2/spectra2_g0.25 data/scan_v2/spectra2_g0.30 ...   （給資料夾，或直接給 .npz 檔）
npz 內容（由 micro_ring_modulator_meep.evaluate 存）：wvl_um（µm）、T_off、T_on。
"""
import glob
import os
import sys
import numpy as np


def analyze(wvl_um, T_off, T_on):
    """回傳 OFF 凹谷的指標 dict。所有波長單位 nm。"""
    wvl = np.asarray(wvl_um) * 1e3                          # µm -> nm
    order = np.argsort(wvl)                                 # 波長由短到長
    wvl, T0, T1 = wvl[order], np.asarray(T_off)[order], np.asarray(T_on)[order]
    k = int(np.argmin(T0))                                  # 最深的凹谷（窗口內可能有多個，取最深）
    base = float(np.percentile(T0, 95))                     # 基線：取高百分位，避開凹谷本身
    depth = base - T0[k]                                    # 凹谷深度（以基線為準）
    half = base - depth / 2                                 # 半深度的穿透率
    i = k
    while i > 0 and T0[i] < half:                           # 往短波長走到穿過半深度
        i -= 1
    j = k
    while j < len(T0) - 1 and T0[j] < half:                 # 往長波長走到穿過半深度
        j += 1
    # 線性內插求更準的交叉點（避免被取樣間隔量化）
    def cross(a, b):
        return wvl[a] + (half - T0[a]) / (T0[b] - T0[a]) * (wvl[b] - wvl[a]) if T0[b] != T0[a] else wvl[a]   # a、b 是索引，回傳波長
    left = cross(i, min(i + 1, len(T0) - 1)) if i < k else wvl[k]
    right = cross(j, max(j - 1, 0)) if j > k else wvl[k]
    fwhm = abs(right - left)
    step = float(np.median(np.diff(wvl)))                   # 頻率取樣間隔換成波長的大小 (nm)
    dT = np.abs(T1 - T0)
    m = int(np.argmax(dT))                                  # 雷射放在 |T_on − T_off| 最大處
    bright, dark = max(T0[m], T1[m]), min(T0[m], T1[m])
    return dict(lam0=wvl[k], depth=depth, fwhm=fwhm, Q=wvl[k] / fwhm if fwhm > 0 else np.nan,
                pts=fwhm / step if step > 0 else np.nan, er=10 * np.log10(bright / max(dark, 1e-12)),
                dTmax=dT[m], tmin=T0[k])


def main(paths):
    files = []
    for p in paths:                                         # 資料夾就展開成裡面的所有 npz
        files += sorted(glob.glob(os.path.join(p, "*.npz"))) if os.path.isdir(p) else [p]
    print(f"{'檔案':<34}{'λ0(nm)':>9}{'深度':>8}{'FWHM(nm)':>10}{'Q':>8}{'點數/FWHM':>11}{'ER(dB)':>8}")
    for f in files:
        d = np.load(f)
        r = analyze(d["wvl_um"], d["T_off"], d["T_on"])
        warn = "  <-- 取樣太粗(<5 點)，深度與 ER 會被低估" if r["pts"] < 5 else ""
        print(f"{os.path.basename(f):<34}{r['lam0']:9.2f}{r['depth']:8.3f}{r['fwhm']:10.3f}{r['Q']:8.0f}{r['pts']:11.1f}{r['er']:8.3f}{warn}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["."])
