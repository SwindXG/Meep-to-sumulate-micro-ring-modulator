#!/usr/bin/env python3
"""
analyze_kR_spectra.py —— 檢查 run_kgap_R.sh 存下來的光譜（kR_s1_R*.npz、kR_s2_R*_g*.npz）為什麼 R=3、R=5 對不上單一共振模型
================================================================================================================
背景（R=3、4、5 的 K(gap) 結果）：R=2.5 與 R=4 的「半高寬」與「最低穿透率」可以用同一個單通道耦合模態理論解釋
（殘差 0.4~0.6%），R=3 與 R=5 不行：半高寬比深度推出來的寬（R=5 在 gap 0.30~0.45 都停在 0.135~0.175 nm），
懷疑窗口裡有第二個共振（環本身是多模，V=2.46，第二組共振會疊在主共振旁）或凹谷不是單純的 Lorentz 形。
這支程式不跑 Meep，只讀 npz，做三件事：
  1. 列出窗口內所有「比基線低 3% 以上」的局部凹谷（位置、深度）：多出來的凹谷就是第二組共振。
  2. 量主凹谷左右兩側的半高半寬：不對稱 = 旁邊有別的共振在拉。
  3. 用單通道 all-pass 模型（K、ε、λ0 三個自由參數，FSR 由假設的 ng 決定）擬合主凹谷附近 ±4 個半高寬，
     印出擬合殘差均方根、K、等效損耗 α = ε/L：殘差大或 α 遠離施加值（3.175 cm^-1）就是單通道模型不夠。
用法：python analyze_kR_spectra.py data/kgap_R/kR_s1_R*.npz data/kgap_R/kR_s2_R*_g*.npz        （檔名要含 R 與 gap，由 --R/--gap 或檔名解析）
      python analyze_kR_spectra.py 檔案... --ng 2.9 --key gauss_T_mode
離線自我測試：python analyze_kR_spectra.py selftest
"""
import argparse
import os
import re
import sys
import numpy as np
from scipy.optimize import least_squares


def allpass_T(dlam_nm, K, eps, fsr_nm):
    """單通道 all-pass 環的功率穿透率；dlam_nm = 偏離共振的波長 (nm)，K = 功率耦合，eps = 單圈功率損耗。"""
    d = 2 * np.pi * dlam_nm / fsr_nm
    a, t = np.exp(-eps / 2), np.sqrt(np.clip(1 - K, 1e-9, 1))
    return (a * a - 2 * a * t * np.cos(d) + t * t) / (1 - 2 * a * t * np.cos(d) + a * a * t * t)


def analyze(wvl, T, R, ng=2.9, label=""):
    """分析一條穿透率曲線（wvl 單位 nm，由小到大）。回傳 dict，並把結果印出。"""
    base = float(np.percentile(T, 90))                         # 基線：第 90 百分位
    Tn = T / base                                              # 正規化，讓基線 = 1
    i0 = int(np.argmin(Tn))                                    # 主凹谷
    lam0, tmin = float(wvl[i0]), float(Tn[i0])
    half = (1 + tmin) / 2                                      # 半高位準
    # 1) 左右兩側各自的半高半寬（線性內插）
    def cross(idx_range):
        for a_, b_ in idx_range:
            if (Tn[a_] - half) * (Tn[b_] - half) <= 0 and Tn[a_] != Tn[b_]:
                return wvl[a_] + (half - Tn[a_]) * (wvl[b_] - wvl[a_]) / (Tn[b_] - Tn[a_])
        return np.nan
    left = cross([(j, j - 1) for j in range(i0, 0, -1)])
    right = cross([(j, j + 1) for j in range(i0, len(Tn) - 1)])
    hl, hr = lam0 - left, right - lam0
    # 2) 其他局部凹谷（比基線低 3% 以上、離主凹谷超過 3 個半高寬）
    fw = (hl + hr) if np.isfinite(hl + hr) else np.nan
    others = []
    for j in range(2, len(Tn) - 2):
        if Tn[j] < Tn[j - 1] and Tn[j] <= Tn[j + 1] and Tn[j] < 0.97 and (np.isnan(fw) or abs(wvl[j] - lam0) > 3 * fw):
            others.append((float(wvl[j]), float(Tn[j])))
    # 3) 單通道擬合（主凹谷附近 ±4 個半高寬；FSR 由 ng 假設）
    fsr = lam0 ** 2 / (ng * 2 * np.pi * R * 1e3)
    L_cm = 2 * np.pi * R * 1e-4
    w = np.abs(wvl - lam0) <= 4 * (fw if np.isfinite(fw) else 0.3)
    res = None
    if w.sum() >= 8:
        def resid(th):
            K, eps, dl = th
            return allpass_T(wvl[w] - lam0 - dl, K, eps, fsr) - Tn[w]
        s = least_squares(resid, [0.01, 0.006, 0.0], bounds=([1e-5, 1e-5, -0.5], [0.5, 0.5, 0.5]))
        res = dict(K=float(s.x[0]), alpha=float(s.x[1] / L_cm), rms=float(np.sqrt(np.mean(s.fun ** 2))))
    print(f"{label}  λ0={lam0:.3f} nm  Tmin={tmin:.3f}  左半寬={hl:.3f} 右半寬={hr:.3f} nm（"
          f"{'對稱' if np.isfinite(hl+hr) and abs(hl-hr) < 0.15*(hl+hr)/2*2 else '不對稱！'}）"
          + (f"  單通道擬合：K={res['K']:.4f} α={res['alpha']:.2f} cm^-1 殘差rms={res['rms']:.3f}" if res else "  （點數不足，沒擬合）"))
    if others:
        print("     其他凹谷：" + "；".join(f"{l:.2f} nm（T={t:.2f}）" for l, t in others[:6]))
    return dict(lam0=lam0, tmin=tmin, hl=hl, hr=hr, others=others, fit=res)


def selftest():
    """合成資料測試：(a) 單一共振 -> 擬合回得到 K、α；(b) 旁邊加第二個共振 -> 偵測到其他凹谷且殘差變大。"""
    R, ng, lam0 = 4.0, 2.9, 1531.25
    fsr = lam0 ** 2 / (ng * 2 * np.pi * R * 1e3)
    L = 2 * np.pi * R * 1e-4
    x = np.arange(-6, 6, 0.004) + lam0
    T1 = allpass_T(x - lam0, 0.0102, 3.175 * L, fsr)
    r = analyze(x, T1, R, ng, "(a) 單一共振")
    assert abs(r["fit"]["K"] - 0.0102) < 5e-4 and abs(r["fit"]["alpha"] - 3.175) < 0.15 and not r["others"]
    T2 = T1 * allpass_T(x - lam0 - 0.9, 0.004, 3.175 * L, fsr)         # 0.9 nm 外再放一個共振
    r2 = analyze(x, T2, R, ng, "(b) 加第二共振")
    assert r2["others"], "應偵測到第二個凹谷"
    print("selftest 通過")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="npz 檔，或 selftest")
    ap.add_argument("--ng", type=float, default=2.9, help="假設的群折射率（只影響 FSR，進而影響 K、α 的換算）")
    ap.add_argument("--key", default="gauss_T_mode", help="npz 內要分析的曲線（gauss_T_mode 或 gauss_T_flux）")
    a = ap.parse_args()
    if a.files[0] == "selftest":
        return selftest()
    for f in a.files:
        m = re.search(r"R([0-9.]+?)(?:_g([0-9.]+))?\.npz$", os.path.basename(f))         # 例：kR_s2_R5_g0.40.npz、kR_s1_R3.npz
        if not m:
            print(f"{f}：檔名解析不出 R，略過"); continue
        R = float(m.group(1)); label = f"{f}"
        d = np.load(f)
        analyze(d["wvl_nm"], d[a.key], R, a.ng, label)


if __name__ == "__main__":
    main()
