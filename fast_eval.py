#!/usr/bin/env python3
"""
fast_eval.py —— 微環調變器的「快速評估」：短時間 Harminv + 耦合模態理論（CMT），每個設計約 2 分鐘（單核）
=====================================================================================================
為什麼可以這樣做：
  全通環在單一共振附近的穿透率是嚴格的洛倫茲形，只由三個數決定：共振波長 λ0、本徵 Q_i（環自己的損耗）、
  耦合 Q_e（漏進直波導）。實測 R=2.5、gap 0.40：用 Harminv 量到的 Q_i、Q_L 畫出的 CMT 曲線與 Meep 完整光譜的
  rms 只差 0.0018；而 Harminv 只要跑約 4000 個時間單位（約 0.8 個能量壽命）就能量到與長時間模擬相同的 Q。
  原本 evaluate 要把場衰減到 1e-6（約 14 個能量壽命）跑三次，一個設計約 40 分鐘。

流程（每個設計）：
  1. 只有環（沒有直波導）的 OFF 模擬 + Harminv -> 本徵 Q_i 與 λ_i。只和環的幾何、材料有關，用 cache 重用。
  2. 有直波導的 OFF 模擬 + Harminv -> 負載 Q_L 與 λ0；同時在 λ_i 記錄環的頻域場，算 Δn_eff、Δα_eff
     （與主程式 effective_from_field 同一套公式）。
     Q_e = 1 / (1/Q_L − 1/Q_i)。
  3. 有直波導的 ON 模擬（環 = N_SI + Δn_eff、吸收 = 基線 + Δα_eff）+ Harminv -> λ_on、Q_L,on；
     Q_e 與 OFF 相同（直波導與 gap 不變），Q_i,on = 1 / (1/Q_L,on − 1/Q_e)。
  4. 用 CMT 公式畫 OFF、ON 穿透率，在細網格上算 ER、IL、OMA、ER@IL≤上限（與主程式 modulator_metrics 同一套）。

有效性檢查（不合格時 valid=False）：
  - Harminv 在目標共振附近（2 倍線寬內）找到第二個振幅相當的模：可能是 CW/CCW 分裂（網格假象），CMT 不適用。
  - Q_L ≥ Q_i（耦合 Q 算出負值或無限大）：量測不一致。
  - 找不到 Q > 1000 的模態。
限制：
  - 只描述單一、孤立的共振；寄生模（第二徑向模）若在線寬附近會被上面的檢查擋下。
  - 抽樣用主程式 evaluate 跑完整光譜複驗（建議每批約 5%），見 compare 子命令。

用法：
  python fast_eval.py one --R 2.5 --gap 0.40            單點（其他參數用主程式 PARAMS）
  python fast_eval.py one --R 2.5 --gap 0.40 --vrev 4   改偏壓
  python fast_eval.py sweep --R 2.5 --gap-range 0.36 0.42 0.005 --center-nm 1531.95 --half-window-nm 6 \
         --jobs 6 --out data/fast_eval/fast_gap_R2.5.csv            平行掃 gap（先算一次只有環，再同時開 6 個單核行程）
  建議單核、同時開多個工作（這台機器記憶體頻寬受限，約 6 個同時跑最划算）；「只有環」的結果存在 data/fast_eval/fast_ring_cache.json
"""
import argparse
import contextlib
import csv
import fcntl
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import meep as mp

with contextlib.redirect_stdout(io.StringIO()):          # 主程式匯入時會印參數說明，這裡不需要
    import micro_ring_modulator_meep as M

T_MIN = 4000.0          # Harminv 取樣時間下限（Meep 時間單位）：R=2.5、Q≈21000 時 4000 已與長模擬的 Q 相同
T_LIFETIMES = 0.4       # 取樣時間至少要有幾個能量壽命（τ = Q/ω）；實測 0.42τ（Q_i=37000、T=4000）已與長模擬相同；高 Q 時自動拉長
Q_MIN = 1000.0          # 視為共振模態的最低 Q（濾掉 Harminv 找到的雜訊或低 Q 的漏模）
SPLIT_AMP_RATIO = 0.1   # 另一個模的振幅超過主模的這個比例、且落在 SPLIT_FWHM 倍線寬內，就判定為分裂
SPLIT_FWHM = 2.0
SPLIT_SAME = 0.02       # 兩個取樣點看到的模相距不到 0.02 倍線寬、且 Q 相差 < SAME_Q_TOL，才視為同一個模。
                        #   同一個模在不同取樣點的 Harminv 結果幾乎完全相同；實測 R=3 有相距 0.1 倍線寬、Q 差 30% 的兩個模
                        #   （比線寬還小的分裂），用寬鬆的門檻會被誤判成同一個模，而這種分裂已會讓凹谷變淺（Tmin 0.056 vs 0.021）。
SAME_Q_TOL = 0.05
PROBE_ANGLES = (np.pi / 2, 2.47, np.pi, 3.83)   # Harminv 取樣點在環中心線上的角度 (rad)：上、左上、左、左下（避開下方的耦合區）


# ============================================================
# 1. 一次短模擬：Harminv（+ 選擇性取場）
# ============================================================
def _harminv_run(p, medium, with_bus, fcen, fwidth, T, field_wvl_um=None):
    """
    建立模擬（幾何與主程式 build_geometry 相同），窄頻高斯光源激發，光源結束後讓 Harminv 取樣 T 個時間單位。
    with_bus=False：拿掉直波導，點光源放在環內（量本徵 Q_i）。
    field_wvl_um：給了就在環附近記錄該波長的 Ez 頻域場（算 Δn_eff 用），回傳 (x, y, w, Ez)。
    回傳 (modes, fields)；modes = 每個取樣點一份 [(波長 µm, Q, 誤差, 振幅)] 清單。
    """
    bus_y, sx, sy = M.cell_geometry(p)
    geometry = M.build_geometry(p, True, medium)
    if not with_bus:
        geometry = geometry[1:]                                  # build_geometry 的第一個物件是直波導
    if with_bus:
        src_x = -sx / 2 + p["DPML"] + 0.5                        # 與主程式相同：直波導左端，離 PML 0.5 µm
        sources = [mp.Source(mp.GaussianSource(fcen, fwidth=fwidth), component=mp.Ez,
                             center=mp.Vector3(src_x, bus_y), size=mp.Vector3(0, M.bus_width(p)))]
    else:
        # 點光源放在環的中心線上；稍微偏離 x 軸，避免剛好落在某些駐波的節點
        ang = 0.3
        sources = [mp.Source(mp.GaussianSource(fcen, fwidth=fwidth), component=mp.Ez,
                             center=mp.Vector3(p["R"] * np.cos(ang), p["R"] * np.sin(ang)))]
    sim = mp.Simulation(cell_size=mp.Vector3(sx, sy), geometry=geometry, sources=sources,
                        boundary_layers=[mp.PML(p["DPML"])], resolution=p["RESOLUTION"],
                        default_material=mp.Medium(index=p["N_CLAD"]))
    # Harminv 取樣點：環中心線上幾個角度（避開下方的耦合區）。
    # 為什麼要多點：CW/CCW 分裂時，兩個分裂模是駐波（cos mφ、sin mφ），單一取樣點可能剛好落在其中一個的節點，
    # 只看得到一個模（實測 R=5、res20 單點漏抓了 0.08 nm 的分裂）。角度間隔取不規則，避免同時落在節點。
    hs = [mp.Harminv(mp.Ez, mp.Vector3(p["R"] * np.cos(a), p["R"] * np.sin(a)), fcen, fwidth)
          for a in PROBE_ANGLES]

    field_dft, meta, region = None, None, None
    if field_wvl_um is not None:
        half = p["R"] + p["W"] / 2 + p.get("EFF_MARGIN", 0.3)
        region = (mp.Vector3(0, 0), mp.Vector3(2 * half, 2 * half))
        field_dft = sim.add_dft_fields([mp.Ez], 1.0 / field_wvl_um, 0, 1,
                                       where=mp.Volume(center=region[0], size=region[1]))
        try:
            meta = M.dft_region_metadata(sim, field_dft, *region)
        except Exception:                                        # noqa: BLE001（網格還沒建好時先 init 再試）
            sim.init_sim()
            meta = M.dft_region_metadata(sim, field_dft, *region)

    sim.run(*[mp.after_sources(h) for h in hs], until_after_sources=T)
    modes = [[(1.0 / m.freq, float(m.Q), float(abs(m.err)), float(abs(m.amp)))
              for m in h.modes if m.freq > 0 and m.Q > 0] for h in hs]       # 每個取樣點一份清單

    fields = None
    if field_dft is not None:
        xs, ys, ws = meta
        ez = np.asarray(sim.get_dft_array(field_dft, mp.Ez, 0))
        ws = np.asarray(ws)
        if ws.shape != ez.shape and ws.size == ez.size:
            ws = ws.reshape(ez.shape)
        fields = (np.asarray(xs), np.asarray(ys), ws, ez)
    return modes, fields


def _pick_mode(modes_by_probe, lam_hint_um=None):
    """
    挑主模：所有取樣點中 Q > Q_MIN、振幅最大的；給了 lam_hint_um 就只看它附近 1 nm 內。
    回傳 (主模, 分裂旗標, 說明)。
    分裂判定：任一取樣點看到的模（振幅 ≥ 該點最大振幅的 SPLIT_AMP_RATIO 倍）不是主模本身
    （波長差 > SPLIT_SAME 倍線寬或 Q 差 > SAME_Q_TOL），且落在主模 SPLIT_FWHM 倍線寬以內。
    """
    cand = []
    for ms in modes_by_probe:
        ms = [m for m in ms if m[1] >= Q_MIN]
        if lam_hint_um is not None:
            ms = [m for m in ms if abs(m[0] - lam_hint_um) <= 1e-3] or ms
        if ms:
            amax = max(m[3] for m in ms)
            cand += [m for m in ms if m[3] >= SPLIT_AMP_RATIO * amax]
    if not cand:
        return None, False, "Harminv 找不到 Q > %g 的模態" % Q_MIN
    main = max(cand, key=lambda m: m[3])
    fwhm = main[0] / main[1]
    def same(m):
        return abs(m[0] - main[0]) <= SPLIT_SAME * fwhm and abs(m[1] - main[1]) <= SAME_Q_TOL * main[1]
    others = [m for m in cand if not same(m) and abs(m[0] - main[0]) <= SPLIT_FWHM * fwhm]
    if others:
        return main, True, ("主模 %.4f nm 附近有另一個模 %.4f nm（可能是 CW/CCW 分裂）"
                            % (main[0] * 1e3, others[0][0] * 1e3))
    return main, False, "ok"


def _measure(p, medium, with_bus, fcen, fwidth, lam_hint_um=None, field_wvl_um=None, t_max=60000.0):
    """跑一次短模擬並挑主模；取樣時間不夠 T_LIFETIMES 個能量壽命時，自動加長重跑（最多到 t_max）。"""
    T = T_MIN
    while True:
        modes, fields = _harminv_run(p, medium, with_bus, fcen, fwidth, T, field_wvl_um)
        main, split, note = _pick_mode(modes, lam_hint_um)
        if main is None:
            return None, split, note, fields, T
        tau = main[1] / (2 * np.pi / main[0])                   # 能量壽命 τ = Q/ω（Meep 單位，c = 1、長度 µm）
        need = T_LIFETIMES * tau
        if T >= need or T >= t_max:
            return main, split, note, fields, T
        T = min(max(need * 1.1, 2 * T), t_max)


# ============================================================
# 2. CMT 穿透率與指標
# ============================================================
def allpass_T(lam, lam0, Qi, Qe):
    """全通環單一共振的穿透率（洛倫茲）：T = ((λ−λ0)² + (γi−γe)²) / ((λ−λ0)² + (γi+γe)²)，γ = λ0/(2Q)。"""
    gi, ge = lam0 / (2 * Qi), lam0 / (2 * Qe)
    d2 = (lam - lam0) ** 2
    return (d2 + (gi - ge) ** 2) / (d2 + (gi + ge) ** 2)


_RING_CACHE = {}
# 「只有環」的結果另存檔案，讓平行的多個行程共用（同一組環只算一次）
RING_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fast_eval", "fast_ring_cache.json")


def _ring_cache_get(key):
    if key in _RING_CACHE:
        return _RING_CACHE[key]
    if os.path.exists(RING_CACHE_PATH):
        with open(RING_CACHE_PATH, encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            data = json.load(f)
        if repr(key) in data:
            mode, split, note = data[repr(key)]
            _RING_CACHE[key] = (tuple(mode) if mode else None, split, note)
            return _RING_CACHE[key]
    return None


def _ring_cache_put(key, value):
    _RING_CACHE[key] = value
    if not mp.am_master():
        return
    with open(RING_CACHE_PATH, "a+", encoding="utf-8") as f:      # a+：檔案不存在就建立；加鎖後整份重寫
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        txt = f.read()
        data = json.loads(txt) if txt.strip() else {}
        mode, split, note = value
        data[repr(key)] = [list(mode) if mode else None, bool(split), note]
        f.seek(0)
        f.truncate()
        json.dump(data, f, ensure_ascii=False, indent=1)


def fast_evaluate(p, verbose=True):
    """
    回傳 dict：與主程式 evaluate 相同的指標鍵（METRIC_KEYS），另加 Q_i、Q_e、Q_L、Q_i_on、Q_L_on、lam0_on_nm、
    dn_eff、dalpha_eff_cm、valid、reason、method='fast'、elapsed_s。
    """
    t_start = time.perf_counter()
    p = M.resolve_pn_params(dict(p))
    out = {k: np.nan for k in M.METRIC_KEYS}
    out.update(valid=False, reason="", method="fast")

    f_min, f_max = 1 / p["WVL_MAX"], 1 / p["WVL_MIN"]
    fcen, fwidth = (f_min + f_max) / 2, (f_max - f_min)       # 光源與 Harminv 的頻帶 = 主程式的掃描窗口
    off_medium = M.si_medium(p["N_SI"], 0.0, p["ALPHA_DOPE"])

    # --- 1. 本徵 Q_i（只有環）：用 cache ---
    key = (p["R"], p["W"], p["N_SI"], p["N_CLAD"], round(p["ALPHA_DOPE"], 9), p["RESOLUTION"], p["DPML"],
           p.get("RING_DX", 0.0), round(fcen, 9), round(fwidth, 9))
    cached = _ring_cache_get(key)
    if cached is None:
        cached = _measure(p, off_medium, False, fcen, fwidth)[:3]
        _ring_cache_put(key, cached)
    ring_mode, split_i, note_i = cached
    if ring_mode is None:
        out["reason"] = "只有環：" + note_i
        return _finish(out, t_start)
    lam_i, Qi = ring_mode[0], ring_mode[1]

    # --- 2. OFF（有直波導）+ 共振場 ---
    main, split, note, fields, _ = _measure(p, off_medium, True, fcen, fwidth,
                                            lam_hint_um=lam_i, field_wvl_um=lam_i)
    if main is None:
        out["reason"] = "OFF：" + note
        return _finish(out, t_start)
    lam0, QL = main[0], main[1]

    # Δn_eff、Δα_eff：與主程式同一套場加權（effective_from_field）
    if p.get("PN_FROM_PHYSICS", False):
        phys = M.pn_carrier_physics(p)
        bus_y = M.cell_geometry(p)[0]
        eff = M.effective_from_field(p, *fields, lam0, phys, bus_y)
    else:
        eff = dict(dn_eff=float(p["DN_EFF"]), dalpha_eff_cm=float(p["DALPHA_EFF"]))

    # --- 3. ON（有直波導）---
    on_medium = M.si_medium(p["N_SI"], eff["dn_eff"], max(p["ALPHA_DOPE"] + eff["dalpha_eff_cm"], 0.0))
    main_on, split_on, note_on, _, _ = _measure(p, on_medium, True, fcen, fwidth, lam_hint_um=lam0)
    if main_on is None:
        out["reason"] = "ON：" + note_on
        return _finish(out, t_start)
    lam_on, QL_on = main_on[0], main_on[1]

    # --- 4. 拆耦合 Q 與本徵 Q ---
    inv_Qe = 1 / QL - 1 / Qi
    if inv_Qe <= 0:
        out["reason"] = f"Q_L ({QL:.0f}) ≥ Q_i ({Qi:.0f})：無法拆出耦合 Q"
        return _finish(out, t_start)
    Qe = 1 / inv_Qe
    inv_Qi_on = 1 / QL_on - inv_Qe
    if inv_Qi_on <= 0:
        out["reason"] = f"ON：Q_L,on ({QL_on:.0f}) ≥ Q_e ({Qe:.0f})"
        return _finish(out, t_start)
    Qi_on = 1 / inv_Qi_on

    # --- 5. CMT 光譜與指標（與主程式 modulator_metrics 同一套）---
    shift = lam_on - lam0
    fw = max(lam0 / QL, lam_on / QL_on)
    lam = np.arange(min(lam0, lam_on) - 5 * fw, max(lam0, lam_on) + 5 * fw, min(lam0 / QL, lam_on / QL_on) / 2000)
    T_off = allpass_T(lam, lam0, Qi, Qe)
    T_on = allpass_T(lam, lam_on, Qi_on, Qe)
    il_max = p.get("ER_IL_MAX_DB", 3.0)
    mod = M._laser_metrics(lam, T_off, T_on, il_max)
    dphi, eta, vpil = M.phase_efficiency(shift, lam0, p)

    flags = [n for s, n in ((split_i, "只有環：" + note_i), (split, "OFF：" + note), (split_on, "ON：" + note_on)) if s]
    out.update(
        valid=not flags, reason="ok" if not flags else "；".join(flags),
        lam0_off_nm=lam0 * 1e3, lam0_on_nm=lam_on * 1e3, shift_nm=shift * 1e3,
        tuning_pm_per_V=(shift * 1e6 / p["V_REV"]) if p["V_REV"] > 0 else np.nan,
        ER_dB=mod["ER_mod"], IL_dB=mod["IL"], OMA=mod["OMA"],
        ER_IL_dB=mod["ER_IL"], IL_at_ER_IL_dB=mod["IL_at_ER_IL"], ER_raw_dB=np.nan,
        phase_eff_rad_per_V=eta, VpiL_Vcm=vpil,
        Q_i=Qi, Q_e=Qe, Q_L=QL, Q_i_on=Qi_on, Q_L_on=QL_on, Tmin_off=float(allpass_T(lam0, lam0, Qi, Qe)),
        dn_eff=eff["dn_eff"], dalpha_eff_cm=eff["dalpha_eff_cm"], metric_method="fast")
    if verbose and mp.am_master():
        print(f"[fast] R={p['R']} gap={p['GAP']}: λ0={lam0*1e3:.3f} nm, Q_i={Qi:.0f}, Q_e={Qe:.0f}, Q_L={QL:.0f}, "
              f"shift={shift*1e3:+.4f} nm, ER={mod['ER_mod']:.2f} dB (IL {mod['IL']:.2f}), "
              f"ER@IL≤{il_max:g}={mod['ER_IL']:.2f} dB, {out['reason']}")
    return _finish(out, t_start)


def _finish(out, t_start):
    out["elapsed_s"] = time.perf_counter() - t_start
    return out


# ============================================================
# 3. CSV 與命令列
# ============================================================
CSV_FIELDS = ["R", "gap", "V_REV", "NA", "ND", "X_JUNC", "resolution", "valid", "reason",
              "lam0_off_nm", "shift_nm", "tuning_pm_per_V", "ER_dB", "IL_dB", "OMA", "ER_IL_dB", "IL_at_ER_IL_dB",
              "Q_i", "Q_e", "Q_L", "Q_i_on", "Q_L_on", "Tmin_off", "dn_eff", "dalpha_eff_cm",
              "phase_eff_rad_per_V", "VpiL_Vcm", "elapsed_s", "INDEX_MODEL"]


def append_csv(path, p, r):
    """把一個設計的結果附加到 CSV（多個行程同時寫時用檔案鎖；新檔先寫標題列）。"""
    row = dict(r, R=p["R"], gap=p["GAP"], V_REV=p["V_REV"], NA=p["NA"], ND=p["ND"],
               X_JUNC=p.get("X_JUNC", 0.0), resolution=p["RESOLUTION"], INDEX_MODEL=p.get("INDEX_MODEL", "drude"))
    row = {k: ("" if isinstance(row.get(k), float) and np.isnan(row[k]) else row.get(k, "")) for k in CSV_FIELDS}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        fields = CSV_FIELDS
        if f.tell() > 0:                                    # 舊檔沿用它的標題列（舊檔沒有 INDEX_MODEL 欄，該欄不寫）
            with open(path, encoding="utf-8-sig") as g:
                fields = next(csv.reader(g))
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if f.tell() == 0:
            w.writeheader()
        w.writerow(row)


def _design_args(ap):
    ap.add_argument("--R", type=float, default=2.5)
    ap.add_argument("--w-bus", type=float, default=0.30)
    ap.add_argument("--res", type=int, default=20)
    ap.add_argument("--vrev", type=float)
    ap.add_argument("--na", type=float)
    ap.add_argument("--nd", type=float)
    ap.add_argument("--xjunc", type=float)
    ap.add_argument("--index-model", choices=("drude", "soref"), help="載子 Δn 的算法（預設用 PARAMS 的 INDEX_MODEL）")
    ap.add_argument("--center-nm", type=float, help="掃描窗口中心 (nm)；不給就用 PARAMS 的窗口")
    ap.add_argument("--half-window-nm", type=float, default=10.0)
    ap.add_argument("--out", help="結果附加到這個 CSV")


def _make_params(a, gap):
    p = dict(M.PARAMS)
    p.update(R=a.R, GAP=gap, W_BUS=a.w_bus, RESOLUTION=a.res)
    for k, v in (("V_REV", a.vrev), ("NA", a.na), ("ND", a.nd), ("X_JUNC", a.xjunc), ("INDEX_MODEL", a.index_model)):
        if v is not None:
            p[k] = v
    if a.center_nm is not None:
        p.update(WVL_MIN=(a.center_nm - a.half_window_nm) / 1e3, WVL_MAX=(a.center_nm + a.half_window_nm) / 1e3)
    return p


def _forward_args(a):
    """把設計參數原樣轉給子行程。"""
    out = ["--R", str(a.R), "--w-bus", str(a.w_bus), "--res", str(a.res), "--half-window-nm", str(a.half_window_nm)]
    for flag, v in (("--vrev", a.vrev), ("--na", a.na), ("--nd", a.nd), ("--xjunc", a.xjunc),
                    ("--index-model", a.index_model),
                    ("--center-nm", a.center_nm), ("--out", a.out)):
        if v is not None:
            out += [flag, str(v)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("one", help="在這個行程裡依序評估一個或多個 gap")
    _design_args(one)
    one.add_argument("--gap", type=float, nargs="+", default=[0.40])
    sw = sub.add_parser("sweep", help="平行掃 gap：先算一次「只有環」，再同時開 --jobs 個單核行程")
    _design_args(sw)
    sw.add_argument("--gap", type=float, nargs="+", help="gap 清單 (µm)")
    sw.add_argument("--gap-range", type=float, nargs=3, metavar=("START", "STOP", "STEP"),
                    help="gap 範圍（含 STOP），例如 0.36 0.42 0.005")
    sw.add_argument("--jobs", type=int, default=6, help="同時跑幾個單核行程（這台機器約 6 個最划算）")
    a = ap.parse_args()
    mp.verbosity(0)

    if a.cmd == "one":
        for gap in a.gap:
            p = _make_params(a, gap)
            r = fast_evaluate(p)
            if mp.am_master():
                if a.out:
                    append_csv(a.out, M.resolve_pn_params(p), r)
                print("RESULT " + ", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                                            for k, v in r.items()))
                sys.stdout.flush()
        return

    # --- sweep ---
    gaps = list(a.gap or [])
    if a.gap_range:
        g0, g1, dg = a.gap_range
        gaps += [round(g, 6) for g in np.arange(g0, g1 + dg / 2, dg)]
    if not gaps:
        raise SystemExit("請給 --gap 或 --gap-range")
    # 先在這個行程算「只有環」（存進 fast_ring_cache.json），子行程直接讀，不會重複算
    p = M.resolve_pn_params(_make_params(a, gaps[0]))
    f_min, f_max = 1 / p["WVL_MAX"], 1 / p["WVL_MIN"]
    fcen, fwidth = (f_min + f_max) / 2, (f_max - f_min)
    key = (p["R"], p["W"], p["N_SI"], p["N_CLAD"], round(p["ALPHA_DOPE"], 9), p["RESOLUTION"], p["DPML"],
           p.get("RING_DX", 0.0), round(fcen, 9), round(fwidth, 9))
    if _ring_cache_get(key) is None:
        print(f"[sweep] 先算只有環的本徵 Q（R={p['R']}）…", flush=True)
        _ring_cache_put(key, _measure(p, M.si_medium(p["N_SI"], 0.0, p["ALPHA_DOPE"]), False, fcen, fwidth)[:3])
    print(f"[sweep] {len(gaps)} 個 gap，{a.jobs} 個行程同時跑，結果寫入 {a.out}", flush=True)

    def run(gap):
        cmd = [sys.executable, os.path.abspath(__file__), "one", "--gap", str(gap)] + _forward_args(a)
        res = subprocess.run(cmd, capture_output=True, text=True)
        line = next((l for l in res.stdout.splitlines() if l.startswith("[fast]")), None)
        print(line or f"[fast] gap={gap} 失敗：{res.stderr.strip().splitlines()[-1:] }", flush=True)

    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        list(ex.map(run, gaps))


if __name__ == "__main__":
    main()
