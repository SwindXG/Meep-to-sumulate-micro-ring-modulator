#!/usr/bin/env python3
"""
plot_best_design.py —— 對一個設計跑完整流程並出圖（預設 = 目前最佳設計：R 2.5、gap 0.38、W_BUS 0.30、NA = ND = 5e17、0 到 −2 V、res 20）。

兩個步驟（可分開跑）：
  meep : 完整 Meep 評估（OFF、OFF 共振場、ON），設定與 scripts/run_gap_er.sh 相同（窗口 0.4 FSR、間隔 5 pm）。
         輸出 structure.png、transmission.png、transmission_full.png、spectra.npz、metrics.json。
         平行：mpirun -np 6 --bind-to none python plot_best_design.py meep
  dyn  : 由 fast_eval 的結果（同一個設計）跑 dyn_eval（25 Gb/s NRZ、含解析 RC），畫
         dyn_spectra.png（靜態光譜 + 雷射位置，若有 Meep 光譜一起疊上）、dyn_eye.png（眼圖）、
         dyn_waveform.png（驅動電壓 / 接面電壓 / 光輸出）、dyn_vs_laser.png（指標對雷射波長）、dyn_vs_bitrate.png。
         python3 plot_best_design.py dyn
輸出資料夾預設 data/best_design/。
"""
import argparse
import contextlib
import csv
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BEST = dict(R=2.5, GAP=0.38, W_BUS=0.30, RESOLUTION=20, NA=5e17, ND=5e17, V_REV=2.0, X_JUNC=0.0)


def run_meep(a, out):
    sys.path.insert(0, HERE)
    with contextlib.redirect_stdout(io.StringIO()):
        import micro_ring_modulator_meep as M
    import meep as mp
    from sweep_resolution_gap import fsr_window
    p = dict(M.PARAMS, R=a.R, GAP=a.gap, W_BUS=a.w_bus, RESOLUTION=a.res, NA=a.na, ND=a.nd, V_REV=a.vrev,
             X_JUNC=a.xjunc, N_G=2.9)
    wmin, wmax, nfreq, fsr = fsr_window(a.R, a.target_nm / 1000, 2.9, 0.4, 0.005)
    p.update(WVL_MIN=wmin, WVL_MAX=wmax, NFREQ=nfreq, ISOLATE_DIP=True, FSR_EST_UM=fsr)
    if mp.am_master():
        M.print_pn_physics(p)
    cwd = os.getcwd()
    os.chdir(out)                       # evaluate 的圖固定存在目前資料夾，切過去就不會蓋到根目錄的 mrm_*.png
    try:
        m = M.evaluate(p, make_plots=True, spectra_out="spectra.npz")
    finally:
        os.chdir(cwd)
    if mp.am_master():
        for old, new in (("mrm_structure.png", "structure.png"), ("mrm_transmission.png", "transmission.png"),
                         ("mrm_transmission_full.png", "transmission_full.png")):
            if os.path.exists(os.path.join(out, old)):
                os.replace(os.path.join(out, old), os.path.join(out, new))
        if os.path.exists(os.path.join(out, "mrm_spectra.npz")):
            os.remove(os.path.join(out, "mrm_spectra.npz"))          # 和 spectra.npz 相同
        js = {k: (v if isinstance(v, (str, bool)) or v is None else
                  (list(v) if isinstance(v, (tuple, list)) else float(v))) for k, v in m.items()}
        with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(dict(design=dict(R=a.R, gap=a.gap, W_BUS=a.w_bus, res=a.res, NA=a.na, ND=a.nd, V_REV=a.vrev),
                           metrics=js), f, ensure_ascii=False, indent=1)
        print("=== Meep 完整評估 ===")
        for k, v in m.items():
            print(f"{k:>16s} : {v}")


def find_fast_row(a):
    """在 fast_eval 的 CSV 裡找同一個設計；找不到就叫 fast_eval 現算。"""
    for fn in ("data/fast_eval/fast_gap_R2.5.csv", "data/fast_eval/fast_bias_doping.csv", "data/fast_eval/fast_best.csv"):
        path = os.path.join(HERE, fn)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if (abs(float(r["R"]) - a.R) < 1e-9 and abs(float(r["gap"]) - a.gap) < 1e-9
                        and abs(float(r["NA"]) - a.na) / a.na < 1e-6 and abs(float(r["ND"]) - a.nd) / a.nd < 1e-6
                        and abs(float(r["V_REV"]) - a.vrev) < 1e-9 and int(float(r["resolution"])) == a.res
                        and r["valid"] == "True"):
                    return r, fn
    import subprocess
    out = "data/fast_eval/fast_best.csv"
    cmd = [sys.executable, "fast_eval.py", "one", "--R", str(a.R), "--gap", str(a.gap), "--w-bus", str(a.w_bus),
           "--res", str(a.res), "--vrev", str(a.vrev), "--na", str(a.na), "--nd", str(a.nd),
           "--center-nm", str(a.target_nm), "--half-window-nm", "6", "--out", out]
    print("fast_eval 沒有這個設計，現算：" + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=HERE, check=True)
    return find_fast_row(a)


def run_dyn(a, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dyn_eval as D

    row, src = find_fast_row(a)
    print(f"fast_eval 結果來自 {src}：λ0 {float(row['lam0_off_nm']):.3f} nm、Q_i {float(row['Q_i']):.0f}、"
          f"Q_e {float(row['Q_e']):.0f}、Q_L {float(row['Q_L']):.0f}、位移 {float(row['shift_nm']) * 1e3:.1f} pm")
    kw = dict(bitrate_gbps=a.bitrate, vpp=a.vrev, f_el_ghz=a.f_el_ghz, rc=not a.no_rc,
              rc_params=dict(c_par_ff=a.c_par, t_slab_um=0.09))
    m = D.dynamic_metrics(row, return_curves=True, **kw)
    c = m.pop("_curves")
    ring = D.Ring(row)
    lam_L, em, bits, spb, dt = c["lam_L"], c["em"], c["bits"], c["spb"], c["dt"]
    k = int(np.argmin(np.abs(lam_L - m["lamL_cons_nm"]))) if m["cons_ok"] else int(np.argmax(em["eye"]))
    lamL = lam_L[k]
    tb = 1e3 / a.bitrate
    lam0 = ring.lam0
    title = (f"R={a.R} µm, gap={a.gap} µm, NA=ND={a.na:.0e} cm$^{{-3}}$, 0 to -{a.vrev:g} V, "
             f"{a.bitrate:g} Gb/s NRZ")
    print(f"雷射 λL = {lamL:.4f} nm（相對 0 V 共振 {(lamL - lam0) * 1e3:+.1f} pm）；眼高 {em['eye'][k]:.3f}、"
          f"動態 ER {em['ER'][k]:.2f} dB、OMA {em['OMA'][k]:.3f}、IL {em['IL'][k]:.2f} dB")
    if m.get("rc"):
        print(f"RC：C_avg {m['Cavg_fF']:.2f} fF、R_s {m['Rs_ohm']:.0f} Ω、f_RC {m['f_RC_ghz']:.1f} GHz、"
              f"{m['E_fJ_bit']:.2f} fJ/bit；光子壽命 {m['tau_p_ps']:.1f} ps（光學頻寬 {m['f_opt_ghz']:.1f} GHz）")

    # ---- 1. 靜態光譜 + 雷射位置 ----
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.linspace(lam0 - 0.25, lam0 + 0.3, 2000)
    ax.plot((x - lam0) * 1e3, ring.T_static(x, 0.0), color="tab:blue", label="0 V (CMT from fast_eval)")
    ax.plot((x - lam0) * 1e3, ring.T_static(x, a.vrev), color="tab:red", label=f"-{a.vrev:g} V (CMT)")
    sp = os.path.join(out, "spectra.npz")
    if os.path.exists(sp):
        d = np.load(sp)
        wl = d["wvl_um"] * 1e3
        sel = (wl > x[0]) & (wl < x[-1])
        ax.plot((wl[sel] - lam0) * 1e3, d["T_off"][sel], ".", ms=3, color="tab:blue", alpha=0.6, label="0 V (Meep)")
        ax.plot((wl[sel] - lam0) * 1e3, d["T_on"][sel], ".", ms=3, color="tab:red", alpha=0.6, label=f"-{a.vrev:g} V (Meep)")
    ax.axvline((lamL - lam0) * 1e3, color="k", ls="--", lw=1, label=f"laser ({(lamL - lam0) * 1e3:+.1f} pm)")
    ax.set_xlabel(f"wavelength - {lam0:.3f} nm  (pm)")
    ax.set_ylabel("through-port transmission")
    ax.set_title("Static spectra and chosen laser wavelength\n" + title, fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dyn_spectra.png"), dpi=160)
    plt.close(fig)

    # ---- 2. 眼圖（兩個位元寬，所有位元疊在一起）----
    T = c["T"][:, k]
    nb = len(bits)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ph = em["phase"][k]
    # 平移時間軸，讓取樣點落在兩個位元寬視窗的 1/4 與 3/4（眼睛在畫面中央）
    off = (int(round(ph * spb)) - spb // 2) % spb
    t2 = np.arange(2 * spb) * dt
    Tp = np.concatenate([T, T, T])
    for i in range(nb):
        seg = Tp[i * spb + off:(i + 2) * spb + off]
        ax.plot(t2, seg, color="tab:blue", alpha=0.25, lw=0.8)
    t_s = (spb // 2) * dt
    for tt in (t_s, t_s + tb):
        ax.axvline(tt, color="gray", ls=":", lw=1)
    s = T.reshape(nb, spb)[:, int(round(ph * spb)) % spb]
    hi_b = 1 if s[bits == 1].mean() >= s[bits == 0].mean() else 0
    top, bot = s[bits == hi_b].min(), s[bits != hi_b].max()
    ax.annotate("", xy=(t_s, bot), xytext=(t_s, top), arrowprops=dict(arrowstyle="<->", color="tab:red", lw=1.5))
    ax.text(t_s + 1.5, (top + bot) / 2, f"inner eye\n{top - bot:.3f}", color="tab:red", va="center", fontsize=9)
    ax.axhline(s[bits == hi_b].mean(), color="tab:green", lw=1, ls="--", label=f"mean '1' {s[bits == hi_b].mean():.3f}")
    ax.axhline(s[bits != hi_b].mean(), color="tab:orange", lw=1, ls="--", label=f"mean '0' {s[bits != hi_b].mean():.3f}")
    ax.set_xlabel("time (ps, shifted so the sampling instants are at 1/4 and 3/4)")
    ax.set_ylabel("optical power / laser power")
    ax.set_xlim(0, 2 * tb)
    ax.set_title(f"Eye diagram (PRBS7): ER {em['ER'][k]:.2f} dB, OMA {em['OMA'][k]:.3f}, IL {em['IL'][k]:.2f} dB\n"
                 + title + (f", f_RC {m['f_RC_ghz']:.0f} GHz" if m.get("rc") else ", no RC"), fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dyn_eye.png"), dpi=160)
    plt.close(fig)

    # ---- 3. 時域波形（前 32 個位元）----
    nshow = 32
    tt = np.arange(nshow * spb) * dt
    v_drive = np.repeat(bits[:nshow].astype(float) * a.vrev, spb)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    a1.step(tt, -v_drive, where="post", color="gray", lw=1, label="driver (ideal NRZ)")
    a1.plot(tt, -c["v"][:nshow * spb], color="tab:purple", lw=1.5, label="junction voltage (after RC)")
    a1.set_ylabel("bias (V)")
    a1.legend(fontsize=8, loc="lower right")
    a1.grid(alpha=0.3)
    a2.plot(tt, T[:nshow * spb], color="tab:blue")
    for i in range(nshow):
        a2.plot((i + ph) * tb, T[i * spb + int(round(ph * spb)) % spb], "o", ms=3,
                color="tab:green" if bits[i] == hi_b else "tab:orange")
    a2.set_ylabel("optical power / laser")
    a2.set_xlabel("time (ps)")
    a2.grid(alpha=0.3)
    a1.set_title("Time-domain waveform (first 32 bits; dots = sampling instants)\n" + title, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dyn_waveform.png"), dpi=160)
    plt.close(fig)

    # ---- 4. 指標對雷射波長 ----
    fig, ax = plt.subplots(figsize=(7, 4.2))
    xl = (lam_L - lam0) * 1e3
    ax.plot(xl, em["eye"], color="tab:red", label="inner eye height")
    ax.plot(xl, em["OMA"], color="tab:blue", label="OMA")
    ax.set_ylabel("eye height, OMA (/ laser power)")
    ax.axhline(0, color="k", lw=0.8)
    ax2 = ax.twinx()
    ax2.plot(xl, em["ER"], color="tab:green", ls="--", label="dynamic ER (dB)")
    ax2.plot(xl, em["IL"], color="tab:gray", ls=":", label="IL (dB)")
    ax2.set_ylabel("dB")
    ax2.set_ylim(0, 15)
    ax.axvline((lamL - lam0) * 1e3, color="k", ls="--", lw=1)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    ax.set_xlabel(f"laser wavelength - {lam0:.3f} nm  (pm)")
    ax.set_title("Dynamic metrics vs laser wavelength (dashed = chosen)\n" + title, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dyn_vs_laser.png"), dpi=160)
    plt.close(fig)

    # ---- 5. 眼高對位元速率 ----
    rates = np.array([5, 10, 15, 20, 25, 30, 40, 50, 60])
    rr = [D.dynamic_metrics(row, **dict(kw, bitrate_gbps=float(b))) for b in rates]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(rates, [r["score"] for r in rr], "o-", color="tab:red", label="best inner eye (constrained)")
    ax.plot(rates, [r["eye_dyn_maxEye"] for r in rr], "s--", color="tab:orange", ms=4, label="best inner eye (no constraint)")
    ax.plot(rates, [r["OMA_dyn_cons"] if r["cons_ok"] else np.nan for r in rr], "^-", color="tab:blue", ms=4,
            label="OMA at that laser")
    ax.axvline(a.bitrate, color="k", ls=":", lw=1)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("bit rate (Gb/s)")
    ax.set_ylabel("/ laser power")
    ax.set_title("Eye height vs bit rate\n" + title.split(", 0 to")[0], fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dyn_vs_bitrate.png"), dpi=160)
    plt.close(fig)

    with open(os.path.join(out, "dyn_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({k2: (v if isinstance(v, (str, bool)) or v is None else float(v)) for k2, v in m.items()},
                  f, ensure_ascii=False, indent=1)
    print("已存：" + ", ".join(f for f in sorted(os.listdir(out)) if f.endswith((".png", ".json"))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("meep", "dyn"))
    ap.add_argument("--R", type=float, default=BEST["R"])
    ap.add_argument("--gap", type=float, default=BEST["GAP"])
    ap.add_argument("--w-bus", type=float, default=BEST["W_BUS"])
    ap.add_argument("--res", type=int, default=BEST["RESOLUTION"])
    ap.add_argument("--na", type=float, default=BEST["NA"])
    ap.add_argument("--nd", type=float, default=BEST["ND"])
    ap.add_argument("--vrev", type=float, default=BEST["V_REV"], help="逆偏擺幅 (V)；動態用 0 到 vrev")
    ap.add_argument("--xjunc", type=float, default=BEST["X_JUNC"])
    ap.add_argument("--target-nm", type=float, default=1531.95, help="Meep 掃描窗口中心 (nm)")
    ap.add_argument("--bitrate", type=float, default=25.0)
    ap.add_argument("--f-el-ghz", type=float, default=None)
    ap.add_argument("--no-rc", action="store_true")
    ap.add_argument("--c-par", type=float, default=0.0, help="寄生電容 (fF)")
    ap.add_argument("--out", default=os.path.join("data", "best_design"))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if a.step == "meep":
        run_meep(a, out)
    else:
        run_dyn(a, out)


if __name__ == "__main__":
    main()
