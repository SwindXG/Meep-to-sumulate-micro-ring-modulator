"""
mode_check_common.py
====================
「凹谷深度被壓在 0.18 以下」的診斷工具箱（給 check_bus_modes.py 與 check_eigenmode_ring.py 共用）。

背景：run_loss_test 證明損耗有正確施加（半高寬增量 = 施加損耗增量），但凹谷深度只有耦合模態理論的 0.18~0.21 倍，
      而且與損耗無關。懷疑量測鏈（光源是 Ez 線源、監測器是 3W 通量線，都沒有挑模態）收了不經過環共振的光；
      另外 2D 模型的直波導其實是多模（V = 2.47 > π/2，除了基模還有奇模）。
這個檔案提供：
  - make_params()    ：由主程式的 PARAMS 產生這次診斷用的參數（固定窗口、取樣點數、損耗）
  - run_case()       ：跑一次模擬（有環或沒環；高斯 Ez 線源或本徵模式光源），同時記錄
                        通量（多種線長／位置）與基模、奇模的模態功率
  - dip_stats()      ：從穿透率曲線量凹谷深度與半高寬（離線純 numpy，可單獨測試）

注意：本檔的 Meep 模態分解部分（add_mode_monitor、get_eigenmode_coefficients、EigenModeSource）
      尚未在真實 Meep 上驗證，只做過語法檢查。出錯時錯誤訊息會直接印出，請貼給我。
"""
import numpy as np


# ============================================================
# 1. 純 numpy 的凹谷量測（不需要 Meep，可離線測試）
# ============================================================
def dip_stats(wvl_nm, T, edge_frac=0.08):
    """
    由穿透率曲線 T(λ) 量凹谷。
    參數：wvl_nm = 波長 (nm，要由小到大排序)；T = 穿透率；edge_frac = 兩端各取這個比例的點當「基線」。
    回傳 dict：base（基線）、tmin（最低點）、depth（= base - tmin）、lam0（凹谷位置 nm）、
              fwhm（半高寬 nm，在 base - depth/2 的位置量；量不到時為 nan）、pts（每個半高寬的取樣點數）。
    說明：基線取窗口兩端的平均，因為窗口只有約 20 nm，遠小於 FSR（約 51 nm），兩端離共振夠遠。
    """
    wvl_nm, T = np.asarray(wvl_nm, float), np.asarray(T, float)
    n = len(T)
    e = max(5, int(edge_frac * n))                       # 兩端各取幾個點
    base = float(np.mean(np.r_[T[:e], T[-e:]]))          # 基線
    k = int(np.argmin(T))                                # 最低點的索引
    tmin = float(T[k])
    depth = base - tmin
    half = base - depth / 2                              # 半深度的穿透率

    # 從最低點往左、往右找第一個穿過半深度的位置，用線性內插求交點波長
    def cross(step):
        i = k
        while 0 <= i + step < n and T[i + step] < half:
            i += step
        j = i + step
        if not (0 <= j < n):                             # 走到邊界還沒穿過 -> 量不到
            return np.nan
        t0, t1 = T[i], T[j]
        w0, w1 = wvl_nm[i], wvl_nm[j]
        return w0 + (half - t0) * (w1 - w0) / (t1 - t0) if t1 != t0 else w0

    left, right = cross(-1), cross(+1)
    fwhm = right - left if np.isfinite(left) and np.isfinite(right) else np.nan
    step_nm = float(np.median(np.diff(wvl_nm)))          # 取樣間隔 (nm)
    pts = fwhm / step_nm if np.isfinite(fwhm) else np.nan
    return dict(base=base, tmin=tmin, depth=depth, lam0=float(wvl_nm[k]), fwhm=fwhm, pts=pts)


# ============================================================
# 2. 參數
# ============================================================
def make_params(mrm, resolution, R, gap, target_nm, half_window_nm, spacing_nm, alpha_extra=0.0, w_bus=None):
    """
    由主程式模組 mrm 的 PARAMS 複製一份，改成這次診斷要用的值：
      resolution = 解析度；R、gap = 環半徑與間隙 (µm)；
      target_nm = 窗口中心 (nm)，要用「同一解析度」下量到的共振位置；
      half_window_nm = 窗口半寬 (nm)；spacing_nm = 取樣間隔 (nm)；alpha_extra = 額外損耗 (cm^-1)；
      w_bus = 直波導（匯流排）寬度 (µm)，None = 與環相同（舊行為）。
    NFREQ = 窗口寬度 / 取樣間隔。回傳已套用物理損耗（resolve_pn_params）的新 dict。
    """
    p = dict(mrm.PARAMS)
    p["RESOLUTION"], p["R"], p["GAP"] = resolution, R, gap
    p["WVL_MIN"] = (target_nm - half_window_nm) / 1e3    # nm -> µm
    p["WVL_MAX"] = (target_nm + half_window_nm) / 1e3
    p["NFREQ"] = int(round(2 * half_window_nm / spacing_nm))
    p["ALPHA_EXTRA"] = alpha_extra
    p["W_BUS"] = w_bus                                   # None 時主程式的 bus_width() 會退回 W
    return mrm.resolve_pn_params(p)                      # 重算 ALPHA_DOPE（摻雜 + 側壁 + 額外）


def line_length(mrm, p, n_width):
    """
    監測線長度：n_width 倍波導寬，但不能伸進 PML。
    直波導在計算區下半部（bus_y < 0），所以下側的空間最小：bus_y - L/2 >= -(sy/2 - DPML)。
    （順帶：主程式的 3W 線 = 1.5 µm，下緣比 PML 內緣深入約 0.05 µm，影響很小。）
    """
    bus_y, _sx, sy = mrm.cell_geometry(p)
    max_len = 2 * (sy / 2 - p["DPML"] - abs(bus_y)) - 0.02   # 留 0.02 µm 餘裕
    return min(n_width * mrm.bus_width(p), max_len)       # n 倍「直波導寬」（W_BUS 沒設就是 W）


# ============================================================
# 3. 跑一次模擬
# ============================================================
def run_case(mrm, mp, p, with_ring, source_kind, extra_flux=False):
    """
    跑一次模擬並回傳 dict。
    參數：
      mrm, mp     = 主程式模組與 meep 模組（由呼叫端傳入，讓本檔不用在匯入時就需要 Meep）
      p           = make_params 的結果
      with_ring   = True 有環（OFF 狀態：N_SI、吸收 ALPHA_DOPE）；False 只有直波導
      source_kind = "gauss"（與主程式相同的 Ez 線源）或 "eigen"（EigenModeSource，只激發基模）
      extra_flux  = True 時多記錄不同線長、不同位置的通量（給 check_bus_modes 用）
    回傳：wvl_nm（由小到大）、flux（3W 通量）、p_even（基模功率 |α|²，前進方向）、p_odd（奇模功率）、
          extra（extra_flux 時的 dict）、t_end（模擬結束的時間，Meep 單位）
    """
    bus_y, sx, sy = mrm.cell_geometry(p)
    f_min, f_max = 1 / p["WVL_MAX"], 1 / p["WVL_MIN"]
    fcen, df = (f_min + f_max) / 2, f_max - f_min
    nfreq = p["NFREQ"]
    src_fw = 2.5 * df                                        # 與主程式相同：光源頻寬 2.5 倍監測頻寬
    L3 = line_length(mrm, p, 3)                              # 3W 線（與主程式相同，必要時縮短）
    src_x = -sx / 2 + p["DPML"] + 0.5                        # 光源位置（與主程式相同）
    mon_x = sx / 2 - p["DPML"] - 0.5                         # 監測器位置（與主程式相同）

    # --- 光源 ---
    gsrc = mp.GaussianSource(fcen, fwidth=src_fw)
    if source_kind == "gauss":
        sources = [mp.Source(gsrc, component=mp.Ez, center=mp.Vector3(src_x, bus_y),
                             size=mp.Vector3(0, mrm.bus_width(p)))]   # 與主程式完全相同（長度 = 直波導寬）
    elif source_kind == "eigen":
        # 本徵模式光源：用 MPB 解出直波導截面的基模（Ez 偏振、y 方向偶對稱），只激發這個模態。
        # eig_parity = ODD_Z + EVEN_Y：ODD_Z 對應 Ez 偏振（2D 的 TM），EVEN_Y 取關於波導中心對稱的模態（基模）。
        sources = [mp.EigenModeSource(gsrc, center=mp.Vector3(src_x, bus_y), size=mp.Vector3(0, L3),
                                      eig_band=1, eig_parity=mp.ODD_Z + mp.EVEN_Y,
                                      direction=mp.X)]
    else:
        raise ValueError("source_kind 要是 'gauss' 或 'eigen'")

    # --- 材料（有環時環用 OFF 的材料：N_SI、吸收 ALPHA_DOPE）---
    ring_medium = mrm.si_medium(p["N_SI"], 0.0, p["ALPHA_DOPE"]) if with_ring else None
    sim = mp.Simulation(cell_size=mp.Vector3(sx, sy),
                        geometry=mrm.build_geometry(p, with_ring, ring_medium),
                        sources=sources,
                        boundary_layers=[mp.PML(p["DPML"])],
                        resolution=p["RESOLUTION"],
                        default_material=mp.Medium(index=p["N_CLAD"]))

    # --- 監測器 ---
    def flux_at(x, length):
        return sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x, bus_y),
                                                           size=mp.Vector3(0, length)))
    flux3 = flux_at(mon_x, L3)                               # 主程式用的通量監測器
    mode_mon = sim.add_mode_monitor(fcen, df, nfreq,         # 模態監測器：同位置、同線長
                                    mp.ModeRegion(center=mp.Vector3(mon_x, bus_y),
                                                  size=mp.Vector3(0, L3)))
    # 反射監測器：放在光源與環之間（光源下游 0.5 µm），用模態分解分出沿 -x 的基模功率 = 環反射回光源的光。
    #   順／逆時針模態若被反射耦合（造成共振分裂），這裡會在共振處量到明顯的反射。
    refl_x = src_x + 0.5
    refl_mon = sim.add_mode_monitor(fcen, df, nfreq,
                                    mp.ModeRegion(center=mp.Vector3(refl_x, bus_y), size=mp.Vector3(0, L3)))
    extra = {}
    if extra_flux:
        extra["L1"] = (line_length(mrm, p, 1), flux_at(mon_x, line_length(mrm, p, 1)))   # 1W 線
        extra["L2"] = (line_length(mrm, p, 2), flux_at(mon_x, line_length(mrm, p, 2)))   # 2W 線
        extra["far"] = (L3, flux_at(mon_x - 3.0, L3))                                   # 往光源方向 3 µm 的 3W 線

    # --- 停止條件：與主程式相同 ---
    decay_pt = mp.Vector3(p["R"], 0) if with_ring else mp.Vector3(mon_x, bus_y)
    sim.run(until_after_sources=mp.stop_when_fields_decayed(50, mp.Ez, decay_pt, p["DECAY"]))
    t_end = float(sim.meep_time())

    # --- 取結果（MPI 下這些是集體操作，每個 rank 都要呼叫）---
    freqs = np.array(mp.get_flux_freqs(flux3))
    order = np.argsort(1 / freqs)                            # 依波長由小到大
    wvl_nm = (1 / freqs)[order] * 1e3
    flux = np.array(mp.get_fluxes(flux3))[order]

    # 基模（偶）與奇模功率：get_eigenmode_coefficients 的 alpha 形狀 (模態數, 頻率數, 2)，
    # 最後一維 0 = 沿 +x 前進、1 = 沿 -x；功率 = |alpha|^2
    res_e = sim.get_eigenmode_coefficients(mode_mon, [1], eig_parity=mp.ODD_Z + mp.EVEN_Y)
    p_even = (np.abs(res_e.alpha[0, :, 0]) ** 2)[order]          # 基模、沿 +x 前進的功率
    p_even_bwd = (np.abs(res_e.alpha[0, :, 1]) ** 2)[order]      # 基模、沿 -x 的功率（監測點處的反向光）
    try:
        res_o = sim.get_eigenmode_coefficients(mode_mon, [1], eig_parity=mp.ODD_Z + mp.ODD_Y)
        p_odd = (np.abs(res_o.alpha[0, :, 0]) ** 2)[order]
        p_odd_bwd = (np.abs(res_o.alpha[0, :, 1]) ** 2)[order]
    except Exception as e:                                   # noqa: BLE001（奇模解不出來就當作沒有，並提醒）
        if mp.am_master():
            print("  [警告] 奇模分解失敗：", type(e).__name__, e)
        p_odd = np.full_like(p_even, np.nan)
        p_odd_bwd = np.full_like(p_even, np.nan)

    res_r = sim.get_eigenmode_coefficients(refl_mon, [1], eig_parity=mp.ODD_Z + mp.EVEN_Y)
    r_fwd = (np.abs(res_r.alpha[0, :, 0]) ** 2)[order]           # 光源與環之間，前進基模功率（≈ 入射）
    r_bwd = (np.abs(res_r.alpha[0, :, 1]) ** 2)[order]           # 光源與環之間，反向基模功率（= 反射）

    out_extra = {}
    for key, (length, mon) in extra.items():
        out_extra[key] = (length, np.array(mp.get_fluxes(mon))[order])
    return dict(wvl_nm=wvl_nm, flux=flux, p_even=p_even, p_odd=p_odd,
                p_even_bwd=p_even_bwd, p_odd_bwd=p_odd_bwd, refl_fwd=r_fwd, refl_bwd=r_bwd,
                extra=out_extra, t_end=t_end)


# ============================================================
# 4. 由凹谷深度與半高寬，用耦合模態理論反推耦合係數與等效損耗（純 numpy）
# ============================================================
def cmt_invert(depth, fwhm_nm, lam_nm, R_um, ng=2.9):
    """
    all-pass 環：半高寬 ≈ (K + ε)·FSR/(2π)，深度 D = 4Kε/(K+ε)²，其中 K = 功率耦合係數，ε = α·L = 單圈功率損耗。
    令 s = K + ε = FWHM·2π/FSR，則 ε = s·(1 - sqrt(1-D))/2、K = s·(1 + sqrt(1-D))/2（取過耦合 K > ε 的那一組解，
    因為 gap 很小時 K 遠大於損耗；另一組解是把 K 與 ε 對調）。
    參數：depth = 凹谷深度；fwhm_nm = 半高寬 (nm)；lam_nm = 共振波長；R_um = 環半徑；ng = 群折射率（假設值 2.9）。
    回傳 (K, ε, α_eff_cm)：α_eff_cm 是單圈損耗換算成的等效功率吸收係數 (cm^-1)。
    """
    L_um = 2 * np.pi * R_um                              # 環周長 (µm)
    fsr_nm = lam_nm ** 2 / (ng * L_um * 1e3)             # FSR (nm)
    s = fwhm_nm * 2 * np.pi / fsr_nm                     # K + ε
    r = np.sqrt(max(1.0 - depth, 0.0))
    eps, K = s * (1 - r) / 2, s * (1 + r) / 2
    return K, eps, eps / (L_um * 1e-4)                   # L 換成 cm


# ============================================================
# 5. 直波導模態的有效折射率：解析公式 與 Meep（MPB）實解
# ============================================================
def slab_modes(n_core, n_clad, width_um, lam_um):
    """
    2D 對稱平板波導（Ez 偏振）的導模：回傳 (V, [(奇偶, n_eff), ...])，由 n_eff 大到小排序。
    偶模條件 u·tan(u) = w、奇模條件 -u·cot(u) = w，其中 w = sqrt(V² - u²)，V = k0·a·sqrt(n_core² - n_clad²)，a = 寬/2；
    n_eff = sqrt(n_core² - (u/(k0·a))²)。單模條件：V < π/2（奇模的截止）。純 numpy（網格找變號再二分），不需要 Meep。
    """
    k0a = 2 * np.pi / lam_um * (width_um / 2)
    V = k0a * np.sqrt(n_core ** 2 - n_clad ** 2)
    out = []
    for parity in ("even", "odd"):
        f = (lambda u: u * np.tan(u) - np.sqrt(max(V ** 2 - u ** 2, 0.0))) if parity == "even" \
            else (lambda u: -u / np.tan(u) - np.sqrt(max(V ** 2 - u ** 2, 0.0)))
        grid = np.linspace(1e-6, V - 1e-9, 20001)
        vals = np.array([f(u) for u in grid])
        for i in np.where((np.sign(vals[:-1]) != np.sign(vals[1:])) & (np.abs(vals[:-1]) < 5) & (np.abs(vals[1:]) < 5))[0]:
            lo, hi = grid[i], grid[i + 1]
            for _ in range(60):                          # 二分法
                mid = 0.5 * (lo + hi)
                if np.sign(f(mid)) == np.sign(f(lo)):
                    lo = mid
                else:
                    hi = mid
            out.append((parity, float(np.sqrt(n_core ** 2 - (0.5 * (lo + hi) / k0a) ** 2))))
    return V, sorted(out, key=lambda t: -t[1])


def meep_bus_neff(mrm, mp, p):
    """
    用 Meep 內建的模態求解器（MPB）直接解「實際離散化網格上」的直波導：基模（偶）與奇模的 n_eff。
    做法：建一個只有直波導的模擬，init_sim 後呼叫 sim.get_eigenmode(頻率, 方向 x, 截面, 第幾個 band, 波向量初始猜測, parity)，
    回傳的 .k.x 是波向量（單位 2π/µm），n_eff = k / 頻率。回傳 dict {"even": n_eff 或 None, "odd": ...}。
    注意：get_eigenmode 的參數在不同 Meep 版本可能略有差異；失敗時回傳 None 並印出錯誤，不中斷。
    """
    bus_y, sx, sy = mrm.cell_geometry(p)
    fcen = 0.5 * (1 / p["WVL_MIN"] + 1 / p["WVL_MAX"])
    mon_x = sx / 2 - p["DPML"] - 0.5
    sim = mp.Simulation(cell_size=mp.Vector3(sx, sy), geometry=mrm.build_geometry(p, False, None),
                        sources=[], boundary_layers=[mp.PML(p["DPML"])], resolution=p["RESOLUTION"],
                        default_material=mp.Medium(index=p["N_CLAD"]))
    sim.init_sim()
    where = mp.Volume(center=mp.Vector3(mon_x, bus_y), size=mp.Vector3(0, line_length(mrm, p, 3)))
    res = {}
    for name, par in (("even", mp.ODD_Z + mp.EVEN_Y), ("odd", mp.ODD_Z + mp.ODD_Y)):
        try:
            em = sim.get_eigenmode(fcen, mp.X, where, 1, mp.Vector3(2.5 * fcen), parity=par)   # 初始猜測 n≈2.5
            res[name] = float(em.k.x / fcen)
        except Exception as e:                           # noqa: BLE001（求不到（例如奇模已截止）就記 None）
            if mp.am_master():
                print(f"  [警告] Meep 解 {name} 模失敗：{type(e).__name__}: {e}")
            res[name] = None
    return res


def k_from_fwhm(fwhm_nm, lam_nm, R_um, alpha_cm, ng=2.9):
    """
    由半高寬與「已知的環總吸收」求功率耦合係數 K（單通道 all-pass 環）：
        半高寬 ≈ (K + ε)·FSR/(2π)，ε = α·L  ->  K = 半高寬·2π/FSR − α·L。
    不依賴凹谷深度，所以深而窄的凹谷（深度對損耗很敏感）也不受影響。
    參數：fwhm_nm = 半高寬 (nm)；lam_nm = 共振波長；R_um = 環半徑；alpha_cm = 環的總吸收 (cm^-1)；ng = 群折射率（假設值 2.9）。
    假設：環的損耗 = 施加的總吸收（W_BUS 單模後驗證過：等效損耗與施加值差 0.1 cm^-1 以內）。
    """
    L_um = 2 * np.pi * R_um
    fsr_nm = lam_nm ** 2 / (ng * L_um * 1e3)
    return fwhm_nm * 2 * np.pi / fsr_nm - alpha_cm * L_um * 1e-4


def find_dips(wvl_nm, T, frac=0.5):
    """
    找出穿透率曲線裡「完整」的共振凹谷：回傳 [(波長 nm, 最低穿透率), ...]，由短到長。
    做法：基線取 T 的第 90 百分位；低於「基線 - frac·最大深度」的連續區段算一個凹谷，取區段內最低點；
    碰到窗口兩端的區段只有半個凹谷，位置不可靠，丟掉。
    用途：窗口寬於一個 FSR 時，由相鄰共振的間距量 FSR，再由 ng = λ²/(FSR·L) 反推群折射率，檢查 ng = 2.9 的假設。
    """
    wvl_nm, T = np.asarray(wvl_nm, float), np.asarray(T, float)
    base = float(np.percentile(T, 90))
    thr = base - frac * (base - float(T.min()))
    below = T < thr
    dips, i, n = [], 0, len(T)
    while i < n:
        if below[i]:
            j = i
            while j + 1 < n and below[j + 1]:
                j += 1
            if i > 0 and j < n - 1:                      # 沒碰到窗口邊緣才算完整
                k = i + int(np.argmin(T[i:j + 1]))
                dips.append((float(wvl_nm[k]), float(T[k])))
            i = j + 1
        else:
            i += 1
    return dips


def ng_from_dips(dips, R_um):
    """由相鄰共振的平均間距求 FSR (nm) 與群折射率 ng；共振少於 2 個回傳 (None, None)。"""
    if len(dips) < 2:
        return None, None
    lams = np.array([d[0] for d in dips])
    fsr = float(np.mean(np.diff(lams)))                  # 平均 FSR (nm)
    lam = float(np.mean(lams))
    return fsr, lam ** 2 / (fsr * 2 * np.pi * R_um * 1e3)
