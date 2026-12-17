"""
micro_ring_modulator_meep.py
============================
用 Meep (FDTD) 模擬「微環調變器」(2D 等效折射率版本)。

做的事：
  1. 建立 直波導 + 環 的 2D 結構
  2. 跑三次模擬：
       (a) 參考：只有直波導（用來歸一化）
       (b) 電壓 OFF（零偏壓）：環是摻雜矽（有基線吸收），接面兩側有一圈窄的空乏區
       (c) 電壓 ON（反向偏壓）：同一種摻雜矽，但空乏區變寬。空乏區內載子被掃光，
           折射率上升 Δn（Soref 效應）、吸收消失，共振往長波長移
  3. 輸出：
       mrm_structure.png     -> 2D 結構平面圖（介電常數分布）
       mrm_transmission.png  -> 穿透率 vs 波長（自動放大到凹谷附近，含指標標註）
       mrm_transmission_full.png -> 穿透率 vs 波長（完整掃描範圍總覽）
       mrm_spectra.npz       -> 光譜資料（之後做逆向設計 / 訓練資料用）
  4. 印出指標：調變消光比 ER、相位調變效率（rad/V、VπL）、調變效率（pm/V）、共振位移

單位：Meep 的長度單位這裡設為 1 µm，所以波長 1.55 µm 對應頻率 1/1.55。

執行方式：
    python micro_ring_modulator_meep.py
    mpirun -np 4 python micro_ring_modulator_meep.py     # 平行加速

注意：這是 2D 近似（矽用等效折射率 n_eff），重點是流程與趨勢；
      要貼近真實元件請之後升級成 3D 或用 MPB 求真正的 n_eff。
"""

import traceback                      # 模擬失敗時印出完整錯誤追蹤
import numpy as np
import matplotlib
matplotlib.use("Agg")              # 沒有視窗的環境（伺服器 / WSL）也能存圖
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import meep as mp

# scipy 只用在洛倫茲擬合；沒安裝時擬合結果為 nan，其他功能照常運作
try:
    from scipy.optimize import curve_fit
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


# ============================================================
# 1. 參數（全部集中在這裡，之後逆向設計只要改這個 dict）
# ============================================================
# 單位約定：Meep 的長度單位在這裡設為 1 µm，所以下面所有「長度」都是 µm，
#           波長 1.55 µm 對應頻率 1/1.55（c = 1）。折射率、吸收係數另有標註單位。
PARAMS = dict(
    # ================= 幾何（設計參數，逆向設計要調的旋鈕）=================
    R=3.0,            # 環「中心線」半徑 (µm)。環的內緣 = R - W/2、外緣 = R + W/2。
                      #   R 越大：FSR 越小（FSR = λ²/(n_g·2πR)）、彎曲輻射損耗越小，但計算區域面積約隨 R² 增加、模擬越慢；
                      #   共振波長約與 R 成正比（同一個階數 m），R 改變 1% 共振約移 15 nm。
    W=0.5,            # 波導寬度 (µm)，環與直波導相同。影響 n_eff、是否單模，也決定空乏區可以占多大比例。
    GAP=0.20,         # 直波導邊緣到環外緣的最短距離 (µm)（不是中心距；中心距 = R + W + GAP）。
                      #   越小：光越容易耦合進環（耦合係數近似指數式變大），凹谷變深變寬、Q 變低；
                      #   太小會變成過耦合，凹谷反而變淺。解析度 40 時 gap 0.08 µm 只有約 3 個像素，不要再往下。
    W_BUS=None,       # 直波導（匯流排）的寬度 (µm)；None = 與環相同（等於 W，行為與舊版完全一樣）。
                      #   為什麼要獨立設：2D 模型 W=0.5、N_SI=2.8 時 V=2.46，超過單模截止 π/2，直波導除了基模還有奇模
                      #   （實測環同時耦合到基模與奇模，耦合有約八成流向奇模，凹谷被扭曲）；真實 3D 矽波導只有基模。
                      #   W_BUS 約 0.30 時 V≈1.48，為單模。只縮匯流排、環維持 W，PN 與損耗模型都不用動。
                      #   匯流排與環的中心距 = R + W/2 + GAP + W_BUS/2（GAP 仍是兩個邊緣之間的最短距離）。
    N_SI=2.8,         # 矽的「等效折射率」（2D 近似，由有效折射率法對 220 nm 厚的矽板算出，見 derive_n_eff.py）。
                      #   真實矽的折射率約 3.48，2D 模擬不能直接用，因為垂直方向的限制要折算進這個值。
    N_CLAD=1.44,      # 包覆層 SiO2 的折射率（也是計算區域的背景材料）。

    # ================= 掃描窗口與取樣（數值參數）=================
    WVL_MIN=1.525,    # 掃描波長下限 (µm)：要涵蓋 OFF 與 ON 的共振（解析度 40、R=3 時 OFF 共振約 1535 nm，放在窗口中央）
    WVL_MAX=1.545,    # 掃描波長上限 (µm)：範圍要小於 FSR（約 41~44 nm），避免抓到別的共振；換解析度或 R 要重設
                      #   （共振位置會隨解析度漂移數 nm，所以窗口不能一直沿用；見 README 11.1）
    NFREQ=4000,       # 頻率取樣點數（20 nm / 4000 = 0.005 nm 間隔）；PN 位移只有約 0.1 nm，間隔要夠細。
                      #   點數多只增加記憶體，不增加模擬時間；太少會漏掉窄的凹谷。
    RESOLUTION=40,    # 每 µm 的像素數（40 -> 格點邊長 25 nm）；空乏區只有 0.06~0.12 µm，解析度太低會畫不準。
                      #   耗時約隨解析度的 2.8 次方增加；共振波長會隨解析度漂移（格點色散），所以同一批資料要固定。
    DPML=1.0,         # PML（完美匹配層，吸收邊界）厚度 (µm)。要大於約半個波長，太薄會有反射。

    # ================= PN 反向偏壓調變（設計參數）=================
    # 做法（有效折射率法）：
    #   1. 反向偏壓使空乏區變寬，「新增的那一層」載子被掃光（p 側電洞、n 側電子）。
    #   2. 只對這個新增層用 Drude/Soref 公式算折射率變化 Δn_c 與吸收變化 Δα_c（層內的值，不做任何平均）。
    #   3. 把 Δn_c、Δα_c 代入場加權公式：Δn_eff = ∬Δn_c|E|²dA / ∬|E|²dA（Δα_eff 同理），
    #      |E|² 取自 OFF 狀態的共振場（見 effective_from_field）。
    #   4. 模擬時 ON 的環整圈換成 N_SI + Δn_eff、吸收 ALPHA_DOPE + Δα_eff；OFF 就是 N_SI、ALPHA_DOPE。
    #   Meep 的吸收不能是負的，所以「損耗變少」用「基線吸收 ALPHA_DOPE 加上（負的）Δα_eff，下限 0」表示。
    PN_FROM_PHYSICS=True,  # True：由下面的 V_REV、NA、ND、M_CE_REL、M_CH_REL 依「遷移率 -> 散射時間 -> 新增層 ΔN -> 新增層 Δn、Δα
                           #   -> 場加權 Δn_eff、Δα_eff」算出，ALPHA_DOPE 也由摻雜算出（會蓋掉下面手動填的 ALPHA_DOPE）；
                           #   False：不經物理計算，直接用下面手動填的 DN_EFF、DALPHA_EFF、ALPHA_DOPE。
    V_REV=2.0,        # 反向偏壓大小 (V)，填正數（>= 0）。越大空乏區越寬、新增層越厚；寬度約與 sqrt(Vbi + V) 成正比。
    NA=5e17,          # p 側受體摻雜濃度 (cm^-3)。常見矽光調變器約 1e17 ~ 1e18。
    ND=5e17,          # n 側施體摻雜濃度 (cm^-3)。空乏區往濃度「較低」的一側延伸得比較多。
    M_CE_REL=0.26,    # 電子的傳導有效質量 m*_ce，以自由電子質量 m0 為單位，視為定值（常用值 0.26）。
    M_CH_REL=0.37,    # 電洞的傳導有效質量 m*_ch，以 m0 為單位，視為定值（常用值 0.37）。
                      #   動量散射時間 τ 不再是輸入：由 μp = qτp/m*_ch、μn = qτn/m*_ce 反推（見 pn_carrier_physics 步驟二）。
    LAMBDA_PHYS_UM=1.55,  # 計算 Δn 用的工作波長 (µm)（Drude 公式裡的 λ，與掃描窗口分開，只影響 Δn 的大小）
    N_SI_BULK=3.476,  # 計算 Δn 用的「體材矽」折射率（公式裡的 n）；不是 2D 模擬用的等效折射率 N_SI
    GAMMA_Y=1.0,      # 垂直方向（晶片厚度方向）的重疊因子 Γ_y，無因次，0~1。論文公式的截面積分是 x、y 兩個方向，
                      #   2D 模擬把 y 壓縮掉了（假設場可分離 E(x,y)=E_x(x)·E_y(y)，且載子在矽厚度內均勻），
                      #   y 的積分在分子分母只剩「垂直模態落在矽內的比例」沒消掉：Δn_eff(3D) = Γ_y × Δn_eff(2D 計算值)，Δα_eff 同理。
                      #   1.0 = 不修正（程式預設）；220 nm 厚的 SOI 大約 0.8~0.9（粗估，請用 MPB/FDE 對你的截面求）。
    EFF_MARGIN=0.3,   # 場加權積分的範圍：環的內外緣各再外擴多少 (µm)。外擴是為了把穿出矽外的消逝場也算進分母；
                      #   太大會碰到直波導（程式會把直波導的格點剔除），太小會漏掉消逝場。
    EFF_EXCLUDE_BUS=1.0,  # 場加權積分時，剔除「離直波導上緣 EFF_EXCLUDE_BUS µm 以內」的所有格點 (µm)。
                      #   原因：直波導裡是強的行進波，它的消逝場會漏進環與波導之間的縫隙，混進 |E|² 的積分（分母偏大）。
                      #   環上的載子分布與共振場沿角度近似均勻，剔除一個角度扇形，分子分母同時少掉，比值不受影響。
    N_G=2.9,          # 環的群折射率 n_g（無因次），只用來由共振位移換算相位調變效率：
                      #   FSR = λ²/(n_g·2πR)，環一圈的相位變化 Δφ = 2π·位移/FSR。
                      #   2.9 是 R=3 µm 時由模擬的 FSR（約 41~44 nm）估出來的值；Meep 窗口只含一個共振時量不到 FSR，
                      #   所以用這個估計值；n_g 差 10%，相位效率就差 10%。可用 derive_n_eff.py 或兩個相鄰共振的間距重新估。
    ALPHA_DOPE=7.0,   # （PN_FROM_PHYSICS=False 時才用；True 時由摻雜算出）摻雜矽的基線吸收係數 (cm^-1)，OFF 與 ON 的環都有；
                      #   換算：dB/cm = 4.34 × cm^-1。越大：環自身損耗越大（Q_i 越低）、凹谷越寬。
    ABSORPTION_MODEL="soref",  # （只在 PN_FROM_PHYSICS=True 時用）摻雜自由載子「吸收」的算法：
                      #   "soref"：Soref & Bennett (1987) 經驗式，1.55 µm：Δα = 8.5e-18·ΔNe + 6.0e-18·ΔNh（cm^-1，N 單位 cm^-3），
                      #            與實驗吻合較好，約比 Drude 大 4 倍；此時吸收與 μ、τ、m* 無關。
                      #   "drude"：由遷移率與有效質量算（e³λ²/(4π²c³ε0 n)·[ΔNe/(m*²μ)…]），數值偏低。
                      #   折射率 Δn 由下面的 INDEX_MODEL 決定（與此選項無關）。
    EFF_SUBGRID=False,  # Δn_eff、Δα_eff 的積分方式。False：只在 Meep 格點上取值（舊行為，所有舊結果都用這個）；
                      #   True：把共振場內插到極座標細網格（徑向 0.25 nm）再積分，空乏層比格點薄時才準。
    INDEX_MODEL="drude",  # （只在 PN_FROM_PHYSICS=True 時用）載子造成的「折射率」變化 Δn 的算法：
                      #   "drude"：Drude 理論式 Δn = −(e²λ²/(8π²c²ε0 n))·[ΔNe/m*_ce + ΔNh/m*_ch]（預設，舊結果都用這個）。
                      #   "soref"：Soref & Bennett (1987) 經驗式，1.55 µm：Δn = −8.8e-22·ΔNe − 8.5e-18·(ΔNh)^0.8
                      #            （N 單位 cm^-3；電洞為非線性），文獻最常用；電洞的 Δn 約為 Drude 的 3 倍，
                      #            波長偏離 1.55 µm 時按 λ² 縮放（與吸收的處理相同）。
    ALPHA_SIDEWALL_DBCM=2.0,  # （只在 PN_FROM_PHYSICS=True 時用）側壁粗糙散射造成的傳播損耗 (dB/cm)，OFF 與 ON 都有。
                      #   2D 的 Meep 邊界是平滑的，算不出粗糙散射，所以用一個「模態損耗」數字補上（功率損耗，換算 cm^-1 = dB/cm ÷ 4.343）。
                      #   依據：220 nm SOI 的 450~500 nm 寬條形波導，傳播損耗主要來自側壁粗糙，文獻典型 1~2 dB/cm
                      #   （實測 1.84~2.65 dB/cm；粗糙度 σ≈2 nm、相關長度≈40 nm 時約 2 dB/cm；製程好的可到 0.4 dB/cm）。
                      #   完整出處見 README 的「損耗來源與依據」。0 = 不加。彎曲輻射不用加（Meep 本來就會算）。
    ALPHA_EXTRA=0.0,  # （只在 PN_FROM_PHYSICS=True 時用）其他額外背景損耗 (cm^-1)，加在總基線吸收上，OFF 與 ON 都有。
                      #   用途：彎曲輻射以外、模型沒涵蓋的其他損耗（例如頂底面粗糙、植入損傷）；預設 0。
                      #   PN_FROM_PHYSICS=False 時請直接改 ALPHA_DOPE。
    DN_EFF=0.0,       # （PN_FROM_PHYSICS=False 時才用）ON 相對 OFF 的有效折射率變化 Δn_eff（無因次，正值 = 共振往長波長移）。
    DALPHA_EFF=0.0,   # （PN_FROM_PHYSICS=False 時才用）ON 相對 OFF 的有效吸收變化 Δα_eff (cm^-1)，負值 = 損耗變小。
    X_JUNC=0.0,       # 接面位置 (µm)：相對環中心線的「徑向偏移」，正值往外（遠離環心）、負值往內。
                      #   接面內側（靠環心）是 p 型、外側是 n 型；新增空乏層位於半徑 R + X_JUNC 的兩側。
                      #   0 = 接面剛好在環的中心線（光場最強處附近），Δn_eff 最大；偏離中心線時新增層與光場重疊變小。

    # ================= 模擬收斂與量測（數值參數）=================
    DECAY=1e-6,       # 停止條件：環內（或參考時的出口）的場強衰減到峰值的多少倍就停止模擬。
                      #   越小越準（高 Q 的光要等它漏光漏完）但越慢；太鬆會讓光譜出現假起伏，甚至 T > 1（not_converged）。
    ER_IL_MAX_DB=3.0, # ER_IL_dB 指標的插入損耗上限 (dB)：只在亮態 IL ≤ 此值的波長中找 ER 最大的雷射位置。
                      #   不設上限時，接近臨界耦合的凹谷底部幾乎全暗，ER 會趨近無限大但 IL 也很大，沒有意義。
    USE_HARMINV=True, # True：在 OFF 的環模擬中加 Harminv，直接從時域衰減量 Q（比半高寬法可靠）。
                      #   尚未在真實 Meep 上驗證（目前每組都量不到值）；出錯時改成 False，不影響其他功能。
    ISOLATE_DIP=False,# True：窗口可以比 FSR 寬，分析時只取最深那個凹谷附近（掃 R 時由 sweep_resolution_gap.py 設定）。
    FSR_EST_UM=0.0,   # ISOLATE_DIP=True 時用的 FSR 估計 (µm)；擷取範圍為凹谷兩側各 0.45 倍 FSR，
                      #   取 0.45 而不是 0.5，是為了不把鄰近共振的邊緣包進來。
)

# 穿透率放大圖的 x 軸範圍：兩個凹谷外側各多留幾倍 FWHM（越小畫面越放大；只影響畫圖，不影響數值）
PLOT_ZOOM = 1.5


# ============================================================
# 1b. 偏壓、摻雜 -> 遷移率 -> 有效質量 -> 載子變化 -> 折射率變化
# ============================================================
# 目的：不要手動猜折射率變化與空乏區寬度，而是由「反向偏壓 V、摻雜 Na、Nd、
#       有效質量 m*」依下面的步驟算出來。V、Na、Nd、m* 都視為定值（散射時間 τ 是算出來的）。
#   步驟一  由摻雜濃度算遷移率 μp、μn                （經驗公式）
#   步驟二  由 μp = q·τp/m*_ch、μn = q·τn/m*_ce 反推動量散射時間 τp、τn   （m* 是定值）
#   步驟三  算出 0 V 與偏壓下的空乏區寬度，得到「新增空乏層」的位置，層內載子被掃光（ΔN = −Na、−Nd）
#   步驟四  用 Drude 模型（Soref 論文的理論式）由層內 ΔN 與 m 算出「新增層」的折射率變化 Δn_c、吸收變化 Δα_c
#   步驟五  把 Δn_c、Δα_c 代入場加權公式得 Δn_eff、Δα_eff（需要共振場，見 effective_from_field）
# 單位：這一區塊用 SI（m、kg、s、C），但摻雜濃度與遷移率照文獻習慣用 cm^-3 與 cm^2/(V·s)，
#       進公式前才換算（1 cm^-3 = 1e6 m^-3；1 cm^2/(V·s) = 1e-4 m^2/(V·s)）。

Q_E = 1.602176634e-19        # 電子電荷 q (C)
C_LIGHT = 2.99792458e8       # 真空光速 c (m/s)
EPS0 = 8.8541878128e-12      # 真空介電常數 ε0 (F/m)
M0 = 9.1093837015e-31        # 自由電子質量 m0 (kg)，只用來把有效質量換算成「幾倍 m0」方便閱讀
EPS_SI_REL = 11.7            # 矽的相對介電常數（算空乏區寬度用）
NI_SI_CM3 = 1.0e10           # 300 K 時矽的本徵載子濃度 ni (cm^-3)（算內建電位 Vbi 用）
KT_Q_300K = 0.025852         # 300 K 的熱電壓 kT/q (V)


def slab_te_profile(width_um, n_core, n_clad, lam_um, x_um):
    """
    對稱平板波導（寬 width_um、芯折射率 n_core、包覆 n_clad）基模（TE，電場平行界面，對應 2D 的 Ez）的 |E|²(x)。
    用途：在還沒有 Meep 場的時候，估計共振場在環截面上的分布，算基線損耗的場加權平均（見 baseline_alpha_weighted）。
    解法：芯內 E = cos(u·x/a)，包覆內 E = cos(u)·exp(-w·(|x|-a)/a)，a = 寬度/2；
          u、w 滿足 u·tan(u) = w 與 u² + w² = V²，V = k0·a·sqrt(n_core² − n_clad²)；對 u 用二分法解。
    x_um：要算的位置（µm，0 在波導中心）。回傳與 x_um 同形狀的 |E|²（未歸一化）。
    """
    a = width_um / 2.0                                              # 半寬 (µm)
    v = (2 * np.pi / lam_um) * a * np.sqrt(n_core ** 2 - n_clad ** 2)   # 歸一化頻率 V
    lo, hi = 1e-9, min(v, np.pi / 2 - 1e-9)                         # 基模的 u 在 (0, min(V, π/2))，f(u) 在此區間單調遞增
    for _ in range(80):                                             # 二分法：f(u) = u·tan(u) − sqrt(V²−u²)
        mid = 0.5 * (lo + hi)
        if mid * np.tan(mid) - np.sqrt(max(v ** 2 - mid ** 2, 0.0)) < 0:
            lo = mid
        else:
            hi = mid
    u = 0.5 * (lo + hi)
    w = np.sqrt(max(v ** 2 - u ** 2, 0.0))
    ax = np.abs(np.asarray(x_um, dtype=float))
    e = np.where(ax <= a, np.cos(u * ax / a), np.cos(u) * np.exp(-w * (ax - a) / a))
    return e ** 2


def baseline_alpha_weighted(r_um, weight, p, a_h_full, a_e_full, xp_off_um, xn_off_um):
    """
    OFF（0 V）狀態的基線摻雜吸收（模態有效值，cm^-1）：
        α_base = ∬ α_c(r)·|E|² dA / ∬ |E|² dA     （和 Δα_eff 同一種場加權定義，只是 α_c 是 0 V 的「絕對」分布）
    α_c(r)（只在矽內，|r−R| ≤ W/2）：
        p 側（r < rj − xp_off）：電洞吸收 a_h_full（全部 Na 個電洞）
        n 側（r > rj + xn_off）：電子吸收 a_e_full（全部 Nd 個電子）
        0 V 空乏區（rj−xp_off ≤ r ≤ rj+xn_off）：載子已被掃光，吸收 = 0
    r_um   ：徑向座標（可為任意形狀的陣列）
    weight ：對應位置的權重，= |E|² × 積分元（平板用 |E|²，Meep 場用 |E|²·(w/r)·範圍遮罩）
    舊版把 α_base 定成「p、n 各占一半、全部載子都在」的 0.5·(a_e + a_h)：沒有場加權，也沒有扣掉 0 V 空乏區，
    與 Δα_eff 的定義不一致。
    """
    half_w = p["W"] / 2
    rj = p["R"] + p.get("X_JUNC", 0.0)                              # 接面的徑向位置
    in_si = np.abs(r_um - p["R"]) <= half_w                         # 只有矽裡才有載子
    p_side = in_si & (r_um < rj - xp_off_um)
    n_side = in_si & (r_um > rj + xn_off_um)
    a_c = np.where(p_side, a_h_full, 0.0) + np.where(n_side, a_e_full, 0.0)
    return float(np.sum(a_c * weight) / np.sum(weight))


def pn_carrier_physics(p):
    """
    由 p 裡的 V_REV、NA、ND、M_CE_REL、M_CH_REL、LAMBDA_PHYS_UM、N_SI_BULK，依四個步驟算出一個 dict，
    每個中間量都留著，方便檢查與印出。為了方便對照，鍵名後面標了單位。
    """
    na, nd, v = p["NA"], p["ND"], p["V_REV"]          # 摻雜 (cm^-3)、反向偏壓 (V)
    if na <= 0 or nd <= 0:
        raise ValueError("NA、ND 必須大於 0")
    if v < 0:
        raise ValueError("V_REV 必須 >= 0（這裡只處理反向偏壓；順向偏壓不適用空乏近似）")

    # ---------- 步驟一：遷移率 μp、μn (cm^2/(V·s)) ----------
    # 經驗公式：摻雜越濃，載子被雜質散射越多，遷移率越低；最後的 +50、+92 是高摻雜時的下限。
    n_tot = na + nd                                                    # 公式裡用 (Na + Nd)
    mu_p = 420.0 / (1.0 + (n_tot / 1.6e17) ** 0.7) + 50.0              # 電洞遷移率 μp
    mu_n = 1318.0 / (1.0 + (n_tot / 1.0e17) ** 0.85) + 92.0            # 電子遷移率 μn

    # ---------- 步驟二：動量散射時間 τp、τn (s) ----------
    # 有效質量 m*_ch、m*_ce 是定值（M_CH_REL、M_CE_REL，單位 m0）；遷移率與散射時間的關係 μ = q·τ/m*，
    # 所以 τ = μ·m*/q。μ 要先換成 m^2/(V·s)。τ 會隨摻雜（經由 μ）改變。
    m_ch = p["M_CH_REL"] * M0                                          # 電洞的傳導有效質量 m*_ch (kg)
    m_ce = p["M_CE_REL"] * M0                                          # 電子的傳導有效質量 m*_ce (kg)
    tau_p = mu_p * 1e-4 * m_ch / Q_E                                   # 電洞的動量散射時間 τp (s)
    tau_n = mu_n * 1e-4 * m_ce / Q_E                                   # 電子的動量散射時間 τn (s)

    # ---------- 步驟三：偏壓下的空乏區與載子變化 ΔNa、ΔNd ----------
    # (a) 內建電位 Vbi = (kT/q)·ln(Na·Nd / ni^2)：p、n 兩邊自然形成的電位差
    vbi = KT_Q_300K * np.log(na * nd / NI_SI_CM3 ** 2)
    # (b) 空乏近似的總寬度 W(V) = sqrt( 2·ε·(Vbi + V)/q · (1/Na + 1/Nd) )，單位 m；
    #     反向偏壓 V 加在內建電位上，所以越大越寬；濃度換成 m^-3 再代入
    eps_si = EPS_SI_REL * EPS0
    def depl_width_m(volt):
        return np.sqrt(2.0 * eps_si * (vbi + volt) / Q_E * (1.0 / (na * 1e6) + 1.0 / (nd * 1e6)))
    w_off, w_on = depl_width_m(0.0), depl_width_m(v)                   # 零偏壓（OFF）與偏壓 V（ON）的總寬度
    # (c) 空乏區往兩側延伸，電荷守恆（Na·xp = Nd·xn），所以往濃度較低的一側延伸得比較多：
    #     xp = W·Nd/(Na+Nd)（p 側）、xn = W·Na/(Na+Nd)（n 側）
    xp_on, xn_on = w_on * nd / (na + nd), w_on * na / (na + nd)      # 偏壓 V 下 p、n 側的空乏深度
    xp_off, xn_off = w_off * nd / (na + nd), w_off * na / (na + nd)  # 0 V 下 p、n 側的空乏深度
    # (d) 偏壓 V 相對 0 V 的「新增空乏層」：p 側 xp_off -> xp_on、n 側 xn_off -> xn_on，各約幾十 nm。
    #     層內載子全部被掃光：p 側 ΔNh = −Na、n 側 ΔNe = −Nd（層外 ΔN = 0）。這是層內的真實值，不做平均。
    d_nh_layer = -na                                                   # p 側新增層的電洞變化 (cm^-3)
    d_ne_layer = -nd                                                   # n 側新增層的電子變化 (cm^-3)

    # ---------- 步驟四：新增層的折射率變化 Δn_c（INDEX_MODEL：Drude 理論式或 Soref 經驗式）----------
    #   Δn = -( e²λ² / (8π²c²ε0 n) ) · [ ΔNe/m*_ce + ΔNh/m*_ch ]
    # 載子「增加」(ΔN>0) 使折射率下降；這裡載子被掃光 (ΔN<0)，所以 Δn 為正。
    lam = p["LAMBDA_PHYS_UM"] * 1e-6                                   # 波長 (m)
    k_drude = Q_E ** 2 * lam ** 2 / (8 * np.pi ** 2 * C_LIGHT ** 2 * EPS0 * p["N_SI_BULK"])
    index_model = p.get("INDEX_MODEL", "drude")
    if index_model not in ("drude", "soref"):
        raise ValueError(f"INDEX_MODEL 只能是 'drude' 或 'soref'，收到 {index_model!r}")
    if index_model == "drude":
        dn_e_layer = -k_drude * (d_ne_layer * 1e6) / m_ce              # n 側新增層的 Δn_c（ΔN 先換成 m^-3）
        dn_h_layer = -k_drude * (d_nh_layer * 1e6) / m_ch              # p 側新增層的 Δn_c
    else:
        # Soref & Bennett 1987 經驗式（1.55 µm）：Δn = −8.8e-22·ΔNe − 8.5e-18·(ΔNh)^0.8，ΔN 單位 cm^-3。
        # 電洞項是非線性的 (ΔNh)^0.8：對「載子被掃光」(ΔN = −N) 取 −[N^0.8]，也就是層內 Δn = +8.5e-18·N^0.8。
        lam_scale2_n = (p["LAMBDA_PHYS_UM"] / 1.55) ** 2
        dn_e_layer = -8.8e-22 * d_ne_layer * lam_scale2_n
        dn_h_layer = 8.5e-18 * abs(d_nh_layer) ** 0.8 * np.sign(-d_nh_layer) * lam_scale2_n

    # ---------- 損耗（自由載子吸收；ABSORPTION_MODEL 選 Soref 經驗式或 Drude）----------
    #   Δα = ( e³λ² / (4π²c³ε0 n) ) · [ ΔNe/(m*_ce² μe) + ΔNh/(m*_ch² μh) ]      （單位 m^-1）
    # 載子減少 (ΔN<0) 損耗變小，所以新增層的 Δα_c 為負。
    k_abs = Q_E ** 3 * lam ** 2 / (4 * np.pi ** 2 * C_LIGHT ** 3 * EPS0 * p["N_SI_BULK"])
    mu_e_si, mu_h_si = mu_n * 1e-4, mu_p * 1e-4                        # 遷移率換成 m^2/(V·s)
    model = p.get("ABSORPTION_MODEL", "soref")
    if model not in ("soref", "drude"):
        raise ValueError(f"ABSORPTION_MODEL 只能是 'soref' 或 'drude'，收到 {model!r}")
    lam_scale2 = (p["LAMBDA_PHYS_UM"] / 1.55) ** 2                     # Soref 係數是 1.55 µm 的值；偏離時按 λ² 估計（自由載子吸收 ∝ λ²）
    def dalpha_cm(dne_cm3, dnh_cm3):
        if model == "soref":
            # Soref & Bennett 1987 經驗式：Δα(cm^-1) = 8.5e-18·ΔNe + 6.0e-18·ΔNh（ΔN 單位 cm^-3，1.55 µm）
            return (8.5e-18 * dne_cm3 + 6.0e-18 * dnh_cm3) * lam_scale2
        # Drude：ΔN 先換成 m^-3；結果 m^-1 再換成 cm^-1（除以 100）
        return k_abs * (dne_cm3 * 1e6 / (m_ce ** 2 * mu_e_si) + dnh_cm3 * 1e6 / (m_ch ** 2 * mu_h_si)) / 100.0
    da_e_layer = dalpha_cm(d_ne_layer, 0.0)                            # n 側新增層的 Δα_c (cm^-1，負)
    da_h_layer = dalpha_cm(0.0, d_nh_layer)                            # p 側新增層的 Δα_c (cm^-1，負)
    # 摻雜矽本身的基線吸收（OFF = 0 V 的絕對損耗，OFF 與 ON 共同的背景，不是 Δα；Δα 只在新增層）：
    # 全部載子（p 側 Na 個電洞、n 側 Nd 個電子）代進同一條式子得到 a_h_full、a_e_full；
    # 再用「平板模態的 |E|² 加權」並「扣掉 0 V 空乏區（沒有載子）」得到模態有效值，與 Δα_eff 的定義一致。
    # （真正的共振場要等 OFF 模擬跑完才有，所以這裡用平板模態估計；取場後 effective_from_field 會用真實場再算一次對照。）
    a_h_full = dalpha_cm(0.0, na)                                      # p 側全部電洞的吸收 (cm^-1)
    a_e_full = dalpha_cm(nd, 0.0)                                      # n 側全部電子的吸收 (cm^-1)
    alpha_dope_uniform = 0.5 * (a_e_full + a_h_full)                   # 舊定義（p、n 各一半、不加權、不扣空乏區），只留來對照
    half_w = p["W"] / 2
    xs = np.linspace(-(half_w + p.get("EFF_MARGIN", 0.3)), half_w + p.get("EFF_MARGIN", 0.3), 2001)   # 截面位置 (µm)
    e2_slab = slab_te_profile(p["W"], p["N_SI"], p["N_CLAD"], p["LAMBDA_PHYS_UM"], xs)
    alpha_dope = baseline_alpha_weighted(p["R"] + xs, e2_slab, p, a_h_full, a_e_full,
                                         xp_off * 1e6, xn_off * 1e6)   # 環的基線摻雜吸收 (cm^-1)
    alpha_sidewall = p.get("ALPHA_SIDEWALL_DBCM", 0.0) / 4.343         # 側壁散射：dB/cm -> cm^-1（功率損耗，4.343 = 10/ln10）

    return dict(
        mu_p_cm2Vs=mu_p, mu_n_cm2Vs=mu_n,                              # 步驟一
        m_ch_m0=m_ch / M0, m_ce_m0=m_ce / M0,                          # 有效質量（定值，以 m0 為單位）
        tau_p_s=tau_p, tau_n_s=tau_n,                                  # 步驟二：算出的動量散射時間 (s)
        vbi_V=vbi, w_off_um=w_off * 1e6, w_on_um=w_on * 1e6,           # 步驟三：總寬度 (µm)
        xp_off_um=xp_off * 1e6, xn_off_um=xn_off * 1e6,                # 0 V 的空乏深度（新增層的內緣）
        xp_on_um=xp_on * 1e6, xn_on_um=xn_on * 1e6,                    # 偏壓下的空乏深度（新增層的外緣）
        dNh_layer_cm3=d_nh_layer, dNe_layer_cm3=d_ne_layer,            # 新增層內的載子變化 (cm^-3)
        dn_e_layer=dn_e_layer, dn_h_layer=dn_h_layer,                  # 步驟四：新增層內的 Δn_c（無因次）
        index_model=index_model,                                       # Δn 所用模型（'drude' 或 'soref'）
        dalpha_e_layer_cm=da_e_layer, dalpha_h_layer_cm=da_h_layer,    # 新增層內的 Δα_c (cm^-1)
        absorption_model=model,                                        # 吸收所用模型（'soref' 或 'drude'）
        a_h_full_cm=a_h_full, a_e_full_cm=a_e_full,                    # 全部載子的吸收（p 側電洞、n 側電子）(cm^-1)
        alpha_dope_cm=alpha_dope,                                      # 基線摻雜吸收（場加權、扣 0 V 空乏區）(cm^-1)
        alpha_dope_uniform_cm=alpha_dope_uniform,                      # 舊定義（只對照用）(cm^-1)
        alpha_sidewall_cm=alpha_sidewall)                              # 側壁粗糙散射 (cm^-1)


def resolve_pn_params(p):
    """
    PN_FROM_PHYSICS=True 時，用物理計算的基線吸收取代 p 裡的 ALPHA_DOPE，回傳新的 dict（不改到原本的 p）；
    False 時原樣回傳。Δn_eff、Δα_eff 需要共振場，不在這裡算（見 effective_index_loss）。可重複呼叫，結果不變。
    """
    if not p.get("PN_FROM_PHYSICS", False):
        return p
    q = dict(p)
    # 環的總基線吸收 = 摻雜的自由載子吸收（Drude，場加權、扣 0 V 空乏區）+ 側壁散射 + 其他額外損耗 ALPHA_EXTRA；
    # 每次都從物理值重算（不是在 q 上累加），所以重複呼叫結果不變
    r = pn_carrier_physics(p)
    q["ALPHA_DOPE"] = r["alpha_dope_cm"] + r["alpha_sidewall_cm"] + p.get("ALPHA_EXTRA", 0.0)
    return q


def print_pn_physics(p):
    """把各步驟的中間結果印出來，方便你檢查每一步的數字合不合理（Δn_eff、Δα_eff 要等模擬取出共振場後才有）。"""
    r = pn_carrier_physics(p)
    print(f"=== PN 載子物理（V_REV = {p['V_REV']} V，NA = {p['NA']:.2e}，ND = {p['ND']:.2e} cm^-3）===")
    print(f"步驟一  μp = {r['mu_p_cm2Vs']:.1f}，μn = {r['mu_n_cm2Vs']:.1f} cm^2/(V·s)")
    print(f"步驟二  τp = {r['tau_p_s']:.2e} s、τn = {r['tau_n_s']:.2e} s（由 μ 與定值有效質量 "
          f"m_p = {r['m_ch_m0']:.2f} m0、m_n = {r['m_ce_m0']:.2f} m0 反推）")
    print(f"步驟三  Vbi = {r['vbi_V']:.3f} V；空乏區總寬度 {r['w_off_um']:.4f} µm（0 V）-> {r['w_on_um']:.4f} µm"
          f"（{p['V_REV']} V）")
    print(f"        新增層：p 側 {r['xp_off_um']:.4f} -> {r['xp_on_um']:.4f} µm"
          f"（厚 {r['xp_on_um'] - r['xp_off_um']:.4f}），n 側 {r['xn_off_um']:.4f} -> {r['xn_on_um']:.4f} µm"
          f"（厚 {r['xn_on_um'] - r['xn_off_um']:.4f}）；層內 ΔNh = {r['dNh_layer_cm3']:.2e}，ΔNe = {r['dNe_layer_cm3']:.2e} cm^-3")
    print(f"步驟四  新增層內 Δn_c（{'Soref 經驗式' if r['index_model'] == 'soref' else 'Drude'}）："
          f"電洞層 {r['dn_h_layer']:+.3e}，電子層 {r['dn_e_layer']:+.3e}（層內真實值，未平均）")
    extra = p.get("ALPHA_EXTRA", 0.0)
    total = r["alpha_dope_cm"] + r["alpha_sidewall_cm"] + extra
    if r["absorption_model"] == "soref":
        print("損耗    吸收模型：Soref 經驗式（Δα = 8.5e-18·ΔNe + 6.0e-18·ΔNh）；步驟一、二的 μ、τ 在此模型下不影響吸收")
    else:
        print("損耗    吸收模型：Drude（由 μ、m* 算）")
    print(f"損耗    摻雜基線吸收 {r['alpha_dope_cm']:.2f} cm^-1（{4.343 * r['alpha_dope_cm']:.1f} dB/cm；"
          f"平板模態場加權、扣掉 0 V 空乏區；舊定義 50/50 平均 = {r['alpha_dope_uniform_cm']:.2f}）")
    print(f"        + 側壁散射 {r['alpha_sidewall_cm']:.2f} cm^-1（{p.get('ALPHA_SIDEWALL_DBCM', 0.0):.2f} dB/cm）"
          f" + 其他 ALPHA_EXTRA {extra:.2f} cm^-1 = 環的總基線吸收 {total:.2f} cm^-1（{4.343 * total:.1f} dB/cm）")
    print(f"        新增層內 Δα_c：電洞層 {r['dalpha_h_layer_cm']:+.2f}，電子層 {r['dalpha_e_layer_cm']:+.2f} cm^-1")
    print("後續    Δn_eff、Δα_eff = 以 OFF 共振場 |E|² 對 Δn_c、Δα_c 加權平均（模擬中取場後計算，結果放在回傳的 metrics）")


# ============================================================
# 2. 幾何與材料
# ============================================================
def bus_width(p):
    """直波導（匯流排）的寬度 (µm)：PARAMS 的 W_BUS；沒設（None 或不存在）就等於環寬 W。"""
    wb = p.get("W_BUS")
    return p["W"] if wb is None else wb


def cell_geometry(p):
    """回傳 (直波導 y 位置, 計算區域寬 sx, 高 sy)。環的圓心放在 (0, 0)。"""
    wb = bus_width(p)                                   # 直波導寬
    # 直波導中心到環中心的距離 = R + W/2 (環外緣) + GAP + Wb/2 (直波導半寬)；Wb = W 時與舊公式 R + W + GAP 相同
    bus_y = -(p["R"] + p["W"] / 2 + p["GAP"] + wb / 2)
    # sx（計算區寬）= 環直徑 2R + 6.0 µm：左右各留 3 µm，放 PML（DPML）、光源與監測器（各距 PML 內緣 0.5 µm）
    #   與足夠的直波導長度，讓光源與監測器離環的耦合區夠遠。
    sx = 2 * p["R"] + 6.0
    # sy（計算區高）：以環心為中心上下對稱，涵蓋直波導（bus_y 加半個波導寬）、PML（DPML）
    #   以及再多 0.5 µm 的餘裕；乘 2 是因為上下對稱（上方空白區用來容納環的上緣與 PML）。
    sy = 2 * (abs(bus_y) + wb / 2 + p["DPML"] + 0.5)
    return bus_y, sx, sy


def si_medium(n0, dn=0.0, dalpha_cm=0.0, wvl=1.55):
    """
    建立矽材料：折射率 n0 + dn，並加入吸收 dalpha_cm (cm^-1)。
    參數：n0 = 基準折射率；dn = 折射率變化量（無因次）；dalpha_cm = 吸收係數（cm^-1，不可為負）；
          wvl = 換算吸收用的參考波長 (µm)，取 1.55（吸收在掃描窗口內視為不隨波長變）。
    吸收用 Meep 的 D_conductivity 表示：
        alpha = 4*pi*kappa / wvl   ->  kappa = alpha*wvl/(4*pi)
        Im(eps) = 2*n*kappa
        sigma   = Im(eps) * omega / n^2      （omega = 2*pi/wvl）
    """
    n = n0 + dn
    alpha = dalpha_cm * 1e-4                    # cm^-1 -> µm^-1
    kappa = alpha * wvl / (4 * np.pi)           # 消光係數
    sigma = 2 * n * kappa * (2 * np.pi / wvl) / n ** 2
    return mp.Medium(index=n, D_conductivity=sigma)


def build_geometry(p, with_ring, ring_medium):
    """
    建立幾何物件清單：直波導，以及（選擇性）環。
    環整圈用同一種材料 ring_medium（PN 的效果已換算成有效折射率／吸收，不再在環內畫空乏環帶）。
    """
    bus_y, _, _ = cell_geometry(p)
    clad = mp.Medium(index=p["N_CLAD"])         # 包覆層（用來把環的內圓挖空）
    bus_medium = mp.Medium(index=p["N_SI"])     # 直波導不受電壓影響，也沒有摻雜吸收，用原本的矽（無損耗）

    # 直波導：沿 x 方向無限延伸（會一路延伸進 PML，避免邊界反射）
    geometry = [mp.Block(size=mp.Vector3(mp.inf, bus_width(p), mp.inf),    # 直波導寬 = W_BUS（沒設就是 W）
                         center=mp.Vector3(0, bus_y),
                         material=bus_medium)]

    if with_ring:
        # 環 = 外圓（矽）減去內圓（包覆層）。後放的物件會蓋過先放的。
        # RING_DX：環心沿 x 的平移 (µm)，預設 0。只給診斷用（平移半個像素可改變環相對網格的對齊，檢查格點造成的假象）；
        #   沿 x 平移不改變 gap。
        c = mp.Vector3(p.get("RING_DX", 0.0), 0)
        geometry += [mp.Cylinder(radius=p["R"] + p["W"] / 2, center=c, material=ring_medium)]
        geometry += [mp.Cylinder(radius=p["R"] - p["W"] / 2, center=c, material=clad)]
    return geometry


# ============================================================
# 3a. 取 DFT 區域的座標與權重（各 Meep 版本 API 不同，依序嘗試）
# ============================================================
def dft_region_metadata(sim, dft, center, size):
    """
    取得 DFT 記錄區域的格點座標 xs、ys（一維）與積分權重 ws（∑ f·w ≈ ∬ f dA）。
    不同 Meep 版本的 API 不一樣（實測：你的版本 get_array_metadata 不接受 dft 參數，也沒有 get_dft_array_metadata；
    Meep 文件說明較新版本已把 get_dft_array_metadata 併入 get_array_metadata，改用 dft_cell 參數），
    所以依序嘗試：
      1. sim.get_array_metadata(dft_cell=...)         （較新版：get_dft_array_metadata 已併入這裡）
      2. sim.get_dft_array_metadata(dft=...)          （較舊版）
      3. sim.get_array_metadata(dft=...)              （部分版本）
      4. sim.get_array_metadata(center=, size=)       （所有版本都有；DFT 的 where 區域與 get_array 的區域用同一套格點，
                                                       之後會檢查它與 Ez 的形狀是否一致，不一致就報錯）
    都失敗時，錯誤訊息會列出你的 Meep 版本與可用的 metadata 相關函式，方便對症修正。
    """
    attempts = [lambda: sim.get_array_metadata(dft_cell=dft)]
    if hasattr(sim, "get_dft_array_metadata"):
        attempts.append(lambda: sim.get_dft_array_metadata(dft=dft))
    attempts.append(lambda: sim.get_array_metadata(dft=dft))
    attempts.append(lambda: sim.get_array_metadata(center=center, size=size))
    errors = []
    for k, fn in enumerate(attempts):
        try:
            xs, ys, _zs, ws = fn()                         # 回傳 (x, y, z, w)
            return np.asarray(xs), np.asarray(ys), np.asarray(ws)
        except Exception as e:                             # noqa: BLE001（這個版本不支援就換下一種）
            errors.append(f"方法{k + 1}: {type(e).__name__}: {e}")
    names = [n for n in dir(sim) if "metadata" in n or "dft" in n.lower()]
    raise RuntimeError(f"取不到 DFT 區域的座標。Meep 版本 {getattr(mp, '__version__', '?')}；"
                       f"可用的相關函式 {names}；嘗試結果 {errors}")


# ============================================================
# 3b. 跑一次模擬，回傳各頻率的穿透功率
# ============================================================
def run_spectrum(p, with_ring, ring_medium=None, want_eps=False, want_harminv=False,
                 field_wvl_um=None, fields_out=None):
    """
    with_ring=False -> 參考模擬（只有直波導）
    with_ring=True  -> 有環，環的（摻雜矽）材料由 ring_medium 決定
    want_harminv=True 且有環時，會在環內放一個 Harminv 監測點，直接由時域的衰減量出 Q。
    field_wvl_um、fields_out：兩個都給（且有環）時，另外在環附近的方形區域記錄波長 field_wvl_um 的
        Ez 頻域場（DFT），把 x、y 座標、積分權重 w、複數場 Ez 放進 fields_out 這個 dict（見 effective_index_loss）。
    回傳 (頻率陣列, 穿透功率 flux 陣列, 介電常數圖或 None, Harminv 模態清單)
    Harminv 模態清單的每一項是 (波長 µm, Q, 誤差估計, 振幅)；沒用 Harminv 時是空清單。
    """
    bus_y, sx, sy = cell_geometry(p)

    # --- 頻率設定 ---
    f_min, f_max = 1 / p["WVL_MAX"], 1 / p["WVL_MIN"]       # 波長 -> 頻率（大小會反過來）
    fcen = (f_min + f_max) / 2                               # 中心頻率
    df = f_max - f_min                                       # 監測的頻寬
    # 光源頻寬 = 2.5 倍監測頻寬：高斯脈衝的頻譜像鐘形，邊緣很弱；取比監測範圍寬一些，
    # 才能讓整個監測範圍內的頻率都有足夠的能量，歸一化時不會除到很小的數字。
    src_fwidth = 2.5 * df

    # --- 光源：直波導左端的寬頻高斯脈衝 ---
    # 這裡用最單純的 Ez 點源（沿波導截面鋪開），主要激發基模。
    # 之後可改用 mp.EigenModeSource 只激發乾淨的基模。
    # 光源 x 位置：離 PML 內緣 0.5 µm（太靠近 PML 會被吸收、也會激發出怪模態）
    src_x = -sx / 2 + p["DPML"] + 0.5
    sources = [mp.Source(mp.GaussianSource(fcen, fwidth=src_fwidth),
                         component=mp.Ez,
                         center=mp.Vector3(src_x, bus_y),
                         size=mp.Vector3(0, bus_width(p)))]  # 光源沿 y 鋪開，長度 = 直波導寬（W_BUS），只激發波導內

    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy),
        geometry=build_geometry(p, with_ring, ring_medium),
        sources=sources,
        boundary_layers=[mp.PML(p["DPML"])],
        resolution=p["RESOLUTION"],
        default_material=mp.Medium(index=p["N_CLAD"]),       # 背景 = 包覆層
    )

    # --- 監測器：直波導右端（through port），在環的耦合區之外 ---
    # 監測器 x 位置：右端離 PML 內緣 0.5 µm（與光源左右對稱），遠離環的耦合區，只收直波導傳出來的光
    mon_x = sx / 2 - p["DPML"] - 0.5
    through = sim.add_flux(
        fcen, df, p["NFREQ"],
        mp.FluxRegion(center=mp.Vector3(mon_x, bus_y),
                      size=mp.Vector3(0, 3 * bus_width(p))))   # 監測線長 3 倍直波導寬：包住波導與兩側的消逝場，才收得到全部功率

    # --- 決定「什麼時候可以停」---
    # 有環：看環裡的場衰減完（共振光要等它漏光漏完，Q 越高越久）
    # 沒環：看直波導出口的場衰減完
    if with_ring:
        decay_pt = mp.Vector3(p["R"], 0)                     # 環右側中心線上的一個點（在矽內），看環內場有沒有衰減完
    else:
        decay_pt = mp.Vector3(mon_x, bus_y)

    # --- Harminv：光源關掉後，分析環內一個點的訊號，找出共振頻率與衰減率（Q）---
    # 光譜法要靠「凹谷夠深」才量得準；Harminv 看的是時域衰減，不受凹谷深淺影響。
    harminv, step_funcs = None, []
    if want_harminv and with_ring:
        try:
            # Harminv(分量, 取樣位置, 中心頻率, 頻寬)：在環右側中心線上取樣，
            # 在 [fcen - df/2, fcen + df/2] 內找衰減的振盪模態（頻率、Q、誤差、振幅）
            harminv = mp.Harminv(mp.Ez, mp.Vector3(p["R"], 0), fcen, df)
            step_funcs.append(mp.after_sources(harminv))   # 只在光源關掉之後才取樣
        except Exception:                                  # noqa: BLE001（建立失敗就不用 Harminv）
            harminv = None

    # --- 選擇性：在環附近記錄共振頻率的 Ez 頻域場（DFT）---
    # Meep 取場的三種方式：
    #   sim.get_field_point(Ez, 點)           ：取「某一個座標」的瞬間場（時域，實數）；
    #   sim.get_array(center, size, 分量)      ：取「一塊區域」每個格點的瞬間場／介電常數；
    #   sim.add_dft_fields + get_dft_array    ：執行期間每個時間步把 E(t)·e^{iωt}·dt 累加起來，
    #                                           得到「某個頻率」的複數場（頻域），共振模態的形狀就是它。
    # 這裡用第三種，因為要的是共振頻率的場分布 E(x,y)，不是某個瞬間的場。
    field_dft = None
    if field_wvl_um is not None and fields_out is not None and with_ring:
        half = p["R"] + p["W"] / 2 + p.get("EFF_MARGIN", 0.3)      # 方形區域的半邊長：包住環與外側的消逝場
        dft_center, dft_size = mp.Vector3(0, 0), mp.Vector3(2 * half, 2 * half)   # 環的圓心在原點的方形區域
        field_dft = sim.add_dft_fields([mp.Ez], 1.0 / field_wvl_um, 0, 1,    # (分量, 中心頻率 fcen, 頻寬 df, 頻率點數 nfreq)：df=0、nfreq=1 即只記 fcen 這一個頻率
                                       where=mp.Volume(center=dft_center, size=dft_size))
        # 座標與權重只和網格有關、與場的數值無關，所以在 sim.run 之前就先取：這個步驟若因 Meep 版本不同而失敗，
        # 馬上就報錯，不會等模擬跑完才發現（一次模擬要跑十幾分鐘）。
        # 第一次失敗可能只是網格還沒建好，所以先 init_sim() 再試一次；仍失敗就直接報錯。
        try:
            dft_meta = dft_region_metadata(sim, field_dft, dft_center, dft_size)
        except Exception:                                  # noqa: BLE001
            if hasattr(sim, "init_sim"):
                sim.init_sim()
            dft_meta = dft_region_metadata(sim, field_dft, dft_center, dft_size)

    # stop_when_fields_decayed(dt, 分量, 位置, 衰減比例)：每隔 dt = 50 個時間單位檢查一次，
    # 該位置的 Ez 振幅衰減到「峰值的 DECAY 倍」以下就停止（光源關掉之後才開始計）。
    sim.run(*step_funcs, until_after_sources=mp.stop_when_fields_decayed(
        50, mp.Ez, decay_pt, p["DECAY"]))

    flux = np.array(mp.get_fluxes(through))
    freqs = np.array(mp.get_flux_freqs(through))

    # 取出 DFT 場（使用 MPI 時這兩個呼叫是「集體操作」，每個 rank 都要呼叫，且每個 rank 都會拿到完整陣列）
    if field_dft is not None:
        # 取這塊 DFT 區域的格點座標 x、y（一維）與積分權重 w（二維，∑ f·w ≈ ∬ f dA，邊界格點權重較小）。
        xs, ys, ws = dft_meta                                # 已在 sim.run 之前取好
        # get_dft_array(DFT 物件, 分量, 第幾個頻率)：回傳該頻率的複數場，形狀 (len(xs), len(ys))；
        # Meep 已把 Yee 格上錯開半格的場內插到格點中心，所以座標與 Ez 的陣列互相對齊
        ez = sim.get_dft_array(field_dft, mp.Ez, 0)
        xs, ys, ws, ez = np.asarray(xs), np.asarray(ys), np.asarray(ws), np.asarray(ez)
        # 不同 Meep 版本的權重 w 可能是一維（攤平）或多一個長度 1 的 z 維度：統一成與 Ez 相同的 (nx, ny)
        if ws.shape != ez.shape and ws.size == ez.size:
            ws = ws.reshape(ez.shape)
        # 檢查：座標長度必須對得上場的形狀，否則 effective_from_field 的 meshgrid 會錯位（寧可報錯也不要算出錯的數字）
        if ez.shape != (len(xs), len(ys)) or ws.shape != ez.shape:
            raise ValueError(f"DFT 場的形狀與座標不一致：Ez {ez.shape}、w {ws.shape}、x {len(xs)}、y {len(ys)}")
        fields_out.update(x=xs, y=ys, w=ws, Ez=ez)

    # 取出介電常數分布，用來畫 2D 結構圖
    eps = None
    if want_eps:
        eps = sim.get_array(center=mp.Vector3(),
                            size=mp.Vector3(sx, sy),
                            component=mp.Dielectric)
    # 整理 Harminv 找到的模態（取不到就當作沒有，不讓整個模擬失敗）
    modes = []
    if harminv is not None:
        try:
            for m in harminv.modes:
                if m.Q > 0 and m.freq > 0:                 # 排除成長（Q<0）或負頻率的假模態；存 (波長, Q, 誤差, 振幅)
                    modes.append((1.0 / m.freq, float(m.Q), float(m.err), float(abs(m.amp))))
        except Exception:                                  # noqa: BLE001
            modes = []
    return freqs, flux, eps, modes


# ============================================================
# 4. 從穿透率曲線抓指標（第六步）
# ============================================================
def analyze_dip(wvl, T):
    """
    在 T(wvl) 裡找最深的凹谷，回傳 λ0、FWHM、Q、ER(dB)。
    wvl 必須由小到大排序。若凹谷不完整（半高寬超出掃描範圍），FWHM/Q 為 nan。
    """
    i = int(np.argmin(T))                       # 凹谷最低點
    lam0, t_min, t_max = wvl[i], T[i], np.max(T)
    if t_max - t_min < 1e-9:                    # 光譜完全是平的：沒有凹谷可量
        return dict(lam0=lam0, fwhm=np.nan, Q=np.nan, ER=0.0)
    half = (t_max + t_min) / 2                  # 半深度（最亮與最暗的正中間）

    # 往左、往右走，直到穿透率回到半深度以上
    l = i
    while l > 0 and T[l] < half:
        l -= 1
    r = i
    while r < len(T) - 1 and T[r] < half:
        r += 1

    fwhm = np.nan
    if T[l] >= half and T[r] >= half:           # 兩邊都真的越過半深度才算有效
        # 線性內插求出越過半深度的精確波長
        wl = wvl[l] + (half - T[l]) * (wvl[l + 1] - wvl[l]) / (T[l + 1] - T[l])
        wr = wvl[r - 1] + (half - T[r - 1]) * (wvl[r] - wvl[r - 1]) / (T[r] - T[r - 1])
        fwhm = wr - wl

    return dict(lam0=lam0, fwhm=fwhm, Q=lam0 / fwhm,
                ER=10 * np.log10(t_max / max(t_min, 1e-12)))


# ------------------------------------------------------------
# 4a. 更可靠的凹谷量測：洛倫茲擬合 + Harminv
# ------------------------------------------------------------
# 為什麼要改：半高寬法只用「最亮點、最暗點、半深度交叉點」幾個點，
# 凹谷只有 2~3% 深、漣漪約 0.3% 時，最亮點（取最大值）會被漣漪拉高，
# 半高寬因此偏差，實測同一組設計重跑 Q 差了約 34%。
# 擬合用凹谷附近全部的點，雜訊會互相平均；並且能給出不確定度。

def lorentz_dip(x, t0, a, x0, g):
    """洛倫茲凹谷：T = t0 - a / (1 + ((x - x0) / (g/2))^2)。t0 基線、a 深度、x0 中心、g 半高寬。"""
    return t0 - a / (1.0 + ((x - x0) / (g / 2.0)) ** 2)


def fit_dip(wvl, T, m):
    """
    對最深的凹谷做洛倫茲擬合。m 是 analyze_dip 的結果（只用來給初始值）。
    回傳 dict：lam0、fwhm（µm）、Q、ER（dB）、Q_err（Q 的相對 1σ 不確定度）、
    rms（殘差）、x/y（擬合曲線，畫圖用）。失敗（沒有 scipy、擬合不收斂）時數值為 nan。
    注意：Q_err 只反映雜訊的隨機部分，漣漪造成的系統偏差不在內。
    """
    bad = dict(lam0=np.nan, fwhm=np.nan, Q=np.nan, ER=np.nan, Q_err=np.nan,
               rms=np.nan, x=None, y=None, model=None)
    if not HAVE_SCIPY:
        return bad

    i = int(np.argmin(T))
    lam0 = wvl[i]
    g0 = m["fwhm"] if np.isfinite(m["fwhm"]) else 5e-4         # 半高寬初始值 (µm)：量不到就假設 0.5 nm（5e-4 µm）
    # 只用凹谷附近（兩側各 8 倍半高寬）的點；太少點就用全部
    sel = np.abs(wvl - lam0) <= 8 * g0
    if sel.sum() < 15:                                         # 點數少於 15 擬合不穩，改用全部資料
        sel = np.ones_like(wvl, dtype=bool)
    x_nm = (wvl[sel] - lam0) * 1e3                             # 以 nm 為單位、以凹谷為原點，數值較穩定
    y = T[sel]
    far = np.abs(x_nm) > 4 * g0 * 1e3                          # 離凹谷超過 4 倍半高寬的點，用來估基線（凹谷的尾巴已很小）
    t0_init = np.median(y[far]) if far.sum() >= 3 else np.max(y)
    # 初始值 p0 = [基線 t0, 深度 a, 中心偏移 x0（相對 lam0，nm）, 半高寬 g（nm）]；深度至少給 1e-4 避免從 0 出發
    p0 = [t0_init, max(t0_init - T[i], 1e-4), 0.0, g0 * 1e3]
    dx = np.median(np.diff(x_nm))
    # 擬合的上下界：基線限制在 0.8~1.2（T 本來就該接近 1）；深度 0~1.5；中心限制在資料範圍內；
    # 半高寬至少 0.5 倍取樣間隔（比取樣還窄的凹谷無法分辨）、至多整個資料範圍
    lower = [0.8, 0.0, x_nm.min(), 0.5 * dx]
    upper = [1.2, 1.5, x_nm.max(), x_nm.max() - x_nm.min()]
    try:
        # maxfev = 最多呼叫模型函式 5000 次；超過還沒收斂就放棄（回傳 nan）
        popt, pcov = curve_fit(lorentz_dip, x_nm, y, p0=p0, bounds=(lower, upper), maxfev=5000)
    except Exception:                                          # noqa: BLE001（擬合失敗就回傳 nan）
        return bad

    t0, a, x0, g = popt
    lam0_fit = lam0 + x0 * 1e-3                                # 回到 µm
    fwhm = g * 1e-3
    err = np.sqrt(pcov[3, 3]) / g if np.isfinite(pcov[3, 3]) else np.nan
    t_min = max(t0 - a, 1e-12)
    resid = y - lorentz_dip(x_nm, *popt)
    return dict(lam0=lam0_fit, fwhm=fwhm, Q=lam0_fit / fwhm,
                ER=10 * np.log10(t0 / t_min), Q_err=float(err),
                rms=float(np.sqrt(np.mean(resid ** 2))),
                x=lam0 + x_nm * 1e-3, y=lorentz_dip(x_nm, *popt),
                # 擬合參數（給 modulator_metrics 在連續波長上重建 T）：(基線 t0, 深度 a, 中心 λ0 (µm), 半高寬 (µm))
                model=(float(t0), float(a), float(lam0_fit), float(fwhm)))


def pick_harminv_mode(modes, lam0_um, tol_um=5e-4):   # tol_um = 容許誤差 (µm)，5e-4 µm = 0.5 nm
    """
    從 Harminv 找到的模態中，挑出離光譜凹谷位置 lam0_um 最近（容許 tol_um）的那一個，
    多個時取振幅最大的。回傳它的 Q；找不到回傳 nan。
    """
    near = [md for md in modes if abs(md[0] - lam0_um) <= tol_um]
    if not near:
        return np.nan
    return max(near, key=lambda md: md[3])[1]


def isolate_main_dip(wvl, T_off, T_on, half_width_um):
    """
    只保留「OFF 最深的那個凹谷」兩側各 half_width_um 以內的資料。
    用在窗口比 FSR 寬（窗口內有好幾個共振）的情況：只分析其中一個，其餘丟掉。
    half_width_um 一般取 0.45 倍 FSR，確保鄰近的共振不會被包進來。
    """
    i = int(np.argmin(T_off))
    keep = np.abs(wvl - wvl[i]) <= half_width_um
    return wvl[keep], T_off[keep], T_on[keep]


FIT_RMS_MAX = 0.01      # 洛倫茲擬合殘差 rms 上限：超過就不信任擬合，改用離散取樣點算指標（實測乾淨的單一共振 rms ≈ 0.002）


def _laser_metrics(lam, T_off, T_on, il_max_db):
    """
    在給定的波長點上算兩種雷射位置的指標（lam 可以是取樣點，也可以是擬合後的細網格）：
      (a) 雷射放在 |T_on − T_off| 最大處（= OMA 最大）：ER_mod、IL、OMA
      (b) 雷射放在「亮態 ≥ 10^(−IL上限/10)」的波長中，亮/暗比最大處：ER_IL、IL_at_ER_IL
    """
    t_off, t_on = np.maximum(T_off, 1e-12), np.maximum(T_on, 1e-12)   # 擬合曲線可能略小於 0，夾到 1e-12 避免 log 出錯
    bright, dark = np.maximum(t_off, t_on), np.minimum(t_off, t_on)
    k = int(np.argmax(np.abs(t_on - t_off)))
    out = dict(lam_L=lam[k], ER_mod=10 * np.log10(bright[k] / dark[k]),
               IL=-10 * np.log10(bright[k]), OMA=float(abs(t_on[k] - t_off[k])))
    ok = bright >= 10 ** (-il_max_db / 10)                  # 亮態的插入損耗不超過上限的波長
    if ok.any():
        ratio = np.where(ok, bright / dark, -np.inf)
        j = int(np.argmax(ratio))
        out.update(lam_L_IL=lam[j], ER_IL=10 * np.log10(ratio[j]), IL_at_ER_IL=-10 * np.log10(bright[j]))
    else:
        out.update(lam_L_IL=np.nan, ER_IL=np.nan, IL_at_ER_IL=np.nan)
    return out


def modulator_metrics(wvl, T_off, T_on, fit_off=None, fit_on=None, il_max_db=3.0):
    """
    調變器指標（雷射固定在某個波長 λ_L，OFF/ON 兩態的穿透率當成 0/1 兩個位準）：
      ER  = 10log10(亮/暗)   調變消光比 (dB)
      IL  = -10log10(亮)     插入損耗 (dB)
      OMA = |T_on − T_off|   光調變振幅（以輸入功率歸一化）
    兩種雷射位置：
      ER_mod：放在 |ΔT| 最大處（OMA 最大，舊版的定義）
      ER_IL ：在 IL ≤ il_max_db 的波長中，取 ER 最大處（文獻常見的「ER 搭配 IL」報法）

    為什麼要用擬合：|ΔT| 在最大值附近非常平，但 ER 對雷射位置極敏感（R=2.5、gap 0.40 實測：
    雷射差 2 pm，ER 由 8.7 變 9.9 dB），只在 5 pm 一點的取樣點上取 argmax，ER 會隨取樣網格在 8.7~11.3 dB 間跳。
    全通環的凹谷是嚴格的洛倫茲形，所以 OFF、ON 各用 fit_dip 擬合後，在 0.01 pm 級的細網格上重建 T 再算。
    任一擬合失敗或殘差 rms > FIT_RMS_MAX 時，退回離散取樣點（method='discrete'）。
    ER_raw 永遠是離散取樣點、ER_mod 定義的舊值，只供對照。
    """
    raw = _laser_metrics(wvl, T_off, T_on, il_max_db)
    good = all(f is not None and f.get("model") is not None and np.isfinite(f.get("rms", np.nan))
               and f["rms"] <= FIT_RMS_MAX for f in (fit_off, fit_on))
    if good:
        (t0a, aa, la, ga), (t0b, ab, lb, gb) = fit_off["model"], fit_on["model"]
        lo = min(la, lb) - 5 * max(ga, gb)                  # 細網格範圍：兩個凹谷外各 5 倍半高寬
        hi = max(la, lb) + 5 * max(ga, gb)
        step = min(ga, gb) / 2000                           # 取樣間隔 = 半高寬的 1/2000（約 0.03 pm），遠細於 ER 的變化尺度
        lam = np.arange(lo, hi, step)
        to = t0a - aa / (1 + ((lam - la) / (ga / 2)) ** 2)
        tn = t0b - ab / (1 + ((lam - lb) / (gb / 2)) ** 2)
        out = _laser_metrics(lam, to, tn, il_max_db)
        out["method"] = "fit"
    else:
        out = dict(raw, method="discrete")
    out["ER_raw"] = raw["ER_mod"]
    out["il_max_db"] = il_max_db
    return out


def phase_efficiency(shift_um, lam0_um, p):
    """
    由共振位移換算「相位調變效率」。回傳 (Δφ, 效率 rad/V, VπL V·cm)。
    原理：環共振時一圈的相位 = 2π 的整數倍；共振波長移動 Δλ，等於一圈的相位多了
          Δφ = 2π·Δλ/FSR      （FSR = λ²/(n_g·L)，L = 2πR 是環一圈的長度）
    指標：
      效率 η    = Δφ / V_REV              (rad/V)  一圈的相位變化 / 偏壓，越大越好
      VπL       = V_REV · L · π / |Δφ|    (V·cm)   讓相位變 π 所需的「電壓 × 長度」，越小越好；
                  這裡 L 取環周長 2πR（因為光在環裡繞很多圈，這是單圈的長度；文獻若用有效長度請另行換算）
    位移為 0（或量不到）時 VπL 沒有意義，回傳 nan。
    """
    if not np.isfinite(shift_um) or not np.isfinite(lam0_um):
        return np.nan, np.nan, np.nan                           # 量不到位移或共振波長
    circ_um = 2 * np.pi * p["R"]                                # 環周長 L (µm)
    fsr_um = lam0_um ** 2 / (p["N_G"] * circ_um)                # 自由頻譜範圍 FSR (µm)
    dphi = 2 * np.pi * shift_um / fsr_um                        # 一圈的相位變化 Δφ (rad)；位移為正（紅移）時為正
    v = p["V_REV"]                                              # 偏壓 (V)
    eta = dphi / v if v > 0 else np.nan                         # 效率 (rad/V)；0 V 沒有意義
    vpil = v * (circ_um * 1e-4) * np.pi / abs(dphi) if (v > 0 and dphi != 0) else np.nan   # 1 µm = 1e-4 cm
    return dphi, eta, vpil


# ============================================================
# 4a. 有效折射率與有效損耗：用共振場 |E|² 對載子造成的 Δn_c、Δα_c 做加權平均
# ============================================================
# 公式（波導截面 S 上，E 為模態電場）：
#     Δn_eff = ∬_S Δn_c(x,y)·|E(x,y)|² dxdy / ∬_S |E(x,y)|² dxdy
#     Δα_eff = ∬_S Δα_c(x,y)·|E(x,y)|² dxdy / ∬_S |E(x,y)|² dxdy
# 意思：載子造成的折射率（損耗）變化，只有「光場所在的位置」才有貢獻，所以用光強當權重取平均。
#
# 2D 模型怎麼對應這個公式（重點）：
#   - 公式裡的 S 是「垂直於傳播方向」的截面。我們的 Meep 是 2D，模擬平面 (x,y) 就是環的「俯視圖」，
#     光沿著環的角度方向 φ 傳播，垂直於傳播方向的截面只剩「徑向 r」這一條線（文獻公式的 y＝垂直方向被等效折射率 N_SI 吸收掉了；
#     注意文獻的 z 是傳播方向、x 是橫向，Meep 的 (x,y) 是俯視圖＝文獻的 x–z 平面，Meep 的 y 不是文獻的 y）。
#   - 環上摻雜沿 φ 均勻，共振場 |E|² 沿 φ 也近似均勻（駐波的節點會讓 |E|² 隨 φ 起伏，
#     但 Δn_c 只依賴 r，分子分母的 φ 起伏相消），所以做法是：
#     對「環的環形區域」的每個格點取 |Ez|²，把 Meep 給的面積權重 w（≈ r dr dφ）除以 r 換成截面的線元 dr dφ
#     （截面是 dr × 垂直方向，沒有 r 因子），對 φ 加總就是沿環各截面的平均。
#   - 2D 的「電場」只有 Ez 一個分量（光源是 Ez，TM 偏振），所以 |E|² = |Ez|²。
#   - 壓縮 y：假設 E(x,y) = E_x(x)·E_y(y)，且 Δn_c 在矽厚度內只隨 x 變，則垂直積分在分子分母各出現一次、互相消掉，
#     只剩分母多出「垂直模態落在矽外的那部分」：Δn_eff(3D) = Γ_y × Δn_eff(2D 計算值)。Γ_y 由參數 GAMMA_Y 給（預設 1.0 = 不修正）。

def polar_resample(p, x, y, ez, bus_y, dr=2.5e-4, nphi=721):
    """
    把直角格點上的 Ez 內插到極座標細網格，回傳 (x, y, w, ez)，形狀與意義和原本的格點資料相同
    （二維陣列 x、y；w = r·dr·dφ），給 effective_from_field 用。只取直波導影響範圍以外的角度。
    """
    from scipy.interpolate import RegularGridInterpolator
    x, ix = np.unique(np.asarray(x), return_index=True)
    y, iy = np.unique(np.asarray(y), return_index=True)
    f = np.asarray(ez)[np.ix_(ix, iy)]
    half = p["W"] / 2 + p.get("EFF_MARGIN", 0.3)
    n = int(round(2 * half / dr))
    r = p["R"] - half + (np.arange(n) + 0.5) * (2 * half / n)       # 每一小格的中點
    phi = np.linspace(0, 2 * np.pi, nphi)[:-1]
    # 整條徑向線都離開直波導影響範圍的角度才用，避免部分角度只算到環的一側
    y_min = bus_y + bus_width(p) / 2 + p.get("EFF_EXCLUDE_BUS", 1.0)
    phi = phi[np.minimum(r[0] * np.sin(phi), r[-1] * np.sin(phi)) > y_min]
    rr, pp = np.meshgrid(r, phi, indexing="ij")
    xx, yy = rr * np.cos(pp), rr * np.sin(pp)
    pts = np.stack([xx, yy], axis=-1)
    e = (RegularGridInterpolator((x, y), f.real, method="cubic")(pts)
         + 1j * RegularGridInterpolator((x, y), f.imag, method="cubic")(pts))
    return xx, yy, rr, e


def effective_from_field(p, x, y, w, ez, lam0_um, phys, bus_y):
    """
    純 numpy 的核心計算（不需要 Meep，方便用合成的場測試）。
    p       : 參數 dict（要有 R、W、X_JUNC、N_SI、N_CLAD、EFF_MARGIN、N_G）
    x, y    : 格點座標（一維陣列，µm）
    w       : 積分權重（二維，形狀 (len(x), len(y))，∑ f·w ≈ ∬ f dA）
    ez      : 共振頻率的複數 Ez（二維，形狀同 w）
    lam0_um : 共振波長 (µm)，只用來換算位移
    phys    : pn_carrier_physics(p) 的結果（取新增層的位置，與層內的 Δn_c、Δα_c）
    bus_y   : 直波導中心的 y 座標（用來把直波導的格點剔除）
    回傳 dict：dn_eff、dalpha_eff_cm、gamma_p、gamma_n、shift_pert_nm、shift_pert_eps_nm、E2_in_ring。
    """
    if p.get("EFF_SUBGRID", False):
        X, Y, w, ez = polar_resample(p, x, y, ez, bus_y)   # 細網格（見 PARAMS 的 EFF_SUBGRID）
    else:
        X, Y = np.meshgrid(x, y, indexing="ij")        # 二維座標網格，索引順序與 ez、w 相同
    r = np.hypot(X, Y)                                 # 每個格點到環心的距離（徑向座標）
    e2 = np.abs(ez) ** 2                               # |E|² = |Ez|²（2D、Ez 偏振）

    # --- 積分範圍：環形區域，剔除直波導的格點 ---
    half_w, margin = p["W"] / 2, p.get("EFF_MARGIN", 0.3)
    in_annulus = np.abs(r - p["R"]) <= half_w + margin  # 環的內外緣各外擴 margin
    # 剔除直波導與它附近的格點：離直波導上緣 EFF_EXCLUDE_BUS 以內（含直波導本身）都不算，
    # 避免直波導的行進波與消逝場混進環的 |E|²（見 PARAMS 的 EFF_EXCLUDE_BUS）
    near_bus = Y <= bus_y + bus_width(p) / 2 + p.get("EFF_EXCLUDE_BUS", 1.0)   # 直波導上緣 = bus_y + 直波導半寬
    # 論文公式的 ∬ dx dy 是「垂直於傳播方向的截面」：環上對應徑向 r 與垂直方向，線元是 dr，不含 r。
    # Meep 給的權重 w 是面積元（≈ r dr dφ），所以除以 r 換成 dr dφ（再對 φ 加總 = 對沿環各截面取平均）。
    # 不除的話多了一個 r 因子（把截面積分變成環形面積積分），對稱時影響很小，但接面偏離中心線時會偏。
    weight = (w / np.maximum(r, 1e-9)) * in_annulus * (~near_bus)   # 積分權重（範圍外為 0）
    denom = np.sum(e2 * weight)                         # 分母 ∬|E|² dA
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("場加權積分的分母為 0（區域內沒有場）")

    # --- Δn_c(r)、Δα_c(r)：新增空乏層（相對 0 V）的分布 ---
    # 接面在 rj = R + X_JUNC；p 在內側、n 在外側。偏壓 V 使空乏區從 0 V 的深度擴到 V 的深度，
    # 「新增的那一層」載子被掃光（ΔN = −Na 或 −Nd），其餘位置 Δn_c = Δα_c = 0。
    rj = p["R"] + p.get("X_JUNC", 0.0)
    p_layer = (r >= rj - phys["xp_on_um"]) & (r < rj - phys["xp_off_um"])    # p 側新增層
    n_layer = (r > rj + phys["xn_off_um"]) & (r <= rj + phys["xn_on_um"])    # n 側新增層
    in_si = np.abs(r - p["R"]) <= half_w                # 只有矽裡才有載子（空乏層超出環寬的部分沒有材料）
    p_layer, n_layer = p_layer & in_si, n_layer & in_si
    gy = p.get("GAMMA_Y", 1.0)                        # 垂直方向的重疊因子（2D 模擬看不到，見 PARAMS 的 GAMMA_Y）
    dn_c = gy * (np.where(p_layer, phys["dn_h_layer"], 0.0) + np.where(n_layer, phys["dn_e_layer"], 0.0))
    da_c = gy * (np.where(p_layer, phys["dalpha_h_layer_cm"], 0.0) + np.where(n_layer, phys["dalpha_e_layer_cm"], 0.0))

    # --- 兩條公式 ---
    dn_eff = np.sum(dn_c * e2 * weight) / denom         # Δn_eff（無因次）
    da_eff = np.sum(da_c * e2 * weight) / denom         # Δα_eff（cm^-1）

    # --- 換算成共振位移，與 Meep 直接量到的 shift_nm 對照 ---
    # (a) 用你的公式：Δλ ≈ λ·Δn_eff / n_g（n_g = 群折射率 N_G）
    shift_a = lam0_um * dn_eff / p["N_G"] * 1e3         # nm
    # (b) 嚴格的一階微擾：Δλ/λ = ∬ n·Δn·|E|² / ∬ n²·|E|²（用實際的 n(r)，不需要 n_g）
    n_loc = np.where(in_si, p["N_SI"], p["N_CLAD"])     # 每個格點的折射率（環內矽、環外包覆層）
    shift_b = lam0_um * np.sum(n_loc * dn_c * e2 * weight) / np.sum(n_loc ** 2 * e2 * weight) * 1e3  # nm
    # --- 基線摻雜吸收：用「真實的 OFF 共振場」算一次（和 pn_carrier_physics 用平板模態估的值對照）---
    alpha_base_field = baseline_alpha_weighted(r, e2 * weight, p, phys["a_h_full_cm"], phys["a_e_full_cm"],
                                               phys["xp_off_um"], phys["xn_off_um"])
    return dict(dn_eff=float(dn_eff), dalpha_eff_cm=float(da_eff),
                alpha_base_field_cm=float(alpha_base_field),            # 真實場算的基線摻雜吸收 (cm^-1)
                gamma_p=float(np.sum(p_layer * e2 * weight) / denom),    # 光場落在 p 側新增層的比例
                gamma_n=float(np.sum(n_layer * e2 * weight) / denom),    # 光場落在 n 側新增層的比例
                shift_pert_nm=float(shift_a), shift_pert_eps_nm=float(shift_b))


def effective_index_loss(p, lam0_um):
    """
    跑一次 OFF 狀態的模擬，在共振波長 lam0_um 取出 Ez 頻域場，再呼叫 effective_from_field，
    得到 Δn_eff、Δα_eff（以及 gamma_p、gamma_n 與位移估計）。
    PN_FROM_PHYSICS=False 時不取場，直接回傳手動填的 DN_EFF、DALPHA_EFF。
    取場是 Meep 的集體操作，所有 MPI rank 都要呼叫。
    """
    if not p.get("PN_FROM_PHYSICS", False):
        return dict(dn_eff=float(p["DN_EFF"]), dalpha_eff_cm=float(p["DALPHA_EFF"]))
    phys = pn_carrier_physics(p)
    ring_medium = si_medium(p["N_SI"], 0.0, p["ALPHA_DOPE"])        # OFF 的環材料
    fields = {}
    run_spectrum(p, True, ring_medium, field_wvl_um=lam0_um, fields_out=fields)
    bus_y, _, _ = cell_geometry(p)
    return effective_from_field(p, fields["x"], fields["y"], fields["w"], fields["Ez"],
                                lam0_um, phys, bus_y)


# ============================================================
# 4b. 有效性檢查與窗口追蹤（逆向設計時，評估函數必須穩健）
# ============================================================
# 為什麼需要：逆向設計會用成千上萬組不同參數呼叫 evaluate。
# 參數一改，共振位置就會移動（例如 R 變 1.7%，共振約移 26 nm），
# 可能跑出掃描窗口、或窗口裡出現兩個共振、或模擬沒跑到收斂。
# 這些情況下 analyze_dip 仍會「算出數字」，但數字是錯的，會誤導最佳化器。
# 做法：每組結果先檢查，不合格就標記為無效，能自動修的就自動修（移窗口、加嚴 DECAY）。

# 錯誤代碼 -> 中文說明（方便記錄與除錯）
REASONS = {
    "ok":            "ok",
    "not_converged": "T>1，模擬尚未收斂（DECAY 太鬆）",
    "no_dip":        "凹谷深度低於門檻（可能耦合太弱而太淺，或共振完全在窗口外；可用 center_um 預測窗口）",
    "edge_low":      "凹谷靠近窗口短波長端（共振可能在窗口外）",
    "edge_high":     "凹谷靠近窗口長波長端（共振可能在窗口外）",
    "incomplete":    "凹谷不完整，量不到半高寬",
    "multi":         "窗口內有多個共振（請縮小 WVL 範圍或改 R）",
}


def check_dip(wvl, T, min_er_db=0.1, edge_frac=0.05, max_T=1.02, multi_frac=0.3):
    """
    檢查一條穿透率曲線的凹谷是否「可信」。回傳錯誤代碼（見 REASONS），"ok" 代表合格。
    wvl 必須由小到大排序。檢查順序很重要：先排除模擬本身的問題，再看凹谷。

    min_er_db : 凹谷深度（dB）低於此值視為「沒有凹谷」。0.1 dB 約等於深度 2.3%。
                實測參考：收斂後的雜訊約 ±0.3%（約 0.013 dB），一個真實但很淺的凹谷
                （深度約 3%）約 0.13 dB，所以 0.1 dB 能分開兩者。想更嚴格可調高。
    edge_frac : 凹谷最低點落在窗口兩端各 5% 以內，視為在邊緣（可能被切掉）。
    max_T     : 穿透率最大值超過此值（理論上不超過 1），視為尚未收斂。
    multi_frac: 比「最亮 - 30% 深度」更低的區段超過一段，視為有多個共振。
    """
    n = len(wvl)
    i = int(np.argmin(T))                       # 凹谷最低點位置
    t_min, t_max = T[i], np.max(T)

    # 1. 模擬品質：T 明顯大於 1 -> 環內的光還沒漏完就停了
    if t_max > max_T:
        return "not_converged"

    # 2. 有沒有凹谷：深度太淺就是雜訊（會被誤判成超高 Q）
    er_db = 10 * np.log10(t_max / max(t_min, 1e-12))
    if er_db < min_er_db:
        return "no_dip"

    # 3. 凹谷在不在邊緣：在邊緣代表共振可能在窗口外
    if i < edge_frac * n:
        return "edge_low"
    if i > (1 - edge_frac) * n:
        return "edge_high"

    # 4. 半高寬量不量得到（兩側都要越過半深度）
    if np.isnan(analyze_dip(wvl, T)["fwhm"]):
        return "incomplete"

    # 5. 有幾個凹谷：數「進入凹谷」的次數。
    #    用遲滯（兩條線）而不是單一門檻：只用一條線時，雜訊在凹谷側壁的門檻附近來回穿越，
    #    一個凹谷會被數成好幾個（假的 multi）。這裡要先低於 enter 線才算進入，
    #    再回升到 leave 線以上才算離開，雜訊小於兩線的間距就不會重複計數。
    #    淺凹谷（深度 2~3%）和雜訊（約 0.2~0.3%）差不到 10 倍，所以先做 5 點移動平均，
    #    並用中位數當基線：最大值會被雜訊的正向極端值拉高，門檻跟著抬高，基線上的雜訊就會被當成凹谷。
    k = 5 if n >= 50 else 1
    Ts = np.convolve(np.pad(T, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    base = np.median(T)                         # 基線（凹谷只佔一小部分，中位數不受影響）
    depth = base - Ts.min()
    enter = base - multi_frac * depth           # 低於這條線 -> 進入一個凹谷
    leave = base - 0.1 * depth                  # 回升到這條線以上 -> 離開凹谷
    n_dips, inside = 0, False
    for t in Ts:
        if not inside and t < enter:
            n_dips, inside = n_dips + 1, True
        elif inside and t > leave:
            inside = False
    if n_dips > 1:
        return "multi"

    return "ok"


def set_window(p, center_um=None, shift_um=0.0):
    """
    回傳新的參數 dict，掃描窗口寬度不變，但平移或重設中心。
      center_um : 指定新的窗口中心 (µm)
      shift_um  : 在現有位置上平移多少 (µm)
    """
    q = dict(p)                                                    # 複製，不改到呼叫者的參數
    width = p["WVL_MAX"] - p["WVL_MIN"]                            # 窗口寬度 (µm)，平移時維持不變
    center = (p["WVL_MIN"] + p["WVL_MAX"]) / 2 if center_um is None else center_um   # 沒指定就用現有中心
    center += shift_um                                             # 再往長（+）或短（-）波長平移
    q["WVL_MIN"], q["WVL_MAX"] = center - width / 2, center + width / 2
    return q


def predict_center(R_new, R_ref, lam_ref_um):
    """
    用已知的一組結果預測新 R 的共振位置：共振條件 m·λ = n_eff·2πR，
    同一個 m 下 λ 與 R 成正比。這只是一階近似（沒考慮 W、GAP 的影響），
    殘餘誤差交給 adjust_for_retry 的窗口追蹤處理。
    """
    return lam_ref_um * R_new / R_ref


def adjust_for_retry(p, wvl, T_off, T_on, c_off, c_on):
    """
    根據兩條光譜的錯誤代碼，嘗試自動修正參數。
    回傳 (新參數, 說明文字)；說明為 None 代表無法自動修正，呼叫端應放棄重試。
    """
    q = dict(p)
    window_codes = {"edge_low", "edge_high", "incomplete"}

    # --- 優先處理窗口位置：把窗口朝凹谷所在的那一側平移 ---
    if {c_off, c_on} & window_codes:
        center = (p["WVL_MIN"] + p["WVL_MAX"]) / 2
        width = p["WVL_MAX"] - p["WVL_MIN"]
        sides = set()                           # 凹谷偏向哪一側（+1 長波長 / -1 短波長）
        for code, T in ((c_off, T_off), (c_on, T_on)):
            if code in window_codes:
                sides.add(int(np.sign(wvl[int(np.argmin(T))] - center)))
        if len(sides) > 1:                      # OFF 偏一邊、ON 偏另一邊：窗口根本太窄
            return p, None
        side = sides.pop()
        # 平移 0.6 倍窗口寬度：原本在邊緣的凹谷會移到靠近窗口中央
        return set_window(p, shift_um=side * 0.6 * width), \
            f"窗口平移 {side * 0.6 * width * 1000:+.1f} nm"

    # --- 其次處理收斂：把 DECAY 縮小 100 倍（跑得更久但更準）---
    if "not_converged" in {c_off, c_on} and p["DECAY"] > 1e-10:
        q["DECAY"] = max(p["DECAY"] * 0.01, 1e-10)      # 縮小 100 倍；1e-10 是下限（再小也不會更準，只會跑很久）
        return q, f"DECAY 加嚴為 {q['DECAY']:.0e}"

    # --- no_dip、multi 等無法靠平移修正 ---
    return p, None


# ============================================================
# 5. 畫圖
# ============================================================
def plot_structure(eps, p, eff=None, filename="mrm_structure.png"):
    """畫 2D 結構平面圖：顏色越深 = 折射率越高（矽）。"""
    bus_y, sx, sy = cell_geometry(p)
    fig, ax = plt.subplots(figsize=(7, 6))                   # 圖的大小（英吋）；存檔時 dpi=200，所以約 1400x1200 像素

    # eps 的軸順序是 (x, y)，imshow 要 (y, x)，所以轉置；origin="lower" 讓 y 往上
    im = ax.imshow(eps.T, origin="lower", cmap="Greys",
                   extent=[-sx / 2, sx / 2, -sy / 2, sy / 2])
    fig.colorbar(im, ax=ax, label=r"relative permittivity $\varepsilon$")

    # PML 內緣（虛線框內才是有效計算區）
    d = p["DPML"]
    ax.add_patch(Rectangle((-sx / 2 + d, -sy / 2 + d), sx - 2 * d, sy - 2 * d,
                           fill=False, ls=":", ec="gray", label="PML inner edge"))
    # 光源與監測器位置
    ax.axvline(-sx / 2 + d + 0.5, color="tab:red", ls="--", label="source")
    ax.axvline(sx / 2 - d - 0.5, color="tab:blue", ls="--", label="through monitor")

    # ---------- 在圖上標示結構參數（每次畫圖都從 p 自動帶入，不用手動改） ----------
    R, W, gap = p["R"], p["W"], p["GAP"]
    # 標註箭頭與文字的共同樣式：橘色雙箭頭
    arrow = dict(arrowstyle="<->", color="tab:orange", lw=1.6, shrinkA=0, shrinkB=0)
    box = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85)
    label = dict(color="tab:orange", fontsize=10, fontweight="bold", bbox=box)

    # R：從環心 (0,0) 畫到環的中心線（45 度方向），文字標在線段旁
    c45 = np.cos(np.pi / 4)
    ax.annotate("", xy=(R * c45, R * c45), xytext=(0, 0), arrowprops=arrow)
    ax.text(R * c45 / 2 - 0.15, R * c45 / 2 + 0.25, f"R = {R} µm", ha="right", **label)   # 放在箭頭左上方（環內空白處）

    # W：環最上方的截面，從內緣量到外緣；文字放在右上側避免遮住環
    ax.annotate("", xy=(0, R + W / 2), xytext=(0, R - W / 2), arrowprops=arrow)
    ax.text(0.4, R + W / 2 + 0.3, f"W = {W} µm", va="bottom", **label)

    # gap：環外緣 (y = -(R+W/2)) 到直波導上緣的距離；gap 很小，文字用引線拉到旁邊
    y_ring_out = -(R + W / 2)
    ax.annotate("", xy=(0, y_ring_out - gap), xytext=(0, y_ring_out), arrowprops=arrow)
    ax.annotate(f"gap = {gap} µm", xy=(0, y_ring_out - gap / 2),
                xytext=(R + 0.9, y_ring_out + 0.45), ha="center", arrowprops=dict(arrowstyle="-", color="tab:orange", lw=1.0),
                **label)

    # 材料與折射率：矽標在環旁、SiO2 標在環心（背景區）
    ax.text(0, -1.0, f"SiO$_2$ cladding\n$n_{{SiO_2}}$ = {p['N_CLAD']}", ha="center", va="center",
            fontsize=9, bbox=box)
    ax.annotate(f"Si ring / bus\n$n_{{Si}}$ = {p['N_SI']}", xy=(-R - W / 2, 0), xytext=(-5.0, -1.5),
                ha="center", va="center", fontsize=9, bbox=box,
                arrowprops=dict(arrowstyle="->", color="black", lw=0.8))

    # 新增空乏層只有幾十 nm 厚、折射率差只有 0.001 左右，在介電常數圖上看不出來，
    # 所以用圓弧畫出接面（虛線）與新增層的四條邊界（PN_FROM_PHYSICS=True 時才有層的位置）
    th = np.linspace(0, 2 * np.pi, 400)
    rj = R + p["X_JUNC"]
    ax.plot(rj * np.cos(th), rj * np.sin(th), color="tab:purple", ls="--", lw=1.0, label="pn junction")
    if p.get("PN_FROM_PHYSICS", False):
        ph = pn_carrier_physics(p)
        # 四條邊界：p 側 rj−xp_on、rj−xp_off；n 側 rj+xn_off、rj+xn_on（兩條之間就是新增層）
        for k, rr in enumerate((rj - ph["xp_on_um"], rj - ph["xp_off_um"], rj + ph["xn_off_um"], rj + ph["xn_on_um"])):
            ax.plot(rr * np.cos(th), rr * np.sin(th), color="tab:cyan", ls=":", lw=0.9,
                    label="new depletion layer" if k == 0 else None)
    # 內側（環中央的白色區）標 p，外側（環外的白色背景）標 n，不蓋在黑色的矽上
    ax.text(-(R - W / 2) + 0.15, 0.0, "p", color="tab:purple", fontsize=13,
            fontweight="bold", ha="left", va="center")
    ax.text(R + W / 2 + 0.15, 0.0, "n", color="tab:purple", fontsize=13,
            fontweight="bold", ha="left", va="center")
    # PN 參數：放左下角的空白處
    pn_info = f"$\\alpha_{{base}}$ = {p['ALPHA_DOPE']:.2f} cm$^{{-1}}$"
    if eff is not None:
        pn_info = (f"$\\Delta n_{{eff}}$ = +{eff['dn_eff']:.2e},  $\\Delta\\alpha_{{eff}}$ = {eff['dalpha_eff_cm']:+.2f} cm$^{{-1}}$\n"
                   + pn_info)
    ax.text(0.02, 0.02, pn_info, transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))

    # 參數總表：放在左上角（計算區的空角落，不會擋到結構）
    info = (f"R = {R} µm\nW = {W} µm\n" + (f"W_bus = {bus_width(p)} µm\n" if bus_width(p) != W else "")
            + f"gap = {gap} µm\n"
            f"$n_{{Si}}$ = {p['N_SI']}\n$n_{{SiO_2}}$ = {p['N_CLAD']}")
    ax.text(0.02, 0.98, info, transform=ax.transAxes, ha="left", va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))

    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title("Micro-ring structure")               # 數值已標在圖上，標題不再重複
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(filename, dpi=200)                           # dpi = 每英吋像素數，越大圖越細
    plt.close(fig)                                           # 關掉圖，避免批次呼叫時記憶體越用越多


def plot_transmission(wvl, T_off, T_on, m_off, m_on, mod, filename="mrm_transmission.png",
                      zoom=True, xlim=None, fit=None):
    """
    畫穿透率 vs 波長（OFF / ON）。
    zoom=True : 自動放大到兩個凹谷附近（兩側各留 PLOT_ZOOM 倍 FWHM）；False 則畫完整掃描範圍。
    xlim      : 手動指定 x 軸範圍 (nm)，例如 (1541, 1547)；優先於 zoom。
    fit       : fit_dip 的結果；給了就把 OFF 凹谷的洛倫茲擬合曲線疊上去，方便肉眼檢查擬合是否合理。
    上圖：自動放大到兩個凹谷附近，才看得出位移與深度差異。
    下圖：ΔT = T_on - T_off，亮暗差最大的地方就是雷射最佳位置。
    """
    w_nm = wvl * 1000                                        # µm -> nm
    l_off, l_on = m_off["lam0"] * 1000, m_on["lam0"] * 1000  # 兩個共振波長 (nm)

    # --- 決定 x 軸範圍 ---
    if xlim is not None:                                     # 手動指定（最優先）
        lo, hi = xlim
    elif zoom:                                               # 自動放大：共振兩側各留 PLOT_ZOOM 倍 FWHM
        fw = np.nanmax([m_off["fwhm"], m_on["fwhm"]]) * 1000
        pad = PLOT_ZOOM * fw if np.isfinite(fw) else 2.0     # 量不到 FWHM 就固定留 2 nm
        lo, hi = min(l_off, l_on) - pad, max(l_off, l_on) + pad
    else:                                                    # 完整掃描範圍
        lo, hi = w_nm.min(), w_nm.max()
    keep = (w_nm >= lo) & (w_nm <= hi)                       # 範圍內的資料點
    if not keep.any():                                       # 手動範圍內沒有資料時退回全部
        keep = np.ones_like(w_nm, dtype=bool)
    y_low = min(T_off[keep].min(), T_on[keep].min())

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(8, 6.5), sharex=True,                 # 上下兩張圖共用 x 軸（波長）
        gridspec_kw=dict(height_ratios=[3, 1.3]))            # 上圖（穿透率）與下圖（ΔT）高度比 3 : 1.3

    # --- 上圖：穿透率 ---
    ax.plot(w_nm, T_off, color="tab:red", lw=1.8, label="OFF (0 V)")
    ax.plot(w_nm, T_on, color="tab:green", lw=1.8, ls="--", label="ON (reverse bias)")
    if fit is not None and fit.get("x") is not None:        # 疊上洛倫茲擬合曲線（OFF）
        ax.plot(fit["x"] * 1000, fit["y"], color="k", lw=1.0, ls=":",
                label="Lorentz fit (OFF)")
    ax.axvline(l_off, color="tab:red", ls=":", lw=0.8)       # OFF 共振位置
    ax.axvline(l_on, color="tab:green", ls=":", lw=0.8)      # ON 共振位置
    ax.set_xlim(lo, hi)
    ax.set_ylim(max(0.0, y_low - 0.05), 1.03)                # y 軸下緣比最低點再低 0.05；上緣 1.03 讓 T≈1 的線不貼框
    ax.set_ylabel("Transmission T")
    ax.set_title(f"Resonance shift = {l_on - l_off:+.3f} nm   (ER = {mod['ER_mod']:.2f} dB)",
                 pad=48)                                      # pad 留給兩列圖例
    ax.grid(alpha=0.3)

    # --- 下圖：ΔT = T_on - T_off ---
    dT = T_on - T_off
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.plot(w_nm, dT, color="tab:blue", lw=1.5)
    ax2.fill_between(w_nm, 0, dT, color="tab:blue", alpha=0.2)
    ax2.set_ylabel("ΔT = T_on − T_off")
    ax2.set_xlabel("Wavelength (nm)")
    ax2.grid(alpha=0.3)

    # --- 雷射波長（若在放大範圍內才畫）---
    lam_L = mod["lam_L"] * 1000
    if lo <= lam_L <= hi:
        ax.axvline(lam_L, color="k", ls="-.", lw=1,
                   label=f"laser {lam_L:.2f} nm (ER = {mod['ER_mod']:.2f} dB)")
        ax2.axvline(lam_L, color="k", ls="-.", lw=1)

    # 圖例放在標題下方、圖框外，避免擋住凹谷
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)


# ============================================================
# 6. 完整流程（包成函式，逆向設計直接呼叫 evaluate）
# ============================================================
# evaluate 回傳的欄位（無效時數值欄位為 nan，欄位固定，方便存成表格）
# 目前只保留兩個指標：ER_dB（調變消光比）與相位調變效率（phase_eff_rad_per_V、VpiL_Vcm）。
# lam0_off_nm（OFF 共振波長，掃描時用來追蹤窗口）與 shift_nm（共振位移，相位效率由它算出）是中間量，一併保留。
METRIC_KEYS = ("lam0_off_nm", "shift_nm", "tuning_pm_per_V", "ER_dB", "IL_dB", "OMA", "ER_IL_dB", "IL_at_ER_IL_dB",
               "ER_raw_dB", "phase_eff_rad_per_V", "VpiL_Vcm")


def _simulate_once(p, make_plots, ref_cache):
    """
    依序跑「參考 -> OFF -> OFF 共振場 -> ON」四次模擬，
    回傳 (波長, T_off, T_on, 介電常數圖, Harminv 模態, 有效折射率/損耗 dict)。
    參考光譜只和直波導、解析度、掃描窗口有關，所以用 ref_cache 重用：
    只要這些沒變，就不用重跑。（R、GAP 只影響計算區域大小，
    對直波導的功率頻譜影響很小，視為可重用。）
    順序不能換：ON 的環材料要用 Δn_eff、Δα_eff，它們需要 OFF 的共振場，而共振場要先知道 OFF 的共振波長。
    """
    key = (bus_width(p), p["N_SI"], p["N_CLAD"], p["RESOLUTION"], p["DPML"],
           p["NFREQ"], round(p["WVL_MIN"], 6), round(p["WVL_MAX"], 6))
    if key not in ref_cache:
        freqs, flux, _, _ = run_spectrum(p, with_ring=False)
        ref_cache[key] = (freqs, flux)
    freqs, ref_flux = ref_cache[key]

    # 電壓 OFF（零偏壓）：摻雜矽，有基線吸收，折射率 N_SI
    off_medium = si_medium(p["N_SI"], 0.0, p["ALPHA_DOPE"])
    _, off_flux, eps, modes = run_spectrum(
        p, True, off_medium, want_eps=make_plots,
        want_harminv=p.get("USE_HARMINV", False))          # Harminv 只在 OFF 的環模擬中使用

    # 穿透率 = 有環 / 參考；頻率轉波長後，排成由短到長
    wvl = 1 / freqs
    order = np.argsort(wvl)
    wvl, T_off = wvl[order], (off_flux / ref_flux)[order]

    # OFF 的共振波長（取最深的凹谷）：取場要用這個波長；找不到時退而用窗口中心
    lam0 = analyze_dip(wvl, T_off)["lam0"]
    if not np.isfinite(lam0):
        lam0 = 0.5 * (p["WVL_MIN"] + p["WVL_MAX"])

    # 取 OFF 共振場 -> 場加權得到 Δn_eff、Δα_eff（PN_FROM_PHYSICS=False 時直接用手動值）
    eff = effective_index_loss(p, lam0)

    # 電壓 ON：整個環換成「N_SI + Δn_eff、吸收 = 基線 + Δα_eff（下限 0，Meep 吸收不能為負）」
    on_medium = si_medium(p["N_SI"], eff["dn_eff"], max(p["ALPHA_DOPE"] + eff["dalpha_eff_cm"], 0.0))
    _, on_flux, _, _ = run_spectrum(p, True, on_medium)
    return wvl, T_off, (on_flux / ref_flux)[order], eps, modes, eff


def evaluate(p, make_plots=False, ref_cache=None, center_um=None, max_retry=2, spectra_out=None):
    """
    給一組參數 p，回傳指標 dict。逆向設計時每組設計都呼叫這個函式。

    p          : 參數 dict（不會被修改）
    make_plots : True 時存圖與 npz（平常批次掃描請關掉）
    ref_cache  : 空 dict；多次呼叫時傳同一個，可重用參考光譜省時間
    center_um  : 預測的共振位置 (µm)，會把掃描窗口移到以它為中心（見 predict_center）
    max_retry  : 檢查不合格時，最多自動修正並重跑幾次
    spectra_out: 檔名（.npz）；給了就把完整光譜存起來，之後可以不重跑 Meep 而重新分析

    回傳 dict 內固定有：
      valid  : True 才代表數字可信；False 時其他數值僅供除錯，不要拿去訓練
      reason : 無效原因（中文），有效時為 "ok"
      retries: 實際重試次數
      window_nm : 最後使用的掃描窗口 (nm)
    以及 METRIC_KEYS 列出的各項指標。
    """
    p = dict(p)                                 # 複製一份，避免改到呼叫者的參數
    p = resolve_pn_params(p)                    # PN_FROM_PHYSICS=True：由摻雜、遷移率、有效質量算出基線吸收 ALPHA_DOPE
    if ref_cache is None:
        ref_cache = {}
    if center_um is not None:
        p = set_window(p, center_um=center_um)  # 窗口移到預測的共振位置

    for attempt in range(max_retry + 1):
        # --- 第一層：模擬失敗（當機、記憶體不足等）也要當成「無效」，不要讓批次中斷 ---
        try:
            wvl_full, Toff_full, Ton_full, eps, modes, eff = _simulate_once(p, make_plots, ref_cache)
        except Exception as e:                  # noqa: BLE001（刻意攔下所有錯誤）
            if mp.am_master():
                traceback.print_exc()           # 印出完整錯誤追蹤，方便找出是哪個 Meep 函式出錯
            return _invalid_result(p, attempt, f"模擬失敗: {e}")

        # --- 窗口比 FSR 寬時，只取最深的那個凹谷附近來分析（掃 R 用）---
        if p.get("ISOLATE_DIP") and p.get("FSR_EST_UM", 0) > 0:
            wvl, T_off, T_on = isolate_main_dip(wvl_full, Toff_full, Ton_full,
                                                0.45 * p["FSR_EST_UM"])
        else:
            wvl, T_off, T_on = wvl_full, Toff_full, Ton_full

        # --- 第二層：檢查 OFF 與 ON 兩條光譜 ---
        c_off, c_on = check_dip(wvl, T_off), check_dip(wvl, T_on)
        if c_off == "ok" and c_on == "ok":
            break

        # --- 第三層：能自動修就修（平移窗口 / 加嚴 DECAY），修完重跑 ---
        if attempt == max_retry:
            break
        new_p, note = adjust_for_retry(p, wvl, T_off, T_on, c_off, c_on)
        if note is None:                        # 無法自動修正，放棄
            break
        if mp.am_master():
            print(f"[retry {attempt + 1}] OFF:{c_off} ON:{c_on} -> {note}")
        p = new_p

    # 組合最終的有效性與原因
    valid = (c_off == "ok" and c_on == "ok")
    reason = "ok" if valid else f"OFF: {REASONS[c_off]}；ON: {REASONS[c_on]}"

    # 算指標（無效時仍會算，但數字只供除錯）
    m_off, m_on = analyze_dip(wvl, T_off), analyze_dip(wvl, T_on)
    fit = fit_dip(wvl, T_off, m_off)                         # 洛倫茲擬合（OFF 的凹谷）
    fit_on = fit_dip(wvl, T_on, m_on)                        # 洛倫茲擬合（ON 的凹谷）
    # 指標在擬合後的連續曲線上算（避免 ER 隨頻率取樣網格跳動）；擬合不可信時自動退回取樣點
    mod = modulator_metrics(wvl, T_off, T_on, fit_off=fit, fit_on=fit_on, il_max_db=p.get("ER_IL_MAX_DB", 3.0))
    # 位移：PN 的位移只有約 0.1 nm，和頻率取樣間隔（0.005~0.02 nm）同量級，
    # 取離散最低點會有量化誤差；兩邊擬合都成功時，改用兩個擬合中心的差（可以細過取樣間隔）
    if np.isfinite(fit["lam0"]) and np.isfinite(fit_on["lam0"]):
        shift_um = fit_on["lam0"] - fit["lam0"]
    else:
        shift_um = m_on["lam0"] - m_off["lam0"]
    # 相位調變效率：優先用擬合的 OFF 共振波長，擬合失敗就用離散最低點
    lam0_ref = fit["lam0"] if np.isfinite(fit["lam0"]) else m_off["lam0"]
    dphi, eta, vpil = phase_efficiency(shift_um, lam0_ref, p)
    metrics = dict(
        valid=valid, reason=reason, retries=attempt,
        window_nm=(p["WVL_MIN"] * 1e3, p["WVL_MAX"] * 1e3),
        lam0_off_nm=m_off["lam0"] * 1e3,                   # 中間量：窗口追蹤用
        shift_nm=shift_um * 1e3,                           # 中間量：相位效率由它算出
        ER_dB=mod["ER_mod"],                               # 指標一：調變消光比（雷射放在 |ΔT| 最大的波長；擬合後的連續曲線上算）
        IL_dB=mod["IL"], OMA=mod["OMA"],                   # 同一雷射位置的插入損耗、光調變振幅
        ER_IL_dB=mod["ER_IL"],                             # 指標一之二：IL ≤ ER_IL_MAX_DB 條件下的最大 ER
        IL_at_ER_IL_dB=mod["IL_at_ER_IL"],                 # 上一項所在雷射位置的實際 IL
        ER_raw_dB=mod["ER_raw"],                           # 舊算法（只在取樣點上取 argmax|ΔT|），只供對照
        metric_method=mod["method"],                       # 'fit'（連續曲線）或 'discrete'（擬合不可信，退回取樣點）
        phase_eff_rad_per_V=eta, VpiL_Vcm=vpil,            # 指標二：相位調變效率
        # 指標三：調變效率（共振位移 / 偏壓，單位 pm/V）。shift_um 是 µm，×1e6 換成 pm；0 V 沒有意義所以留 nan。
        # 這是文獻常用的 tuning efficiency（例如 20~30 pm/V），不依賴 N_G 的估計值
        tuning_pm_per_V=(shift_um * 1e6 / p["V_REV"]) if (p["V_REV"] > 0 and np.isfinite(shift_um)) else np.nan)

    # 場加權的有效折射率／損耗（已在 _simulate_once 算好）：放進額外鍵，不進 CSV
    metrics.update(eff)                                      # dn_eff、dalpha_eff_cm（物理模式還有 gamma_p、gamma_n、shift_pert_*）
    # 基線摻雜吸收的檢查：模擬用的是平板模態估計值（OFF 光譜要先跑才有共振場），這裡用真實 OFF 共振場再算一次對照；
    # 差距大（例如 > 10%）代表平板估計不準，可把 pn_carrier_physics 的估計改成兩段式（先跑一次取場再重跑 OFF）
    if mp.am_master() and "alpha_base_field_cm" in eff:
        a_slab = pn_carrier_physics(p)["alpha_dope_cm"]
        print(f"基線摻雜吸收檢查：平板估計 {a_slab:.3f} cm^-1，真實場 {eff['alpha_base_field_cm']:.3f} cm^-1"
              f"（差 {100 * (eff['alpha_base_field_cm'] / a_slab - 1):+.1f}%）")
        print(f"有效值：Δn_eff = {eff['dn_eff']:+.3e}，Δα_eff = {eff['dalpha_eff_cm']:+.3f} cm^-1；"
              f"OFF 總吸收 {p['ALPHA_DOPE']:.3f} -> ON {max(p['ALPHA_DOPE'] + eff['dalpha_eff_cm'], 0.0):.3f} cm^-1")

    # 只讓主程序存檔（用 MPI 平行時避免每個 rank 都寫檔）
    if make_plots and mp.am_master():
        plot_structure(eps, p, eff)
        plot_transmission(wvl, T_off, T_on, m_off, m_on, mod, fit=fit)
        plot_transmission(wvl, T_off, T_on, m_off, m_on, mod,
                          filename="mrm_transmission_full.png", zoom=False)   # 完整範圍總覽
        np.savez("mrm_spectra.npz", wvl_um=wvl_full, T_off=Toff_full, T_on=Ton_full)
    if spectra_out and mp.am_master():                      # 完整光譜另存，之後可離線重新分析
        np.savez(spectra_out, wvl_um=wvl_full, T_off=Toff_full, T_on=Ton_full)
    return metrics


def _invalid_result(p, retries, reason):
    """模擬根本沒跑出結果時，回傳欄位一致的無效結果（數值全為 nan）。"""
    m = {k: np.nan for k in METRIC_KEYS}
    m.update(valid=False, reason=reason, retries=retries,
             window_nm=(p["WVL_MIN"] * 1e3, p["WVL_MAX"] * 1e3))
    return m


def figure_of_merit(metrics, penalty=-2.0):   # penalty = 無效設計的固定分數，要比任何有效設計的分數都低
    """
    把指標變成「一個分數」（越大越好），給最佳化器用。
    無效的設計（或量不到相位效率）回傳固定的懲罰分數（而不是 nan），讓最佳化器避開那一區；
    原因仍保留在 metrics["reason"]，之後才分得出「真的差」與「量不到」。

    下面的加權只是示範（ER 越大越好、VπL 越小越好），請依專題的實際目標修改，
    例如改成「ER 大於 3 dB 且 VπL 小於 1 V·cm 才算合格」。
    """
    if not metrics["valid"] or not np.isfinite(metrics["VpiL_Vcm"]):
        return penalty
    # ER 以 3 dB 為一單位、VπL 以 1 V·cm 為一單位，兩者大致同一量級再相減
    return metrics["ER_dB"] / 3.0 - metrics["VpiL_Vcm"] / 1.0


def example_scan_R(R_list):
    """
    示範（main 不會自動執行）：掃描不同的環半徑 R，並用上一組有效結果
    預測下一組的共振位置，讓掃描窗口跟著共振走。
    注意：predict_center 假設「同一個階數 m」，R 只能小幅變動（約 1% 內）。
    R 變動很大時（例如 3 -> 4 -> 5 µm）同一階的共振會跑到幾百 nm 外，
    請改用 sweep_resolution_gap.py 的 --Rs 選項（窗口取一個 FSR 寬）。
    用法：rows = example_scan_R([2.9, 3.0, 3.05])
    """
    cache, rows, last = {}, [], None            # cache = 參考光譜快取；rows = 每個 R 的結果；last = (R, OFF 共振波長 µm)
    for R in R_list:
        p = dict(PARAMS, R=R)
        center = predict_center(R, *last) if last else None
        m = evaluate(p, ref_cache=cache, center_um=center)
        m["R"], m["score"] = R, figure_of_merit(m)
        rows.append(m)
        if m["valid"]:                          # 只有可信的結果才拿來當下一次的預測基準
            last = (R, m["lam0_off_nm"] / 1e3)
        print(f"R={R}: valid={m['valid']}, reason={m['reason']}")
    return rows


def main():
    if mp.am_master() and PARAMS.get("PN_FROM_PHYSICS", False):
        print_pn_physics(PARAMS)                # 先印出四步驟的計算結果，確認數字合理再等模擬
    metrics = evaluate(PARAMS, make_plots=True)
    if mp.am_master():
        print("=== Micro-ring modulator metrics ===")
        for k, v in metrics.items():
            print(f"{k:>14s} : {v}")
        if not str(metrics.get("reason", "")).startswith("模擬失敗"):   # 模擬失敗時沒有存任何檔，不要印 Saved
            print("Saved: mrm_structure.png, mrm_transmission.png, mrm_spectra.npz")


if __name__ == "__main__":
    main()
