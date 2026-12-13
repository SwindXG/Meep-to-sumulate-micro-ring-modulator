#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1     # 腳本放在 scripts/，切回專案根目錄再執行（python 檔與 data/ 都在根目錄）
# =====================================================================
# 方案 B 步驟 1~2：對 R = 3、4、5 µm 各量 K(gap)，並實測群折射率 ng（W_BUS = 0.30，OFF 狀態，解析度 20）。
# 兩階段（共振位置會隨 R 大幅移動，不能沿用 R = 2.5 的 1531.9 nm）：
#   階段 1：每個 R 在 gap = 0.25（Q 最低、最快）用寬窗口（±0.55 個 FSR、間隔 0.02 nm）找共振位置 λ0，
#           同時量到相鄰共振的間距 -> FSR -> 實測 ng（檢查 ng = 2.9 的假設）；也得到 K(R, 0.25) 一個資料點。
#   階段 2：用階段 1 的 λ0 當窗口中心（±6 nm、間隔 0.004 nm，接近臨界耦合時半高寬約 0.08 nm，約 20 點），
#           每個 R 掃 gap = 0.30 0.35 0.40 0.45 0.50（共 15 個工作，每次同時跑 3 個，各 4 核 = 12 核）。
# 預計時間：每個工作的模擬時間約與 Q 成正比、也隨計算區面積增加；R=2.5 時 6 個 gap 兩批約 40 分鐘，
#           R=5 的計算區約 2.3 倍大，所以整個腳本我估計要 2~4 小時，這是估計，沒有實測。
# 用法：bash run_kgap_R.sh [W_BUS]      預設 0.30
# 結果：data/kgap_R/log_kR_s1_R*.txt（階段 1）、data/kgap_R/log_kR_s2_R*_g*.txt（階段 2）、最後印出總表；
#       把總表貼給我，或執行  python cmt_fast.py fit data/kgap_R/log_kR_s*.txt data/kgap/log_kgap_w0.30_g*.txt  直接更新理論快算的校準。
# 注意：Meep 模態求解 API 與兩階段的自動解析尚未在真實 Meep 驗證；階段 1 若找不到共振（λ0 解析失敗），該 R 會被略過並提示。
# =====================================================================

D=data/kgap_R                 # 這組模擬的輸出（csv / log / npz）都放這個資料夾
mkdir -p "$D"
export OMP_NUM_THREADS=1       # 每個 MPI 行程只用 1 條執行緒
WBUS=${1:-0.30}                # 直波導寬度 (µm)
RES=20                         # 解析度
RS=(3 4 5)                     # 要量的環半徑 (µm)
GAPS=(0.30 0.35 0.40 0.45 0.50)    # 階段 2 的 gap (µm)

# ---------------- 階段 1：找共振位置與 ng（三個 R 同時跑）----------------
for R in "${RS[@]}"; do
  # 窗口半寬 = 0.55 × FSR 估計；FSR = λ²/(ng·2πR)，λ = 1532 nm、ng 先假設 2.9（只用來決定窗口大小）
  HALF=$(awk -v R=$R 'BEGIN{printf "%.1f", 0.55*1532*1532/(2.9*2*3.14159265*R*1000)}')
  timeout 90m mpirun -np 4 --bind-to none python check_eigenmode_ring.py \
      --resolution $RES --R $R --gap 0.25 --center-nm 1532 --half-window-nm $HALF --spacing-nm 0.02 \
      --sources gauss --w-bus $WBUS --out $D/kR_s1_R$R.npz > $D/log_kR_s1_R$R.txt 2>&1 &
done
wait

# ---------------- 由階段 1 的輸出解析各 R 的 λ0 ----------------
declare -A LAM0
for R in "${RS[@]}"; do
  # 例：「  K（半高寬 − 施加損耗）= 0.0177；λ0 = 1531.91 nm；半高寬 = ...」取第一個 λ0
  L0=$(grep -m1 "K（半高寬" $D/log_kR_s1_R$R.txt | sed -E 's/.*λ0 = ([0-9.]+) nm.*/\1/')
  if [[ "$L0" =~ ^[0-9.]+$ ]]; then LAM0[$R]=$L0; echo "R=$R: λ0 = $L0 nm"; else echo "R=$R: 階段 1 找不到共振，略過（看 $D/log_kR_s1_R$R.txt）"; fi
done

# ---------------- 階段 2：每個 R 掃 gap（每 3 個工作等一次）----------------
n=0
for R in "${RS[@]}"; do
  [[ -z "${LAM0[$R]}" ]] && continue
  for g in "${GAPS[@]}"; do
    timeout 120m mpirun -np 4 --bind-to none python check_eigenmode_ring.py \
        --resolution $RES --R $R --gap $g --center-nm ${LAM0[$R]} --half-window-nm 6 --spacing-nm 0.004 \
        --sources gauss --w-bus $WBUS --out $D/kR_s2_R${R}_g$g.npz > $D/log_kR_s2_R${R}_g$g.txt 2>&1 &
    n=$((n+1))
    if [ $((n % 3)) -eq 0 ]; then wait; fi
  done
done
wait

# ---------------- 總表 ----------------
echo "================ R × gap 結果（請貼給我）================"
for R in "${RS[@]}"; do
  echo "######## R = $R µm ########"
  grep -H -E "ng（由 FSR 實測）|環診斷" $D/log_kR_s1_R$R.txt
  for f in $D/log_kR_s1_R$R.txt $D/log_kR_s2_R${R}_g*.txt; do
    [[ -f $f ]] && grep -H -E "環診斷|T_mode|K（半高寬|Error|Traceback" $f
  done
done
