#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1     # 腳本放在 scripts/，切回專案根目錄再執行（python 檔與 data/ 都在根目錄）
# =====================================================================
# 步驟 4：W_BUS = 0.30（單模直波導）下重量 K(gap)，找臨界耦合的 gap。
# 做法：同一個環（R 2.5、解析度 20、預設損耗 3.175 cm^-1），只掃 gap；每個 gap 跑一次 check_eigenmode_ring.py
#       （參考 + 有環各一次，只有 OFF 狀態，比完整掃描便宜）。由半高寬扣掉施加損耗得 K，
#       臨界耦合在 K ≈ ε（ε = α·L ≈ 0.005），也就是凹谷最深（最低穿透率最接近 0）的地方。
# 已知：gap 0.25 時 K = 0.038，Tmin = 0.576（W_BUS=0.30 的驗證結果）。
# 取樣：窗口 ±10 nm、間隔 0.005 nm（4000 點）。接近臨界時半高寬約 0.08 nm，約 16 點；點數若 < 5~10，凹谷會被低估。
# 時間：模擬時間約與 Q 成正比，gap 越大 Q 越高、越慢；依 gap 0.25 的耗時與 K 的預估，每個工作約 5~20 分鐘（這是估計）。
# 用法：bash scripts/run_kgap.sh [W_BUS]     預設 0.30；一次跑 3 個工作（各 4 核，共 12 核），分兩批
# 注意：gap 變大時共振位置會稍微移動（耦合牽引），窗口 ±10 nm 應足夠；若輸出顯示窗口邊緣，改 CENTER_NM 再跑。
# =====================================================================

D=data/kgap                 # 這組模擬的輸出（csv / log / npz）都放這個資料夾
mkdir -p "$D"
export OMP_NUM_THREADS=1       # 每個 MPI 行程只用 1 條執行緒
WBUS=${1:-0.30}                # 直波導寬度 (µm)
RES=20                         # 解析度
CENTER_NM=1531.86              # 窗口中心 (nm)：W_BUS=0.30、gap 0.25 的共振位置
GAPS=(0.30 0.35 0.40 0.45 0.50 0.55)   # 要掃的 gap (µm)

run() {                        # 參數：gap；--bind-to none 避免 3 個 mpirun 綁到同樣的核心（MPICH 請改成 -bind-to none）
  timeout 90m mpirun -np 4 --bind-to none python check_eigenmode_ring.py \
      --resolution $RES --center-nm $CENTER_NM --gap $1 --spacing-nm 0.005 --sources gauss --w-bus $WBUS \
      --out $D/kgap_w${WBUS}_g$1.npz > $D/log_kgap_w${WBUS}_g$1.txt 2>&1 &
}

n=0
for g in "${GAPS[@]}"; do
  run $g
  n=$((n+1))
  if [ $((n % 3)) -eq 0 ]; then wait; fi    # 每 3 個工作等一次，避免同時超過 12 核
done
wait

echo "================ K(gap) 結果（請貼給我）================"
for g in "${GAPS[@]}"; do
  echo "---------------- gap = $g µm（W_BUS = $WBUS）----------------"
  grep -E "T_flux|T_mode|共振點|K（半高寬|Error|Traceback" $D/log_kgap_w${WBUS}_g$g.txt
done
