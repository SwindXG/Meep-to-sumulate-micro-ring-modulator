#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1     # 腳本放在 scripts/，切回專案根目錄再執行（python 檔與 data/ 都在根目錄）
# =====================================================================
# 診斷第二輪：驗證「用基模功率算的凹谷」是不是對的量法。
# 上一輪結果：光源（Ez 線源 vs 本徵模式）沒有差別；通量法深度 0.087，基模功率法深度 0.53（半高寬相同 0.352 nm）。
# 這一輪：同一個點，額外損耗 ALPHA_EXTRA = 0、10、30 cm^-1 各跑一次（只用 Ez 線源，3 個工作各 4 核，共 12 核）。
#   - 如果基模功率法的深度隨損耗接近耦合模態理論（約 0.5 -> 0.9 -> 0.97），而通量法卡在 0.17 左右，
#     就證明通量法被「不是導模的功率」污染，之後都該改用基模功率；
#   - 同時印出共振點的功率分配（前進基模／前進奇模／其餘／反向），看那些多出來的功率是什麼。
# 用法：bash scripts/run_mode_check2.sh     預計每個工作約 5~10 分鐘（上一輪兩次有環模擬約 2~3 分鐘，這是估計）
# =====================================================================

D=data/mode_check                 # 這組模擬的輸出（csv / log / npz）都放這個資料夾
mkdir -p "$D"
export OMP_NUM_THREADS=1       # 每個 MPI 行程只用 1 條執行緒
RES=20                         # 解析度
CENTER_NM=1532.04              # 窗口中心 (nm)，解析度 20 的共振位置

# run 名稱 額外損耗(cm^-1)；--bind-to none 避免 3 個 mpirun 綁到同樣的核心（MPICH 請改成 -bind-to none）
run() {
  timeout 60m mpirun -np 4 --bind-to none python check_eigenmode_ring.py \
      --resolution $RES --center-nm $CENTER_NM --alpha-extra $2 --sources gauss \
      --out $D/eigcheck_$1.npz > $D/log_eigcheck_$1.txt 2>&1 &
}

run a0  0
run a10 10
run a30 30

wait                           # 等 3 個工作結束

echo "================ 結果（請貼給我）================"
for t in a0 a10 a30; do
  echo "---------------- ALPHA_EXTRA 組別：$t ----------------"
  grep -E "環診斷|T_flux|T_mode|共振點|CMT 反推|奇模分解失敗|Error|Traceback" $D/log_eigcheck_$t.txt
done
