#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1     # 腳本放在 scripts/，切回專案根目錄再執行（python 檔與 data/ 都在根目錄）
# =====================================================================
# 損耗回應測試：確認「施加的環損耗」在模擬裡真的有作用。
# 做法：同一個點（R = 2.5、gap = 0.25、解析度 20），只改額外損耗 ALPHA_EXTRA = 0、10、30 cm^-1（總損耗約 3.2、13.2、33.2），
#       比較三組光譜的凹谷深度與半高寬。耦合模態理論預測：損耗越大，凹谷越深、也越寬
#       （深度約 0.4 -> 0.9 -> 0.97；半高寬約 0.35 -> 0.5 -> 0.75 nm；耦合比 K 以 0.035~0.041 估計）。
#       如果三組的深度與線寬幾乎不變，就代表施加的損耗沒有進到模擬裡，需要查程式。
# 取樣：--target-nm 1524.4 把窗口中心移到實測共振位置、--window-fsr 0.4（約 20 nm）、--spacing-nm 0.01，
#       所以每個半高寬有 30 個以上的點，深度不會被取樣低估。（窗口中心 TARGET_NM 要先改成 smoke.csv 的 lam0_off_nm）
# 用法：bash scripts/run_loss_test.sh        （3 個工作各 4 核，共 12 核；預計每個幾分鐘到十幾分鐘，這是估計）
# =====================================================================

D=data/losstest                 # 這組模擬的輸出（csv / log / npz）都放這個資料夾
mkdir -p "$D"
export OMP_NUM_THREADS=1       # 每個 MPI 行程只用 1 條執行緒
LIMIT=40m                      # 時間上限
TARGET_NM=1524.4             # 掃描窗口中心 (nm)；請改成 data/smoke/smoke.csv 裡的 lam0_off_nm（解析度 20 的共振位置，
                               # 窗口只有約 20 nm 寬，共振偏離中心超過約 9 nm 就會被判成無效）

# run 名稱 額外損耗(cm^-1)；--bind-to none 避免 3 個 mpirun 綁到同樣的核心（MPICH 請改成 -bind-to none）
run() {
  timeout $LIMIT mpirun -np 4 --bind-to none python sweep_resolution_gap.py \
      --Rs 2.5 --resolutions 20 --gaps 0.25 \
      --target-nm $TARGET_NM --window-fsr 0.4 --spacing-nm 0.01 \
      --alpha-extra $2 \
      --out $D/losstest_$1.csv --spectra-dir $D/spectra_losstest_$1 > $D/log_losstest_$1.txt 2>&1 &
}

run a0  0
run a10 10
run a30 30

wait                           # 等 3 個工作結束

# 用離線分析工具印出每組的深度、半高寬、Q、每個半高寬的取樣點數、ER
echo "================ 結果（請貼給我）================"
python analyze_spectra.py $D/spectra_losstest_a0 $D/spectra_losstest_a10 $D/spectra_losstest_a30
echo "---------------- 各組的有效值 / 基線檢查 ----------------"
grep -H -E "基線摻雜吸收檢查|有效值：|\[done\]|模擬失敗" $D/log_losstest_a*.txt
