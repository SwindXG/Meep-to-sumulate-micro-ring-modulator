#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1     # 腳本放在 scripts/，切回專案根目錄再執行（python 檔與 data/ 都在根目錄）
# =====================================================================
# 完整評估（OFF + OFF 共振場 + ON）驗證 ER：W_BUS = 0.30，R = 2.5，解析度 20，gap = 0.35 / 0.40 / 0.45。
# 目的：K(gap) 實測（run_kgap）加耦合模態理論預測的調變 ER：gap 0.35 約 6.2 dB、0.40 約 10.4 dB、0.45 約 6.2 dB（峰值在臨界耦合附近）。
#       這一輪用真實的完整評估（含 PN 的 ON 光譜）量 ER、位移（pm/V）、Δn_eff、Δα_eff，檢驗預測是否成立。
#       預測用的位移 0.0362 nm 與 Δα_eff -0.481 cm^-1 是 W_BUS 未改時量的，這一輪會重量。
# 取樣：--window-fsr 0.4（約 20 nm）、--spacing-nm 0.005（約 4100 點），接近臨界耦合時半高寬約 0.07 nm，約 14 個點。
#       --target-nm 1531.9 是 W_BUS = 0.30 的共振位置（K(gap) 掃描量到 1531.86~1531.97 nm）。
# 用法：bash scripts/run_gap_er.sh        （3 個工作各 4 核，共 12 核；上一輪 K(gap) 兩批共約 40 分鐘，
#                                  完整評估每個工作有 3 次有環模擬，預估約 30~60 分鐘，這是估計）
# =====================================================================

D=data/gap_er                 # 這組模擬的輸出（csv / log / npz）都放這個資料夾
mkdir -p "$D"
export OMP_NUM_THREADS=1       # 每個 MPI 行程只用 1 條執行緒
LIMIT=120m                     # 時間上限
TARGET_NM=1531.9              # 掃描窗口中心 (nm)

# run 參數：gap；--bind-to none 避免 3 個 mpirun 綁到同樣的核心（MPICH 請改成 -bind-to none）
run() {
  timeout $LIMIT mpirun -np 4 --bind-to none python sweep_resolution_gap.py \
      --Rs 2.5 --resolutions 20 --gaps $1 --w-bus 0.30 \
      --target-nm $TARGET_NM --window-fsr 0.4 --spacing-nm 0.005 \
      --out $D/wbus_g$1.csv --spectra-dir $D/spectra_wbus_g$1 > $D/log_wbus_g$1.txt 2>&1 &
}

run 0.35
run 0.40
run 0.45

wait                           # 等 3 個工作結束

echo "================ 結果（請貼給我）================"
python analyze_spectra.py $D/spectra_wbus_g0.35 $D/spectra_wbus_g0.40 $D/spectra_wbus_g0.45
echo "---------------- 各組的有效值 / 位移 / ER ----------------"
grep -H -E "基線摻雜吸收檢查|有效值：|\[done\]|模擬失敗" $D/log_wbus_g*.txt
