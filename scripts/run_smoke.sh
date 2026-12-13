#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1     # 腳本放在 scripts/，切回專案根目錄再執行（python 檔與 data/ 都在根目錄）
# =====================================================================
# 冒煙測試：用「很便宜的一個點」確認改版後的程式在你的真實 Meep 上能跑、數字合理。
# 改版內容：摻雜吸收改 Soref、基線損耗改場加權並扣 0 V 空乏區、新增側壁散射 2 dB/cm。
# 點的選擇：R = 2.5、gap = 0.25（小 gap、凹谷寬、跑得快）、解析度 20（只驗證流程，不是正式數據）。
# 用法：bash scripts/run_smoke.sh        （預計幾分鐘到十幾分鐘，這是估計）
# 跑完請把最後印出的「關鍵行」整段貼給我。
# =====================================================================

D=data/smoke                 # 這組模擬的輸出（csv / log / npz）都放這個資料夾
mkdir -p "$D"
export OMP_NUM_THREADS=1       # 每個 MPI 行程只用 1 條執行緒
LOG=$D/log_smoke.txt              # 完整輸出存這裡

# 4 個 MPI 核心；--bind-to none 避免綁核（MPICH 請改成 -bind-to none）
# 輸出檔用新名字（smoke.csv、spectra_smoke），不會和舊的掃描結果混在一起
timeout 40m mpirun -np 4 --bind-to none python sweep_resolution_gap.py \
    --Rs 2.5 --resolutions 20 --gaps 0.25 \
    --out $D/smoke.csv --spectra-dir $D/spectra_smoke > "$LOG" 2>&1
echo "結束代碼：$?（124 代表超過 40 分鐘被停止）"

# 只挑出要核對的關鍵行：損耗拆解、基線檢查、有效值、完成行、錯誤
echo "================ 關鍵行（請貼給我）================"
grep -E "吸收模型|摻雜基線吸收|側壁散射|基線摻雜吸收檢查|有效值：|\[done\]|模擬失敗|Error|Traceback" "$LOG"
echo "---------------- $D/smoke.csv ----------------"
cat $D/smoke.csv 2>/dev/null
