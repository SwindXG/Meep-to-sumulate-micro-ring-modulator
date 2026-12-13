#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1     # 腳本放在 scripts/，切回專案根目錄再執行（python 檔與 data/ 都在根目錄）
# =====================================================================
# 3 小時 / 16 核心的掃描：同時跑 4 個獨立工作，每個用 4 個 MPI 核心
# 為什麼不用 1 個工作 × 16 核心：這個 2D 網格很小（約 20 萬格），核心一多通訊就拖慢，
# 4 個工作 × 4 核心的總產出通常比 1 × 16 高。
# 用法：在專案根目錄執行  bash scripts/run_scan.sh
# 掃描中途可隨時中斷：每組結果跑完就寫進 CSV，重新執行同一個指令會自動跳過已完成的組合。
# =====================================================================

D=data/scan_v1                 # 這組模擬的輸出（csv / log / npz）都放這個資料夾
mkdir -p "$D"
export OMP_NUM_THREADS=1       # 每個 MPI 行程只用 1 條執行緒，避免 16 核被執行緒搶爆
LIMIT=160m                     # 時間上限：到了就自動停止（留約 20 分鐘整理資料）；每組已寫入 CSV 的結果不會丟失

# gap 依「重要度」排序：先跑中間值，再往兩側補。時間不夠時，沒跑到的是排在最後的極端值。
GAPS="0.20 0.10 0.30 0.15 0.25 0.12 0.35 0.08 0.40"

# run 名稱 環半徑(µm) 解析度(可多個) gap(可多個)
# --bind-to none：同時開多個 mpirun 時，不要讓它們都把行程綁到同樣的核心（OpenMPI 預設會，結果 4 個工作擠在 4 核上）
#   （若你的 MPI 是 MPICH，把 --bind-to none 改成 -bind-to none；不確定就先 mpirun --version 看）
run() {
  timeout $LIMIT mpirun -np 4 --bind-to none python sweep_resolution_gap.py \
      --Rs $2 --resolutions $3 --gaps $4 \
      --out $D/scan_$1.csv --spectra-dir $D/spectra_$1 > $D/log_$1.txt 2>&1 &
}

# 三個環半徑，解析度 40，掃 9 個 gap（每個工作一個 R）
run R2.5 2.5 "40" "$GAPS"
run R3.0 3.0 "40" "$GAPS"
run R3.5 3.5 "40" "$GAPS"
# 收斂檢查：R=3.0 在解析度 30 與 50 下重跑 3 個 gap，與上面解析度 40 的同組結果比較
run conv 3.0 "30 50" "0.12 0.20 0.30"

wait                           # 等 4 個工作都結束

# 合併成一個 CSV（只留一行表頭）；用 ls 確認實際有哪些檔，沒跑出結果的工作會被略過
first=$(ls $D/scan_R*.csv $D/scan_conv.csv 2>/dev/null | head -n 1)
if [ -n "$first" ]; then
  head -n 1 "$first" > $D/scan_all.csv
  for f in $D/scan_R*.csv $D/scan_conv.csv; do [ -f "$f" ] && tail -n +2 "$f" >> $D/scan_all.csv; done
  echo "已合併成 $D/scan_all.csv（$(($(wc -l < $D/scan_all.csv) - 1)) 組）"
fi
