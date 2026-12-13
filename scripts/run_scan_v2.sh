#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1     # 腳本放在 scripts/，切回專案根目錄再執行（python 檔與 data/ 都在根目錄）
# =====================================================================
# 第二輪掃描（依第一輪實測的耗時與趨勢修正）：往大 gap 找臨界耦合
# 第一輪結論：ER 隨 gap 變大而變大（過度耦合），所以這輪只掃更大的 gap；
#            解析度降到 30（耗時約 ∝ 解析度^4，30 比 40 快約 3 倍），R 取最小的 2.5（區域最小、最快）。
# 做法：4 個工作各負責「一個 gap」，每個 4 個 MPI 核心（共 16 核）。
#       各自獨立，先跑完的先寫 CSV，不會被最慢的那個拖住。
# 用法：bash scripts/run_scan_v2.sh
# 注意：gap 越大 Q 越高、耗時越長（第一輪 R=3、解析度 30：gap 0.12 約 12 分鐘，gap 0.20 約 40 分鐘），
#       所以 gap 0.4、0.5 可能在時間內跑不完——這是預期內的，已完成的組合都在各自的 CSV 裡。
# =====================================================================

D=data/scan_v2                 # 這組模擬的輸出（csv / log / npz）都放這個資料夾
mkdir -p "$D"
export OMP_NUM_THREADS=1       # 每個 MPI 行程只用 1 條執行緒
LIMIT=170m                     # 時間上限（可依你的空檔調整）；到了就停，已寫入 CSV 的結果不會丟失

# run 名稱 gap(µm)：R = 2.5、解析度 30 固定；--bind-to none 避免 4 個 mpirun 都綁到同樣的核心
#   （MPICH 請改成 -bind-to none）
run() {
  timeout $LIMIT mpirun -np 4 --bind-to none python sweep_resolution_gap.py \
      --Rs 2.5 --resolutions 30 --gaps $2 \
      --out $D/scan2_$1.csv --spectra-dir $D/spectra2_$1 > $D/log2_$1.txt 2>&1 &
}

run g0.25 0.25
run g0.30 0.30
run g0.40 0.40
run g0.50 0.50

wait                           # 等 4 個工作結束

# 合併成一個 CSV（只留一行表頭）
first=$(ls $D/scan2_g*.csv 2>/dev/null | head -n 1)
if [ -n "$first" ]; then
  head -n 1 "$first" > $D/scan2_all.csv
  for f in $D/scan2_g*.csv; do [ -f "$f" ] && tail -n +2 "$f" >> $D/scan2_all.csv; done
  echo "已合併成 $D/scan2_all.csv（$(($(wc -l < $D/scan2_all.csv) - 1)) 組）"
fi
