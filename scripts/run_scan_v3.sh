#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1     # 腳本放在 scripts/，切回專案根目錄再執行（python 檔與 data/ 都在根目錄）
# =====================================================================
# 第三輪掃描：繼續往更大的 gap（第二輪到 0.5 為止）
# 第二輪結論：R=2.5、解析度 30，gap 0.25→0.5 時 ER 由 0.033 升到 0.097 dB（0.4→0.5 已趨緩），
#            調變效率穩定在約 18.7 pm/V。這輪補 gap 0.55~0.8 看 ER 是否繼續上升或出現極大值。
#            耗時估計：第二輪 gap 0.25/0.3/0.4/0.5 依序約 24/35/62/89 分鐘，每 +0.1 約多 27 分鐘，
#            所以 gap 0.6 約 2 小時、0.7 約 2.4 小時、0.8 約 2.9 小時（外推，不保證）。
# 做法：4 個工作各負責「一個 gap」，每個 4 個 MPI 核心（共 16 核）。
#       各自獨立，先跑完的先寫 CSV，不會被最慢的那個拖住。
# 用法：bash scripts/run_scan_v2.sh
# 注意：gap 越大 Q 越高、耗時越長（第一輪 R=3、解析度 30：gap 0.12 約 12 分鐘，gap 0.20 約 40 分鐘），
#       所以 gap 0.7、0.8 可能在時間內跑不完——這是預期內的，已完成的組合都在各自的 CSV 裡。
# =====================================================================

D=data/scan_v3                 # 這組模擬的輸出（csv / log / npz）都放這個資料夾
mkdir -p "$D"
export OMP_NUM_THREADS=1       # 每個 MPI 行程只用 1 條執行緒
LIMIT=175m                     # 時間上限（可依你的空檔調整）；到了就停，已寫入 CSV 的結果不會丟失

# run 名稱 gap(µm)：R = 2.5、解析度 30 固定；--bind-to none 避免 4 個 mpirun 都綁到同樣的核心
#   （MPICH 請改成 -bind-to none）
run() {
  timeout $LIMIT mpirun -np 4 --bind-to none python sweep_resolution_gap.py \
      --Rs 2.5 --resolutions 30 --gaps $2 \
      --out $D/scan3_$1.csv --spectra-dir $D/spectra3_$1 > $D/log3_$1.txt 2>&1 &
}

run g0.55 0.55
run g0.60 0.60
run g0.70 0.70
run g0.80 0.80

wait                           # 等 4 個工作結束

# 合併成一個 CSV（只留一行表頭）
first=$(ls $D/scan3_g*.csv 2>/dev/null | head -n 1)
if [ -n "$first" ]; then
  head -n 1 "$first" > $D/scan3_all.csv
  for f in $D/scan3_g*.csv; do [ -f "$f" ] && tail -n +2 "$f" >> $D/scan3_all.csv; done
  echo "已合併成 $D/scan3_all.csv（$(($(wc -l < $D/scan3_all.csv) - 1)) 組）"
fi
