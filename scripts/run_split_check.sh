#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1     # 腳本放在 scripts/，切回專案根目錄再執行（python 檔與 data/ 都在根目錄）
# 驗證 R=5、gap=0.40 的凹谷分裂（約 0.08 nm）是不是格點造成的順／逆時針模態反射耦合。
# 三組同時跑（共 20 核）：
#   A：解析度 20（與原結果相同）+ 反射監測器
#   B：解析度 20，環心沿 x 平移 0.5 像素（gap 不變，只改環與網格的對齊）
#   C：解析度 30 + 反射監測器
# 判讀：共振處有明顯反射、且分裂量隨網格對齊／解析度改變 -> 格點造成的反射耦合（數值假象）；
#       沒有反射、分裂量不變 -> 不是反射耦合，要往第二組模態找。
D=data/split_check                 # 這組模擬的輸出（csv / log / npz）都放這個資料夾
mkdir -p "$D"
export OMP_NUM_THREADS=1
COMMON="--R 5 --gap 0.40 --center-nm 1523.47 --half-window-nm 6 --spacing-nm 0.004 --sources gauss --w-bus 0.30"
mpirun -np 6 --bind-to none python check_eigenmode_ring.py --resolution 20 $COMMON --out $D/split_A_res20.npz > $D/log_split_A_res20.txt 2>&1 &
mpirun -np 6 --bind-to none python check_eigenmode_ring.py --resolution 20 --ring-dx-px 0.5 $COMMON --out $D/split_B_res20_dx0.5.npz > $D/log_split_B_res20_dx0.5.txt 2>&1 &
mpirun -np 8 --bind-to none python check_eigenmode_ring.py --resolution 30 $COMMON --out $D/split_C_res30.npz > $D/log_split_C_res30.txt 2>&1 &
wait
grep -H -E "^gauss|反射" $D/log_split_[ABC]_*.txt
