#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1     # 腳本放在 scripts/，切回專案根目錄再執行（python 檔與 data/ 都在根目錄）
# =====================================================================
# 診斷「凹谷深度被壓低」：依序跑 步驟 1（直波導模態）與 步驟 2（同一點換光源／監測方式）
# 步驟 1：check_bus_modes.py      只有直波導，預計幾分鐘（估計）
# 步驟 2：check_eigenmode_ring.py 4 次模擬（其中 2 次有環），預計 10~20 分鐘（依先前每次約 3~5 分鐘估計）
# 用法：bash scripts/run_mode_check.sh
# 前提：這三個檔案要和 micro_ring_modulator_meep.py 放在同一個資料夾
#       （mode_check_common.py、check_bus_modes.py、check_eigenmode_ring.py）。
# 注意：Meep 的模態分解 API 尚未在真實 Meep 上驗證；若出錯，把 log 裡的錯誤訊息貼給我。
# =====================================================================

D=data/mode_check                 # 這組模擬的輸出（csv / log / npz）都放這個資料夾
mkdir -p "$D"
export OMP_NUM_THREADS=1       # 每個 MPI 行程只用 1 條執行緒
RES=20                         # 解析度（與前面的冒煙測試相同）
CENTER_NM=1532.04              # 窗口中心 (nm)：解析度 20 時的共振位置（data/smoke/smoke.csv 的 lam0_off_nm）

# ---- 步驟 1：直波導模態診斷（無環）----
echo "================ 步驟 1：直波導模態診斷 ================"
timeout 20m mpirun -np 4 --bind-to none python check_bus_modes.py \
    --resolution $RES --center-nm $CENTER_NM 2>&1 | tee $D/log_bus_modes.txt

# ---- 步驟 2：同一個點，比較光源與監測方式 ----
echo "================ 步驟 2：光源 × 監測方式 比較 ================"
timeout 60m mpirun -np 4 --bind-to none python check_eigenmode_ring.py \
    --resolution $RES --center-nm $CENTER_NM 2>&1 | tee $D/log_eigenmode_ring.txt

echo "================ 完成，請把上面兩段輸出貼給我 ================"
