#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1     # 腳本放在 scripts/，切回專案根目錄再執行（python 檔與 data/ 都在根目錄）
# =====================================================================
# 驗證「縮窄直波導（W_BUS）後，環是否不再耦合到奇模」。
# 背景：W=0.5 時 2D 直波導是雙模（V=2.46），環把約八成耦合量送進奇模，通量法深度只剩被吸收的功率（0.087 / 0.171 / 0.177）。
# 做法：只把直波導縮窄成 W_BUS（預設 0.30 µm，V≈1.48，單模），環維持 0.5 µm，然後
#   步驟 1：check_bus_modes.py  印出直波導的 n_eff（解析公式 vs Meep 實解），確認單模，並檢查光源／監測器沒有問題。
#   步驟 2：同一個點（R 2.5、gap 0.25、解析度 20）跑 ALPHA_EXTRA = 0、10、30 三組（各 4 核，共 12 核）。
# 預期（通過標準）：共振點「前進奇模」接近 0；通量法與基模功率法的深度一致，並隨損耗接近耦合模態理論
#   （Kₑ 會變，所以不是固定的 0.41/0.91/0.97；重點是三組的 T_flux ≈ T_mode，且損耗越大深度越大後接近 1）。
# 用法：bash scripts/run_wbus_check.sh [W_BUS]      例如  bash scripts/run_wbus_check.sh 0.30     （預設 0.30）
# 預計：步驟 1 幾分鐘；步驟 2 約 5~10 分鐘（依先前每個工作的耗時估計）。
# 注意：窗口中心 CENTER_NM 沿用 W_BUS 未改時的共振位置（1532.04）；縮窄匯流排會讓共振稍微移動，
#       如果結果出現「無效／窗口邊緣」，把 CENTER_NM 改成上一次輸出的 λ0 再跑。Meep 模態求解 API 尚未在真實 Meep 驗證。
# =====================================================================

D=data/wbus_check                 # 這組模擬的輸出（csv / log / npz）都放這個資料夾
mkdir -p "$D"
export OMP_NUM_THREADS=1       # 每個 MPI 行程只用 1 條執行緒
WBUS=${1:-0.30}                # 直波導寬度 (µm)，可由命令列第一個參數指定
RES=20                         # 解析度
CENTER_NM=1532.04              # 窗口中心 (nm)

echo "================ 步驟 1：直波導 n_eff 與模態（W_BUS = $WBUS）================"
timeout 20m mpirun -np 4 --bind-to none python check_bus_modes.py \
    --resolution $RES --center-nm $CENTER_NM --w-bus $WBUS \
    --out $D/bus_modes_w$WBUS.npz 2>&1 | tee $D/log_busmodes_w$WBUS.txt

# run 名稱 額外損耗(cm^-1)；--bind-to none 避免 3 個 mpirun 綁到同樣的核心（MPICH 請改成 -bind-to none）
run() {
  timeout 60m mpirun -np 4 --bind-to none python check_eigenmode_ring.py \
      --resolution $RES --center-nm $CENTER_NM --alpha-extra $2 --sources gauss --w-bus $WBUS \
      --out $D/eigcheck_w${WBUS}_$1.npz > $D/log_eigcheck_w${WBUS}_$1.txt 2>&1 &
}
echo "================ 步驟 2：損耗 0 / 10 / 30 三組（同時跑）================"
run a0  0
run a10 10
run a30 30
wait                           # 等 3 個工作結束

echo "================ 結果（請貼給我）================"
for t in a0 a10 a30; do
  echo "---------------- ALPHA_EXTRA 組別：$t（W_BUS = $WBUS）----------------"
  grep -E "環診斷|T_flux|T_mode|共振點|CMT 反推|奇模分解失敗|Error|Traceback" $D/log_eigcheck_w${WBUS}_$t.txt
done
