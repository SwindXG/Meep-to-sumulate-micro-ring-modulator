#!/usr/bin/env python3
"""
掃偏壓 × 摻雜（R=2.5、W_BUS=0.30、res20），用 fast_eval 快速評估，結果寫入 data/fast_eval/fast_bias_doping.csv。
每種摻雜的 gap 先用耦合律設在最佳耦合（Q_e ≈ 1.1·Q_i）：
  Q_e(gap) = 50720·exp(15.08·(gap − 0.40))（由 data/fast_eval/fast_gap_R2.5.csv 擬合），Q_i ≈ 37163 × 3.175 / α(N)。
先跑每種摻雜的 V=2（同時算好各摻雜「只有環」的 Q_i，存進 fast_ring_cache.json），再跑其餘偏壓。
已經寫進 CSV 的 (摻雜, 偏壓) 會跳過，中斷後重跑即可續跑。
用法：python3 sweep_bias_doping.py
"""
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
GAP = {1e17: 0.473, 2e17: 0.440, 3e17: 0.417, 5e17: 0.386, 1e18: 0.341}   # 各摻雜的最佳耦合 gap (µm)
VOLTS = (1.0, 2.0, 3.0, 4.0)
OUT = os.path.join("data", "fast_eval", "fast_bias_doping.csv")


def done_set():
    path = os.path.join(HERE, OUT)
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8-sig") as f:
        return {(float(r["NA"]), float(r["V_REV"])) for r in csv.DictReader(f)}


def run(job):
    n, v = job
    cmd = [sys.executable, "fast_eval.py", "one", "--R", "2.5", "--gap", str(GAP[n]), "--na", str(n), "--nd", str(n),
           "--vrev", str(v), "--center-nm", "1531.95", "--half-window-nm", "6", "--out", OUT]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    line = next((l for l in r.stdout.splitlines() if l.startswith("[fast]")), None)
    print(f"N={n:.0e} V={v}: " + (line or "失敗 " + r.stderr[-300:]), flush=True)


if __name__ == "__main__":
    done = done_set()
    first = [(n, 2.0) for n in GAP if (n, 2.0) not in done]
    rest = [(n, v) for n in GAP for v in VOLTS if v != 2.0 and (n, v) not in done]
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(run, first))
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(run, rest))
