#!/usr/bin/env bash
# Q2-2 speedup measurement script for test1
# Usage: ./q2_speedup.sh [repeats]
# Default repeats = 5

set -euo pipefail

REPEATS="${1:-5}"            # 可改成 7 或 10
TARGET_BIN="./test_auto_vectorize"
TARGET_TASK="-t 1"           # Q2-2 要測 test1

# 量測函數：在 compute node 上執行，取 wall time（秒）
measure_time() {
  # 透過 run -- 到 compute node，再用 bash -lc 確保 /usr/bin/time 可用
  # 將程式輸出丟棄，只保留 time 的數字（秒）
  run -- bash -lc "TIMEFORMAT=%R; time ${TARGET_BIN} ${TARGET_TASK} >/dev/null" 2>&1

}

median() {
  # 輸入多行數字，輸出中位數
  awk '{a[NR]=$1} END{
    if(NR==0){print "NaN"; exit}
    n=asort(a)
    if(n%2==1) print a[(n+1)/2];
    else       print (a[n/2]+a[n/2+1])/2.0;
  }'
}

mean() {
  awk '{s+=$1; n+=1} END{ if(n==0) print "NaN"; else printf "%.6f\n", s/n }'
}

print_block() {
  local title="$1"; shift
  local arr=("$@")
  echo "== ${title} =="
  printf "raw(s): "
  printf "%s " "${arr[@]}"
  echo
  printf "median(s): "; printf "%s\n" "$(printf "%s\n" "${arr[@]}" | median)"
  printf "mean(s):   "; printf "%s\n" "$(printf "%s\n" "${arr[@]}" | mean)"
  echo
}

# 檢查 AVX2 能力（僅顯示提示，不影響流程）
echo "CPU AVX2 support on worker node?"
run -- bash -lc "grep -m1 -o avx2 /proc/cpuinfo || echo 'avx2 not found' "
echo

# --- Baseline ---
echo "[1/3] Build: baseline (no vectorization)"
make clean >/dev/null
make        >/dev/null

times_base=()
echo "Run baseline x${REPEATS}..."
for ((i=1;i<=REPEATS;i++)); do
  t=$(measure_time)
  echo "  baseline #$i: ${t}s"
  times_base+=("$t")
done
echo

# --- Vectorized (SSE / 128-bit) ---
echo "[2/3] Build: vectorized (SSE / 128-bit)"
make clean >/dev/null
make VECTORIZE=1 >/dev/null

times_vec=()
echo "Run vectorized x${REPEATS}..."
for ((i=1;i<=REPEATS;i++)); do
  t=$(measure_time)
  echo "  vectorized #$i: ${t}s"
  times_vec+=("$t")
done
echo

# --- Vectorized + AVX2 (256-bit) ---
echo "[3/3] Build: vectorized + AVX2 (256-bit)"
make clean >/dev/null
make VECTORIZE=1 AVX2=1 >/dev/null

times_avx2=()
echo "Run vectorized+AVX2 x${REPEATS}..."
for ((i=1;i<=REPEATS;i++)); do
  t=$(measure_time)
  echo "  vectorized+avx2 #$i: ${t}s"
  times_avx2+=("$t")
done
echo

# 統計
med_base="$(printf "%s\n" "${times_base[@]}"  | median)"
med_vec="$(printf  "%s\n" "${times_vec[@]}"   | median)"
med_avx2="$(printf "%s\n" "${times_avx2[@]}"  | median)"

echo "================= SUMMARY ================="
print_block "Baseline"            "${times_base[@]}"
print_block "Vectorized (SSE)"    "${times_vec[@]}"
print_block "Vectorized + AVX2"   "${times_avx2[@]}"

# Speedup（用 median 計算）
speed_vec=$(awk -v b="$med_base" -v o="$med_vec"  'BEGIN{printf "%.3fx", (b/o)}')
speed_avx2=$(awk -v b="$med_base" -v o="$med_avx2" 'BEGIN{printf "%.3fx", (b/o)}')

echo "Speedup vs. baseline (median):"
echo "  Vectorized (SSE):    ${speed_vec}"
echo "  Vectorized + AVX2:   ${speed_avx2}"
echo "==========================================="

