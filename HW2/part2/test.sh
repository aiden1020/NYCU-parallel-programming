#!/usr/bin/env bash
# 測試 VIEW 1 下不同 thread 數的執行時間
# 使用方式：
#   chmod +x test_threads.sh
#   ./test_threads.sh > result.txt

EXE=./mandelbrot
VIEW=1
THREADS=(1 2 3 4 5 6)

echo "=================================="
echo " Mandelbrot VIEW=${VIEW} Speed Test"
echo "=================================="
printf "%-8s %-15s %-15s %-15s\n" "Threads" "Serial(ms)" "Thread(ms)" "Speedup"

for t in "${THREADS[@]}"; do
    # 執行並擷取對應的數值
    OUTPUT=$(${EXE} --view ${VIEW} -t ${t})
    SERIAL_MS=$(echo "$OUTPUT" | grep "\[mandelbrot serial" | sed -E 's/.*\[(.*)\] ms/\1/')
    THREAD_MS=$(echo "$OUTPUT" | grep "\[mandelbrot thread" | sed -E 's/.*\[(.*)\] ms/\1/')
    SPEEDUP=$(echo "$OUTPUT" | grep "speedup" | sed -E 's/.*\((.*)x.*/\1/')

    printf "%-8s %-15s %-15s %-15s\n" "${t}" "${SERIAL_MS}" "${THREAD_MS}" "${SPEEDUP}"
done

