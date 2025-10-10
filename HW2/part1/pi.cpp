#include <iomanip>
#include <iostream>
#include <pthread.h>
#include <vector>

// 步驟 2 技巧：使用 struct 傳遞多個參數
struct ThreadArgs
{
    long long tosses_for_thread;
    unsigned int seed;
};

// 步驟 2：設計 Worker 函式
void *monte_carlo_worker(void *args)
{
    ThreadArgs *thread_args = (ThreadArgs *)args;
    long long local_hits = 0;
    unsigned int seed = thread_args->seed;

    for (long long i = 0; i < thread_args->tosses_for_thread; ++i)
    {
        double x = 2.0 * (double)rand_r(&seed) / RAND_MAX - 1.0;
        double y = 2.0 * (double)rand_r(&seed) / RAND_MAX - 1.0;
        if (x * x + y * y <= 1.0)
        {
            local_hits++;
        }
    }
    // 回傳局部結果
    return (void *)local_hits;
}

int main(int argc, char *argv[])
{
    // --- 檢查參數 ---
    if (argc != 3)
    {
        std::cerr << "Usage: " << argv[0] << " <num_threads> <total_tosses>" << std::endl;
        return 1;
    }

    // --- 準備工作 ---
    int num_threads = std::atoi(argv[1]);
    long long total_tosses = std::atoll(argv[2]);
    long long tosses_per_thread = total_tosses / num_threads;

    // --- 步驟 3：管理執行緒 ---
    // 3a. 宣告 ID
    std::vector<pthread_t> threads(num_threads);
    std::vector<ThreadArgs> thread_args(num_threads);

    // 3b. 建立執行緒
    for (int i = 0; i < num_threads; ++i)
    {
        thread_args[i].tosses_for_thread = tosses_per_thread;
        thread_args[i].seed = time(NULL) + i; // 每個執行緒用不同的種子
        pthread_create(&threads[i], NULL, monte_carlo_worker, &thread_args[i]);
    }

    // 3c. 等待並合併結果
    long long total_hits_in_circle = 0;
    for (int i = 0; i < num_threads; ++i)
    {
        void *result;
        pthread_join(threads[i], &result);
        total_hits_in_circle += (long long int)result;
    }

    // --- 計算最終結果 ---
    double pi_estimate = 4.0 * total_hits_in_circle / total_tosses;
    std::cout << std::fixed << std::setprecision(10) << pi_estimate << std::endl;

    return 0;
}