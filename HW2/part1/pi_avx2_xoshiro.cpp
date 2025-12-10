// pi_avx2_xoshiro_nofs.cpp
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <immintrin.h> // AVX2/FMA intrinsics
#include <iomanip>
#include <iostream>
#include <pthread.h>
#include <unistd.h> // getpid
#include <vector>

// ======================== splitmix64：打散 thread 種子 ========================
static inline uint64_t splitmix64(uint64_t &x)
{
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// ======================== Xoshiro256+（scalar） ========================
struct Xoshiro256Plus
{
    uint64_t s[4];

    static inline uint64_t rotl(const uint64_t x, int k)
    {
        return (x << k) | (x >> (64 - k));
    }

    void seed(uint64_t seed_lo, uint64_t seed_hi)
    {
        uint64_t x = seed_lo ^ (seed_hi + 0x9E3779B97F4A7C15ULL);
        s[0] = splitmix64(x);
        s[1] = splitmix64(x);
        s[2] = splitmix64(x);
        s[3] = splitmix64(x);
        if ((s[0] | s[1] | s[2] | s[3]) == 0)
            s[0] = 1; // 避免全零
    }

    inline uint64_t next_u64()
    {
        const uint64_t result = s[0] + s[3];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }
};

// 將 23-bit mantissa 組成 [0,1) 的 float（避免乘法）
static inline float u01_bits(uint32_t m23)
{
    uint32_t u = 0x3F800000u | (m23 & 0x007FFFFFu); // exponent=127
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f - 1.0f;
}

// 一個 64-bit 隨機數 → 兩個 U(0,1) 的 float（各 23 位 mantissa）
static inline void u01f2_from_u64_bits(uint64_t r, float &u0, float &u1)
{
    u0 = u01_bits((uint32_t)((r >> 41) & 0x7FFFFF));
    u1 = u01_bits((uint32_t)((r >> 18) & 0x7FFFFF));
}

// ======================== False sharing-safe 累加槽 ========================
struct alignas(64) HitSlot
{
    long long v;
    // 額外填充讓每格至少占滿一個 cache line（避免相鄰共享）
    char _pad[64 - sizeof(long long) > 0 ? 64 - sizeof(long long) : 0];
};

// ======================== Thread 參數（對齊，僅讀） ========================
struct alignas(64) ThreadArgs
{
    long long tosses_for_thread; // 僅讀
    HitSlot *out_slot;           // 僅在結尾寫一次 out_slot->v
    Xoshiro256Plus rng_init;     // 初始 RNG 狀態（worker 會複製到本地）
    int core_id;                 // 選配：親和性
    // 填充到至少 64B，避免相鄰元素落在同一 cache line
    char _pad[(64
               - ((sizeof(long long) + sizeof(HitSlot *) + sizeof(Xoshiro256Plus) + sizeof(int))
                  % 64))
              % 64];
};

// ======================== CPU 親和性（選配） ========================
static inline void pin_to_core(int core_id)
{
#ifdef __linux__
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(core_id, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#else
    (void)core_id;
#endif
}

// ======================== 純量 worker（第一象限 + 對偶） ========================
static void *worker_scalar(void *p)
{
    ThreadArgs *a = (ThreadArgs *)p;
    pin_to_core(a->core_id);

    // 把 RNG 狀態複製到本地，避免寫到共享的 args 陣列（杜絕 false sharing）
    Xoshiro256Plus rng = a->rng_init;

    long long hits = 0;
    long long i = 0;

    for (; i + 1 < a->tosses_for_thread; i += 2)
    {
        float u0, u1;
        u01f2_from_u64_bits(rng.next_u64(), u0, u1);
        // base
        float x = u0, y = u1;
        hits += (x * x + y * y <= 1.0f);
        // antithetic
        float x2 = 1.0f - u0, y2 = 1.0f - u1;
        hits += (x2 * x2 + y2 * y2 <= 1.0f);
    }
    if (i < a->tosses_for_thread)
    {
        float u0, u1;
        u01f2_from_u64_bits(rng.next_u64(), u0, u1);
        float x = u0, y = u1;
        hits += (x * x + y * y <= 1.0f);
    }

    // 每個 thread 只寫自己 cache line 的一格，一次性寫回
    a->out_slot->v = hits;
    return nullptr;
}

// 產生 8 個 U(0,1) float 到 __m256（全部在暫存器完成）
__attribute__((target("avx2"))) static inline __m256 gen8_u01(Xoshiro256Plus &rng)
{
    // 4 次 next_u64 → 8 個樣本
    uint32_t m[8];
#pragma unroll 4
    for (int i = 0; i < 4; ++i)
    {
        uint64_t r = rng.next_u64();
        m[2 * i] = (uint32_t)((r >> 41) & 0x7FFFFF);
        m[2 * i + 1] = (uint32_t)((r >> 18) & 0x7FFFFF);
    }
    __m256i mant = _mm256_set_epi32(m[7], m[6], m[5], m[4], m[3], m[2], m[1], m[0]);
    __m256i bits = _mm256_or_si256(mant, _mm256_set1_epi32(0x3F800000));
    __m256 f01 = _mm256_sub_ps(_mm256_castsi256_ps(bits), _mm256_set1_ps(1.0f));
    return f01; // 8 個 U(0,1)
}

// ======================== AVX2+FMA worker（無暫存陣列 + 對偶） ========================
__attribute__((target("avx2,fma"))) static void *worker_avx2(void *p)
{
    ThreadArgs *a = (ThreadArgs *)p;
    pin_to_core(a->core_id);

    // 本地 RNG，避免觸碰共享 args 記憶體
    Xoshiro256Plus rng = a->rng_init;

    long long hits = 0;
    const __m256 one = _mm256_set1_ps(1.0f);

    long long i = 0;
    for (; i < a->tosses_for_thread / 16; ++i)
    {
        // base 8
        __m256 u0 = gen8_u01(rng);
        __m256 v0 = gen8_u01(rng);
        // antithetic 8
        __m256 u1 = _mm256_sub_ps(_mm256_set1_ps(1.0f), u0);
        __m256 v1 = _mm256_sub_ps(_mm256_set1_ps(1.0f), v0);

        // 前 8： base
        __m256 r20 = _mm256_fmadd_ps(u0, u0, _mm256_mul_ps(v0, v0));
        unsigned m0 = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(r20, one, _CMP_LE_OQ));

        // 後 8： antithetic
        __m256 r21 = _mm256_fmadd_ps(u1, u1, _mm256_mul_ps(v1, v1));
        unsigned m1 = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(r21, one, _CMP_LE_OQ));

        hits += __builtin_popcount(m0) + __builtin_popcount(m1);
    }
    i <<= 4;

    // 尾端（兩兩一組：對偶）
    for (; i + 1 < a->tosses_for_thread; i += 2)
    {
        float u0, u1;
        u01f2_from_u64_bits(rng.next_u64(), u0, u1);
        float x = u0, y = u1;
        hits += (x * x + y * y <= 1.0f);
        float x2 = 1.0f - u0, y2 = 1.0f - u1;
        hits += (x2 * x2 + y2 * y2 <= 1.0f);
    }
    if (i < a->tosses_for_thread)
    {
        float u0, u1;
        u01f2_from_u64_bits(rng.next_u64(), u0, u1);
        float x = u0, y = u1;
        hits += (x * x + y * y <= 1.0f);
    }

    a->out_slot->v = hits; // 單次寫回
    return nullptr;
}

// ======================== Main ========================
int main(int argc, char *argv[])
{
    if (argc != 3)
    {
        std::cerr << "Usage: " << argv[0] << " <num_threads> <total_tosses>\n";
        return 1;
    }

    int num_threads = std::atoi(argv[1]);
    long long total_tosses = std::atoll(argv[2]);
    if (num_threads <= 0)
        num_threads = 1;
    if (total_tosses < 0)
        total_tosses = 0;

    long long base = (num_threads > 0) ? (total_tosses / num_threads) : total_tosses;
    long long rem = (num_threads > 0) ? (total_tosses % num_threads) : 0;

    std::vector<pthread_t> threads(num_threads);

    // 對齊到 64B 的 hits 槽（每執行緒一格，避免 false sharing）
    std::vector<HitSlot> hits(num_threads);
    for (int t = 0; t < num_threads; ++t)
        hits[t].v = 0;

    // ThreadArgs 也對齊到 64B，且 worker 只讀其中欄位（避免跨執行緒寫）
    std::vector<ThreadArgs> args(num_threads);

    bool has_avx2 = __builtin_cpu_supports("avx2");
    bool has_fma = __builtin_cpu_supports("fma");
    auto worker_fn = (has_avx2 && has_fma) ? worker_avx2 : worker_scalar;

    uint64_t seed_base = (uint64_t)std::time(nullptr) ^ (uint64_t)getpid();

    for (int t = 0; t < num_threads; ++t)
    {
        args[t].tosses_for_thread = base + (t < rem ? 1 : 0);
        args[t].out_slot = &hits[t];
        args[t].core_id = t; // 簡單對應：thread t 綁定到 core t

        uint64_t s = seed_base ^ (uint64_t)t;
        uint64_t seed_lo = splitmix64(s);
        uint64_t seed_hi = splitmix64(s);
        args[t].rng_init.seed(seed_lo, seed_hi);

        pthread_create(&threads[t], nullptr, worker_fn, &args[t]);
    }

    long long total_hits = 0;
    for (int t = 0; t < num_threads; ++t)
    {
        pthread_join(threads[t], nullptr);
        total_hits += hits[t].v;
    }

    double pi_est = (total_tosses > 0) ? (4.0 * (double)total_hits / (double)total_tosses) : 0.0;
    std::cout << std::fixed << std::setprecision(10) << pi_est << "\n";
    return 0;
}
