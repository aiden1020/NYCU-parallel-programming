#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <immintrin.h>
#include <iomanip>
#include <iostream>
#include <pthread.h>
#include <unistd.h>
#include <vector>

static inline uint64_t splitmix64(uint64_t &x)
{
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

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
            s[0] = 1;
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

struct alignas(64) HitSlot
{
    long long v;
    char _pad[64 - sizeof(long long) > 0 ? 64 - sizeof(long long) : 0];
};

struct alignas(64) ThreadArgs
{
    long long tosses_for_thread;
    HitSlot *out_slot;
    Xoshiro256Plus rng_init;
    int core_id;
    char _pad[(64
               - ((sizeof(long long) + sizeof(HitSlot *) + sizeof(Xoshiro256Plus) + sizeof(int))
                  % 64))
              % 64];
};

static inline void pin_to_core(int core_id)
{
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(core_id, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
}

struct Xoshiro256Plus_x4_AVX2
{
    __m256i s[4];

    static inline __m256i rotl_epi64(const __m256i x, int k)
    {
        return _mm256_or_si256(_mm256_slli_epi64(x, k), _mm256_srli_epi64(x, 64 - k));
    }

    void seed(uint64_t seed_base)
    {
        uint64_t s_scalar[4][4];
        uint64_t seed_gen = seed_base;
        for (int i = 0; i < 4; ++i)
        {
            uint64_t s_sm = splitmix64(seed_gen);
            s_scalar[i][0] = splitmix64(s_sm);
            s_scalar[i][1] = splitmix64(s_sm);
            s_scalar[i][2] = splitmix64(s_sm);
            s_scalar[i][3] = splitmix64(s_sm);
            if ((s_scalar[i][0] | s_scalar[i][1] | s_scalar[i][2] | s_scalar[i][3]) == 0)
                s_scalar[i][0] = 1;
        }
        s[0] = _mm256_set_epi64x(s_scalar[3][0], s_scalar[2][0], s_scalar[1][0], s_scalar[0][0]);
        s[1] = _mm256_set_epi64x(s_scalar[3][1], s_scalar[2][1], s_scalar[1][1], s_scalar[0][1]);
        s[2] = _mm256_set_epi64x(s_scalar[3][2], s_scalar[2][2], s_scalar[1][2], s_scalar[0][2]);
        s[3] = _mm256_set_epi64x(s_scalar[3][3], s_scalar[2][3], s_scalar[1][3], s_scalar[0][3]);
    }

    inline __m256i next_u256()
    {
        const __m256i result = _mm256_add_epi64(s[0], s[3]);
        const __m256i t = _mm256_slli_epi64(s[1], 17);
        s[2] = _mm256_xor_si256(s[2], s[0]);
        s[3] = _mm256_xor_si256(s[3], s[1]);
        s[1] = _mm256_xor_si256(s[1], s[2]);
        s[0] = _mm256_xor_si256(s[0], s[3]);
        s[2] = _mm256_xor_si256(s[2], t);
        s[3] = rotl_epi64(s[3], 45);
        return result;
    }
};

__attribute__((target("avx2"))) static void *worker_avx2_vectorized_int_r16(void *p)
{
    ThreadArgs *a = (ThreadArgs *)p;
    pin_to_core(a->core_id);

    Xoshiro256Plus_x4_AVX2 avx_rng;
    avx_rng.seed(a->rng_init.s[0]);

    long long hits = 0;

    const int RADIUS_BITS = 16;
    const uint64_t R_SQUARED = 1ULL << (2 * RADIUS_BITS);
    const uint32_t COORD_MASK = (1U << RADIUS_BITS) - 1;

    const __m256i VEC_R_SQUARED = _mm256_set1_epi64x(R_SQUARED);
    const __m256i VEC_COORD_MASK_32 = _mm256_set1_epi32(COORD_MASK);
    const __m256i ALL_ONES = _mm256_cmpeq_epi8(VEC_R_SQUARED, VEC_R_SQUARED);

    long long i = 0;
    for (; i < a->tosses_for_thread / 32; ++i)
    {
        __m256i r0 = avx_rng.next_u256();
        __m256i r1 = avx_rng.next_u256();

        __m256i x_b0 = _mm256_and_si256(r0, VEC_COORD_MASK_32);
        __m256i y_b0 = _mm256_srli_epi32(r0, RADIUS_BITS);
        __m256i x_b1 = _mm256_and_si256(r1, VEC_COORD_MASK_32);
        __m256i y_b1 = _mm256_srli_epi32(r1, RADIUS_BITS);

        __m256i r2_b0_p1
            = _mm256_add_epi64(_mm256_mul_epu32(x_b0, x_b0), _mm256_mul_epu32(y_b0, y_b0));
        __m256i r2_b1_p1
            = _mm256_add_epi64(_mm256_mul_epu32(x_b1, x_b1), _mm256_mul_epu32(y_b1, y_b1));

        __m256i x_b0_s = _mm256_and_si256(_mm256_srli_epi64(r0, 32), VEC_COORD_MASK_32);
        __m256i y_b0_s = _mm256_srli_epi64(r0, 32 + RADIUS_BITS);
        __m256i x_b1_s = _mm256_and_si256(_mm256_srli_epi64(r1, 32), VEC_COORD_MASK_32);
        __m256i y_b1_s = _mm256_srli_epi64(r1, 32 + RADIUS_BITS);

        __m256i r2_b0_p2
            = _mm256_add_epi64(_mm256_mul_epu32(x_b0_s, x_b0_s), _mm256_mul_epu32(y_b0_s, y_b0_s));
        __m256i r2_b1_p2
            = _mm256_add_epi64(_mm256_mul_epu32(x_b1_s, x_b1_s), _mm256_mul_epu32(y_b1_s, y_b1_s));

        __m256i x_a0 = _mm256_sub_epi32(VEC_COORD_MASK_32, x_b0);
        __m256i y_a0 = _mm256_sub_epi32(VEC_COORD_MASK_32, y_b0);
        __m256i x_a1 = _mm256_sub_epi32(VEC_COORD_MASK_32, x_b1);
        __m256i y_a1 = _mm256_sub_epi32(VEC_COORD_MASK_32, y_b1);
        __m256i x_a0_s = _mm256_sub_epi32(VEC_COORD_MASK_32, x_b0_s);
        __m256i y_a0_s = _mm256_sub_epi32(VEC_COORD_MASK_32, y_b0_s);
        __m256i x_a1_s = _mm256_sub_epi32(VEC_COORD_MASK_32, x_b1_s);
        __m256i y_a1_s = _mm256_sub_epi32(VEC_COORD_MASK_32, y_b1_s);

        __m256i r2_a0_p1
            = _mm256_add_epi64(_mm256_mul_epu32(x_a0, x_a0), _mm256_mul_epu32(y_a0, y_a0));
        __m256i r2_a1_p1
            = _mm256_add_epi64(_mm256_mul_epu32(x_a1, x_a1), _mm256_mul_epu32(y_a1, y_a1));
        __m256i r2_a0_p2
            = _mm256_add_epi64(_mm256_mul_epu32(x_a0_s, x_a0_s), _mm256_mul_epu32(y_a0_s, y_a0_s));
        __m256i r2_a1_p2
            = _mm256_add_epi64(_mm256_mul_epu32(x_a1_s, x_a1_s), _mm256_mul_epu32(y_a1_s, y_a1_s));

#define GET_HITS(r2_vec) _mm256_andnot_si256(_mm256_cmpgt_epi64(r2_vec, VEC_R_SQUARED), ALL_ONES)

        int m_b0_p1 = _mm256_movemask_epi8(GET_HITS(r2_b0_p1));
        int m_b0_p2 = _mm256_movemask_epi8(GET_HITS(r2_b0_p2));
        int m_b1_p1 = _mm256_movemask_epi8(GET_HITS(r2_b1_p1));
        int m_b1_p2 = _mm256_movemask_epi8(GET_HITS(r2_b1_p2));
        int m_a0_p1 = _mm256_movemask_epi8(GET_HITS(r2_a0_p1));
        int m_a0_p2 = _mm256_movemask_epi8(GET_HITS(r2_a0_p2));
        int m_a1_p1 = _mm256_movemask_epi8(GET_HITS(r2_a1_p1));
        int m_a1_p2 = _mm256_movemask_epi8(GET_HITS(r2_a1_p2));

        hits += (__builtin_popcount(m_b0_p1) + __builtin_popcount(m_b0_p2)
                 + __builtin_popcount(m_b1_p1) + __builtin_popcount(m_b1_p2)
                 + __builtin_popcount(m_a0_p1) + __builtin_popcount(m_a0_p2)
                 + __builtin_popcount(m_a1_p1) + __builtin_popcount(m_a1_p2))
                / 8;
    }

    i *= 32;

    Xoshiro256Plus rng = a->rng_init;
    for (long long j = 0; j < i / 2; ++j)
    {
        rng.next_u64();
    }

    for (; i + 1 < a->tosses_for_thread; i += 2)
    {
        uint64_t r = rng.next_u64();
        uint64_t x1 = r & COORD_MASK;
        uint64_t y1 = (r >> RADIUS_BITS) & COORD_MASK;
        if (x1 * x1 + y1 * y1 <= R_SQUARED)
            hits++;
        uint64_t x2 = (r >> (2 * RADIUS_BITS)) & COORD_MASK;
        uint64_t y2 = (r >> (3 * RADIUS_BITS)) & COORD_MASK;
        if (x2 * x2 + y2 * y2 <= R_SQUARED)
            hits++;
    }
    if (i < a->tosses_for_thread)
    {
        uint64_t r = rng.next_u64();
        uint64_t x = r & COORD_MASK;
        uint64_t y = (r >> RADIUS_BITS) & COORD_MASK;
        if (x * x + y * y <= R_SQUARED)
            hits++;
    }
    a->out_slot->v = hits;
    return nullptr;
}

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
    std::vector<HitSlot> hits(num_threads);
    std::vector<ThreadArgs> args(num_threads);

    bool has_avx2 = __builtin_cpu_supports("avx2");
    auto worker_fn = has_avx2 ? worker_avx2_vectorized_int_r16 : nullptr;
    uint64_t seed_base = (uint64_t)getpid() ^ (uint64_t)time(nullptr);

    for (int t = 0; t < num_threads; ++t)
    {
        args[t].tosses_for_thread = base + (t < rem ? 1 : 0);
        args[t].out_slot = &hits[t];
        args[t].core_id = t;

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
    printf("%.10f\n", pi_est);
    return 0;
}