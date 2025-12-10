#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

struct WorkerArgs
{
    float x0, x1;
    float y0, y1;
    unsigned int width;
    unsigned int height;
    int maxIterations;
    int *output;
    int threadId;
    int numThreads;
};

static inline int mandel(float c_re, float c_im, int max_iter)
{
    float z_re = c_re, z_im = c_im;
    for (int i = 0; i < max_iter; ++i)
    {
        if (z_re * z_re + z_im * z_im > 4.0f)
            return i;
        float zr2 = z_re * z_re;
        float zi2 = z_im * z_im;
        float new_re = zr2 - zi2 + c_re;
        float new_im = 2.0f * z_re * z_im + c_im;
        z_re = new_re;
        z_im = new_im;
    }
    return max_iter;
}

using v4sf = float __attribute__((vector_size(16)));
using v4si = int __attribute__((vector_size(16)));

static inline v4sf load4f(float a, float b, float c, float d)
{
    alignas(16) float t[4] = {a, b, c, d};
    v4sf v;
    std::memcpy(&v, t, sizeof(t));
    return v;
}

static inline v4sf select_v4sf(v4sf mask_ps, v4sf newv, v4sf oldv)
{
    v4si m, n, o;
    std::memcpy(&m, &mask_ps, sizeof(m));
    std::memcpy(&n, &newv, sizeof(n));
    std::memcpy(&o, &oldv, sizeof(o));
    v4si r = (m & n) | (~m & o);
    v4sf out;
    std::memcpy(&out, &r, sizeof(out));
    return out;
}

static inline v4si mask_to_inc(v4sf mask_ps)
{
    v4si m;
    std::memcpy(&m, &mask_ps, sizeof(m));
    v4si one = {1, 1, 1, 1};
    return (m >> 31) & one;
}

void mandelbrot_ispc_vectorized(float x0,
                                float y0,
                                float x1,
                                float y1,
                                int width,
                                int height,
                                int start_row,
                                int total_rows,
                                int max_iterations,
                                int *output)
{
    const float dx = (x1 - x0) / (float)width;
    const float dy = (y1 - y0) / (float)height;

    const int end_row = start_row + total_rows;
    const v4sf four = {4.f, 4.f, 4.f, 4.f};

    for (int j = start_row; j < end_row; ++j)
    {
        const float y = y0 + (float)j * dy;
        const v4sf c_im = {y, y, y, y};
        const int row_off = j * width;

        int i = 0;
        for (; i + 3 < width; i += 4)
        {
            v4sf c_re = load4f(x0 + (float)(i + 0) * dx, x0 + (float)(i + 1) * dx,
                               x0 + (float)(i + 2) * dx, x0 + (float)(i + 3) * dx);

            v4sf z_re = c_re;
            v4sf z_im = c_im;
            v4si iters = {0, 0, 0, 0};

            for (int it = 0; it < max_iterations; ++it)
            {
                v4sf zr2 = z_re * z_re;
                v4sf zi2 = z_im * z_im;
                v4sf mag2 = zr2 + zi2;

                v4sf alive_ps = (mag2 <= four);

                v4si alive_i;
                std::memcpy(&alive_i, &alive_ps, sizeof(alive_i));
                if (alive_i[0] == 0 && alive_i[1] == 0 && alive_i[2] == 0 && alive_i[3] == 0)
                    break;

                v4sf new_re = (zr2 - zi2) + c_re;
                v4sf zrzi = z_re * z_im;
                v4sf new_im = (zrzi + zrzi) + c_im;
                z_re = select_v4sf(alive_ps, new_re, z_re);
                z_im = select_v4sf(alive_ps, new_im, z_im);

                iters = iters + mask_to_inc(alive_ps);
            }

            output[row_off + i + 0] = iters[0];
            output[row_off + i + 1] = iters[1];
            output[row_off + i + 2] = iters[2];
            output[row_off + i + 3] = iters[3];
        }

        for (; i < width; ++i)
        {
            const float x = x0 + (float)i * dx;
            output[row_off + i] = mandel(x, y, max_iterations);
        }
    }
}

//
// worker_thread_start --
//
// Thread entrypoint.
void worker_thread_start(WorkerArgs *const args)
{
    const int H = static_cast<int>(args->height);
    const int T = static_cast<int>(args->numThreads);
    const int tid = static_cast<int>(args->threadId);
    const int chunk = 8;

    for (int start = tid * chunk; start < H; start += T * chunk)
    {
        const int rows = (start + chunk <= H) ? chunk : (H - start);
        mandelbrot_ispc_vectorized(args->x0, args->y0, args->x1, args->y1,
                                   static_cast<int>(args->width), static_cast<int>(args->height),
                                   start, rows, args->maxIterations, args->output);
    }
}

//
// mandelbrot_thread --
//
// Multi-threaded implementation of mandelbrot set image generation.
// Threads of execution are created by spawning std::threads.
void mandelbrot_thread(int num_threads,
                       float x0,
                       float y0,
                       float x1,
                       float y1,
                       int width,
                       int height,
                       int max_iterations,
                       int *output)
{
    static constexpr int max_threads = 32;

    if (num_threads > max_threads)
    {
        fprintf(stderr, "Error: Max allowed threads is %d\n", max_threads);
        exit(1);
    }

    // Creates thread objects that do not yet represent a thread.
    std::array<std::thread, max_threads> workers;
    std::array<WorkerArgs, max_threads> args = {};

    for (int i = 0; i < num_threads; i++)
    {
        // TODO FOR PP STUDENTS: You may or may not wish to modify
        // the per-thread arguments here.  The code below copies the
        // same arguments for each thread
        args[i].x0 = x0;
        args[i].y0 = y0;
        args[i].x1 = x1;
        args[i].y1 = y1;
        args[i].width = width;
        args[i].height = height;
        args[i].maxIterations = max_iterations;
        args[i].numThreads = num_threads;
        args[i].output = output;

        args[i].threadId = i;
    }

    // Spawn the worker threads.  Note that only numThreads-1 std::threads
    // are created and the main application thread is used as a worker
    // as well.
    for (int i = 1; i < num_threads; i++)
    {
        workers[i] = std::thread(worker_thread_start, &args[i]);
    }

    worker_thread_start(&args[0]);

    // join worker threads
    for (int i = 1; i < num_threads; i++)
    {
        workers[i].join();
    }
}

