#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#pragma GCC optimize ("O3")
static inline double rand01(unsigned int *seed) {
    const double invR = 1.0 / (double)RAND_MAX;
    return (double)rand_r(seed) * (2.0 * invR) - 1.0;
}
int main(int argc, char **argv)
{
    // --- DON'T TOUCH ---
    MPI_Init(&argc, &argv);
    double start_time = MPI_Wtime();
    double pi_result;
    long long int tosses = atoi(argv[1]);
    int world_rank, world_size;
    // ---

    MPI_Win win;

    // TODO: MPI init
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    long long base = tosses / world_size;
    long long rem  = tosses % world_size;
    long long local_tosses = base + (world_rank < rem ? 1 : 0);
    long long total = 0;

    unsigned int seed = (unsigned)time(NULL);


    long long local_count = 0;
    for (long long i = 0; i < local_tosses; ++i) {
        double x = rand01(&seed);
        double y = rand01(&seed);
        if (x * x + y * y <= 1.0) {
            ++local_count;
        }
    }
    long long * slots = NULL;
    if (world_rank == 0) {
        slots = (long long*)calloc((size_t)world_size, sizeof(long long));
        MPI_Win_create(slots, (MPI_Aint)(sizeof(long long) * world_size),
                       sizeof(long long), MPI_INFO_NULL, MPI_COMM_WORLD, &win);
    } else {
        MPI_Win_create(NULL, 0, 1, MPI_INFO_NULL, MPI_COMM_WORLD, &win);
    }

    MPI_Win_fence(0, win);
    if (world_rank == 0) {
        slots[0] = local_count;
    } else {
        MPI_Put(&local_count, 1, MPI_LONG_LONG,
                0 , (MPI_Aint)world_rank,
                1, MPI_LONG_LONG, win);
    }
    MPI_Win_fence(0, win); 

    MPI_Win_free(&win);

    if (world_rank == 0)
    {
        long long total = 0;
        for (int i = 0; i < world_size; ++i) total += slots[i];
        pi_result = 4.0 * (double)total / (double)tosses ;
        // --- DON'T TOUCH ---
        double end_time = MPI_Wtime();
        printf("%lf\n", pi_result);
        printf("MPI running time: %lf Seconds\n", end_time - start_time);
        // ---
    }

    MPI_Finalize();
    return 0;
}
