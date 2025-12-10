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

    // TODO: MPI init
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    long long base = tosses / world_size;
    long long rem  = tosses % world_size;
    long long local_tosses = base + (world_rank < rem ? 1 : 0);
    unsigned int seed = (unsigned)time(NULL) ^ (world_rank * 0x9e3779b1u);



    long long local_count = 0;
    for (long long i = 0; i < local_tosses; ++i) {
        double x = rand01(&seed);
        double y = rand01(&seed);
        if (x * x + y * y <= 1.0) {
            ++local_count;
        }
    }
    // TODO: binary tree redunction
    for (int step = 1; step < world_size; step *= 2) {
        if (world_rank % (2 * step) == 0) {
            // Receiver node
            if (world_rank + step < world_size) {
                long long recv_count = 0;
                MPI_Recv(&recv_count, 1, MPI_LONG_LONG, world_rank + step, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                // printf("Rank %d received %lld from rank %d\n", world_rank, recv_count, world_rank + step);
                local_count += recv_count;
            }
        } else if (world_rank % (2 * step) == step) {
            // Sender node
            MPI_Send(&local_count, 1, MPI_LONG_LONG, world_rank - step, 0, MPI_COMM_WORLD);
            // printf("Rank %d sent %lld to rank %d\n", world_rank, local_count, world_rank - step);
            break; 
        }
    }
    if (world_rank == 0)
    {
        // TODO: PI result
        pi_result = 4.0 * (double)local_count / (double)tosses;
        // --- DON'T TOUCH ---
        double end_time = MPI_Wtime();
        printf("%lf\n", pi_result);
        printf("MPI running time: %lf Seconds\n", end_time - start_time);
        // ---
    }

    MPI_Finalize();
    return 0;
}
