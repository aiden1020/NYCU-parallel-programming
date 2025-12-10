#include <cassert>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#include <numeric>
#include <vector>

static MPI_Comm g_cart_comm = MPI_COMM_NULL;
static MPI_Comm g_row_comm = MPI_COMM_NULL;
static MPI_Comm g_col_comm = MPI_COMM_NULL;

static int g_dims[2] = {0, 0};
static int g_my_coords[2] = {-1, -1};

static std::vector<int> g_countsA, g_displsA, g_rows_each_rankA;
static std::vector<int> g_countsB, g_displsB, g_rows_each_rankB;

static inline void build_counts_displs(int total_rows,
                                       int row_size,
                                       int num_ranks,
                                       std::vector<int> &sendcounts,
                                       std::vector<int> &displs,
                                       std::vector<int> &rows_each_rank)
{
    sendcounts.resize(num_ranks);
    displs.resize(num_ranks);
    rows_each_rank.resize(num_ranks);

    const int base = total_rows / num_ranks;
    const int rem = total_rows % num_ranks;

    int disp = 0;
    for (int r = 0; r < num_ranks; ++r)
    {
        int rows = base + (r < rem ? 1 : 0);
        rows_each_rank[r] = rows;
        sendcounts[r] = rows * row_size;
        displs[r] = disp;
        disp += rows * row_size;
    }
}

void construct_matrices(
    int n, int m, int l, const int *a_mat, const int *b_mat, int **a_mat_ptr, int **b_mat_ptr)
{
    int rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    MPI_Dims_create(world_size, 2, g_dims);
    const int P_r = g_dims[0];
    const int P_c = g_dims[1];

    int periods[2] = {0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 2, g_dims, periods, 0, &g_cart_comm);

    int cart_rank;
    MPI_Comm_rank(g_cart_comm, &cart_rank);
    MPI_Cart_coords(g_cart_comm, cart_rank, 2, g_my_coords);
    const int my_row = g_my_coords[0];
    const int my_col = g_my_coords[1];

    MPI_Comm_split(g_cart_comm, my_row, my_col, &g_row_comm);
    MPI_Comm_split(g_cart_comm, my_col, my_row, &g_col_comm);

    int row_rank, col_rank;
    MPI_Comm_rank(g_row_comm, &row_rank);
    MPI_Comm_rank(g_col_comm, &col_rank);

    build_counts_displs(n, m, P_r, g_countsA, g_displsA, g_rows_each_rankA);
    build_counts_displs(l, m, P_c, g_countsB, g_displsB, g_rows_each_rankB);

    const int my_local_n = g_rows_each_rankA[my_row];
    const int my_local_l = g_rows_each_rankB[my_col];

    *a_mat_ptr = (my_local_n > 0) ? (int *)std::malloc(sizeof(int) * my_local_n * m) : nullptr;
    *b_mat_ptr = (my_local_l > 0) ? (int *)std::malloc(sizeof(int) * my_local_l * m) : nullptr;
    assert(*a_mat_ptr != nullptr || my_local_n == 0);
    assert(*b_mat_ptr != nullptr || my_local_l == 0);

    if (my_row == 0)
    {
        MPI_Scatterv(b_mat, g_countsB.data(), g_displsB.data(), MPI_INT, *b_mat_ptr, my_local_l * m,
                     MPI_INT, 0, g_row_comm);
    }

    if (my_col == 0)
    {
        MPI_Scatterv(a_mat, g_countsA.data(), g_displsA.data(), MPI_INT, *a_mat_ptr, my_local_n * m,
                     MPI_INT, 0, g_col_comm);
    }

    MPI_Bcast(*a_mat_ptr, my_local_n * m, MPI_INT, 0, g_row_comm);
    MPI_Bcast(*b_mat_ptr, my_local_l * m, MPI_INT, 0, g_col_comm);
}

void matrix_multiply(
    const int n, const int m, const int l, const int *a_mat, const int *b_mat, int *out_mat)
{
    const int my_row = g_my_coords[0];
    const int my_col = g_my_coords[1];
    const int P_r = g_dims[0];
    const int P_c = g_dims[1];

    int rank;
    MPI_Comm_rank(g_cart_comm, &rank);

    const int my_local_n = g_rows_each_rankA[my_row];
    const int my_local_l = g_rows_each_rankB[my_col];
    std::vector<int> localC;
    if (my_local_n > 0 && my_local_l > 0)
    {
        localC.resize((size_t)my_local_n * my_local_l, 0);

        const int *__restrict aR = a_mat;
        const int *__restrict bR = b_mat;
        for (int i = 0; i < my_local_n; ++i)
        {
            const int *Ai = aR + (size_t)i * m;
            int *Ci = localC.data() + (size_t)i * my_local_l;
            for (int j = 0; j < my_local_l; ++j)
            {
                const int *Bj = bR + (size_t)j * m;
                long long acc = 0;
                for (int k = 0; k < m; ++k)
                {
                    acc += (long long)Ai[k] * (long long)Bj[k];
                }
                Ci[j] = (int)acc;
            }
        }
    }

    if (rank == 0)
    {
        int world_size;
        MPI_Comm_size(g_cart_comm, &world_size);
        std::vector<MPI_Request> reqs(world_size - 1);
        int req_idx = 0;

        for (int r = 1; r < world_size; ++r)
        {
            int src_coords[2];
            MPI_Cart_coords(g_cart_comm, r, 2, src_coords);
            int src_row = src_coords[0];
            int src_col = src_coords[1];

            const int block_n = g_rows_each_rankA[src_row];
            const int block_l = g_rows_each_rankB[src_col];

            if (block_n == 0 || block_l == 0)
                continue;

            const int start_row = g_displsA[src_row] / m;
            const int start_col = g_displsB[src_col] / m;

            MPI_Datatype block_type;
            MPI_Type_vector(block_n, block_l, l, MPI_INT, &block_type);
            MPI_Type_commit(&block_type);

            MPI_Irecv(out_mat + (size_t)start_row * l + start_col, 1, block_type, r, 0, g_cart_comm,
                      &reqs[req_idx++]);

            MPI_Type_free(&block_type);
        }

        if (my_local_n > 0 && my_local_l > 0)
        {
            for (int i = 0; i < my_local_n; ++i)
            {
                std::memcpy(out_mat + (size_t)i * l, localC.data() + (size_t)i * my_local_l,
                            sizeof(int) * my_local_l);
            }
        }

        MPI_Waitall(req_idx, reqs.data(), MPI_STATUSES_IGNORE);
    }
    else
    {
        if (my_local_n > 0 && my_local_l > 0)
        {
            MPI_Send(localC.data(), my_local_n * my_local_l, MPI_INT, 0, 0, g_cart_comm);
        }
    }
}

void destruct_matrices(int *a_mat, int *b_mat)
{
    if (a_mat)
        std::free(a_mat);
    if (b_mat)
        std::free(b_mat);
    if (g_row_comm != MPI_COMM_NULL)
        MPI_Comm_free(&g_row_comm);
    if (g_col_comm != MPI_COMM_NULL)
        MPI_Comm_free(&g_col_comm);
    if (g_cart_comm != MPI_COMM_NULL)
        MPI_Comm_free(&g_cart_comm);
    g_countsA.clear();
    g_displsA.clear();
    g_rows_each_rankA.clear();
    g_countsB.clear();
    g_displsB.clear();
    g_rows_each_rankB.clear();
}