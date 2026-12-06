#include <stdio.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, size;

    int N = 10;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Calculate how many bodies each process gets
    int base = N / size;
    int remainder = N % size;

    int local_count;

    if (rank < remainder)
        local_count = base + 1;
    else
        local_count = base;

    // Calculate the starting body index
    int start = rank * base;

    if (rank < remainder)
        start += rank;
    else
        start += remainder;

    int end = start + local_count - 1;

    printf("Rank %d: Bodies %d to %d (Total: %d)\n",
           rank, start, end, local_count);

    MPI_Finalize();

    return 0;
}