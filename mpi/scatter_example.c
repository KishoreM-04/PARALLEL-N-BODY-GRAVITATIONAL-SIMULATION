
#include <stdio.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, size;

    int data[4] = {10, 20, 30, 40};
    int received;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    MPI_Scatter(
        data, 1, MPI_INT,
        &received, 1, MPI_INT,
        0, MPI_COMM_WORLD
    );

    printf("Process %d received: %d\n", rank, received);

    MPI_Finalize();

    return 0;
}
