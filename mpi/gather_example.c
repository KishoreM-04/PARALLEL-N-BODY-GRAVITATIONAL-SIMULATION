#include <stdio.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, size;

    int received;
    int result;

    int gathered[4];

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 4) {
        if (rank == 0) {
            printf("Please run with 4 processes.\n");
        }

        MPI_Finalize();
        return 1;
    }

    int data[4] = {10, 20, 30, 40};

    // Distribute one value to each process
    MPI_Scatter(
        data, 1, MPI_INT,
        &received, 1, MPI_INT,
        0, MPI_COMM_WORLD
    );

    // Each process performs its own calculation
    result = received + 100;

    printf("Process %d calculated: %d\n", rank, result);

    // Collect results at rank 0
    MPI_Gather(
        &result, 1, MPI_INT,
        gathered, 1, MPI_INT,
        0, MPI_COMM_WORLD
    );

    if (rank == 0) {
        printf("\nResults collected by Root:\n");

        for (int i = 0; i < 4; i++) {
            printf("%d ", gathered[i]);
        }

        printf("\n");
    }

    MPI_Finalize();

    return 0;
}