#include <stdio.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, size;
    int number;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Only root initializes the value
    if (rank == 0) {
        number = 100;
    }

    // Share the value with all processes
    MPI_Bcast(
        &number,
        1,
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );

    printf("Process %d received number: %d\n",
           rank, number);

    MPI_Finalize();

    return 0;
}