
#include <stdio.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank;
    int size;

    // Initialize MPI
    MPI_Init(&argc, &argv);

    // Get the ID of the current process
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Get the total number of processes
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    printf("Hello from MPI!\n");
    printf("Process Rank: %d\n", rank);
    printf("Total Processes: %d\n\n", size);

    // End MPI
    MPI_Finalize();

    return 0;
}
