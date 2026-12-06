
#include <stdio.h>
#include <mpi.h>

#define N 10

int main(int argc, char *argv[])
{
    int rank, size;

    int body_ids[N];
    int local_ids[N];
    int results[N];
    int gathered[N];

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 4) {
        if (rank == 0)
            printf("Please run with 4 processes.\n");

        MPI_Finalize();
        return 1;
    }

    int counts[4];
    int displs[4];

    int base = N / size;
    int remainder = N % size;

    int offset = 0;

    // Calculate distribution information
    for (int i = 0; i < size; i++) {
        counts[i] = base + (i < remainder ? 1 : 0);
        displs[i] = offset;
        offset += counts[i];
    }

    int local_count = counts[rank];

    // Root initializes body indices
    if (rank == 0) {
        for (int i = 0; i < N; i++)
            body_ids[i] = i;
    }

    // Distribute body indices
    MPI_Scatterv(
        body_ids, counts, displs, MPI_INT,
        local_ids, local_count, MPI_INT,
        0, MPI_COMM_WORLD
    );

    // Each process performs a sample calculation
    for (int i = 0; i < local_count; i++) {
        results[i] = local_ids[i] * 10;
    }

    // Collect results at root
    MPI_Gatherv(
        results, local_count, MPI_INT,
        gathered, counts, displs, MPI_INT,
        0, MPI_COMM_WORLD
    );

    if (rank == 0) {
        printf("Collected results:\n");

        for (int i = 0; i < N; i++)
            printf("%d ", gathered[i]);

        printf("\n");
    }

    MPI_Finalize();

    return 0;
}
