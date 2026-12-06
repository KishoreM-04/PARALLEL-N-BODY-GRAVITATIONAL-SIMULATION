
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <mpi.h>

#define G_CONST 6.67430e-11
#define SOFTENING 1e-5

typedef struct {
    double mass;
    double x, y, z;
    double vx, vy, vz;
} Body;

// Generate a random double
double rand_range(double min, double max)
{
    return min + (max - min) *
           ((double)rand() / RAND_MAX);
}

// Initialize bodies on root process
void init_bodies(Body bodies[], int n, int seed)
{
    srand(seed);

    for (int i = 0; i < n; i++) {
        bodies[i].mass = rand_range(1e20, 1e24);

        bodies[i].x = rand_range(-1e6, 1e6);
        bodies[i].y = rand_range(-1e6, 1e6);
        bodies[i].z = rand_range(-1e6, 1e6);

        bodies[i].vx = rand_range(-100, 100);
        bodies[i].vy = rand_range(-100, 100);
        bodies[i].vz = rand_range(-100, 100);
    }
}

// Each process calculates acceleration for its assigned bodies
void compute_local_forces(
    Body bodies[],
    int n,
    int start,
    int local_count,
    double local_ax[],
    double local_ay[],
    double local_az[]
)
{
    for (int k = 0; k < local_count; k++) {

        int i = start + k;

        double ax = 0.0;
        double ay = 0.0;
        double az = 0.0;

        for (int j = 0; j < n; j++) {

            if (i == j)
                continue;

            double dx = bodies[j].x - bodies[i].x;
            double dy = bodies[j].y - bodies[i].y;
            double dz = bodies[j].z - bodies[i].z;

            double dist_sq =
                dx*dx + dy*dy + dz*dz +
                SOFTENING*SOFTENING;

            double inv_dist = 1.0 / sqrt(dist_sq);
            double inv_dist3 =
                inv_dist * inv_dist * inv_dist;

            double accel_mag =
                G_CONST * bodies[j].mass * inv_dist3;

            ax += accel_mag * dx;
            ay += accel_mag * dy;
            az += accel_mag * dz;
        }

        local_ax[k] = ax;
        local_ay[k] = ay;
        local_az[k] = az;
    }
}

// Update all bodies on root process
void update_bodies(
    Body bodies[],
    double ax[],
    double ay[],
    double az[],
    int n,
    double dt
)
{
    for (int i = 0; i < n; i++) {

        bodies[i].vx += ax[i] * dt;
        bodies[i].vy += ay[i] * dt;
        bodies[i].vz += az[i] * dt;

        bodies[i].x += bodies[i].vx * dt;
        bodies[i].y += bodies[i].vy * dt;
        bodies[i].z += bodies[i].vz * dt;
    }
}

int main(int argc, char *argv[])
{
    int rank, size;

    int n = 10;
    int steps = 100;
    double dt = 1.0;
    int seed = 42;

    if (argc > 1) n = atoi(argv[1]);
    if (argc > 2) steps = atoi(argv[2]);
    if (argc > 3) dt = atof(argv[3]);
    if (argc > 4) seed = atoi(argv[4]);

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (n <= 0 || steps < 0 || dt <= 0) {
        if (rank == 0)
            printf("Invalid simulation parameters.\n");

        MPI_Finalize();
        return 1;
    }

    // Allocate memory
    Body *bodies = malloc(n * sizeof(Body));

    double *ax = malloc(n * sizeof(double));
    double *ay = malloc(n * sizeof(double));
    double *az = malloc(n * sizeof(double));

    double *local_ax = malloc(n * sizeof(double));
    double *local_ay = malloc(n * sizeof(double));
    double *local_az = malloc(n * sizeof(double));

    int *counts = malloc(size * sizeof(int));
    int *displs = malloc(size * sizeof(int));

    if (!bodies || !ax || !ay || !az ||
        !local_ax || !local_ay || !local_az ||
        !counts || !displs) {
        fprintf(stderr, "Rank %d: Memory allocation failed.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Divide bodies among processes
    int base = n / size;
    int remainder = n % size;

    int offset = 0;

    for (int i = 0; i < size; i++) {
        counts[i] = base + (i < remainder ? 1 : 0);
        displs[i] = offset;
        offset += counts[i];
    }

    int local_count = counts[rank];
    int start = displs[rank];

    // Root initializes all bodies
    if (rank == 0) {
        init_bodies(bodies, n, seed);

        printf("MPI N-Body Simulation "
               "(N=%d, steps=%d, dt=%.2f, processes=%d)\n",
               n, steps, dt, size);

        printf("Initial Body 0: pos=(%.3f, %.3f, %.3f) "
               "vel=(%.3f, %.3f, %.3f) mass=%.3e\n",
               bodies[0].x, bodies[0].y, bodies[0].z,
               bodies[0].vx, bodies[0].vy, bodies[0].vz,
               bodies[0].mass);
    }

    double start_time = 0.0;

    if (rank == 0)
        start_time = MPI_Wtime();

    // Simulation loop
    for (int step = 0; step < steps; step++) {

        // Share all body information
        MPI_Bcast(
            bodies, n * sizeof(Body),
            MPI_BYTE, 0, MPI_COMM_WORLD
        );

        // Calculate acceleration for assigned bodies
        compute_local_forces(
            bodies, n, start, local_count,
            local_ax, local_ay, local_az
        );

        // Collect acceleration components at root
        MPI_Gatherv(
            local_ax, local_count, MPI_DOUBLE,
            ax, counts, displs, MPI_DOUBLE,
            0, MPI_COMM_WORLD
        );

        MPI_Gatherv(
            local_ay, local_count, MPI_DOUBLE,
            ay, counts, displs, MPI_DOUBLE,
            0, MPI_COMM_WORLD
        );

        MPI_Gatherv(
            local_az, local_count, MPI_DOUBLE,
            az, counts, displs, MPI_DOUBLE,
            0, MPI_COMM_WORLD
        );

        // Root updates all bodies
        if (rank == 0) {
            update_bodies(bodies, ax, ay, az, n, dt);
        }
    }

    if (rank == 0) {
        double elapsed = MPI_Wtime() - start_time;

        printf("Final   Body 0: pos=(%.3f, %.3f, %.3f) "
               "vel=(%.3f, %.3f, %.3f)\n",
               bodies[0].x, bodies[0].y, bodies[0].z,
               bodies[0].vx, bodies[0].vy, bodies[0].vz);

        printf("Elapsed time: %.6f seconds\n", elapsed);
    }

    free(bodies);
    free(ax);
    free(ay);
    free(az);
    free(local_ax);
    free(local_ay);
    free(local_az);
    free(counts);
    free(displs);

    MPI_Finalize();

    return 0;
}
