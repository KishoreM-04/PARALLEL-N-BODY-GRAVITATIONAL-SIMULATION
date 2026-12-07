
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpi.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

// Initialize a realistic planetary solar system on root process
void init_solar_bodies(Body bodies[], int n, int seed)
{
    srand(seed);
    double star_mass = 1.5e25;
    bodies[0].mass = star_mass;
    bodies[0].x = bodies[0].y = bodies[0].z = 0.0;
    bodies[0].vx = bodies[0].vy = bodies[0].vz = 0.0;

    static const double major_r[8] = {1.25e5, 1.85e5, 2.55e5, 3.25e5, 4.85e5, 6.15e5, 7.35e5, 8.45e5};
    static const double major_m[8] = {2.2e22, 5.5e22, 6.8e22, 3.2e22, 6.5e23, 4.0e23, 1.7e23, 1.9e23};
    static const double major_a[8] = {0.4, 1.9, 3.3, 5.1, 1.1, 2.7, 4.3, 5.8};

    for (int i = 1; i < n; i++) {
        double r, ang, m;
        if (i <= 8) {
            r = major_r[i - 1];
            ang = major_a[i - 1] + rand_range(-0.12, 0.12);
            m = major_m[i - 1];
        } else {
            r = (i % 3 == 0) ? rand_range(8.7e5, 9.4e5) : rand_range(3.75e5, 4.35e5);
            ang = rand_range(0.0, 2.0 * M_PI);
            m = rand_range(8.0e19, 3.2e21);
        }
        double incl = rand_range(-0.04, 0.04);
        bodies[i].mass = m;
        bodies[i].x = r * cos(ang) * cos(incl);
        bodies[i].y = r * sin(ang) * cos(incl);
        bodies[i].z = r * sin(incl);
        double v_circ = sqrt(G_CONST * star_mass / r);
        bodies[i].vx = -v_circ * sin(ang);
        bodies[i].vy = v_circ * cos(ang);
        bodies[i].vz = rand_range(-120.0, 120.0);
    }
}

static int owner_rank_for_body(int body_idx, const int counts[], const int displs[], int size)
{
    for (int r = 0; r < size; r++) {
        if (body_idx >= displs[r] && body_idx < displs[r] + counts[r])
            return r;
    }
    return 0;
}

static void write_mpi_trace_step(
    FILE *fp, int step, double sim_time, const Body bodies[],
    const double ax[], const double ay[], const double az[],
    const int counts[], const int displs[], int size, int n
)
{
    if (!fp) return;
    for (int i = 0; i < n; i++) {
        int r_id = owner_rank_for_body(i, counts, displs, size);
        fprintf(
            fp,
            "%d,%.6g,%d,%d,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e\n",
            step, sim_time, i, r_id, bodies[i].mass,
            bodies[i].x, bodies[i].y, bodies[i].z,
            bodies[i].vx, bodies[i].vy, bodies[i].vz,
            ax[i], ay[i], az[i]
        );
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
    const char *trace_path = NULL;
    int use_solar = 0;

    int pos_idx = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--trace") == 0 && i + 1 < argc) {
            trace_path = argv[++i];
        } else if (strcmp(argv[i], "--solar") == 0) {
            use_solar = 1;
        } else {
            if (pos_idx == 0) n = atoi(argv[i]);
            else if (pos_idx == 1) steps = atoi(argv[i]);
            else if (pos_idx == 2) dt = atof(argv[i]);
            else if (pos_idx == 3) seed = atoi(argv[i]);
            pos_idx++;
        }
    }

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
    FILE *trace_fp = NULL;
    if (rank == 0) {
        if (use_solar)
            init_solar_bodies(bodies, n, seed);
        else
            init_bodies(bodies, n, seed);

        if (trace_path) {
            trace_fp = fopen(trace_path, "w");
            if (trace_fp) {
                fprintf(trace_fp, "step,time,body_id,rank_id,mass,x,y,z,vx,vy,vz,ax,ay,az\n");
            }
        }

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
            if (step == 0) {
                write_mpi_trace_step(trace_fp, 0, 0.0, bodies, ax, ay, az, counts, displs, size, n);
            }
            update_bodies(bodies, ax, ay, az, n, dt);
            write_mpi_trace_step(trace_fp, step + 1, (step + 1) * dt, bodies, ax, ay, az, counts, displs, size, n);
        }
    }

    if (rank == 0 && trace_fp) {
        fclose(trace_fp);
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
