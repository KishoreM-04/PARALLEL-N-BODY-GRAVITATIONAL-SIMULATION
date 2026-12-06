#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Gravitational constant (scaled units for simulation stability) */
#define G_CONST 6.67430e-11
#define SOFTENING 1e-5

typedef struct {
    double mass;
    double x, y, z;
    double vx, vy, vz;
} Body;

/* Return a uniform random double in [min_val, max_val]. */
static double rand_range(double min_val, double max_val) {
    double scale = (double)rand() / (double)RAND_MAX;
    return min_val + scale * (max_val - min_val);
}

/* Initialize N bodies with mass, position, and velocity. */
void init_bodies(Body *bodies, int n, unsigned int seed) {
    srand(seed);
    for (int i = 0; i < n; i++) {
        bodies[i].mass = rand_range(1.0e20, 1.0e24);
        bodies[i].x = rand_range(-1.0e6, 1.0e6);
        bodies[i].y = rand_range(-1.0e6, 1.0e6);
        bodies[i].z = rand_range(-1.0e6, 1.0e6);
        bodies[i].vx = rand_range(-100.0, 100.0);
        bodies[i].vy = rand_range(-100.0, 100.0);
        bodies[i].vz = rand_range(-100.0, 100.0);
    }
}

/* Compute gravitational accelerations for all N bodies (O(N^2)). */
void compute_forces(const Body *bodies, int n, double *ax, double *ay, double *az) {
    for (int i = 0; i < n; i++) {
        double fx = 0.0;
        double fy = 0.0;
        double fz = 0.0;

        for (int j = 0; j < n; j++) {
            if (i == j) {
                continue;
            }
            double dx = bodies[j].x - bodies[i].x;
            double dy = bodies[j].y - bodies[i].y;
            double dz = bodies[j].z - bodies[i].z;

            double dist_sq = dx * dx + dy * dy + dz * dz + SOFTENING * SOFTENING;
            double inv_dist = 1.0 / sqrt(dist_sq);
            double inv_dist3 = inv_dist * inv_dist * inv_dist;

            double accel_mag = G_CONST * bodies[j].mass * inv_dist3;
            fx += accel_mag * dx;
            fy += accel_mag * dy;
            fz += accel_mag * dz;
        }

        ax[i] = fx;
        ay[i] = fy;
        az[i] = fz;
    }
}

/* Advance all bodies by one timestep dt using Symplectic Euler. */
void update_bodies(Body *bodies, int n, const double *ax, const double *ay, const double *az, double dt) {
    for (int i = 0; i < n; i++) {
        bodies[i].vx += ax[i] * dt;
        bodies[i].vy += ay[i] * dt;
        bodies[i].vz += az[i] * dt;

        bodies[i].x += bodies[i].vx * dt;
        bodies[i].y += bodies[i].vy * dt;
        bodies[i].z += bodies[i].vz * dt;
    }
}

int main(int argc, char *argv[]) {
    int n = 10;
    int steps = 100;
    double dt = 1.0;
    unsigned int seed = 42;

    if (argc > 1) n = atoi(argv[1]);
    if (argc > 2) steps = atoi(argv[2]);
    if (argc > 3) dt = atof(argv[3]);

    if (n <= 0 || steps <= 0 || dt <= 0.0) {
        fprintf(stderr, "Usage: %s [num_bodies] [steps] [dt]\n", argv[0]);
        return 1;
    }

    Body *bodies = (Body *)malloc((size_t)n * sizeof(Body));
    double *ax = (double *)malloc((size_t)n * sizeof(double));
    double *ay = (double *)malloc((size_t)n * sizeof(double));
    double *az = (double *)malloc((size_t)n * sizeof(double));

    if (!bodies || !ax || !ay || !az) {
        fprintf(stderr, "Memory allocation failed.\n");
        free(bodies);
        free(ax);
        free(ay);
        free(az);
        return 1;
    }

    init_bodies(bodies, n, seed);

    printf("Sequential N-Body Simulation (N=%d, steps=%d, dt=%.2f)\n", n, steps, dt);
    printf("Initial Body 0: pos=(%.3f, %.3f, %.3f) vel=(%.3f, %.3f, %.3f) mass=%.3e\n",
           bodies[0].x, bodies[0].y, bodies[0].z,
           bodies[0].vx, bodies[0].vy, bodies[0].vz,
           bodies[0].mass);

    clock_t start = clock();
    for (int s = 0; s < steps; s++) {
        compute_forces(bodies, n, ax, ay, az);
        update_bodies(bodies, n, ax, ay, az, dt);
    }
    clock_t end = clock();

    double elapsed_sec = (double)(end - start) / (double)CLOCKS_PER_SEC;

    printf("Final   Body 0: pos=(%.3f, %.3f, %.3f) vel=(%.3f, %.3f, %.3f)\n",
           bodies[0].x, bodies[0].y, bodies[0].z,
           bodies[0].vx, bodies[0].vy, bodies[0].vz);
    printf("Elapsed time: %.6f seconds\n", elapsed_sec);

    free(bodies);
    free(ax);
    free(ay);
    free(az);
    return 0;
}