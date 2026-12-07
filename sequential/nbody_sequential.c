#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

/* Initialize a realistic planetary solar system around central star Body 0. */
void init_solar_bodies(Body *bodies, int n, unsigned int seed) {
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

static void write_trace_step(
    FILE *fp, int step, double sim_time, const Body *bodies,
    const double *ax, const double *ay, const double *az, int n
) {
    if (!fp) return;
    for (int i = 0; i < n; i++) {
        fprintf(
            fp,
            "%d,%.6g,%d,0,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e,%.8e\n",
            step, sim_time, i, bodies[i].mass,
            bodies[i].x, bodies[i].y, bodies[i].z,
            bodies[i].vx, bodies[i].vy, bodies[i].vz,
            ax[i], ay[i], az[i]
        );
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
    const char *trace_path = NULL;
    int use_solar = 0;

    int pos_idx = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--trace") == 0 && i + 1 < argc) {
            trace_path = argv[++i];
        } else if (strcmp(argv[i], "--solar") == 0) {
            use_solar = 1;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = (unsigned int)atoi(argv[++i]);
        } else {
            if (pos_idx == 0) n = atoi(argv[i]);
            else if (pos_idx == 1) steps = atoi(argv[i]);
            else if (pos_idx == 2) dt = atof(argv[i]);
            pos_idx++;
        }
    }

    if (n <= 0 || steps <= 0 || dt <= 0.0) {
        fprintf(stderr, "Usage: %s [num_bodies] [steps] [dt] [--trace out.csv] [--solar]\n", argv[0]);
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

    if (use_solar) {
        init_solar_bodies(bodies, n, seed);
    } else {
        init_bodies(bodies, n, seed);
    }

    FILE *trace_fp = NULL;
    if (trace_path) {
        trace_fp = fopen(trace_path, "w");
        if (!trace_fp) {
            fprintf(stderr, "Failed to open trace output: %s\n", trace_path);
        } else {
            fprintf(trace_fp, "step,time,body_id,rank_id,mass,x,y,z,vx,vy,vz,ax,ay,az\n");
        }
    }

    printf("Sequential N-Body Simulation (N=%d, steps=%d, dt=%.2f)\n", n, steps, dt);
    printf("Initial Body 0: pos=(%.3f, %.3f, %.3f) vel=(%.3f, %.3f, %.3f) mass=%.3e\n",
           bodies[0].x, bodies[0].y, bodies[0].z,
           bodies[0].vx, bodies[0].vy, bodies[0].vz,
           bodies[0].mass);

    clock_t start = clock();
    for (int s = 0; s < steps; s++) {
        compute_forces(bodies, n, ax, ay, az);
        if (s == 0) {
            write_trace_step(trace_fp, 0, 0.0, bodies, ax, ay, az, n);
        }
        update_bodies(bodies, n, ax, ay, az, dt);
        write_trace_step(trace_fp, s + 1, (s + 1) * dt, bodies, ax, ay, az, n);
    }
    clock_t end = clock();
    if (trace_fp) fclose(trace_fp);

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