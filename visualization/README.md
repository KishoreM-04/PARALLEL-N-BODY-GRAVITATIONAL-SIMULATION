# Parallel N-Body Visualization & Interface

Interactive visualization suite for **Member 4 (Simulation Visualization and Interface)**, built with Python, NumPy, Matplotlib, and an interactive 3D HTML5 Canvas web dashboard.

## Modules

- `physics_engine.py` — Shared gravitational model ($G = 6.67430 \times 10^{-11}$, Symplectic Euler integrator matching `sequential/nbody_sequential.c` and `mpi/nbody_mpi.c`), planetary archetypes (`Sun`, rocky/terrestrial/ringed/ice planets, asteroid belt), MPI/OpenMP block & spatial partitioning, energy telemetry, and CSV trajectory I/O.
- `c_runner.py` — Compiles (if `gcc` / `mpicc` is available) and executes the real C sequential (`sequential/nbody_sequential.c`) and C MPI (`mpi/nbody_mpi.c`) binaries with `--trace` to feed real C/MPI-computed values and timings directly into the visualizers.
- `planet_sprites.py` — Procedural 3D-shaded planetary & solar RGBA sprites (sunlight terminator, cloud belts, Earth continents/polar ice, Saturn/Uranus tilted 3D rings).
- `nbody_visualizer.py` — **Matplotlib Interactive Simulation Studio** (Planetary Solar System default, warped spacetime field, 3D-shaded planets + MPI rank rings, worker workload & Sequential/OpenMP/MPI scaling telemetry, PNG/CSV export).
- `web_studio.py` + `static/index.html` — **Interactive 3D Web Studio** (responsive for desktop, tablet, and mobile touch/pinch; 3D gravity-well mesh; realistic 3D planets & rings; `Run C Seq` / `Run C MPI` buttons; browser CSV trace loader).

## Quick Start

### 1. Matplotlib Interactive Studio (Proposal Primary Tool)
```bash
python visualization/nbody_visualizer.py
```
Optional flags:
```bash
# Run directly using the real C Sequential or C MPI engine, or compare both side-by-side
python visualization/nbody_visualizer.py --engine sequential
python visualization/nbody_visualizer.py --engine mpi -p 4
python visualization/nbody_visualizer.py --compare -n 80 -p 4 --steps 120

# Switch preset or replay a saved CSV trace
python visualization/nbody_visualizer.py --preset binary_galaxies -n 120 -p 8
python visualization/nbody_visualizer.py --trace path/to/trace.csv

# Save a headless high-resolution snapshot
python visualization/nbody_visualizer.py --save-preview visualization/preview.png --steps 35
```

### 2. Interactive 3D Web Simulation Studio (Desktop, Tablet & Mobile)
```bash
python visualization/web_studio.py --port 8050
```
Then open `http://127.0.0.1:8050` in your browser (opens automatically unless `--no-browser` is passed).

To view and control the simulation from a **phone, tablet, or another laptop** on the same Wi-Fi network:
```bash
python visualization/web_studio.py --host 0.0.0.0 --port 8050
```
The UI automatically adapts to desktop, tablet, and portrait mobile screens, supporting 1-finger touch orbit, 2-finger pinch-to-zoom, and tap-to-inspect body telemetry.

## Standardized CSV Trace Format (C / OpenMP / MPI Integration)

Both visualizers can replay external trajectories formatted with these columns:
```text
step,time,body_id,rank_id,mass,x,y,z,vx,vy,vz,ax,ay,az
```
- `rank_id` identifies the MPI rank or OpenMP thread responsible for computing that body's forces, enabling direct visual verification of parallel domain decomposition.
