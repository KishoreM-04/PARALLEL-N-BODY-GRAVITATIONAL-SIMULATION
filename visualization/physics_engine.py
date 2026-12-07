"""Shared N-body gravitational physics engine, MPI/OpenMP partitioning model, and trace I/O.

Designed to mirror the mathematical model in sequential/nbody_sequential.c and
mpi/nbody_mpi.c while supporting interactive visualization presets, energy telemetry,
gravitational interaction links, and CSV trajectory replay from C/MPI/OpenMP runs.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

G_CONST = 6.67430e-11
DEFAULT_SOFTENING = 1.0e-5

PRESETS: Dict[str, Dict[str, object]] = {
    "orbital_system": {
        "label": "Planetary Solar System",
        "description": "Central Sun with 8 major planets (rocky, terrestrial, ringed & ice giants) and asteroid belt.",
        "default_n": 40,
        "default_dt": 0.35,
        "softening": 8.0e3,
    },
    "binary_galaxies": {
        "label": "Binary Galaxy Merger",
        "description": "Two rotating disk galaxies colliding and exchanging tidal streams.",
        "default_n": 120,
        "default_dt": 0.40,
        "softening": 5.5e4,
    },
    "globular_cluster": {
        "label": "Globular Star Cluster",
        "description": "Self-gravitating spherical cluster in virial-like motion.",
        "default_n": 100,
        "default_dt": 0.5,
        "softening": 4.0e4,
    },
    "c_random_cloud": {
        "label": "C-Baseline Random Cloud",
        "description": "Matches init_bodies() ranges in nbody_sequential.c and nbody_mpi.c.",
        "default_n": 60,
        "default_dt": 1.0,
        "softening": 1.5e4,
    },
}

PLANET_PROFILES = [
    ("sun", "Central Star (Sun)"),
    ("mercury", "Inner Rocky Planet"),
    ("venus", "Cloudy Amber Planet"),
    ("earth", "Oceanic Terrestrial"),
    ("mars", "Rust Desert Planet"),
    ("jupiter", "Banded Gas Giant"),
    ("saturn", "Ringed Gas Giant"),
    ("uranus", "Tilted Ice Giant"),
    ("neptune", "Azure Ice Giant"),
]


def classify_body_archetypes(preset: str, mass: np.ndarray) -> List[Tuple[str, str]]:
    """Assign realistic astrophysical archetypes (type_key, display_name) for each body."""
    n = int(mass.shape[0])
    if n == 0:
        return []
    if preset == "orbital_system":
        out: List[Tuple[str, str]] = []
        for i in range(n):
            if i < len(PLANET_PROFILES):
                out.append(PLANET_PROFILES[i])
            elif i % 3 == 0:
                out.append(("ice_dwarf", "Kuiper Ice Body"))
            else:
                out.append(("asteroid", "Asteroid Belt Body"))
        return out

    max_m = float(np.max(mass))
    rocky_cycle = ["mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune"]
    out = []
    for i in range(n):
        if mass[i] >= max_m * 0.18:
            out.append(("sun", "Massive Star Core"))
        elif mass[i] >= max_m * 0.01:
            ptype = rocky_cycle[i % len(rocky_cycle)]
            out.append((ptype, f"Exoplanet ({ptype.title()})"))
        else:
            out.append(("asteroid", "Planetesimal"))
    return out


@dataclass
class RankPartition:
    """Block decomposition matching mpi/nbody_mpi.c and mpi/work_distribution.c."""

    num_ranks: int
    counts: List[int]
    displs: List[int]
    rank_ids: np.ndarray  # shape (N,), int


@dataclass
class SimulationFrame:
    """Single simulation snapshot for visualization and telemetry."""

    step: int
    sim_time: float
    mass: np.ndarray
    pos: np.ndarray  # (N, 3)
    vel: np.ndarray  # (N, 3)
    acc: np.ndarray  # (N, 3)
    rank_ids: np.ndarray  # (N,)
    kinetic_energy: float
    potential_energy: float
    total_energy: float
    step_compute_ms: float
    top_links: List[Tuple[int, int, float]] = field(default_factory=list)


def compute_rank_partition(
    n: int,
    num_ranks: int,
    pos: Optional[np.ndarray] = None,
    mode: str = "block",
) -> RankPartition:
    """Divide N bodies across `num_ranks` via contiguous block (nbody_mpi.c) or spatial ordering."""
    p = max(1, int(num_ranks))
    base = n // p
    remainder = n % p
    counts: List[int] = []
    displs: List[int] = []
    rank_ids = np.empty(n, dtype=np.int32)

    if mode == "spatial" and pos is not None and pos.shape[0] == n and n > 0:
        # Order bodies spatially so each rank owns a coherent region of space
        order = np.argsort(pos[:, 0] + 0.25 * pos[:, 1], kind="mergesort")
    else:
        order = np.arange(n, dtype=np.int32)

    offset = 0
    for r in range(p):
        c = base + (1 if r < remainder else 0)
        counts.append(c)
        displs.append(offset)
        if c > 0:
            rank_ids[order[offset : offset + c]] = r
        offset += c

    return RankPartition(num_ranks=p, counts=counts, displs=displs, rank_ids=rank_ids)


def estimate_parallel_metrics(n: int, num_ranks: int, serial_step_ms: float) -> Dict[str, object]:
    """Compute workload distribution and analytical Sequential/OpenMP/MPI scaling telemetry."""
    part = compute_rank_partition(n, num_ranks)
    p = part.num_ranks
    pair_evals = [c * max(0, n - 1) for c in part.counts]
    total_pairs = n * max(0, n - 1)
    intra_pairs = sum(c * max(0, c - 1) for c in part.counts)
    cross_pairs = max(0, total_pairs - intra_pairs)
    cross_pair_pct = (cross_pairs / total_pairs * 100.0) if total_pairs > 0 else 0.0

    max_c = max(part.counts) if part.counts else 0
    min_c = min(part.counts) if part.counts else 0
    avg_c = n / p if p > 0 else 0.0
    imbalance_pct = ((max_c - min_c) / avg_c * 100.0) if avg_c > 0 else 0.0

    # OpenMP (shared-memory: barrier/fork overhead only) vs MPI (distributed: Bcast + Gatherv sync)
    serial_fraction = min(0.22, max(0.012, 1.8 / max(n, 4)))
    amdahl_speedup = 1.0 / (serial_fraction + (1.0 - serial_fraction) / p)
    gustafson_speedup = float(p - serial_fraction * (p - 1))

    omp_overhead = 0.008 * np.log2(max(p, 1)) if p > 1 else 0.0
    openmp_speedup = max(1.0, amdahl_speedup / (1.0 + omp_overhead))
    openmp_efficiency_pct = (openmp_speedup / p) * 100.0

    mpi_comm_factor = (0.028 * np.log2(max(p, 1)) + 0.004 * (p - 1)) if p > 1 else 0.0
    effective_speedup = max(1.0, amdahl_speedup / (1.0 + mpi_comm_factor))
    efficiency_pct = (effective_speedup / p) * 100.0
    mpi_comm_share_pct = (mpi_comm_factor / (1.0 + mpi_comm_factor)) * 100.0 if p > 1 else 0.0

    est_openmp_ms = serial_step_ms / openmp_speedup if serial_step_ms > 0 else 0.0
    est_parallel_ms = serial_step_ms / effective_speedup if serial_step_ms > 0 else 0.0

    return {
        "num_ranks": p,
        "counts": part.counts,
        "displs": part.displs,
        "pair_evals_per_rank": pair_evals,
        "total_pair_evals": total_pairs,
        "intra_pairs": intra_pairs,
        "cross_pairs": cross_pairs,
        "cross_pair_pct": float(cross_pair_pct),
        "imbalance_pct": float(imbalance_pct),
        "amdahl_speedup": float(amdahl_speedup),
        "gustafson_speedup": float(gustafson_speedup),
        "openmp_speedup": float(openmp_speedup),
        "openmp_efficiency_pct": float(openmp_efficiency_pct),
        "est_openmp_ms": float(est_openmp_ms),
        "effective_speedup": float(effective_speedup),
        "efficiency_pct": float(efficiency_pct),
        "est_parallel_ms": float(est_parallel_ms),
        "mpi_comm_share_pct": float(mpi_comm_share_pct),
    }


def _init_binary_galaxies(n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mass = np.empty(n, dtype=np.float64)
    pos = np.zeros((n, 3), dtype=np.float64)
    vel = np.zeros((n, 3), dtype=np.float64)

    n1 = max(2, n // 2)
    n2 = max(2, n - n1)
    # Ensure exact total n
    if n1 + n2 != n:
        n1 = n - n2

    cores = [
        (0, n1, np.array([-4.1e5, -1.7e5, 0.0]), np.array([5.4e3, 4.2e3, 0.0]), 8.5e24, 1.0),
        (n1, n, np.array([4.1e5, 1.7e5, 0.0]), np.array([-5.4e3, -4.2e3, 0.0]), 7.2e24, -1.0),
    ]

    for start, end, center, drift, core_mass, spin in cores:
        count = end - start
        if count <= 0:
            continue
        mass[start] = core_mass
        pos[start] = center
        vel[start] = drift

        k = count - 1
        if k <= 0:
            continue
        radii = rng.uniform(6.0e4, 3.3e5, size=k)
        angles = rng.uniform(0.0, 2.0 * np.pi, size=k)
        z_off = rng.normal(0.0, 1.6e4, size=k)

        rx = radii * np.cos(angles)
        ry = radii * np.sin(angles)
        pos[start + 1 : end, 0] = center[0] + rx
        pos[start + 1 : end, 1] = center[1] + ry
        pos[start + 1 : end, 2] = center[2] + z_off

        v_circ = np.sqrt(G_CONST * core_mass / np.sqrt(radii**2 + (3.5e4) ** 2))
        vel[start + 1 : end, 0] = drift[0] - spin * v_circ * np.sin(angles)
        vel[start + 1 : end, 1] = drift[1] + spin * v_circ * np.cos(angles)
        vel[start + 1 : end, 2] = drift[2] + rng.normal(0.0, 4.0e2, size=k)
        mass[start + 1 : end] = rng.uniform(1.0e20, 6.0e21, size=k)

    return mass, pos, vel


def _init_orbital_system(n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mass = np.empty(n, dtype=np.float64)
    pos = np.zeros((n, 3), dtype=np.float64)
    vel = np.zeros((n, 3), dtype=np.float64)

    star_mass = 1.5e25
    mass[0] = star_mass

    # 8 major planets: Mercury .. Neptune analogs
    major_radii = [1.25e5, 1.85e5, 2.55e5, 3.25e5, 4.85e5, 6.15e5, 7.35e5, 8.45e5]
    major_masses = [2.2e22, 5.5e22, 6.8e22, 3.2e22, 6.5e23, 4.0e23, 1.7e23, 1.9e23]
    major_angles = [0.4, 1.9, 3.3, 5.1, 1.1, 2.7, 4.3, 5.8]

    num_major = min(len(major_radii), max(0, n - 1))
    for i in range(num_major):
        r = major_radii[i]
        ang = major_angles[i] + rng.uniform(-0.15, 0.15)
        incl = rng.normal(0.0, 0.035)
        idx = i + 1
        pos[idx, 0] = r * np.cos(ang) * np.cos(incl)
        pos[idx, 1] = r * np.sin(ang) * np.cos(incl)
        pos[idx, 2] = r * r * 0.0 + r * np.sin(incl)

        v_circ = np.sqrt(G_CONST * star_mass / r)
        vel[idx, 0] = -v_circ * np.sin(ang)
        vel[idx, 1] = v_circ * np.cos(ang)
        vel[idx, 2] = rng.normal(0.0, 1.2e2)
        mass[idx] = major_masses[i]

    # Remaining bodies: Main Asteroid Belt (between Mars & Jupiter) + Outer Kuiper Belt
    rem_start = 1 + num_major
    if n > rem_start:
        k = n - rem_start
        belt_radii = np.empty(k, dtype=np.float64)
        for m in range(k):
            if m % 3 == 0:
                belt_radii[m] = rng.uniform(8.7e5, 9.4e5)
            else:
                belt_radii[m] = rng.uniform(3.75e5, 4.35e5)
        angles = rng.uniform(0.0, 2.0 * np.pi, size=k)
        incl = rng.normal(0.0, 0.06, size=k)

        pos[rem_start:, 0] = belt_radii * np.cos(angles) * np.cos(incl)
        pos[rem_start:, 1] = belt_radii * np.sin(angles) * np.cos(incl)
        pos[rem_start:, 2] = belt_radii * np.sin(incl)

        v_circ = np.sqrt(G_CONST * star_mass / belt_radii)
        vel[rem_start:, 0] = -v_circ * np.sin(angles)
        vel[rem_start:, 1] = v_circ * np.cos(angles)
        vel[rem_start:, 2] = rng.normal(0.0, 2.2e2, size=k)
        mass[rem_start:] = rng.uniform(8.0e19, 3.2e21, size=k)

    return mass, pos, vel


def _init_globular_cluster(n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Plummer-like spherical cluster
    u = rng.uniform(0.0, 1.0, size=n)
    scale = 2.6e5
    r = scale / np.sqrt(np.maximum(u ** (-2.0 / 3.0) - 1.0, 0.08))
    r = np.clip(r, 2.0e4, 9.0e5)
    cos_theta = rng.uniform(-1.0, 1.0, size=n)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta**2))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)

    pos = np.column_stack(
        [
            r * sin_theta * np.cos(phi),
            r * sin_theta * np.sin(phi),
            r * cos_theta,
        ]
    )
    mass = rng.uniform(8.0e21, 1.8e23, size=n)
    total_m = float(np.sum(mass))

    # Tangential + isotropic virialized velocity
    v_scale = np.sqrt(G_CONST * total_m / (r + 1.5e5)) * 0.55
    tangential = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros(n)])
    vel = tangential * v_scale[:, None] + rng.normal(0.0, 1.0, size=(n, 3)) * (0.25 * v_scale[:, None])
    # Remove net COM drift
    vel -= np.average(vel, axis=0, weights=mass)
    return mass, pos, vel


def _init_c_random_cloud(n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mass = rng.uniform(1.0e20, 1.0e24, size=n)
    pos = rng.uniform(-1.0e6, 1.0e6, size=(n, 3))
    vel = rng.uniform(-100.0, 100.0, size=(n, 3))
    return mass, pos, vel


class NBodySimulation:
    """Interactive vectorized N-body simulation matching the C/MPI equations."""

    def __init__(
        self,
        n: int = 40,
        preset: str = "orbital_system",
        dt: Optional[float] = None,
        num_ranks: int = 4,
        seed: int = 42,
        softening: Optional[float] = None,
    ) -> None:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS.keys())}")
        self.preset = preset
        self.n = max(2, int(n))
        self.dt = float(dt if dt is not None else PRESETS[preset]["default_dt"])
        self.softening = float(softening if softening is not None else PRESETS[preset]["softening"])
        self.num_ranks = max(1, int(num_ranks))
        self.partition_mode = "spatial"
        self.seed = int(seed)

        self.step_count = 0
        self.sim_time = 0.0
        self.mass = np.zeros(self.n, dtype=np.float64)
        self.pos = np.zeros((self.n, 3), dtype=np.float64)
        self.vel = np.zeros((self.n, 3), dtype=np.float64)
        self.acc = np.zeros((self.n, 3), dtype=np.float64)
        self.partition = compute_rank_partition(self.n, self.num_ranks, mode=self.partition_mode)

        self.reset(n=self.n, preset=self.preset, dt=self.dt, num_ranks=self.num_ranks, seed=self.seed)

    def reset(
        self,
        n: Optional[int] = None,
        preset: Optional[str] = None,
        dt: Optional[float] = None,
        num_ranks: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> SimulationFrame:
        if preset is not None:
            if preset not in PRESETS:
                raise ValueError(f"Unknown preset '{preset}'")
            self.preset = preset
            if softening := PRESETS[preset].get("softening"):
                self.softening = float(softening)
        if n is not None:
            self.n = max(2, int(n))
        if dt is not None:
            self.dt = float(dt)
        if num_ranks is not None:
            self.num_ranks = max(1, int(num_ranks))
        if seed is not None:
            self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        if self.preset == "binary_galaxies":
            self.mass, self.pos, self.vel = _init_binary_galaxies(self.n, rng)
        elif self.preset == "orbital_system":
            self.mass, self.pos, self.vel = _init_orbital_system(self.n, rng)
        elif self.preset == "globular_cluster":
            self.mass, self.pos, self.vel = _init_globular_cluster(self.n, rng)
        else:
            self.mass, self.pos, self.vel = _init_c_random_cloud(self.n, rng)

        self.partition = compute_rank_partition(self.n, self.num_ranks, pos=self.pos, mode=self.partition_mode)
        self.step_count = 0
        self.sim_time = 0.0
        t0 = time.perf_counter()
        self.acc, pot_energy, top_links = self._compute_forces_and_potential(top_k_links=28)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ke = self._compute_kinetic_energy()
        return SimulationFrame(
            step=self.step_count,
            sim_time=self.sim_time,
            mass=self.mass.copy(),
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            acc=self.acc.copy(),
            rank_ids=self.partition.rank_ids.copy(),
            kinetic_energy=ke,
            potential_energy=pot_energy,
            total_energy=ke + pot_energy,
            step_compute_ms=elapsed_ms,
            top_links=top_links,
        )

    def set_num_ranks(self, num_ranks: int) -> None:
        self.num_ranks = max(1, int(num_ranks))
        self.partition = compute_rank_partition(self.n, self.num_ranks, pos=self.pos, mode=self.partition_mode)

    def set_partition_mode(self, mode: str) -> None:
        self.partition_mode = "spatial" if mode == "spatial" else "block"
        self.partition = compute_rank_partition(self.n, self.num_ranks, pos=self.pos, mode=self.partition_mode)

    def _compute_kinetic_energy(self) -> float:
        speed_sq = np.sum(self.vel * self.vel, axis=1)
        return float(0.5 * np.sum(self.mass * speed_sq))

    def _compute_forces_and_potential(
        self, top_k_links: int = 24
    ) -> Tuple[np.ndarray, float, List[Tuple[int, int, float]]]:
        """Compute O(N^2) gravitational accelerations, potential energy, and strongest pair links."""
        # diff[i, j, :] = pos[j] - pos[i]
        diff = self.pos[None, :, :] - self.pos[:, None, :]
        dist_sq = np.sum(diff * diff, axis=2) + self.softening * self.softening
        inv_dist = 1.0 / np.sqrt(dist_sq)
        # Zero self-interaction on diagonal
        np.fill_diagonal(inv_dist, 0.0)
        inv_dist3 = inv_dist * inv_dist * inv_dist

        # Acceleration of body i due to all j: G * sum_j (m_j * diff_ij / r_ij^3)
        weights = G_CONST * self.mass[None, :] * inv_dist3
        acc = np.einsum("ij,ijk->ik", weights, diff)

        # Potential energy U = -sum_{i<j} G m_i m_j / r_ij
        pair_pot = -G_CONST * np.outer(self.mass, self.mass) * inv_dist
        pot_energy = float(0.5 * np.sum(pair_pot))

        # Extract top_k strongest gravitational pair forces (i < j) for interaction overlay
        links: List[Tuple[int, int, float]] = []
        if top_k_links > 0 and self.n >= 2:
            force_mat = G_CONST * np.outer(self.mass, self.mass) * (inv_dist * inv_dist)
            tri_i, tri_j = np.triu_indices(self.n, k=1)
            pair_forces = force_mat[tri_i, tri_j]
            k = min(top_k_links, pair_forces.size)
            if k > 0:
                idx = np.argpartition(pair_forces, -k)[-k:]
                idx = idx[np.argsort(pair_forces[idx])[::-1]]
                max_f = float(pair_forces[idx[0]]) if pair_forces[idx[0]] > 0 else 1.0
                for m_idx in idx:
                    f_val = float(pair_forces[m_idx])
                    if f_val > 0.0:
                        links.append((int(tri_i[m_idx]), int(tri_j[m_idx]), f_val / max_f))

        return acc, pot_energy, links

    def step(self, substeps: int = 1, top_k_links: int = 24) -> SimulationFrame:
        """Advance simulation using Symplectic Euler (matches C/MPI update_bodies)."""
        t0 = time.perf_counter()
        pot_energy = 0.0
        top_links: List[Tuple[int, int, float]] = []
        sub = max(1, int(substeps))
        for s in range(sub):
            want_links = top_k_links if s == sub - 1 else 0
            self.acc, pot_energy, top_links = self._compute_forces_and_potential(top_k_links=want_links)
            self.vel += self.acc * self.dt
            self.pos += self.vel * self.dt
            self.step_count += 1
            self.sim_time += self.dt
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ke = self._compute_kinetic_energy()
        return SimulationFrame(
            step=self.step_count,
            sim_time=self.sim_time,
            mass=self.mass.copy(),
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            acc=self.acc.copy(),
            rank_ids=self.partition.rank_ids.copy(),
            kinetic_energy=ke,
            potential_energy=pot_energy,
            total_energy=ke + pot_energy,
            step_compute_ms=elapsed_ms,
            top_links=top_links,
        )

    def snapshot_frame(self, top_k_links: int = 24) -> SimulationFrame:
        """Return a frame for the current state without advancing time."""
        t0 = time.perf_counter()
        self.acc, pot_energy, top_links = self._compute_forces_and_potential(top_k_links=top_k_links)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ke = self._compute_kinetic_energy()
        return SimulationFrame(
            step=self.step_count,
            sim_time=self.sim_time,
            mass=self.mass.copy(),
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            acc=self.acc.copy(),
            rank_ids=self.partition.rank_ids.copy(),
            kinetic_energy=ke,
            potential_energy=pot_energy,
            total_energy=ke + pot_energy,
            step_compute_ms=elapsed_ms,
            top_links=top_links,
        )

    def compute_potential_grid_2d(
        self, extent: float, grid_size: int = 44
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute 2D gravitational potential field on the XY plane for contour visualization."""
        lin = np.linspace(-extent, extent, grid_size)
        gx, gy = np.meshgrid(lin, lin)
        dx = self.pos[:, 0, None, None] - gx[None, :, :]
        dy = self.pos[:, 1, None, None] - gy[None, :, :]
        dz = self.pos[:, 2, None, None]
        soft = max(self.softening, extent * 0.04)
        dist = np.sqrt(dx * dx + dy * dy + dz * dz + soft * soft)
        phi = -G_CONST * np.sum(self.mass[:, None, None] / dist, axis=0)
        return gx, gy, phi

    def compute_spacetime_grid(
        self, extent: float, grid_size: int = 23
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute gravitationally warped 2D lattice coordinates and normalized potential depth."""
        lin = np.linspace(-extent, extent, grid_size)
        gx, gy = np.meshgrid(lin, lin)
        dx = self.pos[:, 0, None, None] - gx[None, :, :]
        dy = self.pos[:, 1, None, None] - gy[None, :, :]
        dz = self.pos[:, 2, None, None]
        soft = max(self.softening, extent * 0.085)
        dist_sq = dx * dx + dy * dy + dz * dz + soft * soft
        dist = np.sqrt(dist_sq)
        inv_dist = 1.0 / dist
        inv_dist3 = inv_dist * inv_dist * inv_dist

        phi = -G_CONST * np.sum(self.mass[:, None, None] * inv_dist, axis=0)
        pull_x = np.sum(self.mass[:, None, None] * dx * inv_dist3, axis=0)
        pull_y = np.sum(self.mass[:, None, None] * dy * inv_dist3, axis=0)
        pull_mag = np.hypot(pull_x, pull_y)
        max_pull = float(np.percentile(pull_mag, 96)) + 1e-30
        cell_step = (2.0 * extent) / max(grid_size - 1, 1)
        warp_scale = (cell_step * 0.62) / max_pull
        disp_x = pull_x * warp_scale
        disp_y = pull_y * warp_scale
        disp_mag = np.hypot(disp_x, disp_y)
        clamp = np.minimum(1.0, (cell_step * 0.72) / (disp_mag + 1e-12))
        wx = gx + disp_x * clamp
        wy = gy + disp_y * clamp

        phi_min = float(np.min(phi))
        phi_max = float(np.max(phi))
        phi_norm = (phi_max - phi) / (phi_max - phi_min + 1e-30)
        return gx, gy, wx, wy, np.clip(phi_norm, 0.0, 1.0)


TRACE_COLUMNS = [
    "step",
    "time",
    "body_id",
    "rank_id",
    "mass",
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "ax",
    "ay",
    "az",
]


def save_trace_csv(path: Union[str, Path], frames: List[SimulationFrame]) -> Path:
    """Export simulation frames to standardized CSV for C/MPI/OpenMP cross-verification."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(TRACE_COLUMNS)
        for frame in frames:
            n = frame.mass.shape[0]
            for i in range(n):
                writer.writerow(
                    [
                        frame.step,
                        f"{frame.sim_time:.6g}",
                        i,
                        int(frame.rank_ids[i]),
                        f"{frame.mass[i]:.8e}",
                        f"{frame.pos[i, 0]:.8e}",
                        f"{frame.pos[i, 1]:.8e}",
                        f"{frame.pos[i, 2]:.8e}",
                        f"{frame.vel[i, 0]:.8e}",
                        f"{frame.vel[i, 1]:.8e}",
                        f"{frame.vel[i, 2]:.8e}",
                        f"{frame.acc[i, 0]:.8e}",
                        f"{frame.acc[i, 1]:.8e}",
                        f"{frame.acc[i, 2]:.8e}",
                    ]
                )
    return out_path


def load_trace_csv(path: Union[str, Path], softening: float = 1.5e4) -> List[SimulationFrame]:
    """Load trajectory frames produced by C/MPI/OpenMP or Python into SimulationFrame objects."""
    in_path = Path(path)
    grouped: Dict[int, List[dict]] = {}
    with in_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            step = int(row["step"])
            grouped.setdefault(step, []).append(row)

    frames: List[SimulationFrame] = []
    for step in sorted(grouped.keys()):
        rows = sorted(grouped[step], key=lambda r: int(r["body_id"]))
        n = len(rows)
        sim_time = float(rows[0].get("time", step))
        mass = np.array([float(r["mass"]) for r in rows], dtype=np.float64)
        pos = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows], dtype=np.float64)
        vel = np.array([[float(r["vx"]), float(r["vy"]), float(r["vz"])] for r in rows], dtype=np.float64)
        acc = np.array(
            [[float(r.get("ax", 0.0)), float(r.get("ay", 0.0)), float(r.get("az", 0.0))] for r in rows],
            dtype=np.float64,
        )
        rank_ids = np.array([int(r.get("rank_id", 0)) for r in rows], dtype=np.int32)

        ke = float(0.5 * np.sum(mass * np.sum(vel * vel, axis=1)))
        diff = pos[None, :, :] - pos[:, None, :]
        dist = np.sqrt(np.sum(diff * diff, axis=2) + softening * softening)
        np.fill_diagonal(dist, np.inf)
        pot = float(-0.5 * G_CONST * np.sum(np.outer(mass, mass) / dist))

        # Top gravitational links for display
        links: List[Tuple[int, int, float]] = []
        if n >= 2:
            force_mat = G_CONST * np.outer(mass, mass) / (dist * dist)
            tri_i, tri_j = np.triu_indices(n, k=1)
            pf = force_mat[tri_i, tri_j]
            k = min(24, pf.size)
            idx = np.argpartition(pf, -k)[-k:]
            idx = idx[np.argsort(pf[idx])[::-1]]
            max_f = float(pf[idx[0]]) if pf[idx[0]] > 0 else 1.0
            for m_idx in idx:
                if pf[m_idx] > 0:
                    links.append((int(tri_i[m_idx]), int(tri_j[m_idx]), float(pf[m_idx] / max_f)))

        frames.append(
            SimulationFrame(
                step=step,
                sim_time=sim_time,
                mass=mass,
                pos=pos,
                vel=vel,
                acc=acc,
                rank_ids=rank_ids,
                kinetic_energy=ke,
                potential_energy=pot,
                total_energy=ke + pot,
                step_compute_ms=0.0,
                top_links=links,
            )
        )
    return frames
