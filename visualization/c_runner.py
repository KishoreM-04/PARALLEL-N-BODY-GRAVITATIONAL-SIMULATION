"""Bridge to compile and execute sequential/nbody_sequential.c and mpi/nbody_mpi.c.

Supports:
- Pre-compiled binaries (sequential/nbody[.exe], mpi/nbody_mpi[.exe], or WSL ELF binaries)
- Native GCC / Clang / mpicc + mpiexec / mpirun (Linux, macOS, MSYS2, MinGW)
- GCC + Microsoft MPI SDK on Windows (-lmsmpi + mpiexec.exe)
- WSL (Ubuntu/Debian/etc.) on Windows when gcc/mpicc/mpiexec are installed inside WSL
- Multi-processor scaling & efficiency report generation across varying processor counts (P)
"""

from __future__ import annotations

import csv
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from visualization.physics_engine import (
    SimulationFrame,
    compute_rank_partition,
    estimate_parallel_metrics,
    load_trace_csv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SEQ_SRC = REPO_ROOT / "sequential" / "nbody_sequential.c"
MPI_SRC = REPO_ROOT / "mpi" / "nbody_mpi.c"

_EXTRA_BIN_DIRS = [
    r"C:\msys64\ucrt64\bin",
    r"C:\msys64\mingw64\bin",
    r"C:\msys64\usr\bin",
    r"C:\mingw64\bin",
    r"C:\Program Files\Microsoft MPI\Bin",
    "/usr/local/bin",
    "/opt/homebrew/bin",
]

_WSL_CACHE: Optional[Dict[str, object]] = None


def _find_tool(names: List[str]) -> Optional[str]:
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    for d in _EXTRA_BIN_DIRS:
        p_dir = Path(d)
        if not p_dir.exists():
            continue
        for name in names:
            for ext in ("", ".exe"):
                cand = p_dir / f"{name}{ext}"
                if cand.is_file():
                    return str(cand)
    return None


def _find_wsl_exe() -> Optional[str]:
    if os.name != "nt":
        return None
    for cand in [
        shutil.which("wsl"),
        r"C:\Windows\System32\wsl.exe",
        r"C:\Program Files\WSL\wsl.exe",
    ]:
        if cand and Path(cand).is_file():
            return str(cand)
    return None


def _detect_wsl_tools() -> Dict[str, object]:
    global _WSL_CACHE
    if _WSL_CACHE is not None:
        return _WSL_CACHE
    wsl_exe = _find_wsl_exe()
    res: Dict[str, object] = {"wsl_exe": wsl_exe, "gcc": False, "mpicc": False, "mpiexec": False, "openmpi": False}
    if not wsl_exe:
        _WSL_CACHE = res
        return res
    try:
        probe = (
            "command -v gcc >/dev/null 2>&1 && echo HAS_GCC; "
            "command -v mpicc >/dev/null 2>&1 && echo HAS_MPICC; "
            "command -v mpiexec >/dev/null 2>&1 && echo HAS_MPIEXEC; "
            "(mpiexec --version 2>&1 | grep -qiE 'open.?mpi|ompi|prrte' && echo HAS_OMPI) || true"
        )
        proc = subprocess.run([wsl_exe, "sh", "-c", probe], capture_output=True, text=True, timeout=25, check=False)
        out = proc.stdout + "\n" + proc.stderr
        if proc.returncode == 0 or "HAS_" in out:
            res["gcc"] = "HAS_GCC" in out
            res["mpicc"] = "HAS_MPICC" in out
            res["mpiexec"] = "HAS_MPIEXEC" in out
            res["openmpi"] = "HAS_OMPI" in out
            if res["gcc"] or res["mpicc"]:
                _WSL_CACHE = res
    except Exception:
        pass
    return res


def _to_wsl_path(win_path: Path) -> str:
    s = str(win_path.resolve())
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return s.replace("\\", "/")


def _is_up_to_date(binary: Path, source: Path) -> bool:
    return binary.is_file() and source.is_file() and binary.stat().st_mtime >= source.stat().st_mtime


def detect_c_capabilities() -> Dict[str, object]:
    """Inspect available C/MPI binaries and compilers on this system."""
    seq_bin = next((p for p in [REPO_ROOT / "sequential" / "nbody.exe", REPO_ROOT / "sequential" / "nbody"] if p.is_file()), None)
    mpi_bin = next((p for p in [REPO_ROOT / "mpi" / "nbody_mpi.exe", REPO_ROOT / "mpi" / "nbody_mpi"] if p.is_file()), None)
    seq_wsl_bin = REPO_ROOT / "sequential" / "nbody_wsl"
    mpi_wsl_bin = REPO_ROOT / "mpi" / "nbody_mpi_wsl"

    gcc = _find_tool(["gcc", "clang", "cc"])
    mpicc = _find_tool(["mpicc"])
    mpiexec = _find_tool(["mpiexec", "mpirun"])
    msmpi_inc = Path(r"C:\Program Files (x86)\Microsoft SDKs\MPI\Include")
    msmpi_lib = Path(r"C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64")
    has_msmpi_sdk = bool(gcc and msmpi_inc.is_dir() and msmpi_lib.is_dir() and mpiexec)

    wsl_info = _detect_wsl_tools()
    wsl_exe = wsl_info["wsl_exe"]
    # If pre-compiled WSL binaries exist alongside wsl.exe, treat WSL execution as ready
    wsl_seq = bool(wsl_exe and (wsl_info["gcc"] or seq_wsl_bin.is_file()))
    wsl_mpi = bool(wsl_exe and ((wsl_info["mpiexec"] and wsl_info["mpicc"]) or mpi_wsl_bin.is_file()))

    return {
        "sequential_ready": bool(seq_bin or gcc or wsl_seq),
        "mpi_ready": bool((mpi_bin and mpiexec) or (mpicc and mpiexec) or has_msmpi_sdk or wsl_mpi),
        "seq_bin": str(seq_bin) if seq_bin else None,
        "mpi_bin": str(mpi_bin) if mpi_bin else None,
        "seq_wsl_bin": str(seq_wsl_bin) if seq_wsl_bin.is_file() else None,
        "mpi_wsl_bin": str(mpi_wsl_bin) if mpi_wsl_bin.is_file() else None,
        "gcc": gcc,
        "mpicc": mpicc,
        "mpiexec": mpiexec,
        "has_msmpi_sdk": has_msmpi_sdk,
        "wsl_exe": wsl_exe,
        "wsl_seq": wsl_seq,
        "wsl_mpi": wsl_mpi,
        "wsl_openmpi": bool(wsl_info["openmpi"]) or mpi_wsl_bin.is_file(),
    }


def _ensure_sequential_binary(caps: Dict[str, object]) -> Tuple[Path, bool]:
    if caps["seq_bin"] and _is_up_to_date(Path(str(caps["seq_bin"])), SEQ_SRC):
        return Path(str(caps["seq_bin"])), False
    gcc = caps["gcc"]
    if gcc:
        out_bin = REPO_ROOT / "sequential" / ("nbody.exe" if os.name == "nt" else "nbody")
        if not _is_up_to_date(out_bin, SEQ_SRC):
            cmd = [str(gcc), "-O2", str(SEQ_SRC), "-o", str(out_bin), "-lm"]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to compile sequential C module: {proc.stderr.strip()}")
        return out_bin, False
    if caps["wsl_seq"] and caps["wsl_exe"]:
        out_wsl = REPO_ROOT / "sequential" / "nbody_wsl"
        if not _is_up_to_date(out_wsl, SEQ_SRC):
            cmd = [str(caps["wsl_exe"]), "gcc", "-O2", _to_wsl_path(SEQ_SRC), "-o", _to_wsl_path(out_wsl), "-lm"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
            if proc.returncode != 0:
                if out_wsl.is_file():
                    return out_wsl, True
                raise RuntimeError(f"Failed to compile sequential C module in WSL: {proc.stderr.strip()}")
        return out_wsl, True
    if caps["seq_bin"]:
        return Path(str(caps["seq_bin"])), False
    raise RuntimeError("No C compiler (gcc/clang) or WSL gcc found.")


def _ensure_mpi_binary(caps: Dict[str, object]) -> Tuple[Path, bool]:
    if caps["mpi_bin"] and caps["mpiexec"] and _is_up_to_date(Path(str(caps["mpi_bin"])), MPI_SRC):
        return Path(str(caps["mpi_bin"])), False
    out_bin = REPO_ROOT / "mpi" / ("nbody_mpi.exe" if os.name == "nt" else "nbody_mpi")
    if caps["mpicc"] and caps["mpiexec"]:
        if not _is_up_to_date(out_bin, MPI_SRC):
            cmd = [str(caps["mpicc"]), "-O2", str(MPI_SRC), "-o", str(out_bin), "-lm"]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to compile MPI C module: {proc.stderr.strip()}")
        return out_bin, False
    if caps["has_msmpi_sdk"]:
        if not _is_up_to_date(out_bin, MPI_SRC):
            cmd = [
                str(caps["gcc"]),
                "-O2",
                str(MPI_SRC),
                f"-I{r'C:\Program Files (x86)\Microsoft SDKs\MPI\Include'}",
                f"-L{r'C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64'}",
                "-lmsmpi",
                "-o",
                str(out_bin),
                "-lm",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to compile MPI C module with MS-MPI: {proc.stderr.strip()}")
        return out_bin, False
    if caps["wsl_mpi"] and caps["wsl_exe"]:
        out_wsl = REPO_ROOT / "mpi" / "nbody_mpi_wsl"
        if not _is_up_to_date(out_wsl, MPI_SRC):
            cmd = [str(caps["wsl_exe"]), "mpicc", "-O2", _to_wsl_path(MPI_SRC), "-o", _to_wsl_path(out_wsl), "-lm"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
            if proc.returncode != 0:
                if out_wsl.is_file():
                    return out_wsl, True
                raise RuntimeError(f"Failed to compile MPI C module in WSL: {proc.stderr.strip()}")
        return out_wsl, True
    if caps["mpi_bin"] and caps["mpiexec"]:
        return Path(str(caps["mpi_bin"])), False
    raise RuntimeError("No MPI compiler/runtime (mpicc + mpiexec, MinGW + MS-MPI, or WSL MPI) found.")


def run_c_simulation(
    backend: str,
    n: int = 40,
    steps: int = 120,
    dt: float = 0.35,
    num_ranks: int = 4,
    solar: bool = True,
    seed: int = 42,
    include_trace: bool = True,
) -> Tuple[List[SimulationFrame], Optional[float], str]:
    """Execute sequential/nbody_sequential.c or mpi/nbody_mpi.c and return parsed frames & C timing."""
    caps = detect_c_capabilities()
    trace_path: Optional[Path] = None
    if include_trace:
        with tempfile.NamedTemporaryFile("r", suffix=".csv", delete=False, encoding="utf-8") as tmp:
            trace_path = Path(tmp.name)

    try:
        if backend == "sequential":
            exe, use_wsl = _ensure_sequential_binary(caps)
            if use_wsl:
                cmd = [str(caps["wsl_exe"]), _to_wsl_path(exe), str(n), str(steps), str(dt), "--seed", str(seed)]
                if trace_path:
                    cmd.extend(["--trace", _to_wsl_path(trace_path)])
            else:
                cmd = [str(exe), str(n), str(steps), str(dt), "--seed", str(seed)]
                if trace_path:
                    cmd.extend(["--trace", str(trace_path)])
            if solar:
                cmd.append("--solar")
            label = "C SEQUENTIAL (nbody_sequential.c)"
        elif backend == "mpi":
            exe, use_wsl = _ensure_mpi_binary(caps)
            if use_wsl:
                cmd = [str(caps["wsl_exe"]), "mpiexec"]
                if caps.get("wsl_openmpi"):
                    cmd.append("--oversubscribe")
                cmd.extend(["-n", str(max(1, num_ranks)), _to_wsl_path(exe), str(n), str(steps), str(dt), str(seed)])
                if trace_path:
                    cmd.extend(["--trace", _to_wsl_path(trace_path)])
            else:
                mpiexec = caps["mpiexec"]
                if not mpiexec:
                    raise RuntimeError("mpiexec / mpirun not found on this machine.")
                cmd = [str(mpiexec), "-n", str(max(1, num_ranks)), str(exe), str(n), str(steps), str(dt), str(seed)]
                if trace_path:
                    cmd.extend(["--trace", str(trace_path)])
            if solar:
                cmd.append("--solar")
            label = f"C MPI ({num_ranks} RANKS, nbody_mpi.c)"
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=90, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"{label} exited with code {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}")

        elapsed_sec: Optional[float] = None
        m = re.search(r"Elapsed time:\s*([0-9eE.+\-]+)\s*seconds", proc.stdout)
        if m:
            elapsed_sec = float(m.group(1))

        frames: List[SimulationFrame] = []
        if trace_path is not None:
            frames = load_trace_csv(trace_path, softening=8.0e3 if solar else 1.5e4)
            if not frames:
                raise RuntimeError(f"{label} produced an empty trace.")
        return frames, elapsed_sec, label
    finally:
        if trace_path is not None:
            trace_path.unlink(missing_ok=True)


def run_seq_vs_mpi_comparison(
    n: int = 80,
    steps: int = 120,
    dt: float = 0.35,
    num_ranks: int = 4,
    solar: bool = True,
    seed: int = 42,
    sweep: bool = True,
) -> Dict[str, object]:
    """Run BOTH sequential/nbody_sequential.c and mpi/nbody_mpi.c and compare timings & correctness."""
    seq_frames, t_seq, seq_label = run_c_simulation(
        backend="sequential", n=n, steps=steps, dt=dt, num_ranks=1, solar=solar, seed=seed, include_trace=True
    )
    mpi_frames, t_mpi, mpi_label = run_c_simulation(
        backend="mpi", n=n, steps=steps, dt=dt, num_ranks=num_ranks, solar=solar, seed=seed, include_trace=True
    )

    # Pure-compute timings (without CSV disk I/O) for accurate parallel speedup when N is moderate/large
    _, t_seq_compute, _ = run_c_simulation(
        backend="sequential", n=n, steps=steps, dt=dt, num_ranks=1, solar=solar, seed=seed, include_trace=False
    )
    _, t_mpi_compute, _ = run_c_simulation(
        backend="mpi", n=n, steps=steps, dt=dt, num_ranks=num_ranks, solar=solar, seed=seed, include_trace=False
    )

    max_pos_diff = 0.0
    if seq_frames and mpi_frames:
        max_pos_diff = float(np.max(np.abs(seq_frames[-1].pos - mpi_frames[-1].pos)))

    t_seq_val = float(t_seq_compute if t_seq_compute is not None else (t_seq or 0.0))
    t_mpi_val = float(t_mpi_compute if t_mpi_compute is not None else (t_mpi or 0.0))
    speedup = (t_seq_val / t_mpi_val) if (t_seq_val > 0 and t_mpi_val > 0) else 0.0
    efficiency_pct = (speedup / max(1, num_ranks)) * 100.0 if speedup > 0 else 0.0

    sweep_results: List[Dict[str, float]] = []
    if sweep:
        p_candidates = sorted(set([1, 2, 4, num_ranks]))
        for p in p_candidates:
            if p == num_ranks and t_mpi_val > 0:
                t_p = t_mpi_val
            else:
                _, t_p_opt, _ = run_c_simulation(
                    backend="mpi", n=n, steps=steps, dt=dt, num_ranks=p, solar=solar, seed=seed, include_trace=False
                )
                t_p = float(t_p_opt) if t_p_opt is not None else 0.0
            sp = (t_seq_val / t_p) if (t_seq_val > 0 and t_p > 0) else 0.0
            eff = (sp / p) * 100.0 if sp > 0 else 0.0
            sweep_results.append({"p": float(p), "time_sec": t_p, "speedup": sp, "efficiency_pct": eff})

    return {
        "n": n,
        "steps": steps,
        "dt": dt,
        "num_ranks": num_ranks,
        "seq_label": seq_label,
        "mpi_label": mpi_label,
        "t_seq_sec": t_seq_val,
        "t_mpi_sec": t_mpi_val,
        "measured_speedup": speedup,
        "measured_efficiency_pct": efficiency_pct,
        "max_pos_diff": max_pos_diff,
        "seq_frames": seq_frames,
        "mpi_frames": mpi_frames,
        "sweep": sweep_results,
    }


def generate_processor_report(
    n: int = 200,
    steps: int = 100,
    dt: float = 0.35,
    processor_counts: Sequence[int] = (1, 2, 4, 6, 8),
    solar: bool = True,
    seed: int = 42,
) -> Dict[str, object]:
    """Generate a full processor-count scaling report (real C/MPI measurements + analytical models)."""
    p_list = sorted(set(max(1, int(p)) for p in processor_counts))
    c_measured = False
    c_error: Optional[str] = None
    t_seq_val = 0.0
    measured_by_p: Dict[int, float] = {}

    try:
        _, t_seq_opt, _ = run_c_simulation(
            backend="sequential", n=n, steps=steps, dt=dt, num_ranks=1, solar=solar, seed=seed, include_trace=False
        )
        t_seq_val = float(t_seq_opt or 0.0)
        for p in p_list:
            _, t_p_opt, _ = run_c_simulation(
                backend="mpi", n=n, steps=steps, dt=dt, num_ranks=p, solar=solar, seed=seed, include_trace=False
            )
            if t_p_opt is not None:
                measured_by_p[p] = float(t_p_opt)
        c_measured = t_seq_val > 0 and len(measured_by_p) == len(p_list)
    except Exception as exc:
        c_error = str(exc)

    # Analytical baseline time (ms) if C/MPI is unavailable
    est_base_ms = max(0.2, (n * n * steps) * 2.5e-5)
    rows: List[Dict[str, object]] = []
    for p in p_list:
        part = compute_rank_partition(n, p)
        m = estimate_parallel_metrics(n, p, t_seq_val * 1000.0 if c_measured else est_base_ms)
        t_mpi = measured_by_p.get(p)
        if c_measured and t_mpi and t_mpi > 0:
            meas_speedup = t_seq_val / t_mpi
            meas_eff = (meas_speedup / p) * 100.0
            overhead_ms = (p * t_mpi - t_seq_val) * 1000.0
            karp_flatt = ((1.0 / meas_speedup - 1.0 / p) / (1.0 - 1.0 / p)) if (p > 1 and meas_speedup > 0) else 0.0
        else:
            meas_speedup = None
            meas_eff = None
            overhead_ms = None
            karp_flatt = None

        max_b = max(part.counts) if part.counts else 0
        min_b = min(part.counts) if part.counts else 0

        if p == 1:
            obs = "Baseline single-process execution (no parallel speedup)."
        elif meas_speedup is not None:
            if meas_speedup < 1.0:
                obs = "MPI_Bcast + Gatherv + process startup overhead exceeds O(N^2) compute gain at this N."
            elif meas_eff is not None and meas_eff >= 70.0:
                obs = "Strong scaling: high parallel efficiency with balanced body partition."
            else:
                obs = "Speedup increasing, but collective MPI communication lowers per-core efficiency."
        else:
            obs = (
                "Balanced workload; MPI sync scales as O(log P)."
                if float(m["imbalance_pct"]) < 5.0
                else f"Remainder bodies create {m['imbalance_pct']:.1f}% load imbalance."
            )

        rows.append(
            {
                "p": p,
                "bodies_range": f"{min_b}-{max_b}" if min_b != max_b else str(max_b),
                "pair_evals_per_rank": max_b * max(0, n - 1),
                "imbalance_pct": round(float(m["imbalance_pct"]), 2),
                "cross_comm_pct": round(float(m["cross_pair_pct"]), 1),
                "t_seq_ms": round(t_seq_val * 1000.0, 3) if c_measured else None,
                "t_mpi_ms": round(t_mpi * 1000.0, 3) if t_mpi is not None else None,
                "measured_speedup": round(meas_speedup, 3) if meas_speedup is not None else None,
                "measured_efficiency_pct": round(meas_eff, 1) if meas_eff is not None else None,
                "overhead_ms": round(overhead_ms, 3) if overhead_ms is not None else None,
                "karp_flatt_s": round(karp_flatt, 4) if karp_flatt is not None else None,
                "amdahl_speedup": round(float(m["amdahl_speedup"]), 3),
                "amdahl_efficiency_pct": round(float(m["amdahl_speedup"]) / p * 100.0, 1),
                "gustafson_speedup": round(float(m["gustafson_speedup"]), 3),
                "openmp_speedup": round(float(m["openmp_speedup"]), 3),
                "mpi_model_speedup": round(float(m["effective_speedup"]), 3),
                "mpi_model_efficiency_pct": round(float(m["efficiency_pct"]), 1),
                "observation": obs,
            }
        )

    return {
        "n": n,
        "steps": steps,
        "dt": dt,
        "c_measured": c_measured,
        "c_error": c_error,
        "t_seq_ms": round(t_seq_val * 1000.0, 3) if c_measured else None,
        "rows": rows,
    }


def format_report_markdown(report: Dict[str, object]) -> str:
    lines = [
        "# Parallel N-Body Processor Scaling Report",
        "",
        f"- **Bodies (N):** {report['n']}  |  **Steps:** {report['steps']}  |  **dt:** {report['dt']}",
        f"- **Source:** {'Real C Sequential & C MPI Binaries' if report['c_measured'] else 'Analytical Scaling Model'}",
    ]
    if report.get("t_seq_ms") is not None:
        lines.append(f"- **Sequential Baseline Time ($T_{{seq}}$):** {report['t_seq_ms']} ms")
    lines.extend(
        [
            "",
            "| P | Bodies/Core | Imbalance | Cross-Rank Comm | T_mpi (ms) | Measured Speedup | Measured Eff % | Amdahl S (Eff %) | Gustafson S | Observation |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in report["rows"]:  # type: ignore[attr-defined]
        t_mpi = f"{r['t_mpi_ms']}" if r["t_mpi_ms"] is not None else "--"
        m_sp = f"{r['measured_speedup']}x" if r["measured_speedup"] is not None else "--"
        m_ef = f"{r['measured_efficiency_pct']}%" if r["measured_efficiency_pct"] is not None else "--"
        lines.append(
            f"| {r['p']} | {r['bodies_range']} | {r['imbalance_pct']}% | {r['cross_comm_pct']}% | "
            f"{t_mpi} | {m_sp} | {m_ef} | {r['amdahl_speedup']}x ({r['amdahl_efficiency_pct']}%) | "
            f"{r['gustafson_speedup']}x | {r['observation']} |"
        )
    return "\n".join(lines) + "\n"


def format_report_csv(report: Dict[str, object]) -> str:
    buf = io.StringIO()
    rows: List[Dict[str, object]] = report["rows"]  # type: ignore[assignment]
    if not rows:
        return ""
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()
