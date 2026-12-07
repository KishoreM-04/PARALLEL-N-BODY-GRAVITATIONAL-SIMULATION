"""Lightweight HTTP + JSON server for the interactive 3D N-Body Web Simulation Studio.

Serves visualization/static/index.html and exposes JSON endpoints backed by
visualization/physics_engine.py for preset generation, server-side stepping,
parallel scaling telemetry, and CSV trace loading.
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
from typing import Any, Dict, List, Optional
import webbrowser

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visualization.c_runner import (
    detect_c_capabilities,
    format_report_csv,
    format_report_markdown,
    generate_processor_report,
    run_c_simulation,
    run_seq_vs_mpi_comparison,
)
from visualization.system_monitor import SystemTelemetryMonitor
from visualization.physics_engine import (
    G_CONST,
    PRESETS,
    NBodySimulation,
    SimulationFrame,
    classify_body_archetypes,
    compute_rank_partition,
    estimate_parallel_metrics,
    load_trace_csv,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _frame_to_dict(
    frame: SimulationFrame,
    num_ranks: int,
    partition_mode: str = "spatial",
    sim: Optional[NBodySimulation] = None,
    preset: str = "orbital_system",
) -> Dict[str, Any]:
    n = int(frame.mass.shape[0])
    metrics = estimate_parallel_metrics(n, num_ranks, frame.step_compute_ms)
    archetypes = classify_body_archetypes(preset, frame.mass)
    well_grid: Optional[List[List[float]]] = None
    if sim is not None:
        _, _, _, _, phi_norm = sim.compute_spacetime_grid(9.5e5, grid_size=19)
        well_grid = np.round(phi_norm, 3).tolist()
    return {
        "step": frame.step,
        "sim_time": frame.sim_time,
        "n": n,
        "num_ranks": num_ranks,
        "preset": preset,
        "partition_mode": partition_mode,
        "mass": frame.mass.tolist(),
        "pos": frame.pos.tolist(),
        "vel": frame.vel.tolist(),
        "acc": frame.acc.tolist(),
        "rank_ids": frame.rank_ids.tolist(),
        "archetypes": [a[0] for a in archetypes],
        "archetype_names": [a[1] for a in archetypes],
        "kinetic_energy": frame.kinetic_energy,
        "potential_energy": frame.potential_energy,
        "total_energy": frame.total_energy,
        "step_compute_ms": frame.step_compute_ms,
        "top_links": [[int(i), int(j), float(w)] for i, j, w in frame.top_links],
        "gravity_well": well_grid,
        "parallel": metrics,
    }


class SimulationStateManager:
    """Thread-safe holder for the active simulation or loaded C/MPI trace."""

    def __init__(self, preset: str = "orbital_system", n: Optional[int] = None, ranks: int = 4) -> None:
        self._lock = threading.Lock()
        init_n = int(n if n is not None else PRESETS[preset]["default_n"])
        self.sim = NBodySimulation(n=init_n, preset=preset, num_ranks=ranks)
        self.trace_frames: Optional[List[SimulationFrame]] = None
        self.trace_label: Optional[str] = None
        self.trace_elapsed_sec: Optional[float] = None
        self.comparison_summary: Optional[Dict[str, Any]] = None
        self.trace_idx = 0
        self.hw_monitor = SystemTelemetryMonitor()
        self.current_frame = self.sim.snapshot_frame()

    def get_init_payload(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "g_const": G_CONST,
                "presets": PRESETS,
                "active_preset": self.sim.preset,
                "dt": self.sim.dt,
                "softening": self.sim.softening,
                "trace_mode": self.trace_frames is not None,
                "trace_label": self.trace_label,
                "trace_elapsed_sec": self.trace_elapsed_sec,
                "trace_length": len(self.trace_frames) if self.trace_frames else 0,
                "comparison": self.comparison_summary,
                "c_capabilities": detect_c_capabilities(),
                "hardware": self.hw_monitor.snapshot(min_interval_sec=0.0),
                "frame": _frame_to_dict(
                    self.current_frame, self.sim.num_ranks, self.sim.partition_mode, self.sim, self.sim.preset
                ),
            }

    def reset(self, preset: Optional[str], n: Optional[int], dt: Optional[float], ranks: Optional[int]) -> Dict[str, Any]:
        with self._lock:
            self.trace_frames = None
            self.trace_label = None
            self.trace_elapsed_sec = None
            self.comparison_summary = None
            self.trace_idx = 0
            self.current_frame = self.sim.reset(n=n, preset=preset, dt=dt, num_ranks=ranks)
            return {
                "dt": self.sim.dt,
                "softening": self.sim.softening,
                "active_preset": self.sim.preset,
                "trace_mode": False,
                "frame": _frame_to_dict(
                    self.current_frame, self.sim.num_ranks, self.sim.partition_mode, self.sim, self.sim.preset
                ),
            }

    def step(self, substeps: int = 1) -> Dict[str, Any]:
        with self._lock:
            if self.trace_frames:
                self.trace_idx = (self.trace_idx + 1) % len(self.trace_frames)
                self.current_frame = self.trace_frames[self.trace_idx]
                return _frame_to_dict(
                    self.current_frame, self.sim.num_ranks, self.sim.partition_mode, None, self.sim.preset
                )
            self.current_frame = self.sim.step(substeps=substeps)
            return _frame_to_dict(
                self.current_frame, self.sim.num_ranks, self.sim.partition_mode, self.sim, self.sim.preset
            )

    def update_params(
        self, ranks: Optional[int], dt: Optional[float], partition_mode: Optional[str] = None
    ) -> Dict[str, Any]:
        with self._lock:
            if partition_mode is not None:
                self.sim.set_partition_mode(partition_mode)
            if ranks is not None:
                self.sim.set_num_ranks(ranks)
            if dt is not None:
                self.sim.dt = float(dt)
            if self.trace_frames is None:
                self.current_frame = self.sim.snapshot_frame()
            return _frame_to_dict(
                self.current_frame,
                self.sim.num_ranks,
                self.sim.partition_mode,
                self.sim if self.trace_frames is None else None,
                self.sim.preset,
            )

    def run_c_backend(self, backend: str, n: int, steps: int, dt: float, ranks: int, solar: bool) -> Dict[str, Any]:
        frames, elapsed, label = run_c_simulation(
            backend=backend,
            n=n,
            steps=steps,
            dt=dt,
            num_ranks=ranks,
            solar=solar,
        )
        with self._lock:
            self.trace_frames = frames
            self.trace_label = label
            self.trace_elapsed_sec = elapsed
            self.comparison_summary = None
            self.trace_idx = 0
            self.current_frame = frames[0]
            self.sim.preset = "orbital_system" if solar else "c_random_cloud"
            self.sim.n = int(self.current_frame.mass.shape[0])
            self.sim.set_num_ranks(max(1, int(self.current_frame.rank_ids.max()) + 1))
            return {
                "trace_mode": True,
                "trace_length": len(frames),
                "trace_label": label,
                "trace_elapsed_sec": elapsed,
                "frame": _frame_to_dict(self.current_frame, self.sim.num_ranks, "block", None, self.sim.preset),
            }

    def run_c_compare(self, n: int, steps: int, dt: float, ranks: int, solar: bool) -> Dict[str, Any]:
        cmp_res = run_seq_vs_mpi_comparison(
            n=n,
            steps=steps,
            dt=dt,
            num_ranks=ranks,
            solar=solar,
            sweep=True,
        )
        with self._lock:
            self.trace_frames = cmp_res["mpi_frames"]  # type: ignore[assignment]
            self.trace_label = f"C SEQ ({cmp_res['t_seq_sec']:.4f}s) vs C MPI P={ranks} ({cmp_res['t_mpi_sec']:.4f}s)"
            self.trace_elapsed_sec = float(cmp_res["t_mpi_sec"])
            self.trace_idx = 0
            self.current_frame = self.trace_frames[0]
            self.sim.preset = "orbital_system" if solar else "c_random_cloud"
            self.sim.n = int(self.current_frame.mass.shape[0])
            self.sim.set_num_ranks(max(1, int(self.current_frame.rank_ids.max()) + 1))
            self.comparison_summary = {
                "t_seq_sec": cmp_res["t_seq_sec"],
                "t_mpi_sec": cmp_res["t_mpi_sec"],
                "measured_speedup": cmp_res["measured_speedup"],
                "measured_efficiency_pct": cmp_res["measured_efficiency_pct"],
                "max_pos_diff": cmp_res["max_pos_diff"],
                "sweep": cmp_res["sweep"],
            }
            return {
                "trace_mode": True,
                "trace_length": len(self.trace_frames),
                "trace_label": self.trace_label,
                "comparison": self.comparison_summary,
                "frame": _frame_to_dict(self.current_frame, self.sim.num_ranks, "block", None, self.sim.preset),
            }

    def build_processor_report(
        self, n: int, steps: int, dt: float, processor_counts: List[int], solar: bool
    ) -> Dict[str, Any]:
        rep = generate_processor_report(
            n=n,
            steps=steps,
            dt=dt,
            processor_counts=processor_counts or [1, 2, 4, 6, 8],
            solar=solar,
        )
        rep["markdown"] = format_report_markdown(rep)
        rep["csv"] = format_report_csv(rep)
        return rep

    def load_csv_text(self, csv_text: str) -> Dict[str, Any]:
        with self._lock:
            with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tmp:
                tmp.write(csv_text)
                tmp_path = Path(tmp.name)
            try:
                frames = load_trace_csv(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)
            if not frames:
                raise ValueError("CSV trace contained no rows.")
            self.trace_frames = frames
            self.trace_label = "EXTERNAL CSV TRACE"
            self.trace_elapsed_sec = None
            self.trace_idx = 0
            self.current_frame = frames[0]
            ranks = max(1, int(self.current_frame.rank_ids.max()) + 1)
            self.sim.n = int(self.current_frame.mass.shape[0])
            self.sim.set_num_ranks(ranks)
            return {
                "trace_mode": True,
                "trace_length": len(frames),
                "frame": _frame_to_dict(self.current_frame, self.sim.num_ranks, "block", None, self.sim.preset),
            }

    def compute_metrics(self, n: int, ranks: int, serial_ms: float) -> Dict[str, Any]:
        part = compute_rank_partition(n, ranks)
        curve = []
        for p in range(1, 17):
            m = estimate_parallel_metrics(n, p, serial_ms)
            curve.append(
                {
                    "p": p,
                    "amdahl": m["amdahl_speedup"],
                    "gustafson": m["gustafson_speedup"],
                    "openmp": m["openmp_speedup"],
                    "effective": m["effective_speedup"],
                    "efficiency": m["efficiency_pct"],
                }
            )
        return {
            "active": estimate_parallel_metrics(n, ranks, serial_ms),
            "counts": part.counts,
            "curve": curve,
        }


def make_handler(manager: SimulationStateManager):
    class StudioHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

        def log_message(self, format: str, *args) -> None:
            # Keep console output clean
            return

        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/api/init":
                self._send_json(manager.get_init_payload())
                return
            if self.path == "/api/hardware":
                self._send_json(manager.hw_monitor.snapshot(min_interval_sec=0.35))
                return
            if self.path == "/" or self.path == "":
                self.path = "/index.html"
            super().do_GET()

        def do_POST(self) -> None:
            try:
                data = self._read_json()
                if self.path == "/api/reset":
                    resp = manager.reset(
                        preset=data.get("preset"),
                        n=data.get("n"),
                        dt=data.get("dt"),
                        ranks=data.get("ranks"),
                    )
                    self._send_json(resp)
                elif self.path == "/api/step":
                    resp = manager.step(substeps=int(data.get("substeps", 1)))
                    self._send_json(resp)
                elif self.path == "/api/params":
                    resp = manager.update_params(
                        ranks=data.get("ranks"),
                        dt=data.get("dt"),
                        partition_mode=data.get("partition_mode"),
                    )
                    self._send_json(resp)
                elif self.path == "/api/metrics":
                    resp = manager.compute_metrics(
                        n=int(data.get("n", 60)),
                        ranks=int(data.get("ranks", 4)),
                        serial_ms=float(data.get("serial_ms", 1.0)),
                    )
                    self._send_json(resp)
                elif self.path == "/api/run_c":
                    resp = manager.run_c_backend(
                        backend=str(data.get("backend", "sequential")),
                        n=int(data.get("n", 40)),
                        steps=int(data.get("steps", 120)),
                        dt=float(data.get("dt", 0.35)),
                        ranks=int(data.get("ranks", 4)),
                        solar=bool(data.get("solar", True)),
                    )
                    self._send_json(resp)
                elif self.path == "/api/compare_c":
                    resp = manager.run_c_compare(
                        n=int(data.get("n", 80)),
                        steps=int(data.get("steps", 120)),
                        dt=float(data.get("dt", 0.35)),
                        ranks=int(data.get("ranks", 4)),
                        solar=bool(data.get("solar", True)),
                    )
                    self._send_json(resp)
                elif self.path == "/api/report":
                    resp = manager.build_processor_report(
                        n=int(data.get("n", 200)),
                        steps=int(data.get("steps", 100)),
                        dt=float(data.get("dt", 0.35)),
                        processor_counts=[int(x) for x in data.get("processors", [1, 2, 4, 6, 8])],
                        solar=bool(data.get("solar", True)),
                    )
                    self._send_json(resp)
                elif self.path == "/api/load_csv":
                    resp = manager.load_csv_text(str(data.get("csv", "")))
                    self._send_json(resp)
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return StudioHandler


def _detect_lan_ip() -> Optional[str]:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 3D N-Body Web Simulation Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 for phone/tablet LAN access)")
    parser.add_argument("--port", type=int, default=8050, help="Bind port")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="orbital_system")
    parser.add_argument("-n", "--bodies", type=int, default=None)
    parser.add_argument("-p", "--ranks", type=int, default=4)
    parser.add_argument("--engine", choices=["python", "sequential", "mpi"], default="python")
    parser.add_argument("--trace", type=str, default=None, help="Optional CSV trace file to preload")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    manager = SimulationStateManager(preset=args.preset, n=args.bodies, ranks=args.ranks)
    if args.engine in ("sequential", "mpi") and not args.trace:
        n_val = int(args.bodies if args.bodies is not None else PRESETS[args.preset]["default_n"])
        dt_val = float(PRESETS[args.preset]["default_dt"])
        manager.run_c_backend(
            backend=args.engine,
            n=n_val,
            steps=120,
            dt=dt_val,
            ranks=args.ranks,
            solar=(args.preset == "orbital_system"),
        )
    elif args.trace:
        manager.load_csv_text(Path(args.trace).read_text(encoding="utf-8"))

    class _ReusableServer(ThreadingHTTPServer):
        allow_reuse_address = True

    server = None
    bound_port = args.port
    for cand_port in range(args.port, args.port + 11):
        try:
            server = _ReusableServer((args.host, cand_port), make_handler(manager))
            bound_port = cand_port
            break
        except OSError:
            continue
    if server is None:
        server = _ReusableServer((args.host, 0), make_handler(manager))
        bound_port = server.server_address[1]

    local_url = f"http://127.0.0.1:{bound_port}" if args.host == "0.0.0.0" else f"http://{args.host}:{bound_port}"
    print(f"Parallel N-Body 3D Web Studio running at {local_url}")
    if args.host == "0.0.0.0":
        lan_ip = _detect_lan_ip()
        if lan_ip:
            print(f"Open on mobile / tablet (same Wi-Fi): http://{lan_ip}:{bound_port}")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(local_url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Web Studio.")
        server.server_close()


if __name__ == "__main__":
    main()
