"""High-level interactive Matplotlib visualization studio for Parallel N-Body Simulations.

Features:
- Deep-space observatory aesthetic with gravitationally warped spacetime lattice & potential well glow
- Luminous multi-layer bodies with diffraction flares on massive cores & tapered orbital trails
- Parallel Computing visual overlays:
  - Spatial / MPI Block domain decomposition with rank territory hulls & MPI collective arcs
  - Intra-rank (local) vs Cross-rank (MPI_Bcast-dependent) gravitational force links
  - Per-rank Compute vs MPI Sync stacked workload bars
  - Sequential vs OpenMP (shared-memory) vs MPI (distributed) scaling comparison
- Switchable 2D and 3D interactive viewports + full widget control dock + PNG/CSV export
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import sys
from typing import Deque, Dict, List, Optional, Tuple, Union

import matplotlib
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visualization.c_runner import (
    format_report_csv,
    format_report_markdown,
    generate_processor_report,
    run_c_simulation,
    run_seq_vs_mpi_comparison,
)
from visualization.physics_engine import (
    PRESETS,
    NBodySimulation,
    SimulationFrame,
    classify_body_archetypes,
    estimate_parallel_metrics,
    load_trace_csv,
    save_trace_csv,
)
from visualization.planet_sprites import get_planet_sprite
from visualization.system_monitor import SystemTelemetryMonitor

# Deep Space Observatory + Neon Parallel Rank Palette
BG_CANVAS = "#050812"
BG_PANEL = "#0B1121"
BG_WIDGET = "#131C32"
BORDER_COLOR = "#1E293B"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACCENT_CYAN = "#38BDF8"
ACCENT_GOLD = "#FBBF24"
ACCENT_MAGENTA = "#F472B6"
ACCENT_EMERALD = "#34D399"
ACCENT_VIOLET = "#A78BFA"

RANK_COLORS = [
    "#38BDF8",  # Rank 0 - Sky Cyan
    "#F472B6",  # Rank 1 - Neon Pink
    "#34D399",  # Rank 2 - Emerald
    "#FBBF24",  # Rank 3 - Amber Gold
    "#A78BFA",  # Rank 4 - Violet
    "#FB7185",  # Rank 5 - Coral Rose
    "#2DD4BF",  # Rank 6 - Teal
    "#F97316",  # Rank 7 - Solar Orange
    "#60A5FA",
    "#C084FC",
    "#4ADE80",
    "#FACC15",
    "#E879F9",
    "#22D3EE",
    "#FB923C",
    "#818CF8",
]


class NBodyMatplotlibStudio:
    """Interactive Matplotlib application for observing and controlling parallel N-body runs."""

    def __init__(
        self,
        preset: str = "orbital_system",
        n: Optional[int] = None,
        num_ranks: int = 4,
        dt: Optional[float] = None,
        partition_mode: str = "spatial",
        trace_frames: Optional[List[SimulationFrame]] = None,
        engine_label: Optional[str] = None,
        comparison: Optional[Dict[str, object]] = None,
        headless: bool = False,
    ) -> None:
        if headless:
            matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        from matplotlib.collections import LineCollection
        from matplotlib.colors import LinearSegmentedColormap, to_rgba
        from matplotlib.offsetbox import AnnotationBbox, OffsetImage
        from matplotlib.patches import Circle, Polygon
        from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider
        from mpl_toolkits.mplot3d.art3d import Line3DCollection

        self.plt = plt
        self.FuncAnimation = FuncAnimation
        self.LineCollection = LineCollection
        self.Line3DCollection = Line3DCollection
        self.AnnotationBbox = AnnotationBbox
        self.OffsetImage = OffsetImage
        self.Circle = Circle
        self.Polygon = Polygon
        self.to_rgba = to_rgba
        self.Button = Button
        self.CheckButtons = CheckButtons
        self.RadioButtons = RadioButtons
        self.Slider = Slider

        self.gravity_cmap = LinearSegmentedColormap.from_list(
            "deep_gravity",
            ["#050812", "#081229", "#0F1E46", "#271C5E", "#5B21B6"],
        )

        self.headless = headless
        self.trace_frames = trace_frames
        self.engine_label = engine_label
        self.comparison = comparison
        self.trace_idx = 0

        init_n = int(n if n is not None else PRESETS[preset]["default_n"])
        self.sim = NBodySimulation(n=init_n, preset=preset, dt=dt, num_ranks=num_ranks)
        self.sim.set_partition_mode(partition_mode)

        # Interactive states
        self.playing = True
        self.is_3d = False
        self.color_mode = "MPI Rank"
        self.show_trails = True
        self.show_forces = False
        self.show_links = True
        self.show_potential = True
        self.substeps = 1
        self.trail_len = 28
        self.view_extent = 9.5e5
        self.expanded_panel: Optional[str] = None
        self.hw_monitor = SystemTelemetryMonitor()

        # History buffers
        self.trail_history: Deque[np.ndarray] = deque(maxlen=self.trail_len)
        self.step_history: Deque[int] = deque(maxlen=160)
        self.ke_history: Deque[float] = deque(maxlen=160)
        self.pe_history: Deque[float] = deque(maxlen=160)
        self.te_history: Deque[float] = deque(maxlen=160)
        self.recorded_frames: List[SimulationFrame] = []
        self.initial_energy: Optional[float] = None

        if self.trace_frames:
            first_frame = self.trace_frames[0]
            self.sim.n = first_frame.mass.shape[0]
            self.sim.num_ranks = int(np.max(first_frame.rank_ids)) + 1
            self.current_frame = first_frame
            self.view_extent = max(1.0e5, float(np.max(np.abs(first_frame.pos)) * 1.35))
        else:
            self.current_frame = self.sim.snapshot_frame()

        self.initial_energy = self.current_frame.total_energy
        self._record_frame_history(self.current_frame)

        # Deterministic background starfield
        star_rng = np.random.default_rng(11)
        self.bg_stars_xy = star_rng.uniform(-1.0, 1.0, size=(170, 2))
        self.bg_stars_size = star_rng.uniform(1.5, 10.0, size=170)
        self.bg_stars_alpha = star_rng.uniform(0.10, 0.45, size=170)

        self._build_figure()
        self._render_frame()

    def _record_frame_history(self, frame: SimulationFrame) -> None:
        self.trail_history.append(frame.pos.copy())
        self.step_history.append(frame.step)
        self.ke_history.append(frame.kinetic_energy)
        self.pe_history.append(abs(frame.potential_energy))
        self.te_history.append(frame.total_energy)
        if self.initial_energy is None:
            self.initial_energy = frame.total_energy
        if len(self.recorded_frames) < 400:
            self.recorded_frames.append(frame)

    def _clear_history(self) -> None:
        self.trail_history.clear()
        self.step_history.clear()
        self.ke_history.clear()
        self.pe_history.clear()
        self.te_history.clear()
        self.recorded_frames.clear()
        self.initial_energy = None

    @staticmethod
    def _detect_responsive_figsize(headless: bool) -> Tuple[Tuple[float, float], int]:
        """Choose figure size & DPI so the studio fits small laptops up to 4K monitors."""
        if headless:
            return (16.2, 9.5), 105
        try:
            import tkinter as tk

            root = tk.Tk()
            root.withdraw()
            sw = root.winfo_screenwidth()
            sh = root.winfo_screenheight()
            root.destroy()
            dpi = 100
            max_w = max(10.5, min(16.2, (sw * 0.90) / dpi))
            max_h = max(6.4, min(9.5, (sh * 0.86) / dpi))
            # Maintain aspect ratio close to 16:9.4
            aspect = 16.2 / 9.5
            if max_w / max_h > aspect:
                max_w = max_h * aspect
            else:
                max_h = max_w / aspect
            return (round(max_w, 2), round(max_h, 2)), dpi
        except Exception:
            return (13.6, 8.0), 100

    def _build_figure(self) -> None:
        plt = self.plt
        figsize, dpi = self._detect_responsive_figsize(self.headless)
        font_scale = min(1.0, figsize[0] / 16.2)
        plt.rcParams.update(
            {
                "figure.facecolor": BG_CANVAS,
                "axes.facecolor": BG_PANEL,
                "axes.edgecolor": BORDER_COLOR,
                "axes.labelcolor": TEXT_MUTED,
                "xtick.color": TEXT_MUTED,
                "ytick.color": TEXT_MUTED,
                "text.color": TEXT_PRIMARY,
                "font.family": "sans-serif",
                "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial", "Helvetica"],
                "font.size": round(9.0 * max(0.85, font_scale), 1),
            }
        )

        self.fig = plt.figure(figsize=figsize, dpi=dpi)
        try:
            self.fig.canvas.manager.set_window_title("Parallel N-Body Gravitational Simulation Studio")
        except Exception:
            pass

        self.title_text = self.fig.text(
            0.02,
            0.962,
            "PARALLEL N-BODY GRAVITATIONAL SIMULATION  //  OPENMP & MPI OBSERVATORY",
            fontsize=round(13.5 * max(0.82, font_scale), 1),
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
        self.subtitle_text = self.fig.text(
            0.02,
            0.934,
            "",
            fontsize=round(9.3 * max(0.82, font_scale), 1),
            color=ACCENT_CYAN,
        )

        # Left Main Space Viewport
        self.main_rect = [0.045, 0.275, 0.540, 0.615]
        self.ax_main = self.fig.add_axes(self.main_rect, facecolor=BG_CANVAS)

        # Right Telemetry Stack (4 clickable panels)
        self._panel_rects = {
            "energy": [0.635, 0.788, 0.345, 0.112],
            "ranks": [0.635, 0.618, 0.345, 0.112],
            "scaling": [0.635, 0.448, 0.345, 0.112],
            "hardware": [0.635, 0.252, 0.345, 0.112],
        }
        self.ax_energy = self.fig.add_axes(self._panel_rects["energy"], facecolor=BG_PANEL)
        self.ax_ranks = self.fig.add_axes(self._panel_rects["ranks"], facecolor=BG_PANEL)
        self.ax_scaling = self.fig.add_axes(self._panel_rects["scaling"], facecolor=BG_PANEL)
        self.ax_hw = self.fig.add_axes(self._panel_rects["hardware"], facecolor=BG_PANEL)
        self.ax_detail_box = self.fig.add_axes([0.635, 0.255, 0.345, 0.235], facecolor=BG_WIDGET)
        self.ax_detail_box.set_xticks([])
        self.ax_detail_box.set_yticks([])
        self.ax_detail_box.set_visible(False)

        self.fig.canvas.mpl_connect("button_press_event", self._on_panel_click)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key_press)

        # Bottom Control Dock
        ctrl_bg = self.fig.add_axes([0.02, 0.015, 0.96, 0.195], facecolor=BG_PANEL)
        ctrl_bg.set_xticks([])
        ctrl_bg.set_yticks([])
        for spine in ctrl_bg.spines.values():
            spine.set_edgecolor(BORDER_COLOR)
            spine.set_linewidth(1.2)

        self._build_widgets()

    def _build_widgets(self) -> None:
        btn_specs = [
            ("btn_play", [0.025, 0.15, 0.052, 0.042], "Pause" if self.playing else "Play", self._on_toggle_play),
            ("btn_step", [0.081, 0.15, 0.044, 0.042], "Step", self._on_step_once),
            ("btn_reset", [0.129, 0.15, 0.048, 0.042], "Reset", self._on_reset),
            ("btn_dim", [0.181, 0.15, 0.052, 0.042], "3D View", self._on_toggle_3d),
            ("btn_mode", [0.237, 0.15, 0.072, 0.042], "Mode: Parallel", self._on_toggle_proc_mode),
            ("btn_part", [0.313, 0.15, 0.068, 0.042], f"Part: {self.sim.partition_mode.title()}", self._on_toggle_partition),
            ("btn_cmp", [0.385, 0.15, 0.064, 0.042], "Seq vs MPI", self._on_compare_seq_mpi),
            ("btn_rep", [0.453, 0.15, 0.046, 0.042], "Report", self._on_generate_report),
            ("btn_png", [0.503, 0.15, 0.036, 0.042], "PNG", self._on_save_png),
        ]
        self.widgets: Dict[str, object] = {}
        for key, rect, label, cb in btn_specs:
            ax_b = self.fig.add_axes(rect, facecolor=BG_WIDGET)
            btn = self.Button(ax_b, label, color=BG_WIDGET, hovercolor="#1E293B")
            btn.label.set_color(TEXT_PRIMARY)
            btn.label.set_fontsize(8.0)
            btn.label.set_fontweight("bold")
            btn.on_clicked(cb)
            self.widgets[key] = btn

        slider_specs = [
            ("sl_n", [0.088, 0.105, 0.235, 0.022], "Bodies N", 10, 220, self.sim.n, 2),
            ("sl_p", [0.088, 0.070, 0.235, 0.022], "Ranks P", 1, 16, self.sim.num_ranks, 1),
            ("sl_dt", [0.088, 0.035, 0.235, 0.022], "Step dt", 0.05, 2.0, self.sim.dt, 0.05),
            ("sl_spd", [0.435, 0.035, 0.082, 0.022], "Speed", 1, 6, self.substeps, 1),
        ]
        for key, rect, label, vmin, vmax, vinit, vstep in slider_specs:
            ax_s = self.fig.add_axes(rect, facecolor=BG_WIDGET)
            sl = self.Slider(ax_s, label, vmin, vmax, valinit=vinit, valstep=vstep, color=ACCENT_CYAN)
            sl.label.set_color(TEXT_MUTED)
            sl.label.set_fontsize(8.5)
            if key == "sl_spd":
                sl.label.set_position((-0.12, 0.5))
            sl.valtext.set_color(TEXT_PRIMARY)
            sl.valtext.set_fontsize(8.5)
            self.widgets[key] = sl

        self.widgets["sl_n"].on_changed(self._on_n_changed)
        self.widgets["sl_p"].on_changed(self._on_ranks_changed)
        self.widgets["sl_dt"].on_changed(self._on_dt_changed)
        self.widgets["sl_spd"].on_changed(self._on_speed_changed)

        ax_preset = self.fig.add_axes([0.545, 0.028, 0.160, 0.165], facecolor=BG_WIDGET)
        ax_preset.set_title("Scenario Preset", fontsize=8.5, color=ACCENT_CYAN, pad=3)
        preset_keys = list(PRESETS.keys())
        preset_labels = [str(PRESETS[k]["label"]) for k in preset_keys]
        active_idx = preset_keys.index(self.sim.preset)
        rb_preset = self.RadioButtons(ax_preset, preset_labels, active=active_idx, activecolor=ACCENT_CYAN)
        for lbl in rb_preset.labels:
            lbl.set_color(TEXT_PRIMARY)
            lbl.set_fontsize(8)
        rb_preset.on_clicked(self._on_preset_changed)
        self.widgets["rb_preset"] = rb_preset

        ax_color = self.fig.add_axes([0.718, 0.028, 0.112, 0.165], facecolor=BG_WIDGET)
        ax_color.set_title("Color Mapping", fontsize=8.5, color=ACCENT_CYAN, pad=3)
        rb_color = self.RadioButtons(
            ax_color, ["MPI Rank", "Speed", "Force"], active=0, activecolor=ACCENT_MAGENTA
        )
        for lbl in rb_color.labels:
            lbl.set_color(TEXT_PRIMARY)
            lbl.set_fontsize(8)
        rb_color.on_clicked(self._on_color_changed)
        self.widgets["rb_color"] = rb_color

        ax_chk = self.fig.add_axes([0.842, 0.028, 0.128, 0.165], facecolor=BG_WIDGET)
        ax_chk.set_title("Physics & Parallel", fontsize=8.5, color=ACCENT_CYAN, pad=3)
        chk = self.CheckButtons(
            ax_chk,
            ["Trails", "Force Vectors", "Gravity Links", "Spacetime Grid"],
            [self.show_trails, self.show_forces, self.show_links, self.show_potential],
        )
        for lbl in chk.labels:
            lbl.set_color(TEXT_PRIMARY)
            lbl.set_fontsize(8)
        chk.on_clicked(self._on_overlay_toggled)
        self.widgets["chk_overlays"] = chk

    # --- Widget Callbacks ---
    def _on_panel_click(self, event) -> None:
        clicked: Optional[str] = None
        if event.inaxes is self.ax_energy:
            clicked = "energy"
        elif event.inaxes is self.ax_ranks:
            clicked = "ranks"
        elif event.inaxes is self.ax_scaling:
            clicked = "scaling"
        elif event.inaxes is self.ax_hw:
            clicked = "hardware"
        if clicked is None:
            return
        self.expanded_panel = None if self.expanded_panel == clicked else clicked
        self._apply_panel_layout()
        self._render_frame()
        self.fig.canvas.draw_idle()

    def _on_key_press(self, event) -> None:
        if event.key == "escape" and self.expanded_panel is not None:
            self.expanded_panel = None
            self._apply_panel_layout()
            self._render_frame()
            self.fig.canvas.draw_idle()

    def _apply_panel_layout(self) -> None:
        panel_map = {
            "energy": self.ax_energy,
            "ranks": self.ax_ranks,
            "scaling": self.ax_scaling,
            "hardware": self.ax_hw,
        }
        if self.expanded_panel is None:
            for key, ax in panel_map.items():
                ax.set_position(self._panel_rects[key])
                ax.set_visible(True)
            self.ax_detail_box.set_visible(False)
            return

        enlarged_rect = [0.635, 0.525, 0.345, 0.365]
        for key, ax in panel_map.items():
            if key == self.expanded_panel:
                ax.set_position(enlarged_rect)
                ax.set_visible(True)
            else:
                ax.set_visible(False)
        self.ax_detail_box.set_visible(True)

    def _render_detail_box(self, frame: SimulationFrame, metrics: Dict[str, object]) -> None:
        ax = self.ax_detail_box
        ax.cla()
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(ACCENT_CYAN)
            spine.set_linewidth(1.1)

        if self.expanded_panel is None:
            return

        n = frame.mass.shape[0]
        p = int(metrics["num_ranks"])
        lines: List[str] = []
        if self.expanded_panel == "ranks":
            counts: List[int] = metrics["counts"]  # type: ignore[assignment]
            displs: List[int] = metrics["displs"]  # type: ignore[assignment]
            lines = [
                "CALCULATIONS (CLICK GRAPH AGAIN OR ESC TO RESTORE)",
                f"Total O(N^2) Directed Pairs = {n} x {n-1} = {metrics['total_pair_evals']:,}",
                f"Block Partition: counts[r] = N/P + (r < N%P)",
                f"Intra-Rank Pairs = {metrics['intra_pairs']:,} | Cross-Rank (MPI_Bcast) = {metrics['cross_pair_pct']:.1f}%",
                f"Load Imbalance = {metrics['imbalance_pct']:.2f}%  |  MPI Sync Share = {metrics['mpi_comm_share_pct']:.1f}%",
                "Ranks: " + ", ".join([f"R{r}[{displs[r]}..{displs[r]+c-1}]={c}" for r, c in enumerate(counts[:6])]),
            ]
        elif self.expanded_panel == "energy":
            e0 = self.initial_energy if self.initial_energy is not None else frame.total_energy
            drift = abs((frame.total_energy - e0) / e0) * 100.0 if abs(e0) > 1e-30 else 0.0
            virial = (2.0 * frame.kinetic_energy / abs(frame.potential_energy)) if abs(frame.potential_energy) > 1e-30 else 0.0
            lines = [
                "ENERGY CALCULATIONS (CLICK GRAPH AGAIN OR ESC TO RESTORE)",
                f"Kinetic:   K = 0.5 * sum(m_i |v_i|^2) = {frame.kinetic_energy:.4e} J",
                f"Potential: U = -sum(G m_i m_j / r_ij) = {frame.potential_energy:.4e} J",
                f"Total:     E = K + U = {frame.total_energy:.4e} J  (E_0 = {e0:.4e} J)",
                f"Drift = |E - E_0|/|E_0| x 100 = {drift:.4f}%  |  Virial 2K/|U| = {virial:.4f}",
            ]
        elif self.expanded_panel == "hardware":
            hw = self.hw_monitor.snapshot(min_interval_sec=0.45)
            cores: List[float] = hw["cpu_cores_pct"]  # type: ignore[assignment]
            gpu: Dict[str, object] = hw["gpu"]  # type: ignore[assignment]
            eng = gpu.get("engines") or {}
            eng_str = ", ".join(f"{k}:{v:.1f}%" for k, v in eng.items()) if isinstance(eng, dict) and eng else "Idle"
            core_str = "  ".join(f"C{i}:{v:.0f}%" for i, v in enumerate(cores[:14]))
            lines = [
                "HARDWARE TELEMETRY (CLICK GRAPH AGAIN OR ESC TO RESTORE)",
                f"CPU: {hw['cpu_name']} | Combined: {hw['cpu_total_pct']:.1f}% ({hw['cpu_count']} cores)",
                f"Cores: {core_str}",
                f"GPU: {gpu.get('name')} | Usage: {gpu.get('util_pct', 0.0):.1f}% | Mem: {gpu.get('mem_used_gb', 0.0):.2f} GB ({eng_str})",
                f"RAM: {hw['ram_used_gb']:.2f} / {hw['ram_total_gb']:.2f} GB ({hw['ram_pct']:.1f}%)",
            ]
        else:
            lines = [
                "SPEEDUP & EFFICIENCY (CLICK GRAPH AGAIN OR ESC TO RESTORE)",
                f"Speedup S(P) = T_seq / T_par(P)  |  Efficiency E(P) = S(P)/P x 100%",
                f"Amdahl S({p}) = {metrics['amdahl_speedup']:.2f}x ({metrics['amdahl_speedup']/p*100:.1f}% eff)  |  Gustafson = {metrics['gustafson_speedup']:.2f}x",
                f"OpenMP S({p}) = {metrics['openmp_speedup']:.2f}x ({metrics['openmp_efficiency_pct']:.1f}% eff)",
                f"MPI Model S({p}) = {metrics['effective_speedup']:.2f}x ({metrics['efficiency_pct']:.1f}% eff)",
            ]
            if self.comparison:
                lines.append(
                    f"Measured C: T_seq={self.comparison['t_seq_sec']*1000:.2f}ms, "
                    f"T_mpi={self.comparison['t_mpi_sec']*1000:.2f}ms, "
                    f"S={self.comparison['measured_speedup']:.3f}x, E={self.comparison['measured_efficiency_pct']:.1f}%"
                )

        ax.text(
            0.03,
            0.92,
            "\n".join(lines),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.6,
            color=TEXT_PRIMARY,
            linespacing=1.45,
        )

    def _on_toggle_play(self, _event) -> None:
        self.playing = not self.playing
        self.widgets["btn_play"].label.set_text("Pause" if self.playing else "Play")

    def _on_step_once(self, _event) -> None:
        self.playing = False
        self.widgets["btn_play"].label.set_text("Play")
        self._advance_one()
        self._render_frame()
        self.fig.canvas.draw_idle()

    def _on_reset(self, _event=None) -> None:
        self._clear_history()
        if self.trace_frames:
            self.trace_idx = 0
            self.current_frame = self.trace_frames[0]
        else:
            self.current_frame = self.sim.reset()
        self._record_frame_history(self.current_frame)
        self._render_frame()
        self.fig.canvas.draw_idle()

    def _on_toggle_3d(self, _event) -> None:
        self.is_3d = not self.is_3d
        self.widgets["btn_dim"].label.set_text("2D View" if self.is_3d else "3D View")
        self.fig.delaxes(self.ax_main)
        if self.is_3d:
            self.ax_main = self.fig.add_axes(self.main_rect, projection="3d", facecolor=BG_CANVAS)
        else:
            self.ax_main = self.fig.add_axes(self.main_rect, facecolor=BG_CANVAS)
        self._render_frame()
        self.fig.canvas.draw_idle()

    def _on_toggle_partition(self, _event) -> None:
        next_mode = "block" if self.sim.partition_mode == "spatial" else "spatial"
        self.sim.set_partition_mode(next_mode)
        self.widgets["btn_part"].label.set_text(f"Part: {next_mode.title()}")
        if not self.trace_frames:
            self.current_frame = self.sim.snapshot_frame()
        self._render_frame()
        self.fig.canvas.draw_idle()

    def _on_n_changed(self, val) -> None:
        if self.trace_frames:
            return
        self._clear_history()
        self.current_frame = self.sim.reset(n=int(val))
        self._record_frame_history(self.current_frame)
        self._render_frame()

    def _on_ranks_changed(self, val) -> None:
        p = int(val)
        self.sim.set_num_ranks(p)
        if not self.trace_frames:
            self.current_frame = self.sim.snapshot_frame()
        self._render_frame()

    def _on_dt_changed(self, val) -> None:
        self.sim.dt = float(val)

    def _on_speed_changed(self, val) -> None:
        self.substeps = max(1, int(val))

    def _on_preset_changed(self, label: str) -> None:
        if self.trace_frames:
            self.trace_frames = None
        for key, meta in PRESETS.items():
            if meta["label"] == label:
                self._clear_history()
                default_dt = float(meta["default_dt"])
                self.current_frame = self.sim.reset(preset=key, dt=default_dt)
                self._record_frame_history(self.current_frame)
                self._render_frame()
                self.fig.canvas.draw_idle()
                break

    def _on_color_changed(self, label: str) -> None:
        self.color_mode = label
        self._render_frame()
        self.fig.canvas.draw_idle()

    def _on_overlay_toggled(self, label: str) -> None:
        if label == "Trails":
            self.show_trails = not self.show_trails
        elif label == "Force Vectors":
            self.show_forces = not self.show_forces
        elif label == "Gravity Links":
            self.show_links = not self.show_links
        elif label == "Spacetime Grid":
            self.show_potential = not self.show_potential
        self._render_frame()
        self.fig.canvas.draw_idle()

    def _on_save_png(self, _event) -> None:
        out = Path("visualization") / f"snapshot_step_{self.current_frame.step:04d}.png"
        self.save_snapshot(out)
        self.subtitle_text.set_text(f"Saved snapshot -> {out}")
        self.fig.canvas.draw_idle()

    def _on_export_csv(self, _event) -> None:
        out = Path("visualization") / f"trace_{self.sim.preset}_N{self.sim.n}.csv"
        save_trace_csv(out, self.recorded_frames)
        self.subtitle_text.set_text(f"Exported {len(self.recorded_frames)} frames -> {out}")
        self.fig.canvas.draw_idle()

    def _on_toggle_proc_mode(self, _event) -> None:
        if self.sim.num_ranks > 1:
            self._saved_ranks = self.sim.num_ranks
            self.sim.set_num_ranks(1)
            self.widgets["btn_mode"].label.set_text("Mode: Seq (1C)")
            try:
                frames, elapsed, label = run_c_simulation(
                    backend="sequential",
                    n=self.sim.n,
                    steps=120,
                    dt=self.sim.dt,
                    num_ranks=1,
                    solar=(self.sim.preset == "orbital_system"),
                )
                self.trace_frames = frames
                self.trace_idx = 0
                self.engine_label = f"{label} ({elapsed:.4f}s)" if elapsed is not None else label
                self._clear_history()
                self.current_frame = frames[0]
                self.initial_energy = self.current_frame.total_energy
                self._record_frame_history(self.current_frame)
            except Exception:
                self.current_frame = self.sim.snapshot_frame()
        else:
            p = getattr(self, "_saved_ranks", 4)
            self.sim.set_num_ranks(p)
            self.widgets["btn_mode"].label.set_text("Mode: Parallel")
            try:
                frames, elapsed, label = run_c_simulation(
                    backend="mpi",
                    n=self.sim.n,
                    steps=120,
                    dt=self.sim.dt,
                    num_ranks=p,
                    solar=(self.sim.preset == "orbital_system"),
                )
                self.trace_frames = frames
                self.trace_idx = 0
                self.engine_label = f"{label} ({elapsed:.4f}s)" if elapsed is not None else label
                self._clear_history()
                self.current_frame = frames[0]
                self.initial_energy = self.current_frame.total_energy
                self._record_frame_history(self.current_frame)
            except Exception:
                self.current_frame = self.sim.snapshot_frame()
        self._render_frame()
        self.fig.canvas.draw_idle()

    def _on_generate_report(self, _event) -> None:
        self.subtitle_text.set_text("Generating multi-processor scaling report (P=1,2,4,6,8)...")
        self.fig.canvas.draw_idle()
        rep = generate_processor_report(
            n=max(120, self.sim.n),
            steps=100,
            dt=self.sim.dt,
            processor_counts=(1, 2, 4, 6, 8),
            solar=(self.sim.preset == "orbital_system"),
        )
        out_md = Path("visualization") / "processor_scaling_report.md"
        out_csv = Path("visualization") / "processor_scaling_report.csv"
        out_md.write_text(format_report_markdown(rep), encoding="utf-8")
        out_csv.write_text(format_report_csv(rep), encoding="utf-8")
        if rep.get("c_measured"):
            self.comparison = {
                "t_seq_sec": float(rep["t_seq_ms"]) / 1000.0,
                "t_mpi_sec": float(rep["rows"][-1]["t_mpi_ms"] or 0.0) / 1000.0,
                "measured_speedup": float(rep["rows"][-1]["measured_speedup"] or 0.0),
                "measured_efficiency_pct": float(rep["rows"][-1]["measured_efficiency_pct"] or 0.0),
                "max_pos_diff": 0.0,
                "sweep": [
                    {"p": r["p"], "speedup": r["measured_speedup"] or r["mpi_model_speedup"]}
                    for r in rep["rows"]
                ],
            }
        self.expanded_panel = "scaling"
        self._apply_panel_layout()
        self._render_frame()
        self.subtitle_text.set_text(f"Saved Processor Report -> {out_md} & {out_csv}")
        self.fig.canvas.draw_idle()

    def _on_compare_seq_mpi(self, _event) -> None:
        self.subtitle_text.set_text("Running C Sequential & C MPI comparison...")
        self.fig.canvas.draw_idle()
        try:
            cmp_res = run_seq_vs_mpi_comparison(
                n=self.sim.n,
                steps=120,
                dt=self.sim.dt,
                num_ranks=self.sim.num_ranks,
                solar=(self.sim.preset == "orbital_system"),
                sweep=True,
            )
            self.comparison = cmp_res
            self.trace_frames = cmp_res["mpi_frames"]  # type: ignore[assignment]
            self.trace_idx = 0
            self.engine_label = (
                f"C SEQ ({cmp_res['t_seq_sec']:.4f}s) vs C MPI P={self.sim.num_ranks} ({cmp_res['t_mpi_sec']:.4f}s)"
            )
            self._clear_history()
            self.current_frame = self.trace_frames[0]
            self.initial_energy = self.current_frame.total_energy
            self._record_frame_history(self.current_frame)
            self._render_frame()
        except Exception as exc:
            self.subtitle_text.set_text(f"C/MPI Compare failed: {exc}")
        self.fig.canvas.draw_idle()

    def save_snapshot(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(out, dpi=150, facecolor=BG_CANVAS)
        return out

    # --- Simulation & Rendering ---
    def _advance_one(self) -> None:
        if self.trace_frames:
            self.trace_idx = (self.trace_idx + 1) % len(self.trace_frames)
            if self.trace_idx == 0:
                self._clear_history()
            self.current_frame = self.trace_frames[self.trace_idx]
        else:
            self.current_frame = self.sim.step(substeps=self.substeps)
        self._record_frame_history(self.current_frame)

    def _compute_body_colors(self, frame: SimulationFrame) -> np.ndarray:
        if self.color_mode == "MPI Rank":
            return np.array(
                [self.to_rgba(RANK_COLORS[int(r) % len(RANK_COLORS)]) for r in frame.rank_ids],
                dtype=np.float64,
            )
        if self.color_mode == "Speed":
            vals = np.linalg.norm(frame.vel, axis=1)
            cmap = self.plt.get_cmap("cool")
        else:
            vals = np.linalg.norm(frame.acc, axis=1)
            cmap = self.plt.get_cmap("inferno")

        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        normed = (vals - vmin) / (vmax - vmin + 1e-12)
        return cmap(np.clip(normed, 0.08, 0.98))

    def _compute_body_sizes(self, mass: np.ndarray) -> np.ndarray:
        log_m = np.log10(np.maximum(mass, 1.0))
        lo, hi = float(np.min(log_m)), float(np.max(log_m))
        if hi - lo < 1e-6:
            return np.full(mass.shape, 34.0)
        normed = (log_m - lo) / (hi - lo)
        return 18.0 + 185.0 * (normed**1.8)

    def _render_frame(self) -> None:
        frame = self.current_frame
        n = frame.mass.shape[0]
        p = self.sim.num_ranks
        metrics = estimate_parallel_metrics(n, p, frame.step_compute_ms)

        mode_tag = (
            (self.engine_label or "C/MPI TRACE REPLAY")
            if self.trace_frames
            else str(PRESETS[self.sim.preset]["label"]).upper()
        )
        hw = self.hw_monitor.snapshot(min_interval_sec=0.5)
        gpu_dict: Dict[str, object] = hw["gpu"]  # type: ignore[assignment]
        hw_tag = f"CPU: {hw['cpu_total_pct']:.0f}% ({hw['cpu_count']}C)  |  GPU: {gpu_dict.get('util_pct', 0.0):.0f}%"

        if self.comparison:
            self.subtitle_text.set_text(
                f"C SEQ vs C MPI  |  T_seq: {self.comparison['t_seq_sec']:.4f}s  |  "
                f"T_mpi(P={p}): {self.comparison['t_mpi_sec']:.4f}s  |  "
                f"Speedup: {self.comparison['measured_speedup']:.2f}x ({self.comparison['measured_efficiency_pct']:.0f}% eff.)  |  {hw_tag}"
            )
        else:
            self.subtitle_text.set_text(
                f"{mode_tag}  |  STEP {frame.step}  |  t={frame.sim_time:.2f}s  |  N={n}  |  "
                f"P={p} ({self.sim.partition_mode.upper()})  |  MPI: {metrics['effective_speedup']:.2f}x ({metrics['efficiency_pct']:.0f}% eff.)  |  {hw_tag}"
            )

        colors = self._compute_body_colors(frame)
        sizes = self._compute_body_sizes(frame.mass)

        self._render_main_viewport(frame, colors, sizes, metrics)
        if self.expanded_panel in (None, "energy"):
            self._render_energy_panel()
        if self.expanded_panel in (None, "ranks"):
            self._render_rank_panel(metrics)
        if self.expanded_panel in (None, "scaling"):
            self._render_scaling_panel(n, p, frame.step_compute_ms)
        if self.expanded_panel in (None, "hardware"):
            self._render_hardware_panel(hw)
        if self.expanded_panel is not None:
            self._render_detail_box(frame, metrics)

    @staticmethod
    def _convex_hull_2d(pts: np.ndarray) -> np.ndarray:
        """Andrew's monotone chain convex hull for rank territory visualization."""
        if len(pts) < 3:
            return pts
        order = np.lexsort((pts[:, 1], pts[:, 0]))
        pts_s = pts[order]

        def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
            return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

        lower: List[np.ndarray] = []
        for p in pts_s:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        upper: List[np.ndarray] = []
        for p in pts_s[::-1]:
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        return np.array(lower[:-1] + upper[:-1])

    def _render_main_viewport(
        self, frame: SimulationFrame, colors: np.ndarray, sizes: np.ndarray, metrics: Dict[str, object]
    ) -> None:
        ax = self.ax_main
        if self.is_3d:
            elev, azim = ax.elev, ax.azim
            ax.cla()
            ax.view_init(elev=elev, azim=azim)
            ax.set_facecolor(BG_CANVAS)
            ext = self.view_extent
            ax.set_xlim(-ext, ext)
            ax.set_ylim(-ext, ext)
            ax.set_zlim(-ext * 0.65, ext * 0.65)
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            ax.grid(color=BORDER_COLOR, linestyle=":", linewidth=0.5, alpha=0.55)
            ax.set_xlabel("X (m)", fontsize=8, labelpad=4)
            ax.set_ylabel("Y (m)", fontsize=8, labelpad=4)
            ax.set_zlabel("Z (m)", fontsize=8, labelpad=4)
            ax.set_title("3D Gravitational Space & Parallel Domain Decomposition", fontsize=10, color=TEXT_PRIMARY, pad=6)

            if self.show_trails and len(self.trail_history) > 1:
                trail_arr = np.array(self.trail_history)
                segs, seg_cols = [], []
                t_len = trail_arr.shape[0]
                for idx_t in range(t_len - 1):
                    alpha = 0.08 + 0.55 * ((idx_t + 1) / t_len) ** 1.6
                    for b in range(frame.mass.shape[0]):
                        segs.append([trail_arr[idx_t, b], trail_arr[idx_t + 1, b]])
                        c = colors[b].copy()
                        c[3] = alpha
                        seg_cols.append(c)
                ax.add_collection3d(self.Line3DCollection(segs, colors=seg_cols, linewidths=1.0))

            if self.show_links and frame.top_links:
                l_segs, l_cols = [], []
                for i, j, weight in frame.top_links:
                    same_rank = frame.rank_ids[i] == frame.rank_ids[j]
                    l_segs.append([frame.pos[i], frame.pos[j]])
                    base_rgb = (0.98, 0.75, 0.14) if same_rank else (0.96, 0.45, 0.71)
                    l_cols.append((*base_rgb, 0.14 + 0.42 * weight))
                ax.add_collection3d(self.Line3DCollection(l_segs, colors=l_cols, linewidths=0.95))

            ax.scatter(frame.pos[:, 0], frame.pos[:, 1], frame.pos[:, 2], s=sizes * 4.5, c=colors, alpha=0.14, depthshade=False, edgecolors="none")
            ax.scatter(frame.pos[:, 0], frame.pos[:, 1], frame.pos[:, 2], s=sizes, c=colors, alpha=0.96, depthshade=True, edgecolors="#F8FAFC", linewidths=0.35)

            if self.show_forces:
                acc_mag = np.linalg.norm(frame.acc, axis=1)
                scale = (ext * 0.14) / (float(np.max(acc_mag)) + 1e-12)
                ax.quiver(
                    frame.pos[:, 0], frame.pos[:, 1], frame.pos[:, 2],
                    frame.acc[:, 0] * scale, frame.acc[:, 1] * scale, frame.acc[:, 2] * scale,
                    color=ACCENT_GOLD, alpha=0.78, linewidth=0.9,
                )
            return

        # --- 2D Deep Space Gravity Observatory ---
        ax.cla()
        ax.set_facecolor(BG_CANVAS)
        ext = self.view_extent
        ax.set_xlim(-ext, ext)
        ax.set_ylim(-ext, ext)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X Position (m)", fontsize=8.5)
        ax.set_ylabel("Y Position (m)", fontsize=8.5)
        ax.set_title(
            "Gravitational Spacetime Field, Orbits & MPI/OpenMP Domain Decomposition",
            fontsize=10,
            color=TEXT_PRIMARY,
            pad=6,
        )

        # Background starfield
        ax.scatter(
            self.bg_stars_xy[:, 0] * ext,
            self.bg_stars_xy[:, 1] * ext,
            s=self.bg_stars_size,
            color="#CBD5E1",
            alpha=self.bg_stars_alpha,
            edgecolors="none",
            zorder=0,
        )

        # Gravitationally warped spacetime lattice + potential well luminescence
        if self.show_potential and not self.trace_frames:
            gx, gy, wx, wy, phi_norm = self.sim.compute_spacetime_grid(ext, grid_size=23)
            ax.imshow(
                phi_norm,
                extent=[-ext, ext, -ext, ext],
                origin="lower",
                cmap=self.gravity_cmap,
                alpha=0.58,
                interpolation="bicubic",
                zorder=1,
            )
            grid_segs = []
            gsz = wx.shape[0]
            for r in range(gsz):
                for c in range(gsz - 1):
                    grid_segs.append([[wx[r, c], wy[r, c]], [wx[r, c + 1], wy[r, c + 1]]])
                    grid_segs.append([[wx[c, r], wy[c, r]], [wx[c + 1, r], wy[c + 1, r]]])
            ax.add_collection(
                self.LineCollection(grid_segs, colors="#38BDF8", linewidths=0.55, alpha=0.16, zorder=2)
            )
        else:
            ax.grid(color=BORDER_COLOR, linestyle=":", linewidth=0.55, alpha=0.45)

        # Subtle Keplerian guide rings in Planetary Solar System mode
        if self.sim.preset == "orbital_system" and not self.trace_frames:
            for r_orb in [1.25e5, 1.85e5, 2.55e5, 3.25e5, 4.85e5, 6.15e5, 7.35e5, 8.45e5]:
                orb = self.Circle(
                    (0.0, 0.0),
                    r_orb,
                    fill=False,
                    edgecolor="#334155",
                    linestyle="--",
                    linewidth=0.65,
                    alpha=0.32,
                    zorder=2,
                )
                ax.add_patch(orb)

        # Rank spatial territory hulls & MPI collective communication ring (when in MPI Rank + Spatial mode)
        if self.color_mode == "MPI Rank" and self.sim.num_ranks > 1:
            centroids = []
            for r in range(self.sim.num_ranks):
                mask = frame.rank_ids == r
                if not np.any(mask):
                    continue
                pts = frame.pos[mask, :2]
                centroids.append((r, np.mean(pts, axis=0)))
                if self.sim.partition_mode == "spatial" and len(pts) >= 3:
                    hull = self._convex_hull_2d(pts)
                    if len(hull) >= 3:
                        rc = RANK_COLORS[r % len(RANK_COLORS)]
                        poly = self.Polygon(
                            hull,
                            closed=True,
                            facecolor=self.to_rgba(rc, 0.045),
                            edgecolor=self.to_rgba(rc, 0.24),
                            linewidth=0.9,
                            linestyle="--",
                            zorder=2,
                        )
                        ax.add_patch(poly)
            if self.sim.partition_mode == "spatial" and len(centroids) > 1:
                c_segs = []
                for idx_a in range(len(centroids)):
                    for idx_b in range(idx_a + 1, len(centroids)):
                        c_segs.append([centroids[idx_a][1], centroids[idx_b][1]])
                ax.add_collection(
                    self.LineCollection(c_segs, colors="#94A3B8", linewidths=0.7, linestyles="dotted", alpha=0.22, zorder=2)
                )
                for r, c_pt in centroids:
                    rc = RANK_COLORS[r % len(RANK_COLORS)]
                    ax.text(
                        c_pt[0],
                        c_pt[1],
                        f"R{r}",
                        color=rc,
                        fontsize=7.8,
                        fontweight="bold",
                        ha="center",
                        va="center",
                        alpha=0.82,
                        bbox=dict(boxstyle="round,pad=0.18", facecolor="#050812", edgecolor=rc, alpha=0.55, lw=0.6),
                        zorder=8,
                    )

        # Intra-rank (gold) vs Cross-rank MPI-dependent (neon pink) gravitational links
        if self.show_links and frame.top_links:
            intra_segs, intra_cols = [], []
            cross_segs, cross_cols = [], []
            for i, j, weight in frame.top_links:
                seg = [frame.pos[i, :2], frame.pos[j, :2]]
                if frame.rank_ids[i] == frame.rank_ids[j]:
                    intra_segs.append(seg)
                    intra_cols.append((0.98, 0.75, 0.14, 0.12 + 0.45 * weight))
                else:
                    cross_segs.append(seg)
                    cross_cols.append((0.96, 0.45, 0.71, 0.14 + 0.46 * weight))
            if intra_segs:
                ax.add_collection(self.LineCollection(intra_segs, colors=intra_cols, linewidths=0.95, zorder=3))
            if cross_segs:
                ax.add_collection(
                    self.LineCollection(cross_segs, colors=cross_cols, linewidths=0.95, linestyles="--", zorder=3)
                )

        # Tapered fading orbital trails
        if self.show_trails and len(self.trail_history) > 1:
            trail_arr = np.array(self.trail_history)[:, :, :2]
            t_len = trail_arr.shape[0]
            segs, seg_cols, seg_lws = [], [], []
            for idx_t in range(t_len - 1):
                frac = (idx_t + 1) / t_len
                alpha = 0.04 + 0.62 * (frac**1.8)
                lw = 0.55 + 1.1 * frac
                p0, p1 = trail_arr[idx_t], trail_arr[idx_t + 1]
                for b in range(frame.mass.shape[0]):
                    segs.append([p0[b], p1[b]])
                    c = colors[b].copy()
                    c[3] = alpha
                    seg_cols.append(c)
                    seg_lws.append(lw)
            ax.add_collection(self.LineCollection(segs, colors=seg_cols, linewidths=seg_lws, zorder=4))

        # Realistic 3D-shaded Stars & Planets (sprites for stars & major planets, shaded pebbles for belt)
        xy = frame.pos[:, :2]
        archetypes = classify_body_archetypes("trace" if self.trace_frames else self.sim.preset, frame.mass)
        sun_idx = int(np.argmax(frame.mass))
        sun_xy = xy[sun_idx]

        # Determine which bodies get full 3D planet/star sprites (Sun + major planets / top heavy bodies)
        n_bodies = frame.mass.shape[0]
        if self.sim.preset == "orbital_system" and not self.trace_frames:
            sprite_indices = set(range(min(9, n_bodies)))
        else:
            top_k = min(14, n_bodies)
            sprite_indices = set(np.argsort(frame.mass)[-top_k:].tolist())

        # Minor bodies (asteroid belt / planetesimals): crisp rocky/icy points with optional rank ring
        minor_idx = [i for i in range(n_bodies) if i not in sprite_indices]
        if minor_idx:
            m_xy = xy[minor_idx]
            m_sz = sizes[minor_idx] * 0.72
            if self.color_mode == "MPI Rank":
                minor_face = [
                    "#93C5FD" if archetypes[i][0] == "ice_dwarf" else "#94A3B8"
                    for i in minor_idx
                ]
                ax.scatter(m_xy[:, 0], m_xy[:, 1], s=m_sz, c=minor_face, alpha=0.85, edgecolors=colors[minor_idx], linewidths=0.75, zorder=6)
            else:
                ax.scatter(m_xy[:, 0], m_xy[:, 1], s=m_sz, c=colors[minor_idx], alpha=0.88, edgecolors="none", zorder=6)

        # Render full 3D-shaded planetary & solar sprites
        log_m = np.log10(np.maximum(frame.mass, 1.0))
        lo_m, hi_m = float(np.min(log_m)), float(np.max(log_m))
        m_span = max(hi_m - lo_m, 1e-6)

        for i in sorted(sprite_indices, key=lambda idx: frame.mass[idx]):
            ptype, _ = archetypes[i]
            if ptype == "sun":
                ang_bin = 0
                zoom = 0.78 if self.sim.preset == "orbital_system" else 0.56
            else:
                # Point sunlit hemisphere toward the Sun / primary star
                dx_s = float(sun_xy[0] - xy[i, 0])
                dy_s = float(sun_xy[1] - xy[i, 1])
                ang = np.arctan2(dy_s, dx_s)
                ang_bin = int(np.round((ang % (2.0 * np.pi)) / (2.0 * np.pi) * 24.0)) % 24
                m_norm = (log_m[i] - lo_m) / m_span
                base_zoom = 0.28 + 0.34 * (m_norm**1.2)
                if ptype == "jupiter":
                    base_zoom = max(base_zoom, 0.48)
                elif ptype == "saturn":
                    base_zoom = max(base_zoom, 0.44)
                zoom = base_zoom

            sprite = get_planet_sprite(ptype, light_angle_bin=ang_bin, size_px=72)
            oi = self.OffsetImage(sprite, zoom=zoom, interpolation="bilinear")
            ab = self.AnnotationBbox(oi, (xy[i, 0], xy[i, 1]), frameon=False, pad=0.0, zorder=8)
            ax.add_artist(ab)

            # Sleek MPI Rank / Speed indicator ring around major planets
            if self.color_mode == "MPI Rank":
                ring_size = (zoom * 1450.0) if ptype != "sun" else (zoom * 1650.0)
                ax.scatter(
                    [xy[i, 0]],
                    [xy[i, 1]],
                    s=[ring_size],
                    facecolors="none",
                    edgecolors=[colors[i]],
                    linewidths=1.25,
                    linestyles="--",
                    alpha=0.72,
                    zorder=7,
                )

        # Net gravitational acceleration vectors
        if self.show_forces:
            acc_mag = np.linalg.norm(frame.acc[:, :2], axis=1)
            scale = (ext * 0.13) / (float(np.max(acc_mag)) + 1e-12)
            ax.quiver(
                xy[:, 0],
                xy[:, 1],
                frame.acc[:, 0] * scale,
                frame.acc[:, 1] * scale,
                angles="xy",
                scale_units="xy",
                scale=1.0,
                color=ACCENT_GOLD,
                alpha=0.84,
                width=0.0028,
                zorder=9,
            )

        # HUD Telemetry Overlay inside viewport (plain-English interpretation)
        max_v = float(np.max(np.linalg.norm(frame.vel, axis=1)))
        mode_desc = (
            f"Sequential (1 core computes all {metrics['total_pair_evals']:,} pulls)"
            if self.sim.num_ranks <= 1
            else f"Parallel ({self.sim.num_ranks} ranks split {metrics['total_pair_evals']:,} pulls; {metrics['cross_pair_pct']:.0f}% via MPI)"
        )
        hud_left = (
            f"{mode_desc}  |  Max Speed: {max_v:,.0f} m/s\n"
            f"Ring = Processor Owner  |  Gold Line = Local Force  |  Pink Dashed = MPI Cross-Rank Force"
        )
        ax.text(
            0.018,
            0.020,
            hud_left,
            transform=ax.transAxes,
            fontsize=7.3,
            color="#CBD5E1",
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#050812", edgecolor=BORDER_COLOR, alpha=0.78),
            zorder=10,
        )

        # Rank legend in corner
        if self.color_mode == "MPI Rank":
            from matplotlib.lines import Line2D

            shown_ranks = min(self.sim.num_ranks, 8)
            handles = [
                Line2D([0], [0], marker="o", color="none", markerfacecolor=RANK_COLORS[r], markersize=5.8, label=f"R{r}")
                for r in range(shown_ranks)
            ]
            leg = ax.legend(
                handles=handles,
                loc="upper right",
                ncol=min(4, shown_ranks),
                frameon=True,
                facecolor="#050812",
                edgecolor=BORDER_COLOR,
                framealpha=0.82,
                fontsize=7.4,
                handletextpad=0.3,
                columnspacing=0.65,
            )
            for txt in leg.get_texts():
                txt.set_color(TEXT_PRIMARY)

    def _render_energy_panel(self) -> None:
        ax = self.ax_energy
        ax.cla()
        ax.set_facecolor(BG_PANEL)
        drift_pct = 0.0
        if self.initial_energy and abs(self.initial_energy) > 1e-30 and self.te_history:
            drift_pct = abs((self.te_history[-1] - self.initial_energy) / self.initial_energy) * 100.0
        ax.set_title(
            f"Energy Balance: Flat Total = Accurate Physics (Drift: {drift_pct:.2f}%)",
            fontsize=8.8,
            color=TEXT_PRIMARY,
            pad=4,
        )
        steps = list(self.step_history)
        if steps:
            ke_vals = list(self.ke_history)
            pe_vals = list(self.pe_history)
            te_vals = list(self.te_history)
            ax.plot(steps, ke_vals, color=ACCENT_CYAN, lw=1.5, label="Kinetic (K)")
            ax.plot(steps, pe_vals, color=ACCENT_MAGENTA, lw=1.5, label="|Potential| (|U|)")
            ax.plot(steps, te_vals, color=ACCENT_GOLD, lw=1.5, linestyle="--", label="Total (E)")
            lo = min(min(ke_vals), min(pe_vals), min(te_vals))
            hi = max(max(ke_vals), max(pe_vals), max(te_vals))
            span = max(abs(hi - lo), 1.0)
            ax.set_ylim(lo - 0.10 * span, hi + 0.24 * span)
            leg = ax.legend(loc="upper left", fontsize=7.1, frameon=False, ncol=3)
            for t in leg.get_texts():
                t.set_color(TEXT_MUTED)
        ax.grid(color=BORDER_COLOR, linestyle=":", linewidth=0.55)
        ax.tick_params(labelsize=7.5)
        ax.set_ylabel("Energy (J)", fontsize=8)

    def _render_rank_panel(self, metrics: Dict[str, object]) -> None:
        ax = self.ax_ranks
        ax.cla()
        ax.set_facecolor(BG_PANEL)
        p = int(metrics["num_ranks"])
        pair_evals: List[int] = metrics["pair_evals_per_rank"]  # type: ignore[assignment]
        counts: List[int] = metrics["counts"]  # type: ignore[assignment]
        imbalance = float(metrics["imbalance_pct"])
        comm_share = float(metrics["mpi_comm_share_pct"]) / 100.0

        ax.set_title(
            f"Work Per Processor: 1 Core vs {p} Ranks (Imbal={imbalance:.1f}%)",
            fontsize=8.8,
            color=TEXT_PRIMARY,
            pad=4,
        )
        # Include Sequential single-worker baseline bar alongside MPI ranks
        total_seq_ops = float(metrics["total_pair_evals"])
        x_pos = np.arange(p + 1)
        compute_ops = np.array([total_seq_ops] + [float(v) for v in pair_evals], dtype=np.float64)
        sync_ops = np.array([0.0] + [float(v) * comm_share for v in pair_evals], dtype=np.float64)
        bar_colors = ["#64748B"] + [RANK_COLORS[r % len(RANK_COLORS)] for r in range(p)]

        ax.bar(x_pos, compute_ops, color=bar_colors, edgecolor="#0F172A", linewidth=0.6, alpha=0.92, label="Force Ops")
        if p > 1:
            ax.bar(
                x_pos[1:],
                sync_ops[1:],
                bottom=compute_ops[1:],
                color="#475569",
                edgecolor=ACCENT_MAGENTA,
                linewidth=0.6,
                hatch="///",
                alpha=0.75,
                label="MPI Sync",
            )
        ax.set_xticks(x_pos)
        x_labels = [f"SEQ\n({sum(counts)})"] + [f"R{r}\n({c})" for r, c in enumerate(counts)]
        ax.set_xticklabels(x_labels, fontsize=6.8)
        ax.set_ylabel("Pair Evals", fontsize=8)
        ax.grid(axis="y", color=BORDER_COLOR, linestyle=":", linewidth=0.55)
        ax.tick_params(labelsize=7.5)
        totals = compute_ops + sync_ops
        if totals.size:
            ax.set_ylim(0, float(np.max(totals)) * 1.24 + 1.0)
        for idx_x, tot in zip(x_pos, totals):
            lbl = f"{tot/1e3:.1f}k" if tot >= 1000 else f"{int(tot)}"
            ax.text(idx_x, tot + max(1.0, float(np.max(totals)) * 0.02), lbl, ha="center", va="bottom", fontsize=6.8, color=TEXT_PRIMARY)

    def _render_scaling_panel(self, n: int, current_p: int, serial_ms: float) -> None:
        ax = self.ax_scaling
        ax.cla()
        ax.set_facecolor(BG_PANEL)
        ax.set_title("Amdahl, Gustafson & Sequential vs Parallel Speedup", fontsize=9.2, color=TEXT_PRIMARY, pad=4)

        p_vals = np.arange(1, 17)
        amdahl_vals, gustafson_vals, mpi_vals = [], [], []
        for p in p_vals:
            m = estimate_parallel_metrics(n, int(p), serial_ms)
            amdahl_vals.append(m["amdahl_speedup"])
            gustafson_vals.append(m["gustafson_speedup"])
            mpi_vals.append(m["effective_speedup"])

        ax.plot(p_vals, p_vals, color="#475569", linestyle=":", lw=1.0, label="Ideal")
        ax.plot(p_vals, gustafson_vals, color=ACCENT_VIOLET, linestyle="-.", lw=1.2, label="Gustafson")
        ax.plot(p_vals, amdahl_vals, color=ACCENT_EMERALD, lw=1.4, label="Amdahl / OMP")
        ax.plot(p_vals, mpi_vals, color=ACCENT_CYAN, lw=1.7, label="MPI Model")

        if self.comparison and self.comparison.get("sweep"):
            sw = self.comparison["sweep"]  # type: ignore[assignment]
            sp_x = [pt["p"] for pt in sw]
            sp_y = [pt["speedup"] for pt in sw]
            ax.plot(sp_x, sp_y, color=ACCENT_GOLD, marker="*", markersize=7.5, lw=1.6, label="Measured C MPI", zorder=7)
        else:
            cur_m = estimate_parallel_metrics(n, current_p, serial_ms)
            ax.scatter([current_p], [cur_m["effective_speedup"]], color=ACCENT_GOLD, s=48, zorder=6)
            ax.annotate(
                f"P={current_p}: {cur_m['effective_speedup']:.1f}x",
                xy=(current_p, cur_m["effective_speedup"]),
                xytext=(min(10.0, max(1.6, current_p - 1.2)), min(14.5, cur_m["effective_speedup"] + 2.5)),
                fontsize=7.2,
                color=ACCENT_GOLD,
            )

        ax.set_xlim(1, 16)
        ax.set_ylim(0, 16.5)
        ax.set_xlabel("Threads / MPI Processes (P)", fontsize=8)
        ax.set_ylabel("Speedup", fontsize=8)
        ax.grid(color=BORDER_COLOR, linestyle=":", linewidth=0.55)
        ax.tick_params(labelsize=7.5)
        leg = ax.legend(loc="upper left", fontsize=6.7, frameon=False, ncol=2)
        for t in leg.get_texts():
            t.set_color(TEXT_MUTED)

    def _render_hardware_panel(self, hw: Dict[str, object]) -> None:
        ax = self.ax_hw
        ax.cla()
        ax.set_facecolor(BG_PANEL)
        cores: List[float] = hw["cpu_cores_pct"]  # type: ignore[assignment]
        cpu_tot = float(hw["cpu_total_pct"])
        gpu: Dict[str, object] = hw["gpu"]  # type: ignore[assignment]
        gpu_pct = float(gpu.get("util_pct", 0.0))

        ax.set_title(
            f"Live Hardware: CPU {cpu_tot:.1f}% ({len(cores)}C)  |  GPU {gpu_pct:.1f}%",
            fontsize=8.8,
            color=TEXT_PRIMARY,
            pad=3,
        )
        labels = ["CPU"] + [f"C{i}" for i in range(len(cores))] + ["GPU"]
        vals = [cpu_tot] + cores + [gpu_pct]
        bar_cols = [ACCENT_GOLD] + [
            ACCENT_MAGENTA if v >= 75 else (ACCENT_GOLD if v >= 45 else (ACCENT_CYAN if v >= 18 else ACCENT_EMERALD))
            for v in cores
        ] + [ACCENT_VIOLET]

        x = np.arange(len(vals))
        ax.bar(x, vals, color=bar_cols, width=0.72, alpha=0.92)
        ax.set_ylim(0, 108)
        ax.set_xticks(x)
        # Thin out core labels if many cores so text stays crisp
        xtick_lbls = [
            lbl if (lbl in ("CPU", "GPU") or len(cores) <= 8 or i % 2 == 1) else ""
            for i, lbl in enumerate(labels)
        ]
        ax.set_xticklabels(xtick_lbls, fontsize=6.5)
        ax.set_ylabel("%", fontsize=7.5)
        ax.grid(axis="y", color=BORDER_COLOR, linestyle=":", linewidth=0.5)
        ax.tick_params(labelsize=7.0)

    def run_interactive(self) -> None:
        def _animate(_frame_idx):
            if self.playing:
                self._advance_one()
                self._render_frame()
            return []

        self._anim = self.FuncAnimation(self.fig, _animate, interval=35, blit=False, cache_frame_data=False)
        self.plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel N-Body Matplotlib Visualization Studio")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="orbital_system", help="Simulation preset")
    parser.add_argument("-n", "--bodies", type=int, default=None, help="Number of bodies")
    parser.add_argument("-p", "--ranks", type=int, default=4, help="MPI ranks / OpenMP threads to visualize")
    parser.add_argument("--partition", choices=["spatial", "block"], default="spatial", help="Domain decomposition mode")
    parser.add_argument("--dt", type=float, default=None, help="Timestep size")
    parser.add_argument("--engine", choices=["python", "sequential", "mpi"], default="python", help="Computation backend")
    parser.add_argument("--compare", action="store_true", help="Run & compare real C Sequential vs C MPI modules")
    parser.add_argument("--report", action="store_true", help="Generate multi-processor scaling report (P=1,2,4,6,8)")
    parser.add_argument("--trace", type=str, default=None, help="Optional CSV trajectory trace file to replay")
    parser.add_argument("--save-preview", type=str, default=None, help="Render headlessly and save PNG preview")
    parser.add_argument("--steps", type=int, default=120, help="Simulation steps (C engine or headless preview)")
    args = parser.parse_args()

    if args.report:
        n_val = int(args.bodies if args.bodies is not None else 200)
        dt_val = float(args.dt if args.dt is not None else PRESETS[args.preset]["default_dt"])
        rep = generate_processor_report(
            n=n_val,
            steps=max(20, args.steps),
            dt=dt_val,
            processor_counts=(1, 2, 4, 6, 8),
            solar=(args.preset == "orbital_system"),
        )
        out_md = Path("visualization") / "processor_scaling_report.md"
        out_csv = Path("visualization") / "processor_scaling_report.csv"
        out_md.write_text(format_report_markdown(rep), encoding="utf-8")
        out_csv.write_text(format_report_csv(rep), encoding="utf-8")
        print(format_report_markdown(rep))
        print(f"Saved processor scaling report -> {out_md} and {out_csv}")
        if not args.save_preview:
            return

    trace_frames = load_trace_csv(args.trace) if args.trace else None
    engine_label: Optional[str] = None
    comparison: Optional[Dict[str, object]] = None
    if args.compare and not trace_frames:
        n_val = int(args.bodies if args.bodies is not None else PRESETS[args.preset]["default_n"])
        dt_val = float(args.dt if args.dt is not None else PRESETS[args.preset]["default_dt"])
        comparison = run_seq_vs_mpi_comparison(
            n=n_val,
            steps=max(10, args.steps),
            dt=dt_val,
            num_ranks=args.ranks,
            solar=(args.preset == "orbital_system"),
            sweep=True,
        )
        trace_frames = comparison["mpi_frames"]  # type: ignore[assignment]
        engine_label = f"C SEQ ({comparison['t_seq_sec']:.4f}s) vs C MPI ({comparison['t_mpi_sec']:.4f}s)"
        print(
            f"C Sequential: {comparison['t_seq_sec']:.6f}s | C MPI (P={args.ranks}): {comparison['t_mpi_sec']:.6f}s | "
            f"Speedup: {comparison['measured_speedup']:.2f}x | Verification max dr={comparison['max_pos_diff']:.2e}"
        )
    elif args.engine in ("sequential", "mpi") and not trace_frames:
        n_val = int(args.bodies if args.bodies is not None else PRESETS[args.preset]["default_n"])
        dt_val = float(args.dt if args.dt is not None else PRESETS[args.preset]["default_dt"])
        trace_frames, elapsed, label = run_c_simulation(
            backend=args.engine,
            n=n_val,
            steps=max(10, args.steps),
            dt=dt_val,
            num_ranks=args.ranks,
            solar=(args.preset == "orbital_system"),
        )
        t_str = f" ({elapsed:.4f}s)" if elapsed is not None else ""
        engine_label = f"{label}{t_str}"
        print(f"Loaded {len(trace_frames)} frames from {engine_label}")

    headless = bool(args.save_preview)

    studio = NBodyMatplotlibStudio(
        preset=args.preset,
        n=args.bodies,
        num_ranks=args.ranks,
        dt=args.dt,
        partition_mode=args.partition,
        trace_frames=trace_frames,
        engine_label=engine_label,
        comparison=comparison,
        headless=headless,
    )

    if args.save_preview:
        preview_steps = min(35, len(trace_frames) - 1) if trace_frames else min(35, max(0, args.steps))
        for _ in range(preview_steps):
            studio._advance_one()
        studio._render_frame()
        out_path = studio.save_snapshot(args.save_preview)
        print(f"Saved Matplotlib visualization preview to {out_path}")
    else:
        studio.run_interactive()


if __name__ == "__main__":
    main()
