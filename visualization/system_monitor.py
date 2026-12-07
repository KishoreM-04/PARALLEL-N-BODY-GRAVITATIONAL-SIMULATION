"""Real-time cross-platform CPU (per-core + combined), RAM, and GPU telemetry monitor.

Uses zero-dependency native OS APIs:
- Windows CPU: ntdll.NtQuerySystemInformation(SystemProcessorPerformanceInformation=8)
- Windows GPU: pdh.dll (\\GPU Engine(*)\\Utilization Percentage & \\GPU Adapter Memory(*))
  plus nvidia-smi fallback when available
- Linux: /proc/stat, /proc/meminfo, nvidia-smi / drm gpu_busy_percent
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple


class _WinSPPI(ctypes.Structure):
    _fields_ = [
        ("IdleTime", ctypes.c_longlong),
        ("KernelTime", ctypes.c_longlong),
        ("UserTime", ctypes.c_longlong),
        ("DpcTime", ctypes.c_longlong),
        ("InterruptTime", ctypes.c_longlong),
        ("InterruptCount", ctypes.c_ulong),
        ("Reserved", ctypes.c_ulong),
    ]


class _WinMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _PDHCounterValue(ctypes.Structure):
    _fields_ = [("CStatus", ctypes.c_ulong), ("doubleValue", ctypes.c_double)]


class _PDHCounterItemW(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _PDHCounterValue)]


def _read_windows_cpu_name() -> str:
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(val).strip()
    except Exception:
        return platform.processor() or "CPU"


def _read_windows_gpu_name() -> str:
    try:
        import winreg

        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
            for idx in range(8):
                try:
                    sub_name = winreg.EnumKey(root, idx)
                except OSError:
                    break
                if not sub_name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub_name) as sub:
                        val, _ = winreg.QueryValueEx(sub, "DriverDesc")
                        name = str(val).strip()
                        if name:
                            return name
                except OSError:
                    continue
    except Exception:
        pass
    return "System GPU"


class SystemTelemetryMonitor:
    """Thread-safe sampler for individual CPU cores, combined CPU %, RAM, and GPU stats."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._is_windows = os.name == "nt"
        self._is_linux = platform.system().lower() == "linux"
        self._cpu_count = os.cpu_count() or 1
        self._prev_cpu_times: Optional[List[Tuple[int, int]]] = None
        self._last_snapshot: Optional[Dict[str, object]] = None
        self._last_sample_ts = 0.0

        self._cpu_name = _read_windows_cpu_name() if self._is_windows else (platform.processor() or "CPU")
        self._gpu_name = "Unavailable"
        self._nvidia_smi = shutil.which("nvidia-smi")

        # Windows PDH handles
        self._pdh = None
        self._pdh_query = None
        self._pdh_gpu_util = None
        self._pdh_gpu_ded_mem = None
        self._pdh_gpu_shr_mem = None

        if self._is_windows:
            self._init_windows_gpu_pdh()
            if self._gpu_name == "Unavailable":
                self._gpu_name = _read_windows_gpu_name()

        # Prime CPU baseline
        self._read_cpu_times()
        if self._nvidia_smi:
            self._probe_nvidia_name()

    def _probe_nvidia_name(self) -> None:
        try:
            proc = subprocess.run(
                [str(self._nvidia_smi), "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                self._gpu_name = proc.stdout.strip().splitlines()[0].strip()
        except Exception:
            pass

    def _init_windows_gpu_pdh(self) -> None:
        try:
            pdh = ctypes.windll.pdh
            q = ctypes.c_void_p()
            if pdh.PdhOpenQueryW(None, 0, ctypes.byref(q)) != 0:
                return
            c_util = ctypes.c_void_p()
            c_ded = ctypes.c_void_p()
            c_shr = ctypes.c_void_p()
            rc_u = pdh.PdhAddEnglishCounterW(q, r"\GPU Engine(*)\Utilization Percentage", 0, ctypes.byref(c_util))
            rc_d = pdh.PdhAddEnglishCounterW(q, r"\GPU Adapter Memory(*)\Dedicated Usage", 0, ctypes.byref(c_ded))
            rc_s = pdh.PdhAddEnglishCounterW(q, r"\GPU Adapter Memory(*)\Shared Usage", 0, ctypes.byref(c_shr))
            if rc_u != 0:
                pdh.PdhCloseQuery(q)
                return
            pdh.PdhCollectQueryData(q)
            self._pdh = pdh
            self._pdh_query = q
            self._pdh_gpu_util = c_util
            self._pdh_gpu_ded_mem = c_ded if rc_d == 0 else None
            self._pdh_gpu_shr_mem = c_shr if rc_s == 0 else None
        except Exception:
            self._pdh = None

    def _read_pdh_array(self, counter_handle) -> List[Tuple[str, float]]:
        if not self._pdh or not counter_handle:
            return []
        pdh = self._pdh
        buf_size = ctypes.c_ulong(0)
        item_count = ctypes.c_ulong(0)
        # PDH_FMT_DOUBLE = 0x00000200
        rc = pdh.PdhGetFormattedCounterArrayW(
            counter_handle, 0x00000200, ctypes.byref(buf_size), ctypes.byref(item_count), None
        )
        # 0x800007D2 = PDH_MORE_DATA
        if buf_size.value == 0:
            return []
        raw = (ctypes.c_byte * buf_size.value)()
        rc2 = pdh.PdhGetFormattedCounterArrayW(
            counter_handle,
            0x00000200,
            ctypes.byref(buf_size),
            ctypes.byref(item_count),
            ctypes.cast(raw, ctypes.POINTER(_PDHCounterItemW)),
        )
        if rc2 != 0:
            return []
        items = ctypes.cast(raw, ctypes.POINTER(_PDHCounterItemW))
        out: List[Tuple[str, float]] = []
        for i in range(item_count.value):
            if items[i].FmtValue.CStatus == 0:
                out.append((items[i].szName or "", float(items[i].FmtValue.doubleValue)))
        return out

    def _read_cpu_times(self) -> Optional[List[Tuple[int, int]]]:
        """Return list of (idle, total) ticks per logical core."""
        if self._is_windows:
            try:
                buf = (_WinSPPI * self._cpu_count)()
                ret_len = ctypes.c_ulong()
                status = ctypes.windll.ntdll.NtQuerySystemInformation(
                    8, ctypes.byref(buf), ctypes.sizeof(buf), ctypes.byref(ret_len)
                )
                if status != 0:
                    return None
                n = max(1, ret_len.value // ctypes.sizeof(_WinSPPI))
                out: List[Tuple[int, int]] = []
                for i in range(n):
                    idle = int(buf[i].IdleTime)
                    # On Windows SPPI, KernelTime includes IdleTime
                    total = int(buf[i].KernelTime) + int(buf[i].UserTime)
                    out.append((idle, total))
                return out
            except Exception:
                return None

        if self._is_linux:
            try:
                lines = Path("/proc/stat").read_text(encoding="utf-8").splitlines()
                out = []
                for line in lines:
                    if line.startswith("cpu") and len(line) > 3 and line[3].isdigit():
                        parts = [int(x) for x in line.split()[1:]]
                        idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
                        total = sum(parts)
                        out.append((idle, total))
                return out or None
            except Exception:
                return None

        return None

    def _sample_cpu(self) -> Tuple[float, List[float]]:
        curr = self._read_cpu_times()
        if not curr:
            return 0.0, [0.0] * self._cpu_count
        if not self._prev_cpu_times or len(self._prev_cpu_times) != len(curr):
            self._prev_cpu_times = curr
            time.sleep(0.04)
            curr = self._read_cpu_times() or curr

        per_core: List[float] = []
        for (idle0, tot0), (idle1, tot1) in zip(self._prev_cpu_times, curr):
            dtot = tot1 - tot0
            didle = idle1 - idle0
            if dtot > 0:
                busy = max(0.0, min(100.0, 100.0 * (1.0 - (didle / dtot))))
            else:
                busy = 0.0
            per_core.append(round(busy, 1))
        self._prev_cpu_times = curr
        avg = round(sum(per_core) / max(1, len(per_core)), 1)
        return avg, per_core

    def _sample_ram(self) -> Tuple[float, float, float]:
        if self._is_windows:
            try:
                mem = _WinMemoryStatusEx()
                mem.dwLength = ctypes.sizeof(_WinMemoryStatusEx)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                    tot_gb = mem.ullTotalPhys / (1024**3)
                    avail_gb = mem.ullAvailPhys / (1024**3)
                    used_gb = max(0.0, tot_gb - avail_gb)
                    return round(used_gb, 2), round(tot_gb, 2), float(mem.dwMemoryLoad)
            except Exception:
                pass
        if self._is_linux:
            try:
                info: Dict[str, int] = {}
                for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                    k, v = line.split(":", 1)
                    info[k] = int(v.strip().split()[0])
                tot_kb = info.get("MemTotal", 0)
                avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
                used_kb = max(0, tot_kb - avail_kb)
                pct = (used_kb / tot_kb * 100.0) if tot_kb > 0 else 0.0
                return round(used_kb / (1024**2), 2), round(tot_kb / (1024**2), 2), round(pct, 1)
            except Exception:
                pass
        return 0.0, 0.0, 0.0

    def _sample_gpu(self) -> Dict[str, object]:
        # 1. NVIDIA SMI if available
        if self._nvidia_smi:
            try:
                proc = subprocess.run(
                    [
                        str(self._nvidia_smi),
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    parts = [float(x.strip()) for x in proc.stdout.strip().splitlines()[0].split(",")]
                    return {
                        "available": True,
                        "name": self._gpu_name,
                        "util_pct": round(parts[0], 1),
                        "mem_used_gb": round(parts[1] / 1024.0, 2),
                        "mem_total_gb": round(parts[2] / 1024.0, 2),
                        "engines": {"3D/Compute": round(parts[0], 1)},
                    }
            except Exception:
                pass

        # 2. Windows PDH GPU Engine + Adapter Memory (works for Intel Arc/UHD, AMD Radeon, NVIDIA)
        if self._is_windows and self._pdh and self._pdh_query:
            try:
                if self._pdh.PdhCollectQueryData(self._pdh_query) == 0:
                    eng_items = self._read_pdh_array(self._pdh_gpu_util)
                    engines: Dict[str, float] = {}
                    for inst, val in eng_items:
                        if val <= 0.0:
                            continue
                        if "engtype_" in inst:
                            etype = inst.split("engtype_", 1)[1]
                        else:
                            etype = "Engine"
                        engines[etype] = engines.get(etype, 0.0) + val

                    # Cap each engine at 100% and take overall GPU utilization as max active engine (Task Manager style)
                    cleaned_engines = {k: round(min(100.0, v), 1) for k, v in engines.items() if v >= 0.05}
                    gpu_pct = max(cleaned_engines.values()) if cleaned_engines else 0.0

                    ded_items = self._read_pdh_array(self._pdh_gpu_ded_mem)
                    shr_items = self._read_pdh_array(self._pdh_gpu_shr_mem)
                    ded_bytes = max([v for _, v in ded_items], default=0.0)
                    shr_bytes = max([v for _, v in shr_items], default=0.0)
                    mem_gb = round((ded_bytes + shr_bytes) / (1024**3), 2)

                    return {
                        "available": True,
                        "name": self._gpu_name,
                        "util_pct": round(gpu_pct, 1),
                        "mem_used_gb": mem_gb,
                        "mem_total_gb": None,
                        "engines": cleaned_engines,
                    }
            except Exception:
                pass

        # 3. Linux sysfs DRM GPU busy %
        if self._is_linux:
            for p in Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"):
                try:
                    val = float(p.read_text(encoding="utf-8").strip())
                    return {
                        "available": True,
                        "name": self._gpu_name,
                        "util_pct": round(val, 1),
                        "mem_used_gb": 0.0,
                        "mem_total_gb": None,
                        "engines": {"GPU": round(val, 1)},
                    }
                except Exception:
                    continue

        return {
            "available": False,
            "name": self._gpu_name,
            "util_pct": 0.0,
            "mem_used_gb": 0.0,
            "mem_total_gb": None,
            "engines": {},
        }

    def snapshot(self, min_interval_sec: float = 0.25) -> Dict[str, object]:
        """Return latest hardware telemetry, sampling at most every `min_interval_sec`."""
        with self._lock:
            now = time.monotonic()
            if self._last_snapshot is not None and (now - self._last_sample_ts) < min_interval_sec:
                return self._last_snapshot

            cpu_avg, cpu_cores = self._sample_cpu()
            ram_used, ram_total, ram_pct = self._sample_ram()
            gpu = self._sample_gpu()

            snap: Dict[str, object] = {
                "cpu_name": self._cpu_name,
                "cpu_count": len(cpu_cores),
                "cpu_total_pct": cpu_avg,
                "cpu_cores_pct": cpu_cores,
                "ram_used_gb": ram_used,
                "ram_total_gb": ram_total,
                "ram_pct": ram_pct,
                "gpu": gpu,
                "timestamp": time.time(),
            }
            self._last_snapshot = snap
            self._last_sample_ts = now
            return snap
