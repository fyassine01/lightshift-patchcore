"""Resource gates of the pilot (docs/MILESTONE3_PILOT_PLAN.md §11, D12, R6).

* Memory (D12): before each object's real run, commit available >= 1.25 x the peak committed memory
  measured by the Stage 4 synthetic test. The pagefile's potential maximum is not counted: commit
  available is the system's current commit limit minus its commit charge.
* Disk (R6): free space on the output volume >= projected outputs + 5 GB.
* Otherwise: BLOCKED -- resource constraints. Closing programs and checking again is allowed;
  reducing seeds, images, objects, families or batch logic is not.
"""
from __future__ import annotations

import ctypes
import platform
import shutil
from pathlib import Path

MEMORY_MARGIN = 1.25
DISK_EXTRA_BYTES = 5 * 1024**3
BLOCKED = "BLOCKED — resource constraints"


def commit_status() -> dict | None:
    """System memory now: physical total / available, commit limit / available (bytes). None if unknown."""
    system = platform.system()
    if system == "Windows":
        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = Status()
        status.dwLength = ctypes.sizeof(Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return {"physical_total": int(status.ullTotalPhys), "physical_available": int(status.ullAvailPhys),
                "commit_limit": int(status.ullTotalPageFile), "commit_available": int(status.ullAvailPageFile)}
    if system == "Linux":
        try:
            info = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, value = line.split(":", 1)
                info[key] = int(value.split()[0]) * 1024
            return {"physical_total": info["MemTotal"], "physical_available": info.get("MemAvailable"),
                    "commit_limit": info["CommitLimit"],
                    "commit_available": info["CommitLimit"] - info["Committed_AS"]}
        except (OSError, KeyError, ValueError):
            return None
    return None


def process_peaks() -> dict:
    """Peak working set and peak committed (private) bytes of this process, as the Milestone 2 sampler."""
    if platform.system() == "Windows":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        query = kernel32.K32GetProcessMemoryInfo
        query.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        query.restype = ctypes.c_int
        if not query(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return {}
        return {"peak_working_set": int(counters.PeakWorkingSetSize),
                "peak_committed": int(counters.PeakPagefileUsage)}
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"peak_working_set": int(peak if platform.system() == "Darwin" else peak * 1024)}


def disk_free(path) -> int:
    """Free bytes on the volume that holds `path` (or its nearest existing parent)."""
    p = Path(path).resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    return int(shutil.disk_usage(p).free)


def memory_gate(peak_committed: int, commit_available: int, margin: float = MEMORY_MARGIN) -> dict:
    required = margin * peak_committed
    ok = commit_available >= required
    return {"rule": f"commit available >= {margin} x measured peak committed (D12)",
            "peak_committed": int(peak_committed), "required": int(required),
            "commit_available": int(commit_available), "status": "PASS" if ok else BLOCKED}


def disk_gate(projected_output_bytes: int, free_bytes: int, extra: int = DISK_EXTRA_BYTES) -> dict:
    required = projected_output_bytes + extra
    ok = free_bytes >= required
    return {"rule": "free space on the output volume >= projected outputs + 5 GB (R6)",
            "projected_outputs": int(projected_output_bytes), "required": int(required),
            "free": int(free_bytes), "status": "PASS" if ok else BLOCKED}


STAGE4_WORKLOAD = (1000, 1000)


def dimension_gate(max_image_pixels: int, workload=STAGE4_WORKLOAD) -> dict:
    """Stage 6 accounts for the ACTUAL image dimensions (Stage 3 review, decision E).

    1000 x 1000 is one standardized synthetic workload of Stage 4, not a maximum benchmark image size.
    If an object's largest image (measured in step 6b) has more pixels than the workload whose peak was
    measured, that peak does not cover it: BLOCKED until the peak is re-measured at the actual size.
    """
    limit = int(workload[0]) * int(workload[1])
    ok = int(max_image_pixels) <= limit
    return {"rule": "largest actual image (pixels) <= pixels of the Stage 4 workload whose peak was measured",
            "max_image_pixels": int(max_image_pixels), "workload": list(workload), "workload_pixels": limit,
            "status": "PASS" if ok else BLOCKED}


def resource_gate(peak_committed: int, projected_output_bytes: int, output_dir,
                  commit_available: int | None = None, free_bytes: int | None = None,
                  max_image_pixels: int | None = None, workload=STAGE4_WORKLOAD) -> dict:
    """Memory, disk and (when given) image-dimension gates; measured values default to the machine state."""
    if commit_available is None:
        status = commit_status()
        if status is None:
            return {"status": BLOCKED, "reason": "commit available cannot be measured on this system"}
        commit_available = status["commit_available"]
    if free_bytes is None:
        free_bytes = disk_free(output_dir)
    out = {"memory": memory_gate(peak_committed, commit_available),
           "disk": disk_gate(projected_output_bytes, free_bytes)}
    if max_image_pixels is not None:
        out["dimensions"] = dimension_gate(max_image_pixels, workload)
    passed = all(g["status"] == "PASS" for g in out.values())
    out["status"] = "PASS" if passed else BLOCKED
    return out
