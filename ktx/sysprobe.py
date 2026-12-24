"""Cross-platform hardware probe: CPU, RAM, GPU, disk, power, pagefile/swap.

Works on Windows, Linux and macOS with only the standard library plus psutil (optional
but strongly recommended). No admin rights needed. Every value may be None when the
platform does not expose it; consumers must handle that.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import socket
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from .util import MIB, GIB, run_capture, which, models_dir

try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover
    psutil = None

IS_WIN = os.name == "nt"
IS_LINUX = sys.platform.startswith("linux")
IS_MAC = sys.platform == "darwin"

# (regex on GPU name, vram GiB, effective memory bandwidth GB/s)
GPU_TABLE: list[tuple[re.Pattern, float, float]] = [
    (re.compile(r, re.I), v, b) for r, v, b in [
        (r"RTX\s*5090", 32, 1792), (r"RTX\s*5080", 16, 960), (r"RTX\s*5070\s*Ti", 16, 896),
        (r"RTX\s*5070", 12, 672), (r"RTX\s*5060\s*Ti", 16, 448), (r"RTX\s*5060", 8, 448),
        (r"RTX\s*4090", 24, 1008), (r"RTX\s*4080\s*Super", 16, 736), (r"RTX\s*4080", 16, 736),
        (r"RTX\s*4070\s*Ti\s*Super", 16, 672), (r"RTX\s*4070\s*Ti", 12, 504), (r"RTX\s*4070", 12, 504),
        (r"RTX\s*4060\s*Ti", 8, 288), (r"RTX\s*4060", 8, 272),
        (r"RTX\s*3090\s*Ti", 24, 936), (r"RTX\s*3090", 24, 936), (r"RTX\s*3080\s*Ti", 12, 912),
        (r"RTX\s*3080", 10, 760), (r"RTX\s*3070\s*Ti", 8, 608), (r"RTX\s*3070", 8, 448),
        (r"RTX\s*3060\s*Ti", 8, 448), (r"RTX\s*3060", 12, 360), (r"RTX\s*3050", 8, 224),
        (r"RTX\s*2080\s*Ti", 11, 616), (r"RTX\s*2080", 8, 448), (r"RTX\s*2070", 8, 448),
        (r"RTX\s*2060", 6, 336), (r"GTX\s*1660", 6, 192), (r"GTX\s*1650", 4, 128),
        (r"GTX\s*1080\s*Ti", 11, 484), (r"GTX\s*1080", 8, 320), (r"GTX\s*1070", 8, 256), (r"GTX\s*1060", 6, 192),
        (r"RTX\s*A6000", 48, 768), (r"RTX\s*A5000", 24, 640), (r"RTX\s*A4000", 16, 448),
        (r"Quadro\s*RTX\s*3000", 6, 192), (r"T600", 4, 160),
        (r"RX\s*9070\s*XT", 16, 645), (r"RX\s*9070", 16, 645), (r"RX\s*7900\s*XTX", 24, 960),
        (r"RX\s*7900\s*XT", 20, 800), (r"RX\s*7900\s*GRE", 16, 576), (r"RX\s*7800\s*XT", 16, 624),
        (r"RX\s*7700\s*XT", 12, 432), (r"RX\s*7600", 8, 288), (r"RX\s*6950\s*XT", 16, 512),
        (r"RX\s*6900\s*XT", 16, 512), (r"RX\s*6800\s*XT", 16, 512), (r"RX\s*6800", 16, 512),
        (r"RX\s*6750\s*XT", 12, 432), (r"RX\s*6700\s*XT", 12, 384), (r"RX\s*6600", 8, 224),
        (r"RX\s*5700\s*XT", 8, 448), (r"RX\s*580", 8, 256),
        (r"Arc\s*B580", 12, 456), (r"Arc\s*A770", 16, 560), (r"Arc\s*A750", 8, 512),
        (r"Apple\s*M4\s*Max", 48, 546), (r"Apple\s*M4\s*Pro", 24, 546), (r"Apple\s*M4", 16, 120),
        (r"Apple\s*M3\s*Max", 48, 400), (r"Apple\s*M3\s*Pro", 18, 300), (r"Apple\s*M3", 16, 100),
        (r"Apple\s*M2\s*Ultra", 64, 800), (r"Apple\s*M2\s*Max", 32, 400), (r"Apple\s*M2\s*Pro", 16, 300),
        (r"Apple\s*M2", 16, 100), (r"Apple\s*M1\s*Ultra", 32, 800), (r"Apple\s*M1\s*Max", 32, 400),
        (r"Apple\s*M1\s*Pro", 16, 200), (r"Apple\s*M1", 8, 68),
    ]
]


@dataclass
class Gpu:
    name: str
    vendor: str = "unknown"
    vram_mb: int | None = None
    free_mb: int | None = None
    driver: str | None = None
    bandwidth_gbs: float | None = None
    unified: bool = False  # Apple silicon / integrated sharing system RAM

    @property
    def vram_gib(self) -> float | None:
        return None if self.vram_mb is None else round(self.vram_mb / 1024, 1)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["vram_gib"] = self.vram_gib
        return d


@dataclass
class Profile:
    os_name: str = ""
    os_version: str = ""
    hostname: str = ""
    arch: str = ""
    python: str = ""
    cpu_name: str = ""
    cpu_cores: int | None = None
    cpu_threads: int = os.cpu_count() or 1
    cpu_avx2: bool | None = None
    cpu_avx512: bool | None = None
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    swap_total_mb: int = 0
    swap_used_mb: int = 0
    gpus: list[Gpu] = field(default_factory=list)
    disk_path: str = ""
    disk_total_gb: float | None = None
    disk_free_gb: float | None = None
    disk_kind: str | None = None
    battery_percent: float | None = None
    on_ac: bool | None = None
    admin: bool | None = None

    # ---- derived helpers
    @property
    def ram_total_gb(self) -> float:
        return self.ram_total_mb / 1024

    @property
    def ram_available_gb(self) -> float:
        return self.ram_available_mb / 1024

    @property
    def gpu(self) -> Gpu | None:
        """Primary GPU: first discrete NVIDIA/AMD, else first entry."""
        for g in self.gpus:
            if g.vendor in ("nvidia", "amd") and not g.unified:
                return g
        return self.gpus[0] if self.gpus else None

    @property
    def vram_mb(self) -> int:
        g = self.gpu
        return g.vram_mb if g and g.vram_mb else 0

    @property
    def vram_gib(self) -> float:
        return self.vram_mb / 1024

    @property
    def is_hybrid(self) -> bool:
        g = self.gpu
        return bool(g and g.unified and IS_MAC)

    @property
    def ubatch_arch(self) -> str:
        if self.cpu_avx512:
            return "AVX-512"
        if self.cpu_avx2:
            return "AVX2"
        return "baseline"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ram_total_gb"] = round(self.ram_total_gb, 1)
        d["ram_available_gb"] = round(self.ram_available_gb, 1)
        d["vram_gib"] = round(self.vram_gib, 1)
        d["gpu"] = self.gpu.to_dict() if self.gpu else None
        d["is_hybrid"] = self.is_hybrid
        return d


# ---------------------------------------------------------------- CPU

def _cpu_name() -> str:
    if IS_WIN:
        rc, out, _ = run_capture(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"], 4)
        if rc == 0 and out.strip():
            return out.strip()
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except Exception:  # noqa: BLE001
            pass
    elif IS_LINUX:
        try:
            for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif IS_MAC:
        rc, out, _ = run_capture(["sysctl", "-n", "machdep.cpu.brand_string"], 2)
        if rc == 0:
            return out.strip()
    return platform.processor() or platform.machine()


def _cpu_features() -> tuple[bool | None, bool | None]:
    avx2 = avx512 = None
    if IS_LINUX:
        try:
            txt = Path("/proc/cpuinfo").read_text(errors="ignore")
            flags = next((l for l in txt.splitlines() if l.startswith("flags")), "")
            avx2 = " avx2 " in f" {flags} "
            avx512 = " avx512f " in f" {flags} "
        except OSError:
            pass
    elif IS_WIN:
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            # constants from winnt.h (Windows 10+)
            avx2 = bool(k32.IsProcessorFeaturePresent(40))
            avx512 = bool(k32.IsProcessorFeaturePresent(41))
        except Exception:  # noqa: BLE001
            pass
    elif IS_MAC:
        avx2 = platform.machine().lower() in ("x86_64", "amd64")
        avx512 = False
    return avx2, avx512


def _cpu_cores() -> int | None:
    if IS_WIN:
        return None
    try:
        return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    except OSError:
        return None


# ---------------------------------------------------------------- RAM / swap

def _ram_info() -> tuple[int, int, int, int]:
    if psutil is not None:
        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        return vm.total // MIB, vm.available // MIB, sm.total // MIB, sm.used // MIB
    if IS_LINUX:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            info[k] = int(v.strip().split()[0]) * 1024
        total = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", info.get("MemFree", 0) + info.get("Cached", 0))
        return total // MIB, avail // MIB, info.get("SwapTotal", 0) // MIB, (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) // MIB
    if IS_WIN:
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys // MIB, m.ullAvailPhys // MIB, 0, 0
        except Exception:  # noqa: BLE001
            pass
    return 0, 0, 0, 0


# ---------------------------------------------------------------- GPU

def _match_gpu(name: str) -> tuple[float | None, float | None]:
    for rx, vram, bw in GPU_TABLE:
        if rx.search(name):
            return vram, bw
    return None, None


def _vendor_of(name: str) -> str:
    n = name.lower()
    if "nvidia" in n or re.search(r"\b(rtx|gtx|quadro|tesla|titan)\b", n):
        return "nvidia"
    if "amd" in n or "radeon" in n or "firepro" in n:
        return "amd"
    if "intel" in n or "arc" in n or "iris" in n or "uhd" in n:
        return "intel"
    if "apple" in n:
        return "apple"
    return "unknown"


def _nvidia_gpus() -> list[Gpu]:
    exe = which("nvidia-smi")
    if not exe:
        if IS_WIN:
            cand = Path(r"C:\Windows\System32\nvidia-smi.exe")
            if cand.is_file():
                exe = str(cand)
        if not exe:
            return []
    cmd = [exe, "--query-gpu=name,memory.total,memory.free,driver_version",
           "--format=csv,noheader,nounits"]
    rc, out, _ = run_capture(cmd, 3)
    if rc != 0:
        return []
    gpus: list[Gpu] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        try:
            vram_mb = int(float(parts[1]))
        except ValueError:
            vram_mb = None
        try:
            free_mb = int(float(parts[2]))
        except (ValueError, IndexError):
            free_mb = None
        driver = parts[3] if len(parts) > 3 else None
        _, bw = _match_gpu(name)
        if bw is None and vram_mb:
            bw = vram_mb / 1024 * 30  # very rough GB/s proxy
        gpus.append(Gpu(name=name, vendor="nvidia", vram_mb=vram_mb, free_mb=free_mb,
                        driver=driver, bandwidth_gbs=bw))
    return gpus


def _linux_amd_gpus() -> list[Gpu]:
    gpus: list[Gpu] = []
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return gpus
    for card in sorted(drm.glob("card[0-9]*")):
        dev = card / "device"
        if not dev.is_dir():
            continue
        try:
            vendor = (dev / "vendor").read_text().strip()
        except OSError:
            continue
        name = ""
        try:
            name = (dev / "product_name").read_text().strip()
        except OSError:
            pass
        if vendor == "0x1002":
            vram = None
            for fn in ("mem_info_vram_total", "vram_total"):
                f = dev / fn
                if f.is_file():
                    vram = int(f.read_text().strip()) // MIB
                    break
            if not name:
                name = "AMD Radeon Graphics"
            _, bw = _match_gpu(name)
            gpus.append(Gpu(name=name, vendor="amd", vram_mb=vram, bandwidth_gbs=bw))
        elif vendor == "0x10de":
            # Already handled by nvidia-smi; skip unless empty
            if not _nvidia_gpus():
                vram = None
                f = dev / "mem_info_vram_total"
                if f.is_file():
                    vram = int(f.read_text().strip()) // MIB
                name = name or "NVIDIA GPU"
                _, bw = _match_gpu(name)
                gpus.append(Gpu(name=name, vendor="nvidia", vram_mb=vram, bandwidth_gbs=bw))
    return gpus


def _win_other_gpus() -> list[Gpu]:
    """Fallback when nvidia-smi is absent: ask CIM for video controllers (takes ~1s)."""
    rc, out, _ = run_capture(["powershell", "-NoProfile", "-Command",
                              "Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)\" }"], 4)
    gpus: list[Gpu] = []
    if rc != 0:
        return gpus
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        name, _, ram = line.partition("|")
        vram_mb = None
        try:
            r = int(ram)
            if r > 0:
                vram_mb = round(r / MIB)
        except ValueError:
            pass
        vendor = _vendor_of(name)
        if vendor in ("intel", "microsoft", "unknown"):
            unified = True
        else:
            unified = False
        _, bw = _match_gpu(name)
        gpus.append(Gpu(name=name, vendor=vendor, vram_mb=vram_mb, bandwidth_gbs=bw, unified=unified))
    return gpus


def _mac_gpus() -> list[Gpu]:
    rc, out, _ = run_capture(["sysctl", "-n", "hw.memsize"], 2)
    mem_gb = int(out.strip()) / GIB if rc == 0 and out.strip().isdigit() else 0
    chip = platform.processor() or ""
    rc, out2, _ = run_capture(["sysctl", "-n", "machdep.cpu.brand_string"], 2)
    if rc == 0 and out2.strip():
        chip = out2.strip()
    if "apple" in chip.lower():
        _, bw = _match_gpu(chip)
        # unified memory: up to ~75% usable as VRAM, report ~65% as "vram"
        return [Gpu(name=chip, vendor="apple", vram_mb=int(mem_gb * 0.65 * 1024), bandwidth_gbs=bw, unified=True)]
    return [Gpu(name="Apple GPU", vendor="apple", vram_mb=int(mem_gb * 0.5 * 1024), unified=True)]


def detect_gpus() -> list[Gpu]:
    gpus = _nvidia_gpus()
    if IS_LINUX:
        amd = _linux_amd_gpus()
        names = {g.name for g in gpus}
        gpus += [g for g in amd if g.name not in names]
    elif IS_WIN:
        if not gpus:
            gpus = [g for g in _win_other_gpus() if g.vendor in ("amd", "intel", "nvidia")]
        else:
            # add integrated GPUs too (useful for display, not inference)
            for g in _win_other_gpus():
                if g.vendor == "intel" and g.name not in {x.name for x in gpus}:
                    gpus.append(g)
    elif IS_MAC:
        gpus = _mac_gpus()
    return gpus


# ---------------------------------------------------------------- disk / power / admin

def _disk(path: Path) -> tuple[float | None, float | None]:
    try:
        if psutil is not None:
            u = psutil.disk_usage(str(path))
            return round(u.total / GIB, 1), round(u.free / GIB, 1)
        st = shutil.disk_usage(str(path))
        return round(st.total / GIB, 1), round(st.free / GIB, 1)
    except Exception:  # noqa: BLE001
        return None, None


def _linux_disk_kind(path: Path) -> str | None:
    try:
        dev = os.stat(path).st_dev
        major, minor = os.major(dev), os.minor(dev)
        p = Path(f"/sys/dev/block/{major}:{minor}")
        real = p.resolve()
        name = real.name
        # partition (nvme0n1p2, sda1) -> parent disk
        if real.parent.name == "block" and name and not (real / "queue").is_dir():
            pass
        if name.startswith("nvme") or name.startswith("md") or "nvme" in str(real):
            rot = real / "queue" / "rotational"
            if rot.is_file() and rot.read_text().strip() == "1":
                return "HDD"
            return "NVMe"
        rot = real / "queue" / "rotational"
        if rot.is_file():
            v = rot.read_text().strip()
            if v == "1":
                return "HDD"
            return "NVMe" if name.startswith("nvme") else "SSD"
        return None
    except Exception:  # noqa: BLE001
        return None


def _win_disk_kind(path: Path) -> str | None:
    """Use Get-Partition/Get-Disk for the drive; fall back to the first physical disk."""
    drive = None
    try:
        drive = path.resolve().drive  # e.g. "J:"
    except Exception:  # noqa: BLE001
        drive = None
    letter = drive[0] if drive and len(drive) >= 1 else None
    ps = ("$d = Get-Partition -DriveLetter '" + letter + "' -ErrorAction SilentlyContinue | "
          "Get-Disk -ErrorAction SilentlyContinue | Select-Object -First 1; "
          "$pd = $d | Get-PhysicalDisk -ErrorAction SilentlyContinue; "
          "if ($d) { '{0}|{1}|{2}' -f $d.BusType, $pd.MediaType, $pd.BusType }")
    rc, out, _ = run_capture(["powershell", "-NoProfile", "-Command", ps], 6)
    if rc == 0 and "|" in out:
        bus, _, rest = out.strip().partition("|")
        media_disk, _, bus_phys = rest.partition("|")
        return _classify_disk_kind(bus, media_disk or bus_phys)
    rc, out, _ = run_capture(["powershell", "-NoProfile", "-Command",
                              "Get-PhysicalDisk | Sort-Object DeviceId | Select-Object -First 1 | "
                              "ForEach-Object { '{0}|{1}' -f $_.BusType, $_.MediaType }"], 5)
    if rc == 0 and "|" in out:
        bus, _, media = out.strip().partition("|")
        return _classify_disk_kind(bus, media)
    return None


def _classify_disk_kind(bus: str, media: str) -> str | None:
    bus_l, media_l = (bus or "").lower(), (media or "").lower()
    ml = bus_l + " " + media_l
    is_ssd = "ssd" in ml
    is_hdd = "hdd" in ml or "hdd" in bus_l
    if "usb" in ml:
        if "nvme" in ml:
            return "USB-NVMe"
        if is_ssd:
            return "USB-SSD"
        if is_hdd:
            return "USB-HDD"
        return "USB"
    if "nvme" in ml:
        return "NVMe"
    if is_ssd:
        return "SSD"
    if is_hdd:
        return "HDD"
    return None


def _disk_kind(path: Path) -> str | None:
    if IS_LINUX:
        return _linux_disk_kind(path)
    if IS_WIN:
        return _win_disk_kind(path)
    return None


def _battery() -> tuple[float | None, bool | None]:
    if psutil is None:
        return None, None
    try:
        b = psutil.sensors_battery()
        if b is None:
            return None, None
        return round(b.percent, 0), bool(b.power_plugged)
    except Exception:  # noqa: BLE001
        return None, None


def _is_admin() -> bool | None:
    try:
        if IS_WIN:
            import ctypes
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        if hasattr(os, "geteuid"):
            return os.geteuid() == 0
    except Exception:  # noqa: BLE001
        pass
    return None


# ---------------------------------------------------------------- public

def probe(disk_path: Path | None = None) -> Profile:
    avx2, avx512 = _cpu_features()
    ram_total, ram_avail, swap_total, swap_used = _ram_info()
    gpus = detect_gpus()
    dpath = Path(disk_path) if disk_path else models_dir()
    dtotal, dfree = _disk(dpath)
    bat, ac = _battery()
    p = Profile(
        os_name=platform.system(),
        os_version=platform.release(),
        hostname=socket.gethostname(),
        arch=platform.machine(),
        python=platform.python_version(),
        cpu_name=_cpu_name(),
        cpu_cores=_cpu_cores(),
        cpu_threads=os.cpu_count() or 1,
        cpu_avx2=avx2,
        cpu_avx512=avx512,
        ram_total_mb=ram_total,
        ram_available_mb=ram_avail,
        swap_total_mb=swap_total,
        swap_used_mb=swap_used,
        gpus=gpus,
        disk_path=str(dpath),
        disk_total_gb=dtotal,
        disk_free_gb=dfree,
        disk_kind=_disk_kind(dpath),
        battery_percent=bat,
        on_ac=ac,
        admin=_is_admin(),
    )
    return p
