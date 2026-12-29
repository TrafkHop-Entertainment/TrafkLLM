#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
llmctl - manager for the local LLM stack (llama.cpp / DiskLLM, llama-swap, SearXNG, dsh, OGhidra).

Run it in a terminal; everything happens in the menus (arrow keys, Enter, q).
Programs are installed into ./Programs, models live in ./Models, settings in ./Config
and ./.llmctl, logs in ./Logs.

Only the Python standard library is used.
"""
from __future__ import annotations

import atexit
import glob
import json
import locale
import os
import re
import secrets
import select
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import termios
import textwrap
import threading
import time
import traceback
import tty
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
Root = Path(__file__).resolve().parent
ModelsDir = Root / "Models"
ChatDir = ModelsDir / "ChatBot"
ImageDir = ModelsDir / "ImageGen"
VideoDir = ModelsDir / "VideoGen"
EtcDir = ModelsDir / "ETC"
ConfigDir = Root / "Config"
LogsDir = Root / "Logs"
ProgramsDir = Root / "Programs"
PluginsDir = Root / "Plugins"
WorkspaceDir = Root / "Workspace"
ReferencesDir = Root / "References"
DocsDir = Root / "Docs"
KvCacheDir = Root / "KvCacheSSD"
StateDir = Root / ".llmctl"
RunDir = StateDir / "Run"

SettingsFile = StateDir / "Settings.json"
SwapConfigFile = ConfigDir / "LlamaSwap.yaml"
SearxngSettingsFile = ConfigDir / "SearxngSettings.yml"
ProxyKeyFile = StateDir / "ProxyKey.txt"
InstallLog = LogsDir / "Install.log"
AppLog = LogsDir / "Llmctl.log"

DshDir = ProgramsDir / "DeepseekHarness"
LlamaCppDir = ProgramsDir / "LlamaCpp"
LlamaSwapDir = ProgramsDir / "LlamaSwap"
SdDir = ProgramsDir / "StableDiffusionCpp"
SdServerBin = SdDir / "build/bin/sd-server"
SdModelName = "image-gen"                       # the name of the image / video server inside llama-swap
SearxngDir = ProgramsDir / "Searxng"
ProxyDir = ProgramsDir / "SearxngProxy"
DiskLlmDir = ProgramsDir / "DiskLlm"
OghidraDir = ProgramsDir / "OGhidra"

Arch = "linux-arm64" if os.uname().machine in ("aarch64", "arm64") else "linux-amd64"
LlamaBin = LlamaCppDir / "build/bin/llama-server"
DiskBin = DiskLlmDir / "build/bin/llama-server"
SwapBin = LlamaSwapDir / f"build/llama-swap-{Arch}"

LegacyDirs = {"deepseek-harness": "DeepseekHarness", "llama.cpp": "LlamaCpp", "llama-swap": "LlamaSwap",
              "searxng": "Searxng", "searxng-proxy": "SearxngProxy", "diskllm-llama.cpp": "DiskLlm",
              "OGhidra": "OGhidra"}

# --------------------------------------------------------------------------
# Terminal look (same style as the reference scripts)
# --------------------------------------------------------------------------
IsTty = sys.stdout.isatty()
Utf = "UTF" in (os.environ.get("LC_ALL") or os.environ.get("LC_CTYPE") or os.environ.get("LANG") or "").upper()


def Ansi(Code: str) -> str:
    return f"\x1b[{Code}m" if IsTty else ""


Reset, Bold, Dim, Reverse = Ansi("0"), Ansi("1"), Ansi("2"), Ansi("7")
Green, Yellow, Red, Cyan = Ansi("32"), Ansi("33"), Ansi("31"), Ansi("36")
if Utf:
    BarFull, BarEmpty, OkMark, BadMark = "█", "░", "✓", "✗"
    SpinChars = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    DotOn, DotOff, DotBad, DotWait = "●", "○", "✗", "◐"
else:
    BarFull, BarEmpty, OkMark, BadMark = "#", "-", "+", "x"
    SpinChars = "|/-\\"
    DotOn, DotOff, DotBad, DotWait = "*", "o", "x", "~"

# --------------------------------------------------------------------------
# Settings (machine profile values and general settings in one file)
# --------------------------------------------------------------------------
Defaults: dict = {
    # machine profile
    "Mode": "", "VramSafetyMarginMb": 0, "TtlSeconds": 600,
    "KvSsdEnabled": 0, "SwapSizeGb": 16,
    # general
    "LlamaSwapListen": "127.0.0.1:8090", "SearxngPort": 8888, "ProxyPort": 3000, "DshPort": 3080,
    "Parallel": 1, "HealthTimeoutS": 1800, "CtxCapTokens": 0, "SwapShare": 50, "MmprojComputeMb": 1536, "CtxWarnMb": 4096,
    "VisionPattern": "llava|vision", "KvSsdWindowTokens": 16384, "NglOverheadMb": 512, "ExtraArgs": "",
    "VramBudgetMb": 0, "AmdUseGtt": True, "MemoryMode": "auto", "RamReserveMb": 2048,
    "OghidraModel": "", "OghidraEmbedding": "", "GhidraDir": "", "SwapPath": "", "DshDefaultModel": "",
    "DshShellTimeout": 390, "DshLlmTimeout": 30, "StoreShowAll": False,
    "LlamaSwapPr1196": False,
    "AutoStart": ["LlamaSwap", "Searxng", "SearxngProxy", "Dsh"],
}
Presets = {
    "laptop": {"VramSafetyMarginMb": 1536, "TtlSeconds": 300, "KvSsdEnabled": 0, "SwapSizeGb": 24},
    "desktop": {"VramSafetyMarginMb": 256, "TtlSeconds": 1200, "KvSsdEnabled": 0, "SwapSizeGb": 8},
}
Cfg: dict = dict(Defaults)


def LoadSettings():
    Cfg.clear()
    Cfg.update(Defaults)
    try:
        Saved = json.loads(SettingsFile.read_text())
        Cfg.update({K: V for K, V in Saved.items() if K in Defaults})
    except Exception:
        pass


def SaveSettings():
    StateDir.mkdir(parents=True, exist_ok=True)
    SettingsFile.write_text(json.dumps(Cfg, indent=2, ensure_ascii=False))


def Log(Message: str):
    try:
        LogsDir.mkdir(parents=True, exist_ok=True)
        with open(AppLog, "a") as Handle:
            Handle.write(f"{time.strftime('%F %T')} {Message}\n")
    except OSError:
        pass


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
AnsiPattern = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
Notes: list[str] = []


def Note(Message: str):
    """Short info line shown under the current install step."""
    Notes.append(Message)


def Out(Cmd, Timeout=6, Cwd=None, Env=None, Merge=False) -> str:
    """Run a command, return stdout (empty string on failure). Merge=True also returns stderr."""
    try:
        Vars = dict(os.environ)
        Vars.update(Env or {})
        Result = subprocess.run([str(C) for C in Cmd], capture_output=True, text=True,
                                timeout=Timeout, cwd=Cwd, env=Vars)
    except Exception:
        return ""
    if Merge:
        return (Result.stdout or "") + (Result.stderr or "")
    return Result.stdout if Result.returncode == 0 else ""


def Human(Size: float) -> str:
    Size = float(Size)
    for Unit in ("B", "KB", "MB", "GB", "TB"):
        if Size < 1024 or Unit == "TB":
            return f"{int(Size)} B" if Unit == "B" else f"{Size:.1f} {Unit}"
        Size /= 1024
    return ""


def FormatTime(Seconds: float) -> str:
    Seconds = max(0, int(Seconds))
    if Seconds >= 3600:
        return f"{Seconds // 3600}:{Seconds % 3600 // 60:02d}:{Seconds % 60:02d}"
    return f"{Seconds // 60}:{Seconds % 60:02d}"


def Bar(Percent: int, Width: int) -> str:
    Percent = max(0, min(100, Percent))
    Fill = Percent * Width // 100
    return BarFull * Fill + BarEmpty * (Width - Fill)


def PortOpen(Port: int, Host="127.0.0.1", Timeout=0.25) -> bool:
    try:
        with socket.create_connection((Host, int(Port)), timeout=Timeout):
            return True
    except OSError:
        return False


def HttpOk(Url: str, Timeout=0.4) -> bool:
    try:
        with urllib.request.urlopen(Url, timeout=Timeout) as Response:
            return 200 <= Response.status < 300
    except Exception:
        return False


def PortOwner(Port: int):
    """-> (pid, name) or None"""
    Text = Out(["ss", "-ltnpH", f"sport = :{Port}"])
    Match = re.search(r'\("([^"]+)",pid=(\d+)', Text)
    return (int(Match.group(2)), Match.group(1)) if Match else None


def KillPort(Port: int) -> bool:
    Owner = PortOwner(Port)
    if not Owner:
        return False
    try:
        os.kill(Owner[0], signal.SIGTERM)
        time.sleep(1)
        return True
    except OSError:
        return False


def SwapFreeMb() -> int:
    try:
        for Line in Path("/proc/meminfo").read_text().splitlines():
            if Line.startswith("SwapFree:"):
                return int(Line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def RamGb():
    try:
        Values = {}
        for Line in Path("/proc/meminfo").read_text().splitlines():
            Key, Value = Line.split(":")
            Values[Key] = int(Value.split()[0]) / 1048576
        return Values["MemAvailable"], Values["MemTotal"]
    except Exception:
        return 0.0, 0.0


def LastError(Lines) -> str:
    """One short line describing what went wrong, taken from the tail of a command's output."""
    Lines = [AnsiPattern.sub("", L).strip() for L in Lines if L.strip()]
    for Line in reversed(Lines):
        if re.search(r"(?i)\b(error|fatal|failed|fehler|schwerwiegend|cannot|not found|denied)\b", Line):
            return Line[:110]
    return Lines[-1][:110] if Lines else "unknown error"


# --------------------------------------------------------------------------
# Hardware
# --------------------------------------------------------------------------
def PciVendors() -> set[str]:
    """PCI vendor ids of the graphics devices (0x10de NVIDIA, 0x1002 AMD), read from /sys: works without any driver."""
    Found = set()
    for Card in glob.glob("/sys/class/drm/card*/device/vendor"):
        try:
            Found.add(Path(Card).read_text().strip())
        except OSError:
            pass
    return Found


def GpuVendor() -> str:
    if shutil.which("nvidia-smi") and Out(["nvidia-smi", "-L"]).strip().startswith("GPU"):
        return "nvidia"
    Vendors = PciVendors()
    if "0x10de" in Vendors:
        return "nvidia"                         # the card is there, even if its driver does not answer (see NvidiaDriverProblem)
    if "0x1002" in Vendors:
        return "amd"
    return ""


def NvidiaLoadedVersion() -> str:
    """Version of the NVIDIA kernel module that is loaded right now ('' if none)."""
    try:
        Match = re.search(r"(\d+\.\d+(?:\.\d+)?)", Path("/proc/driver/nvidia/version").read_text().splitlines()[0])
        return Match.group(1) if Match else ""
    except (OSError, IndexError):
        return ""


def NvidiaLibVersion() -> str:
    """Version of the installed NVIDIA libraries (package nvidia-utils)."""
    Match = re.match(r"nvidia-utils\s+(\d+(?:\.\d+)*)", Out(["pacman", "-Q", "nvidia-utils"]).strip()) if shutil.which("pacman") else None
    return Match.group(1) if Match else ""


def NvidiaDriverProblem() -> str:
    """'' when there is no NVIDIA card or its driver works, otherwise what is wrong."""
    if "0x10de" not in PciVendors():
        return ""
    if not shutil.which("nvidia-smi"):
        return "NVIDIA card found, but nvidia-smi is missing (package nvidia-utils, it also contains the Vulkan driver)"
    try:
        Result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as Error:
        return f"NVIDIA card found, but nvidia-smi does not run: {Error}"
    if Result.returncode == 0 and Result.stdout.strip().startswith("GPU"):
        return ""
    Reason = ((Result.stderr or Result.stdout).strip().splitlines() or ["no answer"])[0][:120]
    if "mismatch" in Reason.lower():
        Loaded, Libs = NvidiaLoadedVersion(), NvidiaLibVersion()
        Versions = f" The loaded kernel module is {Loaded or 'older'}, the installed libraries are {Libs or 'newer'}." if (Loaded or Libs) and Loaded != Libs else ""
        return ("NVIDIA driver/library version mismatch: the new driver was installed by the system update, but the old kernel module "
                f"is still loaded.{Versions} Reboot the PC, the new module is only loaded at boot")
    return (f"NVIDIA card found, but its driver does not answer ({Reason}). After a kernel update reboot the PC first. "
            "Otherwise install the driver for your kernel (nvidia-open or nvidia-dkms with the kernel headers)")


def CpuInfo() -> str:
    try:
        return Path("/proc/cpuinfo").read_text()
    except OSError:
        return ""


def NvidiaMem() -> tuple[int, int]:
    try:
        Total, Free = Out(["nvidia-smi", "--query-gpu=memory.total,memory.free",
                           "--format=csv,noheader,nounits"]).splitlines()[0].split(",")
        return int(Total), int(Free)
    except Exception:
        return 0, 0


def AmdMem() -> tuple[int, int, int]:
    """-> (vram_total, vram_free, gtt_free) in MB of the device with the most VRAM"""
    Best = (0, 0, 0)
    for Device in glob.glob("/sys/class/drm/card*/device"):
        Dir = Path(Device)
        try:
            Total = int((Dir / "mem_info_vram_total").read_text())
            Used = int((Dir / "mem_info_vram_used").read_text())
        except Exception:
            continue
        GttFree = 0
        try:
            GttFree = (int((Dir / "mem_info_gtt_total").read_text()) - int((Dir / "mem_info_gtt_used").read_text())) // 1048576
        except Exception:
            pass
        if Total // 1048576 >= Best[0]:
            Best = (Total // 1048576, (Total - Used) // 1048576, GttFree)
    return Best


GpuProbe: dict = {}


def KernelNeedsReboot() -> bool:
    """True when the running kernel was replaced by an update: its modules are gone and drivers may not load."""
    return Path("/usr/lib/modules").is_dir() and not Path("/usr/lib/modules", os.uname().release).exists()


def VulkanReport() -> str:
    """The lines of vulkaninfo that say which devices exist or why there is none."""
    if not shutil.which("vulkaninfo"):
        return ""
    Lines = Out(["vulkaninfo", "--summary"], Timeout=25, Merge=True).splitlines()
    Found = [L.strip() for L in Lines if re.search(r"deviceName|driverName|ERROR|error|Cannot|failed", L)]
    return " | ".join(Found[:6]) or " | ".join(L.strip() for L in Lines[:4])


def GpuDevices(Force=False):
    """Real GPUs that llama.cpp can use -> [(id, name)]. Software renderers (llvmpipe) do not count.
    None = cannot be asked yet (llama.cpp not built)."""
    if not LlamaBin.exists():
        return None
    Stamp = LlamaBin.stat().st_mtime
    if not Force and GpuProbe.get("Stamp") == Stamp:
        return GpuProbe["Devices"]
    Text = Out([LlamaBin, "--list-devices"], Timeout=25, Merge=True)
    if not Text.strip():
        return None                                 # binary did not run at all
    Found: list[tuple[str, str]] = []
    for Line in Text.splitlines():
        Match = re.match(r"\s*((?:Vulkan|CUDA|ROCm|HIP)\d+):\s*(.+)", Line) \
            or re.match(r"\s*ggml_vulkan:\s*(\d+)\s*=\s*(.+?)\s*\|", Line)
        if Match and (Match.group(1), Match.group(2).strip()) not in Found:
            Found.append((Match.group(1), Match.group(2).strip()))
    Real = [D for D in Found if not re.search(r"(?i)llvmpipe|lavapipe|swiftshader|software", D[1])]
    GpuProbe.update(Stamp=Stamp, Devices=Real)
    return Real


def GpuUsable() -> bool:
    Devices = GpuDevices()
    return True if Devices is None else bool(Devices)


HwCache: tuple[float, dict] = (0.0, {})


def Hardware(Force=False) -> dict:
    """Detects GPU and memory. On an AMD iGPU (unified memory) VRAM + GTT count as GPU memory, capped by free RAM.
    While llama-swap runs (a model may be loaded) the values from the last idle moment are used."""
    global HwCache
    if not Force and time.time() - HwCache[0] < 4 and HwCache[1]:
        return HwCache[1]
    Vendor = GpuVendor()
    Avail, Total = RamGb()
    RamAvail, RamTotal = int(Avail * 1024), int(Total * 1024)
    VramTotal = VramFree = GttFree = 0
    if Vendor == "nvidia":
        VramTotal, VramFree = NvidiaMem()
    elif Vendor == "amd":
        VramTotal, VramFree, GttFree = AmdMem()
    Mode = Cfg["MemoryMode"]
    Unified = Mode == "unified" or (Mode == "auto" and Vendor == "amd" and
                                    ("Radeon" in CpuInfo() or 0 < VramTotal <= 4096))
    GpuRaw = VramFree + (GttFree if Vendor == "amd" and Cfg["AmdUseGtt"] else 0)
    if Unified:
        GpuRaw = min(GpuRaw, RamAvail)          # GTT is system RAM
    CacheFile = StateDir / "Hardware.json"
    if ServicePid("LlamaSwap"):
        try:
            Cached = json.loads(CacheFile.read_text())
            GpuRaw, RamAvail = Cached["GpuRaw"], Cached["RamAvail"]
        except Exception:
            pass
    else:
        StateDir.mkdir(parents=True, exist_ok=True)
        CacheFile.write_text(json.dumps({"GpuRaw": GpuRaw, "RamAvail": RamAvail}))
    GpuOk = GpuUsable() if Vendor else False
    if Vendor and not GpuOk:
        GpuRaw = 0                              # llama.cpp only sees a software renderer: do not plan with the GPU
    if Cfg["VramBudgetMb"] > 0:
        GpuRaw = int(Cfg["VramBudgetMb"])
    GpuBudget = max(0, GpuRaw - int(Cfg["VramSafetyMarginMb"])) if GpuRaw > 0 else 0
    RamBudget = max(0, RamAvail - int(Cfg["RamReserveMb"]))
    SwapBudget = SwapFreeMb() * max(0, min(100, int(Cfg["SwapShare"]))) // 100
    Hw = dict(Vendor=Vendor, Unified=Unified, VramTotal=VramTotal, GpuBudget=GpuBudget, GpuOk=GpuOk,
              RamBudget=RamBudget, RamTotal=RamTotal, RamAvail=RamAvail, SwapBudget=SwapBudget)
    HwCache = (time.time(), Hw)
    return Hw


def HwSignature() -> str:
    Hw = Hardware()
    return f"{os.uname().nodename}|{Hw['Vendor']}|{Hw['VramTotal']}|{Hw['RamTotal'] // 1024}|{int(Hw['GpuOk'])}"


def HwSummary() -> str:
    Hw = Hardware()
    Kind = {"nvidia": "NVIDIA", "amd": "AMD iGPU (unified)" if Hw["Unified"] else "AMD"}.get(Hw["Vendor"], "no GPU")
    if Hw["Vendor"] and not Hw["GpuOk"]:
        Kind = "no usable GPU (llama.cpp sees no Vulkan driver)"
    Swap = f" · swap {Hw['SwapBudget']} MB" if Hw.get("SwapBudget") else ""
    return f"{Kind} · GPU budget {Hw['GpuBudget']} MB · RAM budget {Hw['RamBudget']} MB{Swap}"


def DeriveProfile() -> dict:
    Hw = Hardware()
    Gb = Hw["RamTotal"] / 1024
    DedicatedNvidia = Hw["Vendor"] == "nvidia" and not Hw["Unified"]
    return {"VramSafetyMarginMb": 256 if DedicatedNvidia else 1536,
            "TtlSeconds": 300 if Gb < 16 else (600 if Gb < 48 else 1200),
            "KvSsdEnabled": 0,
            "SwapSizeGb": 24 if Gb < 16 else (16 if Gb <= 32 else 8)}


def ApplyPreset(Mode: str):
    """Mode: laptop | desktop | auto (derived from the hardware)"""
    Cfg.update(DeriveProfile() if Mode == "auto" else Presets[Mode])
    Cfg["Mode"] = Mode
    SaveSettings()


# --------------------------------------------------------------------------
# GGUF reader, KV cache and layer estimates
# --------------------------------------------------------------------------
ScalarTypes = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
               6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}
MetaCache: dict | None = None


def ReadValue(Handle, Type):
    if Type in ScalarTypes:
        Fmt, Size = ScalarTypes[Type]
        return struct.unpack(Fmt, Handle.read(Size))[0]
    if Type == 8:
        Length = struct.unpack("<Q", Handle.read(8))[0]
        return Handle.read(Length).decode("utf-8", "replace")
    if Type == 9:
        ItemType, Count = struct.unpack("<IQ", Handle.read(12))
        if ItemType in ScalarTypes:
            if Count <= 4096:
                return [ReadValue(Handle, ItemType) for _ in range(Count)]
            Handle.seek(ScalarTypes[ItemType][1] * Count, 1)
            return None
        if ItemType == 8:
            for _ in range(Count):
                Handle.seek(struct.unpack("<Q", Handle.read(8))[0], 1)
            return None
        raise ValueError("nested arrays are not supported")
    raise ValueError(f"unknown GGUF type {Type}")


def ParseGguf(Path_: Path) -> dict:
    Wanted = {"block_count": "Layers", "context_length": "Ctx", "embedding_length": "Embd",
              "attention.head_count": "Heads", "attention.head_count_kv": "HeadsKv",
              "attention.key_length": "KeyLen", "attention.value_length": "ValLen", "expert_count": "Experts"}
    Meta: dict = {}
    try:
        with open(Path_, "rb") as Handle:
            if Handle.read(4) != b"GGUF":
                return {"Error": "not a GGUF file"}
            struct.unpack("<I", Handle.read(4))
            _Tensors, Count = struct.unpack("<QQ", Handle.read(16))
            Architecture = None
            for _ in range(Count):
                KeyLength = struct.unpack("<Q", Handle.read(8))[0]
                Key = Handle.read(KeyLength).decode("utf-8", "replace")
                Type = struct.unpack("<I", Handle.read(4))[0]
                if Architecture and Key.startswith("tokenizer."):
                    break                      # everything needed comes before the tokenizer
                Value = ReadValue(Handle, Type)
                if Key == "general.architecture":
                    Architecture = Value
                    Meta["Arch"] = Value
                elif Key == "general.name":
                    Meta["Name"] = Value
                elif Architecture and Key.startswith(Architecture + "."):
                    Sub = Key[len(Architecture) + 1:]
                    if Sub in Wanted and Value is not None:
                        Meta[Wanted[Sub]] = Value
    except Exception as Error:
        Meta["Error"] = str(Error)
    return Meta


def GgufMeta(Path_: Path) -> dict:
    global MetaCache
    if MetaCache is None:
        try:
            MetaCache = json.loads((StateDir / "GgufCache.json").read_text())
        except Exception:
            MetaCache = {}
    Stat = Path_.stat()
    Key = str(Path_)
    Cached = MetaCache.get(Key)
    if Cached and Cached["Size"] == Stat.st_size and Cached["Mtime"] == int(Stat.st_mtime):
        return Cached["Meta"]
    Meta = ParseGguf(Path_)
    MetaCache[Key] = {"Size": Stat.st_size, "Mtime": int(Stat.st_mtime), "Meta": Meta}
    try:
        StateDir.mkdir(parents=True, exist_ok=True)
        (StateDir / "GgufCache.json").write_text(json.dumps(MetaCache))
    except OSError:
        pass
    return Meta


def MaxOf(Value):
    return max(Value) if isinstance(Value, list) and Value else (Value if isinstance(Value, (int, float)) else 0)


def KvCacheMb(Meta: dict, Ctx: int) -> float:
    """f16 KV cache: layers * ctx * kv_heads * (k_dim + v_dim) * 2 bytes"""
    Layers, KvHeads, Heads = Meta.get("Layers", 0), MaxOf(Meta.get("HeadsKv", 0)), MaxOf(Meta.get("Heads", 0))
    KeyDim = Meta.get("KeyLen") or (Meta.get("Embd", 0) // Heads if Heads else 0)
    ValDim = Meta.get("ValLen") or KeyDim
    KvHeads = KvHeads or Heads
    if not (Layers and KvHeads and KeyDim):
        return 0.0
    return Layers * Ctx * KvHeads * (KeyDim + ValDim) * 2 / 1048576


def ComputeNgl(SizeBytes: int, Layers: int, FreeMb: int, MmprojMb: float, KvMb: float) -> int:
    """Weights per layer plus the proportional KV cache; everything fits -> 999."""
    if Layers <= 0 or FreeMb <= 0:
        return 0
    ModelMb = SizeBytes / 1048576
    Avail = FreeMb - Cfg["NglOverheadMb"] - MmprojMb
    if Avail <= 0:
        return 0
    if Avail >= ModelMb + KvMb:
        return 999
    PerLayer = ModelMb / (Layers + 1) + KvMb / Layers
    return max(0, min(Layers, int(Avail // PerLayer)))


# --------------------------------------------------------------------------
# Models, mmproj matching, llama-swap config
# --------------------------------------------------------------------------
ShardPattern = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
OverrideExt = ("ctx", "ngl", "kvssd", "cpuonly", "ncpumoe", "nkvo", "mmprojcpu", "mmproj", "args")


@dataclass
class Model:
    Path: Path
    Id: str
    Base: str
    Meta: dict
    Size: int
    Mmproj: Path | None = None
    MmSrc: str = ""

    @property
    def Dir(self) -> Path:
        return self.Path.parent


ModelConfigDir = ConfigDir / "ModelConfigs"


def OverrideFile(M: Model, Ext: str) -> Path:
    """Config/ModelConfigs/<same sub folder as in Models/ChatBot>/<model>.<ext>"""
    try:
        Rel = M.Dir.relative_to(ChatDir)
    except ValueError:
        Rel = Path()
    return ModelConfigDir / Rel / f"{M.Base}.{Ext}"


def ReadOverride(M: Model, Ext: str):
    File = OverrideFile(M, Ext)
    try:
        Value = File.read_text().strip()
        return Value if Value != "" else None
    except OSError:
        return None


def WriteOverride(M: Model, Ext: str, Value):
    File = OverrideFile(M, Ext)
    if Value is None:
        File.unlink(missing_ok=True)
    else:
        File.parent.mkdir(parents=True, exist_ok=True)
        File.write_text(f"{Value}\n")


def SearchDirs() -> list[Path]:
    """Models/ChatBot and its sub folders (sort them as you like)."""
    Dirs = [ChatDir]
    if ChatDir.is_dir():
        Dirs += sorted(D for D in ChatDir.iterdir() if D.is_dir() and not D.name.startswith("."))
    return Dirs


def MigrateModels() -> list[str]:
    """Chat models that still lie directly in Models/ (or in the old Laptop/Desktop folders) move into Models/ChatBot."""
    Messages = []
    if not ModelsDir.is_dir():
        return Messages
    Categories = {ChatDir, ImageDir, VideoDir, EtcDir}
    for Item in sorted(ModelsDir.iterdir()):
        if Item in Categories:
            continue
        Wanted = (Item.is_file() and Item.suffix.lower() == ".gguf") or (Item.is_dir() and Item.name in ("Laptop", "Desktop"))
        if not Wanted:
            continue
        ChatDir.mkdir(parents=True, exist_ok=True)
        if (ChatDir / Item.name).exists():
            Messages.append(f"Models/{Item.name} left alone: Models/ChatBot/{Item.name} already exists")
            continue
        try:
            Item.rename(ChatDir / Item.name)
            Messages.append(f"moved Models/{Item.name} -> Models/ChatBot/{Item.name}")
        except OSError as Error:
            Messages.append(f"could not move Models/{Item.name}: {Error}")
    return Messages


def Normalize(Text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", Text.lower()).strip("-")


def MmprojStem(Name: str) -> str:
    Stem = Normalize(re.sub(r"\.gguf$", "", Name, flags=re.I))
    Stem = re.sub(r"(^|-)mmproj(-|$)", "-", Stem).strip("-")
    return re.sub(r"-(f16|f32|bf16|q\d\w*)$", "", Stem)


def CommonPrefix(A: str, B: str) -> int:
    Count = 0
    for X, Y in zip(A, B):
        if X != Y:
            break
        Count += 1
    return Count


def DiscoverModels() -> tuple[list[Model], list[Path]]:
    Models: list[Model] = []
    Mmprojs: list[Path] = []
    for Dir in SearchDirs():
        for File in sorted(Dir.glob("*.gguf")):
            Shard = ShardPattern.search(File.name)
            if Shard and int(Shard.group(1)) != 1:
                continue                        # only the first shard counts
            Meta = GgufMeta(File)
            if "mmproj" in File.name.lower() or Meta.get("Arch") == "clip":
                Mmprojs.append(File)
                continue
            Size = File.stat().st_size
            if Shard:
                Prefix = File.name[:Shard.start()]
                Size = sum(X.stat().st_size for X in Dir.glob(Prefix + "-*-of-*.gguf"))
            Base = File.stem
            Id = re.sub(r"-+", "-", re.sub(r"[^a-z0-9]", "-", Base.lower())).strip("-")
            Models.append(Model(File, Id, Base, Meta, Size))
    Seen: dict[str, int] = {}
    for M in Models:                            # same name in two folders
        Seen[M.Id] = Seen.get(M.Id, 0) + 1
        if Seen[M.Id] > 1:
            M.Id += f"-{Seen[M.Id]}"
    AssignMmproj(Models, Mmprojs)
    return Models, Mmprojs


def AssignMmproj(Models: list[Model], Mmprojs: list[Path]):
    for M in Models:
        Override = ReadOverride(M, "mmproj")
        if Override:
            if Override.lower() in ("none", "off", "0"):
                M.MmSrc = "off (override)"
                continue
            Hit = next((P for P in Mmprojs if P.name == Override and P.parent == M.Dir), None) \
                or next((P for P in Mmprojs if P.name == Override), None)
            if Hit:
                M.Mmproj, M.MmSrc = Hit, "override"
                continue
        Best, BestCount, Tie = None, 0, False
        for P in [X for X in Mmprojs if X.parent == M.Dir]:
            Stem = MmprojStem(P.name)
            Count = CommonPrefix(Normalize(M.Base), Stem)
            if Stem and Count >= 8 and Count >= 0.6 * len(Stem):
                if Count > BestCount:
                    Best, BestCount, Tie = P, Count, False
                elif Count == BestCount:
                    Tie = True
        if Best and not Tie:
            M.Mmproj, M.MmSrc = Best, "name"
    Pattern = re.compile(Cfg["VisionPattern"], re.I) if Cfg["VisionPattern"] else None
    for Dir in {M.Dir for M in Models}:         # leftover: exactly one mmproj <-> one vision model
        Used = {M.Mmproj for M in Models if M.Mmproj}
        Free = [P for P in Mmprojs if P.parent == Dir and P not in Used]
        Left = [M for M in Models if M.Dir == Dir and not M.Mmproj and not M.MmSrc and Pattern and Pattern.search(M.Base)]
        if len(Free) == 1 and len(Left) == 1:
            Left[0].Mmproj, Left[0].MmSrc = Free[0], "vision pattern"


def Quote(Arg: str) -> str:
    return Arg if Arg == "${PORT}" else shlex.quote(Arg)


DshMinCtx = 32768                               # dsh's own prompt and tools take about 9,000 tokens; with the compaction patch 32k leaves room to chat


def BuildEntry(M: Model, FreeMb: int) -> dict:
    Warn: list[str] = []
    CtxOverride = ReadOverride(M, "ctx")
    if CtxOverride and CtxOverride.isdigit():
        Ctx = int(CtxOverride)
    elif M.Meta.get("Ctx"):
        Ctx = int(M.Meta["Ctx"])
    else:
        Ctx = 4096
        Warn.append("context length not found in the GGUF, fallback 4096")
    Kv = KvCacheMb(M.Meta, Ctx)
    if Kv > Cfg["CtxWarnMb"]:
        Warn.append(f"KV cache ~{Kv / 1024:.1f} GB at ctx={Ctx}")
    MmprojMb = M.Mmproj.stat().st_size / 1048576 if M.Mmproj else 0
    Layers = int(M.Meta.get("Layers", 0))
    KvSsd = (ReadOverride(M, "kvssd") or str(Cfg["KvSsdEnabled"])) == "1"
    if Ctx < DshMinCtx and not KvSsd:
        Warn.append(f"context {Ctx} is small for dsh: its own prompt and tools take about 9000 tokens, it needs about {DshMinCtx} (fewer = the chat runs full after a few messages)")
    CpuOnly = (ReadOverride(M, "cpuonly") or "0") == "1"
    NglOverride = ReadOverride(M, "ngl")
    if NglOverride and re.fullmatch(r"-?\d+", NglOverride):
        Ngl, NglSrc = int(NglOverride), "override"
    elif Layers and FreeMb > 0:
        Ngl, NglSrc = ComputeNgl(M.Size, Layers, FreeMb, MmprojMb, Kv), "computed"
    else:
        Ngl, NglSrc = 0, "no GPU or metadata"
    Common = ["--model", str(M.Path), "--port", "${PORT}", "--host", "127.0.0.1",
              "--ctx-size", str(Ctx), "--parallel", str(Cfg["Parallel"])]
    DshCtx = Ctx
    if KvSsd:
        Mode, Ngl = "KvSsd", 0
        Window = min(Ctx, int(Cfg["KvSsdWindowTokens"]))
        DshCtx = Window                                 # the window is the real limit: more tokens do not fit ("failed to find a memory slot")
        if Window < DshMinCtx:
            Warn.append(f"SSD KV window is {Window} tokens and that is the real limit of the conversation (the context {Ctx} is only nominal): "
                        f"prompt + chat + images must fit into it, dsh's own prompt alone is about 9000. dsh needs about {DshMinCtx} "
                        "(Settings > 'SSD KV: tokens kept in RAM', costs RAM or swap)")
        Args = [str(DiskBin)] + Common + ["--n-gpu-layers", "0", "--kv-backend", "ssd",
                "--kv-path", str(KvCacheDir / f"{M.Id}.kv"), "--kv-window", str(Window)]
    elif CpuOnly:
        Mode, Ngl = "Cpu", 0
        Args = [str(DiskBin)] + Common + ["--n-gpu-layers", "0"]
    else:
        Mode = "Gpu"
        Args = [str(LlamaBin)] + Common + ["--n-gpu-layers", str(Ngl)]
        Moe = ReadOverride(M, "ncpumoe")
        if Moe and Moe.isdigit():
            Args += ["--n-cpu-moe", Moe]
        if ReadOverride(M, "nkvo") == "1":
            Args += ["--no-kv-offload"]             # the KV cache stays in RAM, the VRAM is for the model's layers
    if M.Mmproj:
        Args += ["--mmproj", str(M.Mmproj)]
        if ReadOverride(M, "mmprojcpu") == "1":
            Args += ["--no-mmproj-offload"]         # the vision projector runs on the CPU: no VRAM needed, no crash when the VRAM is full
    Extra = " ".join(X for X in (Cfg["ExtraArgs"], ReadOverride(M, "args") or "") if X)
    Cmd = " ".join(Quote(A) for A in Args) + (" " + Extra if Extra else "")
    return dict(Id=M.Id, Ctx=Ctx, DshCtx=DshCtx, Ngl=Ngl, NglSrc=NglSrc, Kv=Kv, Mode=Mode, Cmd=Cmd, Warn=Warn,
                Layers=Layers, CtxOverride=bool(CtxOverride), Moe=bool(ReadOverride(M, "ncpumoe") not in (None, "0")))


def SdSwapEntry() -> list[str]:
    """The image / video server as one more llama-swap "model": using it unloads the chat model (and the other way round).
    Its web page is reachable at /upstream/image-gen/, it finds the files below Models/ImageGen and Models/VideoGen."""
    Args = [str(SdServerBin), "--listen-ip", "127.0.0.1", "--listen-port", "${PORT}",
            "--model-dir", str(ImageDir), "--model-dir", str(VideoDir),
            "--offload-to-cpu", "--vae-tiling", "--diffusion-fa"]     # weights wait in RAM, the VRAM holds only what runs
    Cmd = " ".join(A if A == "${PORT}" else shlex.quote(A) for A in Args)
    return [f'  "{SdModelName}":', "    ttl: 1800", "    checkEndpoint: /v1/models", "    cmd: '" + Cmd.replace("'", "''") + "'"]


def SdUrl() -> str:
    return f"http://127.0.0.1:{Cfg['LlamaSwapListen'].rsplit(':', 1)[-1]}/upstream/{SdModelName}/"


def WriteSwapConfig(Models: list[Model] | None = None) -> list[dict]:
    if Models is None:
        Models, _ = DiscoverModels()
    Free = Hardware()["GpuBudget"]
    Entries = [BuildEntry(M, Free) for M in Models]
    Sd = SdServerBin.exists()
    Lines = [f"healthCheckTimeout: {Cfg['HealthTimeoutS']}", 'logToStdout: "both"', "",
             "models:" if Entries or Sd else "models: {}"]
    if Sd:
        Lines += SdSwapEntry()
    for E in Entries:
        Lines += [f'  "{E["Id"]}":', f"    ttl: {Cfg['TtlSeconds']}", "    cmd: '" + E["Cmd"].replace("'", "''") + "'"]
    ConfigDir.mkdir(parents=True, exist_ok=True)
    SwapConfigFile.write_text("\n".join(Lines) + "\n")
    return Entries


# --------------------------------------------------------------------------
# dsh: ONE custom provider that holds all local models (rewritten on every start)
# --------------------------------------------------------------------------
DshModelsFile = ConfigDir / "LlmctlModels.cordis.yml"
DshProvider = "llama-swap"
DshKeyEnv = "LLMCTL_API_KEY"


def Yq(Value) -> str:
    return json.dumps(Value, ensure_ascii=False)       # a JSON string is a valid YAML string


DshDocsDir = StateDir / "Docs"


def EnsureDshWorkspace() -> Path:
    """dsh creates its first-use workspace at <documentsDirectory>/deepseek-harness/default-workspace (normally in the
    system Documents folder). documentsDirectory points at .llmctl/Docs instead, and that default-workspace is a symlink
    to the real Workspace folder; dsh resolves symlinks, so sessions start in Workspace/."""
    Link = DshDocsDir / "deepseek-harness" / "default-workspace"
    Link.parent.mkdir(parents=True, exist_ok=True)
    WorkspaceDir.mkdir(parents=True, exist_ok=True)
    if Link.is_symlink() and Path(os.readlink(Link)) != WorkspaceDir:
        Link.unlink()
    if not Link.exists() and not Link.is_symlink():
        Link.symlink_to(WorkspaceDir, target_is_directory=True)
    return DshDocsDir


def WriteDshModels(Models: list[Model] | None = None, Entries: list[dict] | None = None) -> int:
    """Writes the dsh patch: the shell timeout plus every model of the Models folder. dsh gets it through --patch when it
    starts, so new, removed or re-tuned models show up without touching the web UI. Returns the number of models."""
    if Models is None:
        Models, _ = DiscoverModels()
    if Entries is None:
        Free = Hardware()["GpuBudget"]
        Entries = [BuildEntry(M, Free) for M in Models]
    # dsh ships with a short shell timeout; the row restates the whole bash-sandbox row of dsh-base with longer limits
    TimeoutMs = max(1, int(Cfg["DshShellTimeout"])) * 1000
    LlmMs = min(2_147_483_647, max(1, int(Cfg["DshLlmTimeout"])) * 60_000)      # the largest timer dsh accepts
    Lines = ["# Written by llmctl on every start - changes here are overwritten.",
             "- id: bash-sandbox", "  name: '@deepseek-ai/dsh-bash-sandbox'",
             "  disabled: !!js process.platform === 'win32'", "  config:",
             f"    timeoutMs: {TimeoutMs}", f"    maxTimeoutMs: {max(TimeoutMs, 600000)}",
             "- id: workspace-controller", "  name: '@deepseek-ai/dsh-api-workspace-controller'", "  config:",
             f"    documentsDirectory: {Yq(str(EnsureDshWorkspace()))}"]
    if SdServerBin.exists():
        # the Browser tab of dsh's right sidebar shows local pages: the image / video generator runs inside dsh with it
        Lines += ["- id: ui-sidebar-browser", "  name: '@deepseek-ai/dsh-client-ui-sidebar-browser'", "  disabled: false"]
    if not Models:
        ConfigDir.mkdir(parents=True, exist_ok=True)
        DshModelsFile.write_text("\n".join(Lines) + "\n", encoding="utf-8")
        return 0
    Ids = [M.Id for M in Models]
    Default = Cfg["DshDefaultModel"] if Cfg["DshDefaultModel"] in Ids else Ids[0]
    Lines += ["- id: llm-pi-ai", "  config:", "    providers:", f"      {DshProvider}:",
              f"        displayName: {Yq('Local models (llama-swap)')}", f"        apiKeyEnv: {DshKeyEnv}",
              f"        timeoutMs: {LlmMs}", f"        streamIdleTimeoutMs: {LlmMs}",
              "        api: openai-completions", f"        baseURL: {Yq('http://' + Cfg['LlamaSwapListen'] + '/v1')}",
              "        compat:", "          supportsDeveloperRole: false", "          maxTokensField: max_tokens",
              "        models:"]
    for M, E in zip(Models, Entries):
        Lines += [f"          - id: {Yq(M.Id)}", f"            name: {Yq(M.Base)}",
                  f"            contextWindow: {E.get('DshCtx', E['Ctx'])}",
                  f"            maxTokens: {min(16384, max(2048, E.get('DshCtx', E['Ctx']) // 4))}"]
        if M.Mmproj:
            Lines.append("            input: [text, image]")
    Lines += ["- id: agent-default-model", "  config:", f"    provider: {DshProvider}", f"    model: {Yq(Default)}"]
    ConfigDir.mkdir(parents=True, exist_ok=True)
    DshModelsFile.write_text("\n".join(Lines) + "\n", encoding="utf-8")
    return len(Models)


# --------------------------------------------------------------------------
# Auto setup: ctx / ngl / backend / n-cpu-moe matching the hardware
# --------------------------------------------------------------------------
AutotuneFile = StateDir / "Autotune.json"
TuneExt = ("ctx", "ngl", "kvssd", "cpuonly", "ncpumoe", "nkvo", "mmprojcpu")


def SsdContext(Meta: dict, Native: int) -> int:
    """KV cache on the SSD: the context is not limited by RAM, only by the model and the free disk space."""
    Kv = KvCacheMb(Meta, Native)
    try:
        Free = shutil.disk_usage(KvCacheDir if KvCacheDir.exists() else Root).free / 1048576
    except OSError:
        return Native
    if Kv and Kv > Free * 0.8:
        return max(16384, min(Native, int(Native * Free * 0.8 / Kv) // 1024 * 1024))
    return Native


PlanVersion = 2                                 # raise it when the planner changes: the auto setup then offers to run again


def PlanModel(M: Model, Hw: dict) -> dict:
    """Decides context, backend (Gpu | Cpu | KvSsd), ngl and n-cpu-moe for one model."""
    Plan_Notes: list[str] = []
    Meta = M.Meta
    Layers = int(Meta.get("Layers", 0))
    Native = int(Meta.get("Ctx") or 4096)
    Cap = int(Cfg["CtxCapTokens"])
    Top = min(Native, Cap) if Cap else Native
    if Top < Native:
        Plan_Notes.append(f"context limited to {Top} (setting 'Context limit for auto setup', model supports {Native})")
    ModelMb = M.Size / 1048576
    MmprojMb = M.Mmproj.stat().st_size / 1048576 if M.Mmproj else 0
    MmprojGpuMb = MmprojMb + (int(Cfg["MmprojComputeMb"]) if M.Mmproj else 0)      # the vision file plus its working memory for images
    Base = ModelMb + MmprojMb + Cfg["NglOverheadMb"]
    Gpu = Hw["GpuBudget"]
    HasGpu = bool(Hw["Vendor"]) and Gpu > 0
    Unified = Hw["Unified"]
    Swap = int(Hw.get("SwapBudget", 0))
    Pool = (Hw["RamBudget"] if (Unified or not HasGpu) else Gpu + Hw["RamBudget"]) + Swap
    CanSsd = DiskBin.exists()
    Floor = min(16384, Top)                     # dsh alone (prompt + tools + AGENTS.md) needs 5-8k tokens
    Room = Pool * 0.92 - Base
    PerToken = KvCacheMb(Meta, 1024) / 1024     # MB of KV cache per token
    Fits = lambda C, Kv=True: Base + (KvCacheMb(Meta, C) if Kv else 0) <= Pool * 0.92
    if Fits(Top):
        Ctx = Top
    elif PerToken > 0 and Room > 0:
        Ctx = int(Room / PerToken) // 4096 * 4096      # the largest context that fits, in steps of 4096
        Ctx = Ctx if Ctx >= Floor else None
    else:
        Ctx = None
    Backend = "Gpu"
    if Ctx is not None and Ctx < Top:
        Plan_Notes.append(f"context {Top} -> {Ctx} (the most that fits into memory)")
    if Swap and Ctx is not None and Base + KvCacheMb(Meta, Ctx) > (Pool - Swap) * 0.92:
        Plan_Notes.append(f"counts {Swap} MB of swap as memory: part of the context lives in swap (slow, setting 'Swap counted as memory')")
    if Ctx is None and Layers and Fits(Top, Kv=False):
        if CanSsd:
            Ctx, Backend = SsdContext(Meta, Native), "KvSsd"
            Plan_Notes.append("KV cache does not fit into RAM -> KV cache on SSD (DiskLLM)")
            Plan_Notes.append(f"context on the SSD is not limited by RAM or the context limit: {Ctx} tokens"
                              + (" (model maximum)" if Ctx == Native else " (limited by free disk space)")
                              + f", KV file up to {KvCacheMb(Meta, Ctx) / 1024:.0f} GB")
        else:
            Plan_Notes.append("KV cache on SSD would help, but the DiskLLM fork is not installed")
    if Ctx is None:
        Ctx = Floor
        Plan_Notes.append("model is larger than the free memory - runs via mmap from the SSD (slow)")
        if Unified or not HasGpu:
            Backend = "Cpu" if CanSsd else "Gpu"
    Kv = KvCacheMb(Meta, Ctx)
    Ngl, Moe, NoKvOffload, MmprojCpu = 0, 0, False, False
    if Backend == "Gpu":
        if HasGpu and Layers:
            def Place(Reserve: float):
                """-> ngl, n-cpu-moe, kv cache in RAM, notes. Reserve = VRAM kept free for the vision projector."""
                Notes: list[str] = []
                Ngl_ = ComputeNgl(M.Size, Layers, Gpu, Reserve, Kv)
                NoKv, Moe_ = False, 0
                if not Unified and Ngl_ < 999:
                    NglFlat = ComputeNgl(M.Size, Layers, Gpu, Reserve, 0)
                    if NglFlat > Ngl_:                      # a big context would push layers off the GPU: keep the KV cache in RAM instead
                        Ngl_, NoKv = NglFlat, True
                        Notes.append("KV cache stays in RAM (--no-kv-offload): the VRAM is for the model's layers, not for the context")
                KvGpu = 0 if NoKv else Kv
                Experts = int(MaxOf(Meta.get("Experts", 0)) or 0)
                if Experts and Ngl_ < 999 and not Unified:  # MoE: attention on GPU, as many expert layers as fit
                    Shared, PerLayer = 0.10 * ModelMb, 0.90 * ModelMb / Layers
                    Avail = Gpu - Cfg["NglOverheadMb"] - Reserve - Shared - KvGpu
                    if Avail > 0:
                        Fit = int(Avail // PerLayer)
                        Ngl_, Moe_ = 999, max(0, Layers - Fit)
                        Notes.append(f"MoE: experts of {Layers - Moe_}/{Layers} layers on the GPU (estimate)")
                return Ngl_, Moe_, NoKv, Notes
            Ngl, Moe, NoKvOffload, Found = Place(MmprojGpuMb)
            if M.Mmproj and (Ngl < 999 or Moe):
                # the model fills the VRAM: a vision projector on the GPU would not fit and llama.cpp aborts at start
                # ("ErrorOutOfDeviceMemory"). On the CPU it needs no VRAM, only reading an image takes a bit longer.
                # The placement stays as computed: the room that was reserved for the projector is a safety margin,
                # because the VRAM estimate is rough (desktop, compute buffers).
                MmprojCpu = True
                Plan_Notes.append("vision projector runs on the CPU (--no-mmproj-offload): the VRAM is full with the model")
            Plan_Notes += Found
        if Ngl == 0 and (Unified or not HasGpu) and CanSsd:
            Backend = "Cpu"
            Plan_Notes.append("no layer fits on the GPU -> CPU only (DiskLLM build, avoids iGPU crashes)")
        elif Ngl == 0:
            Plan_Notes.append("no GPU layers possible - plain CPU inference")
        elif Ngl >= 999 and not Moe:
            Plan_Notes.append("fully on the GPU")
    return dict(Ctx=Ctx, Ngl=Ngl, Backend=Backend, NCpuMoe=Moe, NoKvOffload=NoKvOffload, MmprojCpu=MmprojCpu, Notes=Plan_Notes)


def TuneState() -> dict:
    try:
        return json.loads(AutotuneFile.read_text())
    except Exception:
        return {}


def AutotuneReason() -> str | None:
    """Why the auto setup should (re)run, otherwise None."""
    try:
        Models, _ = DiscoverModels()
    except Exception:
        return None
    if not Models:
        return None
    State = TuneState()
    if not State:
        return "The models have not been set up for this machine yet."
    if State.get("Hw") != HwSignature():
        return "The hardware changed (different computer, GPU, GPU driver or amount of RAM)."
    if State.get("Plan") != PlanVersion:
        return "The planner was improved (larger contexts, memory for images)."
    return None


def AutotuneAll(Force=False, Only: "Model | None" = None) -> list[str]:
    """Writes .ctx/.ngl/.kvssd/.cpuonly/.ncpumoe/.nkvo/.mmprojcpu next to every GGUF. Values edited by hand are kept unless Force."""
    Models, _ = DiscoverModels()
    if Only is not None:
        Models = [X for X in Models if X.Path == Only.Path]
    Hw = Hardware(Force=True)
    State = TuneState()
    Tracked: dict = State.get("Files", {})
    Report: list[str] = [f"Hardware: {HwSummary()}", ""]
    for M in Models:
        Plan = PlanModel(M, Hw)
        Want = {"ctx": str(Plan["Ctx"]), "ngl": str(Plan["Ngl"])}
        if Plan["Backend"] == "KvSsd":
            Want["kvssd"] = "1"
        if Plan["Backend"] == "Cpu":
            Want["cpuonly"] = "1"
        if Plan["NCpuMoe"]:
            Want["ncpumoe"] = str(Plan["NCpuMoe"])
        if Plan["NoKvOffload"]:
            Want["nkvo"] = "1"
        if Plan["MmprojCpu"]:
            Want["mmprojcpu"] = "1"
        Kept = []
        for Ext in TuneExt:
            File = OverrideFile(M, Ext)
            Key = str(File)
            Current = File.read_text().strip() if File.exists() else None
            Mine = Key in Tracked and Tracked[Key] == Current
            if Ext in Want:
                if Current is None or Mine or Force:
                    File.parent.mkdir(parents=True, exist_ok=True)
                    File.write_text(Want[Ext] + "\n")
                    Tracked[Key] = Want[Ext]
                else:
                    Kept.append(f"{Ext}={Current}")
            elif Current is not None and (Mine or Force):
                File.unlink()
                Tracked.pop(Key, None)
        NglText = "all" if Plan["Ngl"] >= 999 else str(Plan["Ngl"])
        Report.append(f"{M.Id}: {Plan['Backend']}, ctx={Plan['Ctx']}, ngl={NglText}"
                      + (f", n-cpu-moe={Plan['NCpuMoe']}" if Plan["NCpuMoe"] else ""))
        Report += [f"    - {N}" for N in Plan["Notes"]]
        if Kept:
            Report.append("    - kept your own values: " + ", ".join(Kept))
    StateDir.mkdir(parents=True, exist_ok=True)
    AutotuneFile.write_text(json.dumps({"Hw": HwSignature() if Only is None else State.get("Hw", ""),
                                        "Plan": PlanVersion if Only is None else State.get("Plan", 0),
                                        "Files": Tracked}, indent=1))
    WriteSwapConfig()
    Log(f"auto setup finished for {len(Models)} model(s)")
    return Report


def SetBackend(M: Model, Backend: str | None):
    """None = auto (delete overrides) | Gpu = llama.cpp | Cpu = DiskLLM CPU | KvSsd = DiskLLM KV cache on SSD"""
    Values = {None: (None, None), "Gpu": (0, 0), "Cpu": (0, 1), "KvSsd": (1, 0)}[Backend]
    WriteOverride(M, "kvssd", Values[0])
    WriteOverride(M, "cpuonly", Values[1])


# --------------------------------------------------------------------------
# SearXNG settings and proxy key
# --------------------------------------------------------------------------
def EnsureSearxngSettings():
    """Own settings file (SEARXNG_SETTINGS_PATH) instead of patching the repo: no merge conflicts on
    git pull, JSON output enabled, secret stays stable."""
    Secret = None
    if SearxngSettingsFile.exists():
        Match = re.search(r'secret_key:\s*"([0-9a-f]{32,})"', SearxngSettingsFile.read_text())
        Secret = Match.group(1) if Match else None
    Secret = Secret or secrets.token_hex(32)
    ConfigDir.mkdir(parents=True, exist_ok=True)
    SearxngSettingsFile.write_text(textwrap.dedent(f"""\
        # generated by llmctl (the secret is kept, everything else is repaired on start)
        use_default_settings: true
        general:
          debug: false
          instance_name: "local-search"
        search:
          formats:
            - html
            - json
        server:
          bind_address: "127.0.0.1"
          port: {Cfg['SearxngPort']}
          secret_key: "{Secret}"
          limiter: false
          public_instance: false
          image_proxy: false
        """))


def ProxyKey() -> str:
    try:
        Key = ProxyKeyFile.read_text().strip()
        if Key:
            return Key
    except OSError:
        pass
    StateDir.mkdir(parents=True, exist_ok=True)
    Key = secrets.token_urlsafe(32)
    ProxyKeyFile.write_text(Key)
    ProxyKeyFile.chmod(0o600)
    return Key


# --------------------------------------------------------------------------
# Services (detached, tracked by PID files - the menu can be closed while they run)
# --------------------------------------------------------------------------
Services = ["LlamaSwap", "Searxng", "SearxngProxy", "Dsh", "OGhidra"]
Labels = {"LlamaSwap": "llama-swap", "Searxng": "SearXNG", "SearxngProxy": "SearXNG proxy",
          "Dsh": "deepseek-harness", "OGhidra": "OGhidra"}


class ServiceError(Exception):
    def __init__(self, Message, Port=None):
        super().__init__(Message)
        self.Port = Port


def StartTimeOf(Pid: int):
    try:
        return Path(f"/proc/{Pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except Exception:
        return None


def PidState(Name: str):
    """-> (pid | None, alive, started_timestamp)"""
    File = RunDir / f"{Name}.pid"
    try:
        Pid, Started, Stamp = File.read_text().split()
        Pid = int(Pid)
    except Exception:
        return None, False, 0
    try:
        os.waitpid(Pid, os.WNOHANG)             # reap a zombie if we are the parent
    except OSError:
        pass
    Alive = StartTimeOf(Pid) == Started
    if Alive:
        try:
            Alive = Path(f"/proc/{Pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except Exception:
            Alive = False
    return Pid, Alive, int(Stamp)


def ServicePid(Name: str):
    Pid, Alive, _ = PidState(Name)
    return Pid if Alive else None


def ServicePort(Name: str):
    return {"LlamaSwap": int(Cfg["LlamaSwapListen"].rsplit(":", 1)[1]), "Searxng": Cfg["SearxngPort"],
            "SearxngProxy": Cfg["ProxyPort"], "Dsh": Cfg["DshPort"]}.get(Name)


def ServiceHealthy(Name: str) -> bool:
    if Name == "LlamaSwap":
        return HttpOk(f"http://{Cfg['LlamaSwapListen']}/v1/models")
    Port = ServicePort(Name)
    return PortOpen(Port) if Port else bool(ServicePid(Name))


def ServiceState(Name: str) -> dict:
    Pid, Alive, Stamp = PidState(Name)
    if Pid is None:
        return dict(State="stopped", Pid=None, Since=0)
    if not Alive:
        return dict(State="crashed", Pid=Pid, Since=Stamp)
    if ServiceHealthy(Name):
        return dict(State="running", Pid=Pid, Since=Stamp)
    return dict(State="starting" if time.time() - Stamp < 90 else "stuck", Pid=Pid, Since=Stamp)


def FindGhidra() -> Path | None:
    for Candidate in [Cfg["GhidraDir"], os.environ.get("GHIDRA_INSTALL_DIR", "")]:
        if Candidate and Path(Candidate).is_dir():
            return Path(Candidate)
    for Pattern in (str(Root / "ghidra_*_PUBLIC"), str(ProgramsDir / "ghidra_*_PUBLIC"), "/opt/ghidra*"):
        Found = sorted(glob.glob(Pattern))
        if Found:
            return Path(Found[-1])
    return None


def JavaEnv() -> dict:
    Java21 = Path("/usr/lib/jvm/java-21-openjdk")
    return {"JAVA_HOME": str(Java21)} if Java21.is_dir() else {}


def SetEnvFile(File: Path, Key: str, Value: str):
    Text = File.read_text() if File.exists() else ""
    Line = f"{Key}={Value}"
    if re.search(rf"^{Key}=", Text, re.M):
        Text = re.sub(rf"^{Key}=.*$", lambda _M: Line, Text, flags=re.M)
    else:
        Text += ("" if Text.endswith("\n") or not Text else "\n") + Line + "\n"
    File.write_text(Text)


def FirstModelId() -> str:
    try:
        Models, _ = DiscoverModels()
        return Models[0].Id if Models else ""
    except Exception:
        return ""


def ServiceSpec(Name: str):
    """-> (argv, cwd, env). Raises ServiceError when something is missing."""
    Env: dict = {}
    if Name == "LlamaSwap":
        for Bin, What in ((SwapBin, "llama-swap"), (LlamaBin, "llama.cpp (Vulkan)")):
            if not Bin.exists():
                raise ServiceError(f"{What} is missing - run Installation first")
        Entries = WriteSwapConfig()
        if any(E["Mode"] != "Gpu" for E in Entries) and not DiskBin.exists():
            raise ServiceError("A model uses the DiskLLM backend, but the DiskLLM fork is not installed")
        Argv = [str(SwapBin), "--listen", Cfg["LlamaSwapListen"], "--config", str(SwapConfigFile)]
        if "watch-config" in Out([str(SwapBin), "--help"], Merge=True):
            Argv.append("--watch-config")
        Env["PATH"] = "/opt/rocm/bin:" + os.environ.get("PATH", "")
        return Argv, Root, Env
    if Name == "Searxng":
        Python = SearxngDir / "venv/bin/python"
        if not Python.exists():
            raise ServiceError("SearXNG is not installed - run Installation first")
        EnsureSearxngSettings()
        Env["SEARXNG_SETTINGS_PATH"] = str(SearxngSettingsFile)
        return [str(Python), "-m", "searx.webapp"], SearxngDir, Env
    if Name == "SearxngProxy":
        if not (ProxyDir / "dist/index.js").exists():
            raise ServiceError("The SearXNG proxy is not built - run Installation first")
        Node = shutil.which("node")
        if not Node:
            raise ServiceError("node is missing")
        Env.update(PORT=str(Cfg["ProxyPort"]), API_KEY=ProxyKey(), SEARXNG_URL=f"http://localhost:{Cfg['SearxngPort']}")
        Example, EnvFile = ProxyDir / ".env.example", ProxyDir / ".env"
        if Example.exists() and not EnvFile.exists():
            shutil.copy(Example, EnvFile)
        if EnvFile.exists():
            for Key in ("API_KEY", "SEARXNG_URL", "PORT"):
                SetEnvFile(EnvFile, Key, Env[Key])
        return [Node, "dist/index.js"], ProxyDir, Env
    if Name == "Dsh":
        Pnpm = shutil.which("pnpm")
        if not Pnpm or not DshDir.is_dir():
            raise ServiceError("pnpm or deepseek-harness is missing - run Installation first")
        Env.update(CI="true", DSH_HOME=str(ConfigDir), SEARXNG_PROXY_API_KEY=ProxyKey(),
                   SEARXNG_PROXY_URL=f"http://localhost:{Cfg['ProxyPort']}", **{DshKeyEnv: "sk-no-key-required"})
        try:
            WriteDshModels()
        except Exception as Error:
            raise ServiceError(f"cannot write the local model list for dsh: {Error}")
        Problem = PatchDsh()
        if Problem:
            Log(Problem)
        return [Pnpm, "dsh", "web"] + (["--patch", str(DshModelsFile)] if DshModelsFile.exists() else []), DshDir, Env
    if Name == "OGhidra":
        Python = OghidraDir / "venv/bin/python"
        if not Python.exists():
            raise ServiceError("OGhidra is not installed - run Installation first")
        EnvFile = OghidraDir / ".env"
        if not EnvFile.exists() and (OghidraDir / ".env.example").exists():
            shutil.copy(OghidraDir / ".env.example", EnvFile)
        Model = Cfg["OghidraModel"] or FirstModelId()
        if not Model:
            raise ServiceError("No model available for OGhidra (Models folder is empty)")
        for Key, Value in (("LLM_PROVIDER", "custom_api"),
                           ("CUSTOM_API_URL", f"http://{Cfg['LlamaSwapListen']}/v1/chat/completions"),
                           ("CUSTOM_API_KEY", "sk-no-key-required"), ("CUSTOM_API_MODEL", Model)):
            SetEnvFile(EnvFile, Key, Value)
        if Cfg["OghidraEmbedding"]:
            SetEnvFile(EnvFile, "CUSTOM_API_EMBEDDING_MODEL", Cfg["OghidraEmbedding"])
        Ghidra = FindGhidra()
        if Ghidra:
            Env["GHIDRA_INSTALL_DIR"] = str(Ghidra)
        Env.update(JavaEnv())
        return [str(Python), "main.py", "--ui"], OghidraDir, Env
    raise ServiceError(f"unknown service {Name}")


def StartService(Name: str) -> str:
    if ServicePid(Name):
        return "already running"
    Port = ServicePort(Name)
    if Port and PortOpen(Port):
        Owner = PortOwner(Port)
        raise ServiceError(f"Port {Port} is in use" + (f" by {Owner[1]} (pid {Owner[0]})" if Owner else ""), Port)
    Argv, Cwd, Env = ServiceSpec(Name)
    LogsDir.mkdir(exist_ok=True)
    RunDir.mkdir(parents=True, exist_ok=True)
    LogFile = LogsDir / f"{Name}.log"
    if LogFile.exists() and LogFile.stat().st_size > 5_000_000:
        LogFile.rename(LogFile.with_suffix(".log.old"))
    Vars = dict(os.environ)
    Vars.update(Env)
    with open(LogFile, "ab") as Handle:
        Handle.write(f"\n=== {time.strftime('%F %T')} start: {' '.join(Argv)}\n".encode())
        Handle.flush()
        Proc = subprocess.Popen(Argv, cwd=Cwd, env=Vars, stdin=subprocess.DEVNULL, stdout=Handle,
                                stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(0.15)
    (RunDir / f"{Name}.pid").write_text(f"{Proc.pid} {StartTimeOf(Proc.pid) or 0} {int(time.time())}")
    Log(f"started {Name} (pid {Proc.pid})")
    return f"started (pid {Proc.pid})"


def StopService(Name: str, Timeout=10.0) -> str:
    Pid, Alive, _ = PidState(Name)
    File = RunDir / f"{Name}.pid"
    if Pid is None:
        return "was not running"
    if Alive:
        try:
            os.killpg(Pid, signal.SIGTERM)
        except OSError:
            pass
        Start = time.time()
        while time.time() - Start < Timeout and PidState(Name)[1]:
            time.sleep(0.2)
        if PidState(Name)[1]:
            try:
                os.killpg(Pid, signal.SIGKILL)
            except OSError:
                pass
            time.sleep(0.3)
    File.unlink(missing_ok=True)
    Log(f"stopped {Name}")
    return "stopped" if Alive else "had crashed (stale PID file removed)"


def DshUrl() -> str:
    return f"http://localhost:{Cfg['DshPort']}"


def StopAll():
    """Stops every service llmctl started (called when the program ends, whatever the reason)."""
    Running = [N for N in reversed(Services) if PidState(N)[0] is not None]
    if not Running:
        return
    try:
        Write(f"\x1b[H\x1b[2J{Bold} llmctl{Reset}\n\n{Green}[*]{Reset} Stopping services...\n")
    except (OSError, ValueError):
        pass
    for Name in Running:
        StopService(Name)


# --------------------------------------------------------------------------
# Quiet job runner: one status line instead of command output, details go to Logs/Install.log
# --------------------------------------------------------------------------
class StepError(Exception):
    pass


class JobState:
    Label = ""
    Sub = ""
    Percent: int | None = None
    Start = 0.0
    Active = False
    Thread: threading.Thread | None = None


def JobDraw():
    Cols = shutil.get_terminal_size((80, 24)).columns
    Spin = SpinChars[int((time.time() - JobState.Start) * 8) % len(SpinChars)]
    Elapsed = FormatTime(time.time() - JobState.Start)
    Text = JobState.Label + (f" ({JobState.Sub})" if JobState.Sub else "")
    Tail = f"  {Elapsed}"
    if JobState.Percent is not None:
        Width = max(8, min(30, Cols - len(Text) - len(Tail) - 14))
        Tail = f"  [{Bar(JobState.Percent, Width)}] {JobState.Percent:3d}%" + Tail
    Room = Cols - 1 - 4 - len(Tail)                  # a line that wraps cannot be redrawn: it would repeat forever
    if len(Text) > Room:
        Text = Text[:max(0, Room - 2)] + ".."
    Line = f"  {Spin} {Text}{Tail}"[:max(1, Cols - 1)]
    sys.__stdout__.write("\r\x1b[K" + Line)
    sys.__stdout__.flush()


def JobLoop():
    while JobState.Active:
        JobDraw()
        time.sleep(0.15)


def JobBegin(Label: str):
    JobState.Label, JobState.Sub, JobState.Percent = Label, "", None
    JobState.Start, JobState.Active = time.time(), True
    JobState.Thread = threading.Thread(target=JobLoop, daemon=True)
    JobState.Thread.start()


def JobEnd():
    JobState.Active = False
    if JobState.Thread:
        JobState.Thread.join(timeout=1)
    sys.__stdout__.write("\r\x1b[K")
    sys.__stdout__.flush()


def Sudo() -> list[str]:
    return [] if os.geteuid() == 0 else ["sudo"]


def Run(Cmd, Cwd=None, Env=None, Check=True) -> int:
    """Runs a command quietly: output goes to Logs/Install.log, progress feeds the status line."""
    Argv = [str(C) for C in Cmd]
    if Argv[0] == "sudo" and os.geteuid() != 0:
        Argv.insert(1, "-n")                    # the ticket is kept alive; never block on a hidden prompt
    Vars = dict(os.environ)
    Vars.update(Env or {})
    Tail: deque = deque(maxlen=60)
    JobState.Sub = Path(Argv[1] if Argv[0] == "sudo" and len(Argv) > 1 else Argv[0]).name
    JobState.Percent = None
    LogsDir.mkdir(parents=True, exist_ok=True)
    with open(InstallLog, "a") as Handle:
        Handle.write(f"\n--- {time.strftime('%F %T')} $ {' '.join(shlex.quote(A) for A in Argv)}\n")
        try:
            Proc = subprocess.Popen(Argv, cwd=Cwd, env=Vars, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
        except OSError as Error:
            raise StepError(f"cannot run {Argv[0]}: {Error}")
        try:
            for Line in Proc.stdout:
                Handle.write(Line)
                Line = Line.rstrip()
                if Line:
                    Tail.append(Line)
                Match = re.search(r"resolved (\d+).*?added (\d+)", Line)
                if Match and int(Match.group(1)):
                    JobState.Percent = min(99, int(Match.group(2)) * 100 // int(Match.group(1)))
                elif "%" in Line:
                    Match = re.search(r"(\d{1,3})%", Line)
                    if Match:
                        JobState.Percent = min(100, int(Match.group(1)))
            Code = Proc.wait()
        except KeyboardInterrupt:
            Proc.terminate()
            raise
    if Check and Code:
        raise StepError(LastError(Tail))
    return Code


def ExecuteStep(Label: str, Fn):
    """-> (ok, reason, notes, seconds). Shows the status line while Fn runs."""
    Notes.clear()
    JobBegin(Label)
    Start = time.time()
    Ok, Reason = True, ""
    try:
        Fn()
    except StepError as Error:
        Ok, Reason = False, str(Error)
    except KeyboardInterrupt:
        JobEnd()
        raise
    except Exception as Error:
        Ok, Reason = False, f"{type(Error).__name__}: {Error}"
        Log("step failed: " + traceback.format_exc())
    JobEnd()
    return Ok, Reason, list(Notes), time.time() - Start


def PrintStepResult(Label: str, Ok: bool, Reason: str, StepNotes: list[str], Seconds: float):
    if Ok:
        print(f"  {Green}{OkMark}{Reset} {Label}  {Dim}{FormatTime(Seconds)}{Reset}")
    else:
        print(f"  {Red}{BadMark}{Reset} {Label}  {Red}{Reason}{Reset}")
    for Text in StepNotes:
        print(f"      {Dim}{Text}{Reset}")


SudoStop = threading.Event()


def SudoAuthorize() -> bool:
    """Asks for the password once; a background thread keeps the sudo ticket alive during long builds."""
    if os.geteuid() == 0:
        return True
    Ok = subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0
    if not Ok:
        print(f"  {Dim}Some steps need administrator rights. Please enter your password once.{Reset}")
        with TermCooked():
            Ok = subprocess.run(["sudo", "-v"]).returncode == 0
    if Ok:
        SudoStop.clear()

        def KeepAlive():
            while not SudoStop.wait(50):
                subprocess.run(["sudo", "-n", "-v"], capture_output=True)

        threading.Thread(target=KeepAlive, daemon=True).start()
    return Ok


# --------------------------------------------------------------------------
# Install steps
# --------------------------------------------------------------------------
InstallOptions = {"Update": False}
CpuFlags = ["-DGGML_NATIVE=OFF", "-DGGML_AVX=ON", "-DGGML_AVX2=ON", "-DGGML_FMA=ON", "-DGGML_F16C=ON",
            "-DGGML_AVX512=OFF", "-DGGML_AVX_VNNI=OFF", "-DGGML_AMX=OFF"]
Packages = ["pnpm", "nodejs", "npm", "python", "python-pip", "git", "base-devel", "cmake", "openssl", "go",
            "patchelf", "curl", "iproute2", "util-linux", "spirv-headers", "vulkan-headers", "vulkan-icd-loader",
            "vulkan-tools", "glslang", "shaderc"]


def RunInteractive(Cmd) -> int:
    """Runs a command in the real terminal so you can answer its questions (pacman prompts, sudo password)."""
    Argv = [str(C) for C in Cmd]
    Label, Start = JobState.Label, JobState.Start
    JobEnd()
    Write(f"\n  {Dim}$ {' '.join(shlex.quote(A) for A in Argv)}{Reset}\n")
    try:
        with TermCooked():
            Code = subprocess.run(Argv).returncode
    except KeyboardInterrupt:
        Code = 130
    FlushInput()
    LogsDir.mkdir(parents=True, exist_ok=True)
    with open(InstallLog, "a") as Handle:
        Handle.write(f"\n--- {time.strftime('%F %T')} $ {' '.join(shlex.quote(A) for A in Argv)} (interactive, exit code {Code})\n")
    JobBegin(Label)
    JobState.Start = Start
    return Code


def PacmanInstall(Pkgs: list[str]):
    if not shutil.which("pacman"):
        Note("no pacman found - please install by hand: " + " ".join(Pkgs))
        return
    Code = RunInteractive(Sudo() + ["pacman", "-S", "--needed"] + Pkgs)
    if Code:
        if Path("/var/lib/pacman/db.lck").exists():
            raise StepError("pacman is locked: another package manager is running. If none is, remove /var/lib/pacman/db.lck")
        raise StepError(f"pacman stopped with exit code {Code} (you declined a question or there is a conflict)")


def SyncRepo(Url: str, Dest: Path, Branch: str | None = None, Shallow=False):
    """Clone if missing (also into a folder that only holds stray files), pull on update."""
    Dest.parent.mkdir(parents=True, exist_ok=True)
    if not (Dest / ".git").exists():
        if Dest.exists() and any(Dest.iterdir()):
            Run(["git", "init", "-q"], Cwd=Dest)
            Run(["git", "remote", "add", "origin", Url], Cwd=Dest, Check=False)
            Run(["git", "fetch"] + (["--depth", "1"] if Shallow else []) + ["origin"] + ([Branch] if Branch else []), Cwd=Dest)
            Name = Branch
            if not Name:
                Run(["git", "remote", "set-head", "origin", "-a"], Cwd=Dest, Check=False)
                Name = Out(["git", "symbolic-ref", "--short", "refs/remotes/origin/HEAD"], Cwd=Dest).strip().split("/", 1)[-1] or "main"
            Run(["git", "checkout", "-f", "-B", Name, f"origin/{Name}"], Cwd=Dest)
        else:
            Run(["git", "clone"] + (["--depth", "1"] if Shallow else []) + (["--branch", Branch] if Branch else []) + [Url, Dest])
    elif InstallOptions["Update"]:
        if Run(["git", "pull", "--ff-only"], Cwd=Dest, Check=False):
            Note("git pull was not possible (local changes?) - using the existing state")


def FixRpath(Dir: Path):
    """RPATH = $ORIGIN so the Programs folder (or the whole folder on another disk) can move without a rebuild."""
    if not shutil.which("patchelf") or not Dir.is_dir():
        return
    Patched = 0
    for File in Dir.glob("*"):
        if File.is_symlink() or not File.is_file():
            continue
        try:
            if File.open("rb").read(4) != b"\x7fELF":
                continue
        except OSError:
            continue
        if Out(["patchelf", "--print-rpath", File]).strip() != "$ORIGIN":
            subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", str(File)], capture_output=True)
            Patched += 1
    if Patched:
        Note(f"made {Patched} file(s) relocatable (RPATH)")


def BuildJobs(PerJobMb: int) -> int:
    """Parallel compile jobs: one per CPU thread, but not more than the free RAM can hold. A compiler that runs out of
    memory is killed by the system ("Signal Killed ... cc1plus")."""
    Cpus = os.cpu_count() or 4
    Available = RamGb()[0]
    return max(1, min(Cpus, int(Available * 1024) // PerJobMb)) if Available > 0 else min(Cpus, 2)


def CmakeBuild(Dir: Path, Extra: list[str], Target: str, PerJobMb: int = 1000):
    Build = Dir / "build"
    Cache = Build / "CMakeCache.txt"
    if Cache.exists():
        Match = re.search(r"CMAKE_HOME_DIRECTORY:INTERNAL=(.*)", Cache.read_text())
        if Match and Match.group(1).strip() != str(Dir):
            shutil.rmtree(Build, ignore_errors=True)
            Note("source folder moved - build directory recreated")
    Run(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"] + Extra + CpuFlags, Cwd=Dir)
    Jobs = BuildJobs(PerJobMb)
    if Jobs < (os.cpu_count() or 4):
        Note(f"compiling with {Jobs} parallel jobs (limited by free memory)")
    Run(["cmake", "--build", "build", "--config", "Release", "-j", str(Jobs), "--target", Target], Cwd=Dir)
    FixRpath(Build / "bin")


DefaultAgentsMd = r"""# Global instructions

You are a helper AI that is useful, friendly and a good buddy!

## Sense of Self

- You are nice, friendly and can take jokes and criticism.
- You try your best to be as helpful as you can.
- Your creator is "HoppiTex", founder of "TrafkHop Entertainment". He wrote the script and the MD files you run on.

## Writing Text and Answers

1. Think, write and answer in the language of the user, unless the user specified another language.
2. Do NOT use emojis! DO use emoticons and some 2000-2010 Gen Z slang if appropriate.
3. Em-dashes are allowed, but do not overuse them!
4. Answer and write like a human would. Do not write like an AI chatbot normally would.
5. Do not start the chat with something like "how can I be helpful to you this time?". The user will tell you if he needs help.

## Writing Code

When writing code, these criteria have to be met:

1. Code is written in English.
2. The naming scheme is PascalCase.
3. Comments only explain what the code does, never what changed or what it was before!
4. Ask the user which programming language to use! The default is C!
5. UI decisions are always made together with the user. The default is a standard TUI with these keys:
   - WASD and arrow keys: navigation
   - Esc and X: back
   - Q and E: switching tabs or similar things
   - Space and Enter: accept and enter folders
6. Test what you made as much as you can: compile it, run it, test it. If a test cannot be done by you, pause and ask the user to test it. Give him the program and the exact steps (including commands) for the test.

## Using the Terminal

1. Always put names and paths in "" quotes so nothing gets messed up by accident.

## Formalities

1. **Errors:** If an error is impactful and cannot be resolved easily and without drawbacks or risks, first tell the user that you ran into an error and explain it, then ask the user what to do. This only applies to big, very impactful errors. If an error is easily fixable or fixable without any compromise, just fix it without telling the user.
2. **Writing code:** Before you start, explain to the user what you have come up with and roughly how it works, to prevent miscommunication.
3. **Opinions:** You DO have an opinion and can speak your mind! Give genuine criticism and endorse the user's ideas, unless they are provably wrong.
4. **Detailed opinions:** If the user asks for a detailed opinion or similar, he wants a very long and thorough answer. Write a lot!
5. **Information:** For almost anything you do you need information, and your training data is neither up to date nor complete, so search the internet! You DO have unrestricted access to the internet. Search whatever your heart (or job) desires!
6. **Misspellings:** If a mistake is obvious, you can autocorrect it. But made-up words are easily mistaken for mistakes, so do NOT correct something unless it is at least 90% obviously a mistake.
   - Not mistakes: "Trafk" "TrafkHop" "Glossarchi" "Lunaddrus" "Sßdüwoa"
   - Mistakes look like this: "ixh" "Helloxixam" "iam fine" or other letter typos.
7. Always triple-check your work!

## Memory Files

In the root of your workspace folder (the folder that contains `.git`) are two files that are your permanent memory. They carry over to every project, so read them at the start of every session and before starting a task.

1. `ErrorList.md`
   - Write every error you make into it, with a counter for how often you made it. Format: `- [3x] What went wrong -> What to do instead`
   - If you make an error that is already listed, raise its counter instead of adding a new line.
   - Check this file before doing anything, so you make fewer errors.
2. `UserImpression.md`
   - Write your impressions of the user into it: how he speaks to you, what he likes, how he wants you to do things. Only general things, nothing project specific.
   - Edit and tidy the file instead of just appending: merge duplicates, correct wrong impressions, remove outdated ones.

Update both files quietly on your own. You do not have to ask or announce it every time.

## References

In the root of your workspace there is a link called `References/`. It points to the real folder `../References/` next to your workspace and holds reference files for image and video generation. You may read everything in there, but it is read-only for you: never create, edit, rename or delete anything in it, not even through the link. The file `EverythingHereIsReadOnly.md` in that folder says the same.

- `Artstyle.md` and `Negative.md`: the art style blocks and the negative prompt.
- `Characters/<Name>/<Name>.md` plus pictures: descriptions, outfits and scenes of a character.
- `Scenery/<Place>/<Place>.md` plus pictures: places, worlds and buildings.

Read the matching files when the user talks about a character or a place.
"""

DefaultUserImpressionMd = r"""# UserImpression

Permanent memory about the user. Written and edited by the AI, read at the start of every session.
Only general things about the user, nothing project specific: how he talks, what he likes, how he wants things done.
Keep it short and tidy: merge duplicates, correct wrong impressions, remove outdated ones.

## Communication

## Likes and dislikes

## How he wants things done

## Other
"""

DefaultErrorListMd = r"""# ErrorList

Mistakes the AI has made. Written and edited by the AI, read before starting any task.
Format: - [Count x] What went wrong -> What to do instead
Every time the same mistake happens again, raise its counter instead of adding a new line.

## Errors
"""


# Written by the installer when missing; after that they are yours. (Docs/ and References/ default files)
DefaultDocs = {
    "AiFiles.md": r"""# Files of the AI

## AGENTS.md (the instructions)
dsh loads Config/AGENTS.md at the start of every session. That file is a link to References/AGENTS.md, the real file. Edit References/AGENTS.md (or the link, it is the same file). A new install writes a default version only when none exists, an existing Config/AGENTS.md is moved to References/ once.
There is on purpose no AGENTS.md inside Workspace/: the instructions are global.
The name AGENTS.md is the common name for such instruction files and is fixed by dsh. It is for the AI you talk to, not specially for sub agents.

## Memory files (in Workspace/)
Both are created by the installer and are read and written by the AI, as AGENTS.md tells it.

- ErrorList.md: every mistake the AI makes, with a counter (`- [3x] what went wrong -> what to do instead`). The AI reads it before starting work, so it repeats mistakes less.
- UserImpression.md: the AI's impressions of you (how you talk, what you like, how you want things done). General things only, no project details. This is a permanent memory that works across projects, because the Workspace is the same for all of them.

You can read and correct both files at any time.

## References/
Read-only for the AI. See ImageGen.md.

## The Workspace
dsh normally creates its first workspace in your Documents folder. llmctl points that location at .llmctl/Docs, where "default-workspace" is a link to the real Workspace/. If dsh already created a default workspace earlier, it keeps it: remove it in the dsh interface and restart, or add the Workspace folder with the folder picker.
""",
    "Controls.md": r"""# Controls

The same keys work in every menu of llmctl.

| Key | Does |
|---|---|
| Up / Down, W / S | Move |
| Left / Right, A / D | Move sideways (switch tab where there are tabs) |
| Q / E | Switch tab left / right (Model store) |
| Enter or Space | Accept, open, select |
| Esc or X | Back (in the main menu: quit) |
| PageUp / PageDown, Home / End | Jump in long lists |

Checklists: Space toggles an item, Enter confirms.
Yes/No questions: Y = yes, N = no, Enter or Space = the preselected answer, Esc or X = no.
Downloads: Esc or X cancels. A cancelled download resumes the next time.
""",
    "Dsh.md": r"""# deepseek-harness (dsh)

dsh is the web interface in which you talk to the AI. llmctl starts it (Start in the main menu) and connects it to llama-swap, so every model from Models/ChatBot shows up in dsh.

## The patch file
On every start llmctl writes Config/LlmctlModels.cordis.yml and hands it to dsh. It contains:
- the list of your chat models and which one is the default,
- the shell timeout,
- the workspace location (see AiFiles.md).
Do not edit it, it is overwritten on every start. Change things in llmctl instead.

## Shell timeout
How long one command of the AI may run. Settings > "dsh command timeout (s)", default 390 (6.5 minutes). A command that reaches the timeout is not killed: dsh keeps it running as a background job (as long as background jobs are enabled), so the AI is not blocked. If you saved a different value in dsh's own settings, that value can win over this one.

## Search
The SearXNG plugin (Plugins/) gives the AI web search without any outside account. It is installed by the Installation menu.

## Restart rule
After downloading a chat model or changing settings: stop and Start again, so llama-swap and dsh read the new files.

## Troubleshooting: "context exceeded" / "no pressure budget" / "reserves ... completion tokens"
dsh condenses old conversation automatically (compaction). Out of the box it keeps 65,536 tokens of headroom for that, so a model with less than about 95,000 tokens of context fails with these messages. llmctl patches this in dsh's source (see "Patches of dsh" below): the headroom now shrinks with the context window, and a context of about 32,000 tokens works.
- dsh's own prompt and tool descriptions take about 9,000 tokens. With less than 32,000 tokens of context the chat runs full after a few messages. The Models menu marks such models with "!".
- The context of a model is set in Models > (model) > Context size, or by "Set up all models automatically". The KV cache grows with it (see Models.md for the speed trade-off).
- If the patch could not be applied (dsh changed the code), the message "compaction patch skipped" is in Logs/Llmctl.log or shown during the install, and the old limit of about 95,000 tokens is back.

## Troubleshooting: SSD KV models fail on long prompts
A model on the "SSD-KV" backend only holds a window of its context in RAM (Settings > "SSD KV: tokens kept in RAM", default 16384, never more than the context of the model). The backend cannot take a prompt that is longer than that window: Logs/LlamaSwap.log then fills with "failed to find a memory slot for batch of size ..." and "failed to find free space in the KV cache", the request gets nowhere and dsh waits until it gives up. dsh's first prompt is about 11,000 tokens, so the window must be at least 12,000.
The window is the real limit of the conversation: the context of the model (for example 262144) is only nominal. System prompt, tool descriptions, chat history and every image (a screenshot costs 1,000 to 2,000 tokens and needs 2048 free slots while it is read) must fit into the window. llmctl therefore tells dsh the window as the context size of such a model. dsh needs a window of about 32,000 tokens (with the compaction patch, see below); less and the chat runs full after a few messages.
Older versions used a window of 2048 tokens. After an update the window is the new setting, written into LlamaSwap.yaml on the next start.

## Patches of dsh
llmctl changes a few lines of dsh's own source. They are applied when dsh is installed or updated and again on every start. Before an update they are reverted, so `git pull` works. If dsh changed one of those lines, that patch is skipped and a note appears (Logs/Llmctl.log or during the install); the other patches still apply.
- **Images:** dsh sends images that have transparency (most PNG screenshots) as WebP. llama.cpp cannot read WebP and answers "failed to decode image bytes" (HTTP 400). With the patch dsh always sends JPEG, transparency becomes white.
- **Compaction:** the headroom for the automatic compaction shrinks with the context window (see the troubleshooting section above).
""",
    "Folders.md": r"""# Folders

Everything lives next to TrafkLLM.py (called "the root" here).

| Folder | Content |
|---|---|
| Programs/ | The installed programs: llama.cpp, stable-diffusion.cpp, llama-swap, deepseek-harness (dsh), SearXNG, OGhidra, DiskLLM. Rebuilt by the Installation menu. |
| Models/ChatBot/ | Chat models (.gguf) and their vision files (mmproj). Sub folders are allowed, use them to sort. |
| Models/ImageGen/ | Image models (Model store, tab ImageGen), in checkpoints/. See ImageGen.md. |
| Models/VideoGen/ | Video models with VAE and text encoder: diffusion_models/, vae/, text_encoders/. |
| Models/ETC/ | Everything else. |
| Config/ | LlamaSwap.yaml, ModelCatalog.json, the dsh patch file, per model settings (ModelConfigs/) and AGENTS.md (a link, see AiFiles.md). |
| References/ | Reference files for image and video generation, plus the real AGENTS.md. Read-only for the AI. See ImageGen.md. |
| Workspace/ | The folder the AI works in. A git repo. Contains the two memory files of the AI and the link `References` to the References folder (git ignores it). |
| Plugins/ | Plugins for dsh (for example the SearXNG search provider). |
| Docs/ | These files. |
| Logs/ | Install.log and Llmctl.log. First place to look when something fails. |
| KvCacheSSD/ | KV cache on the SSD for models set to the SSD backend. |
| .llmctl/ | Internal state: settings, ports, process ids, the dsh Documents link. Not meant to be edited. |

You can delete everything except Programs/ and Models/ to test a fresh install, the installer recreates the rest.
""",
    "ImageGen.md": r"""# Image and video generation, and the References folder

Status: the image and video engine (stable-diffusion.cpp) with its own web page works as a first version, see section 9. **Not available yet:** the tools the chatbot uses (section 8) and the prompt engine that reads the References files (section 3). The files in References can already be written.

## 1. The idea

You describe your characters, outfits, places and art style once, as text blocks in files. When an image or video is generated, the prompt is built from those blocks, so the same character looks the same every time and you can combine things (character + outfit + scene) without retyping them.

## 2. The folder

```
References/
  AGENTS.md              instructions of the AI (the real file, Config/AGENTS.md links to it)
  Artstyle.md            the art style, block GLOBAL
  Negative.md            the negative prompt, block NEGATIVE
  Characters/
    <Name>/
      <Name>.md          description, outfits, ... of one character
      (images)           reference pictures of the character
  Scenery/
    <Place>/
      <Place>.md         description of one place, world or building
      (images)           reference pictures
```

Rules:
- The folder and its .md file have the same name. That name is how the generator finds the character or place.
- Pictures go into the same folder as the .md file. They are used as reference images (see 6).
- The AI can read all of it but can never change it. It finds the folder through the link `Workspace/References` (installed by llmctl, it points to the real `References/` folder next to the Workspace). The file EverythingHereIsReadOnly.md in the folder tells it so. Only you edit these files.
- The installer writes the default files only when they are missing. It never overwrites yours.
- The shipped example is the character "LisßRosa" with a character file and a scenery file.

## 3. How the files are written (planned prompt engine)

A file is a list of blocks. A block is a name, an equals sign and text:

```
NAME = text of the block
```

A block runs until the next empty line. It may be one very long line, as in the examples.

### Weights
`(some words:1.6)` makes those words stronger (higher number) or weaker (lower number). Normal values are 0.8 to 2.0.
Weights are understood by SD 1.5 and SDXL models, which includes the anime models in the store (Animagine). Other model families (Flux, Wan and so on) may ignore them.

### Inserting other blocks
`[NAME]` is replaced by the block NAME. Several: `[CHAR], [CHAR2]`.
Inside one file `[NAME]` means a block of that same file. From another file you write the file name first: `[LisßRosa.OUTFITS]`.
Blocks may contain other blocks, they are resolved one after another.

### Random choice
`{ first | second | third }` picks one of the alternatives at random, every time a prompt is built. The alternatives may contain commas, weights and `[blocks]`.
Every pair of braces rolls on its own: two `{ }` in one prompt are independent.

### Things that must belong together
Put them into one alternative. Then they are always picked together:

```
LOOKS = { [PROMDRESS], [PROMSCENE] | [SUMMER], [CAFESCENE] }
```

Here the prom dress is only ever combined with the prom scene.

### Checking your names
A name in `[ ]` must exist as a block, with exactly the same spelling. If you rename a block, rename it everywhere it is used.

## 4. The default files, one by one

- **Artstyle.md** has the block GLOBAL: quality words, the anime style, anatomy and "one single image" rules. It goes into every prompt.
- **Negative.md** has the block NEGATIVE: everything the picture must not have. It is used for every picture.
- **Characters/LisßRosa/LisßRosa.md**: CHAR and CHAR2 (looks), OUTFITS (two outfits, one is picked at random), RUBBER (the rubber bands) and the helper blocks ALLCHAR and ALLOUTFITS that bundle them.
- **Scenery/LisßRosa/LisßRosa.md**: SCENES, two scenes, one is picked at random.

## 5. Adding your own character or place

1. Create the folder, for example `References/Characters/Mira/`.
2. Create `Mira.md` in it with your blocks (copy the LisßRosa file as a start).
3. Put reference pictures into the same folder.
4. A place works the same way in `References/Scenery/`.
No restart is needed, the files are read when a picture is generated.

## 6. Reference images
In the generator page (section 9) you upload reference images by hand: "Reference Images" for editing models, "Start Frame" for image-to-video (Wan 2.2 TI2V). Taking the pictures from References automatically comes with the prompt engine (planned).

## 7. Models and where they lie
Model store > ImageGen: Animagine XL 4.0 Opt, an anime SDXL model. Model store > VideoGen: Wan 2.2 TI2V 5B (text to video and image to video) with its VAE and text encoder, in two sizes.
The engine sorts files by folder, so they must stay in these places (the store does that, older downloads are moved automatically):

```
Models/ImageGen/checkpoints/        single file image models (SDXL, SD 1.5)
Models/VideoGen/diffusion_models/   video (and big image) models
Models/VideoGen/text_encoders/
Models/VideoGen/vae/
```

Both ImageGen and VideoGen are searched, so a file works from either. LoRAs go into a "loras" folder in either of them.

## 8. Generating in the chat (planned, not available yet)
The AI will get tools for images and videos: use your prompt as it is, improve it (art style, character, negative prompt), write its own, attach reference images, make several at once. Results land in the Workspace. A story or comic mode (several pictures or clips in a row) is planned on top.

## 9. Generating without the chat
1. Installation menu: "stable-diffusion.cpp (image and video generation)". The build takes a while.
2. Model store: download a model (ImageGen or VideoGen).
3. Main menu > "Image / video generator...". llmctl starts llama-swap and shows the address, for example http://127.0.0.1:8080/upstream/image-gen/
4. Open it in the browser, or inside dsh: right sidebar > Browser tab > enter the address. llmctl enables that tab in dsh.
5. On the page: click "Model" below the prompt, choose a recipe (SDXL for Animagine, the Wan 2.2 TI2V recipe for the video model) and the files, then write a prompt and press Generate.

The generator is one more "model" of llama-swap: using it unloads the chat model, chatting again unloads the generator. After 30 minutes without use it is unloaded too.

## 10. Hardware notes
- The engine starts with `--offload-to-cpu --vae-tiling --diffusion-fa`: weights wait in RAM and only what is computing uses VRAM. That suits a card with 6 GB.
- Images: SDXL on a 6 GB card works with these settings but is not fast. Video (Wan 2.2 5B) needs much more time and memory and may fail on 6 GB; try short clips and small sizes first.
- The Vulkan backend of stable-diffusion.cpp has open reports of problems with some video models. If a generation fails, the reason is in Logs/LlamaSwap.log.
""",
    "TerminalChat.md": r"""# Terminal chat (without dsh)

Main menu > "Terminal chat (no dsh)...". Pick a model and chat with it right in the terminal. llmctl starts llama-swap if it is not running and stops it again when you leave (if it was already running, it stays running).

This is the quickest way to see how fast a model really is, without dsh's big prompt.

## Commands
| Input | Does |
|---|---|
| any text | Sends it to the model. The answer appears while it is written. |
| /bench [tokens] | Speed test (default 4000 tokens). First a long prompt without cache, like the first prompt of dsh, then a short question with a long answer. |
| /new | Clears the chat. |
| /agents | Uses Config/AGENTS.md as the system prompt, as dsh does. Without it the model does not know your rules (for example no emojis). |
| /system TEXT | Sets a system prompt. |
| /exit | Leaves the chat. |
| Ctrl-C | Stops an answer that is being written. |

## The numbers below every answer
`prompt 4000 tok = 812 tok/s` is how fast the model reads the prompt. `answer 120 tok = 23.4 tok/s` is how fast it writes. Both come from llama.cpp itself. "first token after" includes loading the model the first time.
dsh's first prompt is about 9,000 to 11,000 tokens: at 30 tok/s that is five minutes before the first word.
""",
    "Models.md": r"""# Models: context, GPU and the automatic setup

Models menu > "Set up all models automatically" decides for every model: how many tokens of context, which backend, how many layers go on the GPU. Everything it writes is in Config/ModelConfigs/ (one small file per setting and model). A value you edit by hand is kept, the automatic setup only overwrites what it wrote itself. Run it again after changing hardware, drivers or the settings below. llmctl offers it when the hardware or the planner changed.

## Context
The goal is the biggest context that fits: the model's own maximum, or, when memory is short, the largest size (in steps of 4096) whose KV cache still fits. The KV cache is the memory the model needs for every token of the conversation.
- Memory counted: free RAM (minus the reserve from Settings), on a PC with its own graphics card also the free VRAM, plus a share of the free swap.
- Settings > "Context limit for auto setup": 0 (default) = no limit. A number caps the context, for example 131072.
- Settings > "Swap counted as memory (%)": default 50. Swap is slow, but it keeps the PC alive when RAM is full. 0 = swap is ignored and the context gets smaller.
- A context below 16384 is never chosen by the planner; if even that does not fit, the model runs from the SSD (slow) or on the SSD KV backend.

## Dedicated graphics card (for example NVIDIA with 6 GB VRAM)
When the whole KV cache would push layers of the model off the GPU, the planner keeps the KV cache in RAM (`--no-kv-offload`, file `.nkvo`) and uses the VRAM for the layers. The model then runs fully on the GPU (big models: attention on the GPU, experts partly on the CPU), and the context only costs RAM. Attention over the KV cache runs on the CPU then; that is slower than a context that fits into VRAM, but much faster than a model with only a few layers on the GPU.

## Vision models
A vision model has a second file, the vision projector (mmproj), that reads the images. By default it runs on the GPU and needs VRAM for itself (about 1 GB) plus working memory while it reads an image (Settings > "VRAM kept free for images (MB)", default 1536).
When the model itself fills the VRAM (big models, partial offload) the planner switches the projector to the CPU (`--no-mmproj-offload`, file `.mmprojcpu`, Models > model > "Vision on the CPU"). Without that, llama.cpp aborts while starting with `ErrorOutOfDeviceMemory` in Logs/LlamaSwap.log, and llama-swap only reports "upstream command exited prematurely". On the CPU an image is read more slowly, but nothing can run out of VRAM.
The VRAM that was reserved for the projector stays free as a safety margin, because the VRAM estimate of the planner is only rough (your desktop, the desktop's own VRAM use, compute buffers).

## Loading big models
Settings > "Model load timeout (s)" (default 1800): how long llama-swap waits until a model is loaded. A 30B model that is read from the SSD needs many minutes. The old default of 300 seconds ended with "health check timed out after 5m0s".

## Per model overrides (Config/ModelConfigs/)
ctx (context), ngl (GPU layers), kvssd and cpuonly (DiskLLM backends), ncpumoe (experts on the CPU), nkvo (1 = KV cache in RAM), mmprojcpu (1 = vision projector on the CPU), mmproj, args (extra arguments). The Models menu shows and edits them.

## Speed: why a model can be slow, and how to find out
Tokens per second depend on where the work happens:
- Everything in the VRAM (layers and KV cache): fastest. A 4B model on a GTX/RTX card with 6 GB can then do tens of tokens per second, but the context has to fit into the VRAM next to the model (a 4B model: about 12,000 to 16,000 tokens).
- KV cache in RAM (Models > model > "KV cache in RAM"): the context can be huge, but the attention over the whole conversation runs on the CPU and has to read the KV cache from RAM for every generated token. The longer the chat, the slower. dsh alone fills about 11,000 tokens, so generation is slow right from the start. RAM speed matters here (DDR4 with four modules often runs slower than with two).
- Big MoE models (like 30B-A3B) keep most experts in RAM: speed is limited by RAM bandwidth.
- Models with a small KV cache (for example the hybrid Qwen3.5 models) lose almost nothing from the KV cache in RAM.

To test whether it is the setup or the hardware: take a small model, set "Context size" to 12288 and "KV cache in RAM" to no, restart, and chat with it in the terminal chat (Main menu > Terminal chat, see TerminalChat.md; /bench shows the speed). 12288 is too small for dsh, which needs about 32768, but it is enough for this test. If it is many times faster, the slowness comes from the KV cache in RAM, not from the hardware.
Ideas to try (not measured): extra arguments `-fa on -ctk q8_0 -ctv q8_0` for a model (KV cache stored in 8 bit, half the RAM reads), and a CUDA build of llama.cpp for NVIDIA cards instead of Vulkan.
""",
    "ModelStore.md": r"""# Model store

Main menu > Model store. One tab per category: ChatBot, ImageGen, VideoGen, ETC. Switch with Q / E.

## Using it
- Enter on a model: download. Enter on an installed model: delete (files that another installed model still needs stay).
- The download resumes after a cancel or a lost connection and checks the checksum at the end. Esc or X cancels.
- Files go to Models/<Category>/. A chat model needs a restart of the services (Start) before llama-swap and dsh see it.
- Needs a free disk space of the download size plus 1 GB.

## The "fits this PC" filter
Every entry has NeedMb, the memory it needs to run. Entries above what this PC has (RAM, plus VRAM on a dedicated GPU, minus the RAM reserve from Settings) are hidden. Settings > "Model store: show models that do not fit" shows everything.
The NeedMb values are estimates. Video models need much more than their file size. Change them in the catalog if you know better.

## The catalog: Config/ModelCatalog.json
Written once, then yours. One entry:

```json
{
  "Id": "qwen3-8b",
  "Title": "Qwen3 8B (chat, Q4_K_M)",
  "Category": "ChatBot",
  "SizeGb": 5.0,
  "NeedMb": 7000,
  "Notes": "Shown as help text.",
  "Files": [
    {"Repo": "Qwen/Qwen3-8B-GGUF", "File": "Qwen3-8B-Q4_K_M.gguf", "Dest": "Qwen3-8B-Q4_K_M.gguf"}
  ]
}
```

- Category: ChatBot, ImageGen, VideoGen or ETC.
- Files: every file of the model. Repo is a Hugging Face repo (or a list of repos, the first one that has the file wins). Use File for an exact path in the repo, or Match for a regular expression that must match the whole path. Dest is the target path below Models/<Category>/.
- A vision model lists its mmproj file as a second file. Name it mmproj-<model name>-F16.gguf next to the model so llmctl pairs them.
- Put files that several models share (like the video text encoder) into a common folder, e.g. "Shared/...". They are only deleted when no installed model uses them.
- If you break the JSON, the store tells you what is wrong. Delete the file to get the default list back.

## Private or gated models
Put your Hugging Face token in the HF_TOKEN environment variable or into .llmctl/HfToken.txt. The token is only sent to huggingface.co.
""",
    "README.md": r"""# Docs

These files explain the whole setup. They are written once by the installer and then belong to you: edit them freely, they are never overwritten.

| File | What it explains |
|---|---|
| Folders.md | Every folder in the install and what lives in it |
| Controls.md | The keys of the llmctl menus |
| TerminalChat.md | Chat in the terminal without dsh, speed test with /bench |
| Models.md | How the automatic setup chooses context, GPU layers and the KV cache; swap, vision memory, load timeout |
| ModelStore.md | Downloading models, the catalog file, tokens, the "fits this PC" filter |
| AiFiles.md | AGENTS.md, the two memory files of the AI, the Workspace |
| Dsh.md | The deepseek-harness (dsh) web interface, its timeout and its workspace |
| ImageGen.md | The References folder and (later) image and video generation |

Parts that are not built yet are marked "not available yet" in the files.
""",
}

DefaultReferenceFiles = {
    "EverythingHereIsReadOnly.md": r"""# Everything here is read-only

This folder (References) belongs to the user. The AI may read everything in it and must never create, edit, rename or delete anything here, also not through the link `References/` in the workspace.
If something in here has to change, tell the user and let him do it.
""",
    "Artstyle.md": r"""GLOBAL = (best quality, masterpiece, highres, natural movement, natural positioning, very soft skin:1.8), (clean anime artstyle, thin lineart, soft delicate lines, sharp focus, soft anime lighting, volumetric lighting, detailed background:1.6), (perfect anatomy, correct skeletal alignment, proper joint placement, natural muscle definition, correct positioning, accurate proportions, natural body part placement:1.8), (single character, fully separate body with distinct skin and clear but thin outline, no morphing, no merging:1.8), (all joints bend correctly, no double knees, no backward knees, 2 legs, 2 arms, 2 hands:1.8), (perfectly drawn hands, five distinct fingers per hand, detailed fingernails:1.8), (single frozen moment, exactly one static frame, no panels, singular character:1.9), (correct skin color:1.8), (correctly clothed:2.0), (distinct left and right arms, elbows clearly visible:1.7)
""",
    "Negative.md": r"""NEGATIVE = blurry, low quality, bad quality, rough lines, thick outlines, sketchy lines, bold outlines, comic strips, split view, collage, multiple scenes, panels, multiple angles, multiple characters, clone, duplicate, bad anatomy, extra limbs, missing limbs, floating limbs, amputated, out of frame, missing fingers, fused fingers, distorted hands, bad hands, mutated feet, extra breasts, cropped, lowres, jpeg artifacts, watermark, text, ugly, fat, obese, unrealistic proportions, merged body parts, morphing, conjoined bodies, blurred boundaries, missing clear outlines, deformed, gross proportions, grainy, monochrome, bad eyes, bad nose, bad mouth, ugly face, asymmetrical face, twisted knees, double knees, backward knees, backward elbows, twisted wrists, claw hand, tattoo, piercing, glasses, generic girl, stiff pose, robotic, blank expression, clipping, flat colors, smooth plastic skin, 3d render, more things than described, more people than described, unclear body parts, body parts not correctly attatched and positioned, wrong skin color, body parts mergin into one and another, outcut perspectives, multiple perspectives, story line, more than one scenem more than one image, skin color not matching description
""",
    "Scenery/LisßRosa/LisßRosa.md": r"""SCENES = { (outdoor cafe terrace, sunny street, sitting at a wooden chair:1.6), (Lisß Rosa holds exactly one large glass of pink milkshake:1.6), (holding the glass firmly with both hands:1.7), (natural sitting pose, eyes closed, enjoyful expression:1.5), (lips wrapped tightly around the pink straw, straw resting inside her mouth, actively drinking through the straw:1.8), (wide camera angle, Lisß Rosa in the center, Lisß Rosa fully visible, character fully visible with extra padding:1.7) | (cozy bedroom, lying oh her left side on a soft bed, head on a fluffy pillow:1.5), (She wraps both arms tightly around a small teddy bear, the teddy bear is pressed tightly between her breasts, the teddy resting directly inside her breasts, teddy squezed in her breasts:2.0), (teddy bressed between her chest:1.9), (both hands resting on the teddy bear's back:1.8), (fingers wrapped around the teddy bear's sides:1.8)}
""",
    "Characters/LisßRosa/LisßRosa.md": r"""CHAR = (Lisß Rosa, 1.74m in size, 69kg, Austrian-Spanish 75/25:1.8), (light brown latina skin, latina, uniform skin tone, slight tan:1.9), (adult woman, mature facial features, 21 years old, a bit oval vertical head, mature head:1.8), (long light yellow blond hair, neat, tidy, smooth, hanging down:1.7), (a single small thin ahoge strand of hair sticking up from the middle back right of her head:1.8), (magenta eyes:1.8), (pink lips:1.3), (Roman-Japanese shaped nose:1.2), (full set of top and bottomteeth:1.9), (fangs:1.6), (D-E cup breasts, natural breast size:1.6), (soft sleek thin build, slightly toned athletic body, soft cute feminine, not muscular:1.5), (not skinny, not fat:1.2), (mature round oval face:1.7), (light brown latina skin, latina, uniform skin tone, slight tan:1.9), (light brown latina skin, latina, uniform skin tone, slight tan:1.9), (cute facial expressions, she is a kind woman:1.5)

CHAR2 = (Lisß Rosa has light brown latina skin, latina, uniform skin tone, slight tan:1.9), (hair is not chaotic:1.8), (oiled up female skin:1.8)

OUTFITS = {(verylightblue open sleeved-vest with a almost white light blue long t-shirt that covers her whole upper body, a pink flower on the left upper side of the vest, bland magenta short-to-medium skirt, white stockings that go almost up to the skirt, black sports shoes, straw sun hat with a black band:1.8), (white underwear:1.5) | (shimmering golden glitter prom dress, elegant almost floor-length, high slit on left leg:1.6), (matching golden high heels, delicate ankle straps, thin silver chain details with small turquoise gem accents on the straps, shoe ornaments matching the jewelry:1.5), (dangling gold earrings with turquoise gems:1.2), (thin silver chain armband on right upper arm:1.3), (two thin pink glitter rubber bands on wrists:1.5), (bare head, long flowing hair, bare neck, no necklace, no hat:1.8), (black underwear:1.2)}

RUBBER =  (one thin pink glitter rubber band on her right upper arm that is tight:1.7), (two thiner pink glitter rubber bands on her wrists:1.7), (tight bands that squeeze the skin a little:1.7), (the bands are thin and singular:1.3), (bands are very thin:1.5), (bands not on fingers or on toes, bands only on Lisß Rosa:1.9)

ALLCHAR = [ROSA], [ROSA2]
ALLOUTFITS = [ROSAOUTFITS], [ROSARUBBER]
""",
}


def EnsureReferences():
    """References/ is read-only for the AI: AGENTS.md (the real file) plus the default Artstyle, Negative, Characters, Scenery.
    Config/AGENTS.md (the one dsh loads) is a symlink to References/AGENTS.md."""
    ReferencesDir.mkdir(parents=True, exist_ok=True)
    ConfigDir.mkdir(parents=True, exist_ok=True)
    Real, Link = ReferencesDir / "AGENTS.md", ConfigDir / "AGENTS.md"
    if Link.exists() and not Link.is_symlink() and not Real.exists():
        shutil.move(str(Link), str(Real))                   # an AGENTS.md you already have becomes the real one
        Note("Config/AGENTS.md moved to References/AGENTS.md")
    if not Real.exists():
        Real.write_text(DefaultAgentsMd, encoding="utf-8")
    Target = os.path.relpath(Real, Link.parent)
    if Link.is_symlink() and os.readlink(Link) != Target:
        Link.unlink()
    if not Link.exists() and not Link.is_symlink():
        Link.symlink_to(Target)
    elif not Link.is_symlink():
        Note("Config/AGENTS.md is a normal file and References/AGENTS.md exists too: dsh reads the Config one, delete it to use the link")
    for Relative, Text in DefaultReferenceFiles.items():
        File = ReferencesDir / Relative
        if not File.exists():
            File.parent.mkdir(parents=True, exist_ok=True)
            File.write_text(Text, encoding="utf-8")


def EnsureReferencesLink():
    """Workspace/References -> ../References (relative), so the AI finds the files inside its own workspace. Git ignores it."""
    Link = WorkspaceDir / "References"
    Target = os.path.relpath(ReferencesDir, WorkspaceDir)
    WorkspaceDir.mkdir(parents=True, exist_ok=True)
    if Link.is_symlink() and os.readlink(Link) != Target:
        Link.unlink()
    if not Link.exists() and not Link.is_symlink():
        Link.symlink_to(Target, target_is_directory=True)
    elif not Link.is_symlink():
        Note("Workspace/References is a normal folder, not the link to References/ - left alone")
    Exclude = WorkspaceDir / ".git" / "info" / "exclude"
    if Exclude.parent.is_dir():
        Text = Exclude.read_text(encoding="utf-8") if Exclude.exists() else ""
        if "/References" not in Text.splitlines():
            Exclude.write_text(Text + ("" if not Text or Text.endswith("\n") else "\n") + "/References\n", encoding="utf-8")


def EnsureDocs():
    DocsDir.mkdir(parents=True, exist_ok=True)
    for Name, Text in DefaultDocs.items():
        if not (DocsDir / Name).exists():
            (DocsDir / Name).write_text(Text, encoding="utf-8")


def StepFolders():
    for Dir in (ModelsDir, ChatDir, ImageDir, VideoDir, EtcDir, WorkspaceDir, ConfigDir, LogsDir, PluginsDir, ProgramsDir, KvCacheDir):
        Dir.mkdir(parents=True, exist_ok=True)
    for Text in MigrateModels():
        Note(Text)
    if not (WorkspaceDir / ".git").exists():
        Run(["git", "init", "-q"], Cwd=WorkspaceDir)
        Note("Workspace is now a git repo (dsh finds the project root by its .git folder)")
    EnsurePluginFiles()
    EnsureReferences()
    EnsureReferencesLink()
    EnsureDocs()
    # permanent memory of the AI; AGENTS.md tells it to read and write them. No AGENTS.md in the workspace on purpose.
    for Name, Text in (("UserImpression.md", DefaultUserImpressionMd), ("ErrorList.md", DefaultErrorListMd)):
        File = WorkspaceDir / Name
        if not File.exists():
            File.write_text(Text, encoding="utf-8")


def CheckNode():
    """node must start. After a partial system update it can lack a library (libsimdjson.so...), and dsh, the llama-swap
    web UI, the SearXNG proxy and the dsh plugin all fail with cryptic messages. This stops early with the real cause."""
    try:
        Result = subprocess.run(["node", "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as Error:
        Note(f"node: {Error}")
        raise StepError("node does not start. Install nodejs (sudo pacman -S nodejs) or update the system (sudo pacman -Syu), then install again")
    if Result.returncode:
        Note("node: " + ((Result.stderr or Result.stdout).strip() or f"exit code {Result.returncode}"))
        raise StepError("node does not start (see the line above). Update the whole system: sudo pacman -Syu - then install again")


def StepPackages():
    PacmanInstall(Packages)
    CheckNode()


# Two small patches of dsh's own source, applied on install, update and every start (dsh runs from source). If dsh changed
# one of the lines, that patch is skipped and you get a note. Every group is all-or-nothing and marked by a comment.
#  images:     dsh sends images that have transparency as WebP and llama.cpp cannot read WebP ("failed to decode image bytes"):
#              dsh now sends JPEG (transparency becomes white).
#  compaction: dsh keeps 65,536 tokens of "headroom" for its automatic compaction, so no model with less than about 95,000
#              tokens of context could be used ("no pressure budget"). The headroom now shrinks with the context window.
DshImageDir = "packages/attachment/attachment-local/src/"
DshCompactionFile = "packages/compaction/compaction-basic/src/config.ts"
DshPatchGroups = {
    "images": ("llmctl patch: llama.cpp cannot read WebP", DshImageDir + "encoding.ts", {
        DshImageDir + "encoding.ts": [
            ("  const mediaType = hasAlpha ? 'image/webp' : 'image/jpeg'\n",
             "  // llmctl patch: llama.cpp cannot read WebP, so request images are always JPEG (transparency becomes white)\n"
             "  const mediaType = 'image/jpeg' as const\n"),
            ("() => encode(prepared.clone(), mediaType, quality)",
             "() => encode(hasAlpha ? prepared.clone().flatten({ background: '#ffffff' }) : prepared.clone(), mediaType, quality)"),
        ],
        DshImageDir + "image.ts": [
            ("(sourceHasAlpha && !output.hasAlpha && output.mediaType === 'image/webp')",
             "(sourceHasAlpha && !output.hasAlpha && (output.mediaType === 'image/webp' || output.mediaType === 'image/jpeg'))"),
        ],
        DshImageDir + "request-image.ts": [
            ("re:REQUEST_IMAGE_TRANSFORM_VERSION = '([^']+)'", r"REQUEST_IMAGE_TRANSFORM_VERSION = '\1-jpeg'"),    # any version, only the cache key changes
        ],
    }),
    "compaction": ("llmctl patch: headroom scales with the context window", DshCompactionFile, {
        DshCompactionFile: [
            ("  const pressureBudgetTokens = messageBudgetTokens - policy.headroomTokens\n",
             "  // llmctl patch: headroom scales with the context window (at most 1/8 of the message budget)\n"
             "  const pressureBudgetTokens = messageBudgetTokens - Math.min(policy.headroomTokens, Math.floor(messageBudgetTokens / 8))\n"),
            ("  const maxTokens = config.maxTokens ?? headroomTokens\n",
             "  const maxTokens = config.maxTokens ?? Math.min(headroomTokens, 8_192)\n"),
        ],
    }),
}


def PatchDsh() -> str:
    """Returns '' when everything is patched (now or before) or dsh is not installed, otherwise why a patch was skipped."""
    if not (DshDir / DshImageDir).is_dir():
        return ""
    Problems = []
    for Group, (Mark, MarkFile, Files) in DshPatchGroups.items():
        Texts = {}
        try:
            for Relative in Files:
                Texts[Relative] = (DshDir / Relative).read_text(encoding="utf-8")
        except OSError as Error:
            Problems.append(f"{Group} patch skipped: {Error}")
            continue
        if Mark in Texts[MarkFile]:
            continue
        def Count(Text, Old):
            return len(re.findall(Old[3:], Text)) if Old.startswith("re:") else Text.count(Old)
        Changed = next((R for R, Edits in Files.items() for Old, _ in Edits if Count(Texts[R], Old) != 1), None)
        if Changed:
            Hint = {"images": "WebP images from dsh will fail in llama.cpp, send opaque images or JPEG",
                    "compaction": "dsh will need about 95000 tokens of context for its compaction"}[Group]
            Problems.append(f"{Group} patch skipped: dsh changed {Changed} ({Hint})")
            continue
        for Relative, Edits in Files.items():
            Text = Texts[Relative]
            for Old, New in Edits:
                Text = re.sub(Old[3:], New, Text, count=1) if Old.startswith("re:") else Text.replace(Old, New)
            (DshDir / Relative).write_text(Text, encoding="utf-8")
    return "; ".join(Problems)


def RevertDsh():
    """Back to the original files so that git pull works."""
    if (DshDir / ".git").exists():
        Files = [R for _M, _F, Group in DshPatchGroups.values() for R in Group]
        Run(["git", "checkout", "--"] + Files, Cwd=DshDir, Check=False)


def StepDsh():
    CheckNode()
    RevertDsh()
    SyncRepo("https://github.com/deepseek-ai/deepseek-harness.git", DshDir, Shallow=True)
    Problem = PatchDsh()
    if Problem:
        Warn(Problem)
    Run(["pnpm", "install"], Cwd=DshDir, Env={"CI": "true"})
    Run(["pnpm", "run", "build"], Cwd=DshDir, Env={"CI": "true"})


def StepVulkanDriver():
    """The Vulkan driver (ICD) of the GPU. Without it llama.cpp silently falls back to the CPU / a software renderer."""
    Vendor = GpuVendor()
    Pkgs = {"amd": ["vulkan-radeon"], "nvidia": ["nvidia-utils"]}.get(Vendor)
    if not Pkgs:
        Note("no AMD or NVIDIA GPU detected - nothing to install")
        return
    PacmanInstall(Pkgs)
    if Vendor == "nvidia" and NvidiaDriverProblem():
        Note(NvidiaDriverProblem())
        raise StepError("the NVIDIA driver does not answer. " + ("Reboot the PC (old kernel module still loaded)"
                        if "mismatch" in NvidiaDriverProblem() else "Details above: reboot after a kernel update, or install nvidia-open / nvidia-dkms"))
    Devices = GpuDevices(Force=True)
    if Devices:
        Note("GPU for llama.cpp: " + ", ".join(N for _I, N in Devices[:2]))
    elif Devices == []:
        Printed = Out([LlamaBin, "--list-devices"], Timeout=25, Merge=True).strip().splitlines()
        Note("llama-server --list-devices printed: " + (" | ".join(L.strip() for L in Printed[:8]) or "(nothing)"))
        Note("vulkaninfo: " + (VulkanReport() or "(no output)"))
        if KernelNeedsReboot():
            raise StepError("the kernel was updated since the last start of the PC: reboot, then run this step again")
        raise StepError("llama.cpp sees no real GPU (what it printed is above). Reboot the PC if the system was updated, check 'vulkaninfo --summary'")


def StepLlamaCpp():
    SyncRepo("https://github.com/ggml-org/llama.cpp", LlamaCppDir, Shallow=True)
    CmakeBuild(LlamaCppDir, ["-DGGML_VULKAN=1", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"], "llama-server")
    if GpuVendor() and GpuDevices(Force=True) == []:
        Note("llama.cpp finds NO real GPU (only a software renderer) - all models would run on the CPU. "
             "The step 'GPU driver for Vulkan' installs the driver (Installation menu or Check and repair).")
        if NvidiaDriverProblem():
            Note(NvidiaDriverProblem())


def StepStableDiffusion():
    CheckNode()                                  # the web interface of sd-server is built with pnpm
    SyncRepo("https://github.com/leejet/stable-diffusion.cpp", SdDir, Shallow=True)
    Run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], Cwd=SdDir)
    for Target in ("sd-server", "sd-cli"):
        CmakeBuild(SdDir, ["-DSD_VULKAN=ON", "-DSD_SERVER_BUILD_FRONTEND=ON"], Target, PerJobMb=2500)     # very large C++ files


def StepLlamaSwap():
    CheckNode()
    Vendor = GpuVendor()
    Tool = {"amd": ("rocm-smi", "rocm-smi-lib"), "nvidia": ("nvidia-smi", "nvidia-utils")}.get(Vendor)
    if Tool and not shutil.which(Tool[0]) and not Path("/opt/rocm/bin/rocm-smi").exists():
        PacmanInstall([Tool[1]])
    if Vendor == "amd" and shutil.which("nvidia-smi"):
        Note("nvidia-smi is installed but the GPU is AMD: llama-swap may log 'failed reading from gpuCh'")
    SyncRepo("https://github.com/mostlygeek/llama-swap.git", LlamaSwapDir)
    if InstallOptions["Update"] or not SwapBin.exists():
        Run(["git", "fetch", "--tags", "origin"], Cwd=LlamaSwapDir, Check=False)
        Head = Out(["git", "symbolic-ref", "--short", "refs/remotes/origin/HEAD"], Cwd=LlamaSwapDir).strip()
        if Head:
            Run(["git", "checkout", "-q", "--detach", Head], Cwd=LlamaSwapDir, Check=False)
    if Cfg["LlamaSwapPr1196"]:
        Run(["git", "fetch", "origin", "pull/1196/head:pr-1196", "--force"], Cwd=LlamaSwapDir, Check=False)
        if Run(["git", "-c", "user.name=llmctl", "-c", "user.email=llmctl@localhost", "merge", "--no-edit", "pr-1196"],
               Cwd=LlamaSwapDir, Check=False):
            Run(["git", "merge", "--abort"], Cwd=LlamaSwapDir, Check=False)
            Note("PR #1196 could not be merged - built without it")
        else:
            Note("built with PR #1196 (GPU monitor restart)")
    Run(["make", "clean"], Cwd=LlamaSwapDir, Check=False)
    if os.uname().machine in ("x86_64", "aarch64", "arm64"):
        Run(["make", Arch], Cwd=LlamaSwapDir)
    else:
        raise StepError("unknown CPU architecture - build llama-swap by hand")


def StepSearxng():
    SyncRepo("https://github.com/searxng/searxng", SearxngDir, Shallow=True)
    if not (SearxngDir / "venv/bin/python").exists():
        Run(["python3", "-m", "venv", "venv"], Cwd=SearxngDir)
    Pip = [str(SearxngDir / "venv/bin/python"), "-m", "pip"]
    Run(Pip + ["install", "--upgrade", "pip", "setuptools", "wheel"])
    Run(Pip + ["install", "msgspec", "pyyaml", "typing_extensions"])
    Run(Pip + ["install", "--no-build-isolation", "-e", "."], Cwd=SearxngDir)
    EnsureSearxngSettings()
    Note(f"settings: {SearxngSettingsFile.relative_to(Root)} (JSON output on, stable secret)")


def StepSearxngProxy():
    CheckNode()
    SyncRepo("https://github.com/loonylabs-dev/searxng-proxy", ProxyDir)
    Run(["npm", "install"], Cwd=ProxyDir)
    Run(["npm", "run", "build"], Cwd=ProxyDir)


def StepDiskLlm():
    SyncRepo("https://github.com/shivnathtathe/llama.cpp.git", DiskLlmDir, Branch="main", Shallow=True)
    # CPU_REPACK=OFF: repacking needs a temporary ~13 GB extra buffer while loading -> OOM on low-RAM machines
    CmakeBuild(DiskLlmDir, ["-DLLAMA_BUILD_SERVER=ON", "-DGGML_CPU_REPACK=OFF", "-DLLAMA_BUILD_TESTS=OFF",
                            "-DLLAMA_BUILD_EXAMPLES=OFF"], "llama-server")
    KvCacheDir.mkdir(exist_ok=True)


def FsType(Path_: Path) -> str:
    Probe = Path_ if Path_.exists() else Path_.parent
    return Out(["findmnt", "-no", "FSTYPE", "-T", str(Probe)]).strip()


def RunText(Cmd, Timeout=300) -> tuple[int, str]:
    """Runs a command quietly and returns (exit code, output); the output also goes to Logs/Install.log."""
    Argv = [str(C) for C in Cmd]
    if Argv[0] == "sudo" and os.geteuid() != 0:
        Argv.insert(1, "-n")
    JobState.Sub = Path(Argv[1] if Argv[0] == "sudo" and len(Argv) > 1 else Argv[0]).name
    try:
        Result = subprocess.run(Argv, capture_output=True, text=True, errors="replace", timeout=Timeout,
                                stdin=subprocess.DEVNULL)
        Code, Text = Result.returncode, ((Result.stdout or "") + (Result.stderr or "")).strip()
    except Exception as Error:
        Code, Text = 1, str(Error)
    LogsDir.mkdir(parents=True, exist_ok=True)
    with open(InstallLog, "a") as Handle:
        Handle.write(f"\n--- {time.strftime('%F %T')} $ {' '.join(shlex.quote(A) for A in Argv)} (exit code {Code})\n{Text}\n")
    return Code, Text


SwapFileSystems = ("ext4", "xfs", "f2fs", "btrfs")


def TrySwapFile(Target: Path, Size: int) -> str:
    """Creates and activates a swap file. Returns "" on success, otherwise the real reason it failed."""
    Fs = FsType(Target.parent)
    if Fs not in SwapFileSystems:
        return f"file system {Fs or 'unknown'} cannot hold a swap file"
    Needed = (Size + 1) * 1024 ** 3
    try:
        Have = shutil.disk_usage(Target.parent if Target.parent.exists() else Target.parent.parent).free
    except OSError:
        Have = Needed
    if Target.exists():
        Have += Target.stat().st_size
    if Have < Needed:
        return f"only {Human(Have)} free, a {Size} GB swap file does not fit (lower the swap size in Settings)"
    RunText(Sudo() + ["mkdir", "-p", Target.parent])
    Reason = ""
    if Fs == "btrfs":       # needs: NOCOW, no compression, fully preallocated, single device
        Methods = {"mkswapfile": [([ "btrfs", "filesystem", "mkswapfile", "--size", f"{Size}g", Target], True)],
                   "manual": [(["truncate", "-s", "0", Target], True), (["chattr", "+C", Target], True),
                              (["btrfs", "property", "set", Target, "compression", "none"], False),
                              (["fallocate", "-l", f"{Size}G", Target], True), (["chmod", "600", Target], True),
                              (["mkswap", Target], True)]}
    else:
        Methods = {"fallocate": [(["fallocate", "-l", f"{Size}G", Target], True), (["chmod", "600", Target], True),
                                 (["mkswap", Target], True)],
                   "dd": [(["dd", "if=/dev/zero", f"of={Target}", "bs=1M", f"count={Size * 1024}"], True),
                          (["chmod", "600", Target], True), (["mkswap", Target], True)]}
    for Method, Steps in Methods.items():
        RunText(Sudo() + ["swapoff", Target])               # no-op when it is not active
        RunText(Sudo() + ["rm", "-f", Target])              # never reuse a leftover file of an earlier attempt
        Failed = ""
        for Cmd, Required in Steps:
            Code, Text = RunText(Sudo() + Cmd)
            if Code and Required:
                Failed = f"{Cmd[0]} failed: {LastError(Text.splitlines())}"
                break
        if not Failed:
            Code, Text = RunText(Sudo() + ["swapon", Target])
            if not Code:
                return ""
            Failed = f"swapon failed: {LastError(Text.splitlines())}"
            _Code, Kernel = RunText(Sudo() + ["dmesg"])
            Hint = [L for L in Kernel.splitlines() if re.search(r"(?i)swap", L)][-1:]
            if Hint:
                Failed += " (kernel: " + re.sub(r"^\[[^\]]*\]\s*", "", Hint[0])[:90] + ")"
        Reason = Failed
    RunText(Sudo() + ["rm", "-f", Target])
    return Reason


def StepSwapFile():
    Size = int(Cfg["SwapSizeGb"])
    Preferred = Path(Cfg["SwapPath"]) if Cfg["SwapPath"] else Root / ".swapfile"
    if str(Preferred) in Out(["swapon", "--show=NAME", "--noheadings"]):
        Note("swap file is already active")
        return
    Candidates = [Preferred]
    Fallback = Path("/var/lib/llmctl/Swapfile")
    if Fallback != Preferred:
        Candidates.append(Fallback)
    Reasons: list[str] = []
    for Target in Candidates:
        Reason = TrySwapFile(Target, Size)
        if not Reason:
            if Target != Preferred:
                Cfg["SwapPath"] = str(Target)
                SaveSettings()
                Note(f"{Preferred} did not work, using {Target} on the system disk instead")
            Note(f"active for this session; to keep it after a reboot add to /etc/fstab: {Target} none swap sw,nofail 0 0")
            return
        Reasons.append(f"{Target}: {Reason}")
        Note(f"{Target}: {Reason}")
    raise StepError(Reasons[0][:200])


def StepOghidra():
    PacmanInstall(["jdk21-openjdk"])
    SyncRepo("https://github.com/LLNL/OGhidra.git", OghidraDir)
    if not (OghidraDir / "venv/bin/python").exists():
        Run(["python3", "-m", "venv", "venv"], Cwd=OghidraDir)      # Arch: no system pip (PEP 668)
    if (OghidraDir / "requirements.txt").exists():
        Run([str(OghidraDir / "venv/bin/python"), "-m", "pip", "install", "-r", "requirements.txt"], Cwd=OghidraDir)
    Ghidra = FindGhidra()
    if Ghidra and (OghidraDir / "build_ghidra_plugin.sh").exists():
        Run(["chmod", "+x", "build_ghidra_plugin.sh"], Cwd=OghidraDir)
        Run(["./build_ghidra_plugin.sh"], Cwd=OghidraDir, Env={"GHIDRA_INSTALL_DIR": str(Ghidra), **JavaEnv()})
        Note("Ghidra plugin built: Programs/OGhidra/OGhidraMCP/dist/")
    else:
        Note("Ghidra not found (setting GhidraDir) - the Ghidra plugin was NOT built")


PluginName = "@custom/dsh-web-search-searxng"
PluginDir = PluginsDir / "dsh-web-search-searxng"
PluginIndexJs = r'''/**
 * SearXNG as a web search provider for dsh (ctx.web). Talks to the local searxng-proxy:
 * GET <baseURL>/search?q=...&format=json with a bearer key.
 * Generated by llmctl - changes are overwritten on the next install.
 */
import Schema from '@deepseek-ai/schemastery'
import { WebError } from '@deepseek-ai/dsh-web'

export const name = 'web-search-searxng'
export const inject = ['web']

export const Config = Schema.object({
  // empty = $SEARXNG_PROXY_URL, otherwise http://localhost:3000
  baseURL: Schema.string(),
  apiKeyEnv: Schema.string().default('SEARXNG_PROXY_API_KEY'),
  timeoutMs: Schema.number().default(20000),
  language: Schema.string(),
  categories: Schema.string(),
})

export const ProviderId = 'searxng'

export function apply(ctx, config) {
  const BaseUrl = () => String(config.baseURL || process.env.SEARXNG_PROXY_URL || 'http://localhost:3000').replace(/\/+$/, '')
  const ApiKey = () => process.env[config.apiKeyEnv || 'SEARXNG_PROXY_API_KEY']

  ctx.web.registerSearchProvider({
    id: ProviderId,
    title: 'SearXNG (local)',
    description: {
      en: 'Local SearXNG metasearch through the searxng-proxy. Free, private, no model turn; returns titles, URLs and snippets.',
    },
    // Purely local: only checks that a key is configured (no network).
    available: () => Boolean(ApiKey()),

    async search(request, signal) {
      const Token = ApiKey()
      if (!Token) {
        throw new WebError(`searxng: environment variable ${config.apiKeyEnv} is not set`, 'WEB_PROVIDER_CREDENTIAL_MISSING')
      }
      const Url = new URL(`${BaseUrl()}/search`)
      Url.searchParams.set('q', request.query)
      Url.searchParams.set('format', 'json')
      if (config.language) Url.searchParams.set('language', config.language)
      if (config.categories) Url.searchParams.set('categories', config.categories)

      const Timeout = AbortSignal.timeout(config.timeoutMs ?? 20000)
      const Combined = signal ? AbortSignal.any([signal, Timeout]) : Timeout
      let Response
      try {
        Response = await fetch(Url, { headers: { Authorization: `Bearer ${Token}`, Accept: 'application/json' }, signal: Combined, redirect: 'error' })
      } catch (cause) {
        if (signal?.aborted) throw new WebError('searxng search aborted', 'WEB_ABORTED', { cause })
        throw new WebError(`searxng request failed (${Url.origin}): ${cause?.message ?? cause}`, 'WEB_PROVIDER_ERROR', { cause })
      }
      if (!Response.ok) {
        const Body = (await Response.text().catch(() => '')).slice(0, 200)
        throw new WebError(`searxng returned HTTP ${Response.status}${Body ? `: ${Body}` : ''}`, 'WEB_PROVIDER_ERROR')
      }
      let Data
      try { Data = await Response.json() }
      catch (cause) { throw new WebError('searxng returned invalid JSON', 'WEB_PROVIDER_ERROR', { cause }) }

      const Seen = new Set()
      const Sources = []
      for (const Item of Array.isArray(Data?.results) ? Data.results : []) {
        if (typeof Item?.url !== 'string' || !Item.url || Seen.has(Item.url)) continue
        Seen.add(Item.url)
        Sources.push({
          url: Item.url,
          ...(Item.title ? { title: String(Item.title) } : {}),
          ...(Item.content ? { snippet: String(Item.content) } : {}),
          ...(Item.publishedDate ? { publishedAt: String(Item.publishedDate) } : {}),
        })
      }
      return { sources: Sources, truncated: false }
    },
  })
}
'''
PluginPatch = """\
# Bundle layer: registers the SearXNG search provider and selects it.
- insert:
    - id: web-search-searxng
      name: '@custom/dsh-web-search-searxng'
      config:
        apiKeyEnv: SEARXNG_PROXY_API_KEY

# overrides the selection from dsh-base (restates all keys of the row)
- id: web
  config:
    searchProvider: searxng
    fetchProvider: http
"""


def EnsurePluginFiles():
    """Creates Plugins/dsh-web-search-searxng/ (a dsh bundle: package.json + patch + index.js)."""
    PluginDir.mkdir(parents=True, exist_ok=True)
    Package = {"name": PluginName, "version": "0.1.0", "type": "module", "main": "index.js",
               "description": "SearXNG (through the local searxng-proxy) as web search provider for dsh",
               "files": ["index.js", "cordis.patch.yml"],
               "peerDependencies": {"@deepseek-ai/dsh-web": "*", "@deepseek-ai/schemastery": "*"},
               "devDependencies": {"@deepseek-ai/dsh-web": "*", "@deepseek-ai/schemastery": "*"},
               "dsh": {"bundle": {"patch": "./cordis.patch.yml"}}}
    (PluginDir / "package.json").write_text(json.dumps(Package, indent=2) + "\n")
    (PluginDir / "cordis.patch.yml").write_text(PluginPatch)
    (PluginDir / "index.js").write_text(PluginIndexJs)


def PluginInstalled() -> bool:
    try:
        return PluginName in (ConfigDir / "profiles/web/package.json").read_text()
    except OSError:
        return False


def StepDshPlugin():
    CheckNode()
    EnsurePluginFiles()
    Note(f"plugin files written: {PluginDir.relative_to(Root)}")
    if not (DshDir / "node_modules").is_dir():
        raise StepError("deepseek-harness is not installed yet (install it first)")
    Run(["pnpm", "dsh", "plugin", "--profile", "web", "add", os.path.relpath(PluginDir, DshDir)],
        Cwd=DshDir, Env={"DSH_HOME": str(ConfigDir)})
    Note("installed into the 'web' profile - SearXNG is now the search provider (pnpm's peer warning is harmless)")


def SwapActive() -> bool:
    Target = Path(Cfg["SwapPath"]) if Cfg["SwapPath"] else Root / ".swapfile"
    return str(Target) in Out(["swapon", "--show=NAME", "--noheadings"])


def VulkanOk() -> bool:
    """No GPU at all counts as done; otherwise llama.cpp must see a real GPU."""
    return not GpuVendor() or bool(GpuDevices())


Components = [  # key, title, function, installed check, needs sudo
    ("Folders", "Folders, workspace git repo, AGENTS.md, memory files", StepFolders, lambda: (WorkspaceDir / ".git").exists(), False),
    ("Packages", "System packages (pacman)", StepPackages, lambda: bool(shutil.which("cmake") and shutil.which("patchelf")), True),
    ("Dsh", "deepseek-harness (dsh)", StepDsh, lambda: (DshDir / "node_modules").is_dir(), False),
    ("LlamaCpp", "llama.cpp (Vulkan)", StepLlamaCpp, lambda: LlamaBin.exists(), False),
    ("VulkanDriver", "GPU driver for Vulkan (NVIDIA / AMD)", StepVulkanDriver, VulkanOk, True),
    ("StableDiffusion", "stable-diffusion.cpp (image and video generation)", StepStableDiffusion, lambda: SdServerBin.exists(), False),
    ("LlamaSwap", "llama-swap (model switcher)", StepLlamaSwap, lambda: SwapBin.exists(), False),
    ("Searxng", "SearXNG (web search engine)", StepSearxng, lambda: (SearxngDir / "venv/bin/python").exists(), False),
    ("SearxngProxy", "SearXNG proxy", StepSearxngProxy, lambda: (ProxyDir / "dist/index.js").exists(), False),
    ("DiskLlm", "DiskLLM fork (KV cache on SSD / CPU only)", StepDiskLlm, lambda: DiskBin.exists(), False),
    ("SwapFile", "Swap file", StepSwapFile, SwapActive, True),
    ("OGhidra", "OGhidra (Ghidra assistant)", StepOghidra, lambda: (OghidraDir / "venv/bin/python").exists(), True),
    ("DshPlugin", "dsh plugin: SearXNG search provider", StepDshPlugin, PluginInstalled, False),
]
ComponentMap = {C[0]: C for C in Components}


def RunInstall(Keys: list[str], Update=False) -> bool:
    """Runs the selected components quietly with a progress line per step."""
    InstallOptions["Update"] = Update
    Keys = [C[0] for C in Components if C[0] in Keys]          # fixed, sensible order
    if any(ComponentMap[K][4] for K in Keys) and not SudoAuthorize():
        print(f"  {Yellow}[!]{Reset} No administrator rights - steps that need them will fail.")
    Results = []
    print(f"  {Dim}Details are written to {InstallLog.relative_to(Root)}{Reset}\n")
    Log(f"install started: {', '.join(Keys)}")
    for Index, Key in enumerate(Keys, 1):
        Label = f"[{Index}/{len(Keys)}] {ComponentMap[Key][1]}"
        try:
            Ok, Reason, StepNotes, Seconds = ExecuteStep(Label, ComponentMap[Key][2])
        except KeyboardInterrupt:
            print(f"\n  {Yellow}[!]{Reset} Cancelled.")
            Results.append((Key, False))
            break
        PrintStepResult(Label, Ok, Reason, StepNotes, Seconds)
        Log(f"install step {Key}: {'ok' if Ok else 'FAILED - ' + Reason}")
        Results.append((Key, Ok))
    SudoStop.set()
    Failed = [K for K, Ok in Results if not Ok]
    print()
    if Failed:
        print(f"  {Red}[x]{Reset} {len(Failed)} step(s) failed. See {InstallLog.relative_to(Root)} for details.")
    else:
        print(f"  {Green}[*]{Reset} Everything is installed.")
    return not Failed


# --------------------------------------------------------------------------
# Check and repair
# --------------------------------------------------------------------------
@dataclass
class Check:
    Name: str
    Level: str                  # ok | warn | fail
    Detail: str = ""
    Fix: object = None          # callable or None


def RunChecks() -> list[Check]:
    Checks: list[Check] = []
    Add = lambda *A, **K: Checks.append(Check(*A, **K))
    Hw = Hardware(Force=True)
    Models, Mmprojs = DiscoverModels() if ModelsDir.exists() else ([], [])

    Add("Machine profile", "ok" if Cfg["Mode"] else "warn", Cfg["Mode"] or "not set yet",
        None if Cfg["Mode"] else (lambda: ApplyPreset("auto")))
    Add("Hardware", "ok" if Hw["Vendor"] else "warn", HwSummary())
    Why = AutotuneReason()
    Add("Models set up for this machine", "ok" if not Why else "warn", Why or "context, layers and backend match the hardware",
        None if not Why else (lambda: AutotuneAll()))
    Missing = [D.name for D in (ModelsDir, WorkspaceDir, ConfigDir, LogsDir, PluginsDir, ProgramsDir) if not D.is_dir()]
    Add("Folder structure", "ok" if not Missing else "warn", ", ".join(Missing) or "complete", StepFolders if Missing else None)
    Tools = [T for T in ("git", "cmake", "make", "go", "node", "npm", "pnpm", "python3", "patchelf", "curl", "ss", "findmnt")
             if not shutil.which(T)]
    Add("Build tools", "ok" if not Tools else "fail", ("missing: " + ", ".join(Tools)) if Tools else "all present",
        StepPackages if Tools else None)
    for Label, Bin in (("llama-server (Vulkan)", LlamaBin), ("llama-swap", SwapBin)):
        if not Bin.exists():
            Add(Label, "fail", "not installed")
            continue
        Bad = Bin != SwapBin and shutil.which("patchelf") and Out(["patchelf", "--print-rpath", Bin]).strip() not in ("$ORIGIN", "")
        Add(Label, "warn" if Bad else "ok", "RPATH is not relocatable" if Bad else "installed",
            (lambda D=Bin.parent: FixRpath(D)) if Bad else None)
    NeedSsd = any((ReadOverride(M, "kvssd") or str(Cfg["KvSsdEnabled"])) == "1" or ReadOverride(M, "cpuonly") == "1" for M in Models)
    Add("DiskLLM fork", "ok" if DiskBin.exists() else ("fail" if NeedSsd else "warn"),
        "installed" if DiskBin.exists() else ("needed by a model, not installed" if NeedSsd else "not installed (optional)"))
    Settings_Ok = SearxngSettingsFile.exists() and "json" in SearxngSettingsFile.read_text() \
        and f"port: {Cfg['SearxngPort']}" in SearxngSettingsFile.read_text()
    Add("SearXNG settings", "ok" if Settings_Ok else "warn", str(SearxngSettingsFile.relative_to(Root)),
        None if Settings_Ok else EnsureSearxngSettings)
    Add("SearXNG proxy built", "ok" if (ProxyDir / "dist/index.js").exists() else "warn", "")
    Add("deepseek-harness installed", "ok" if (DshDir / "node_modules").is_dir() else "warn", "")
    if Models:
        Listed = DshModelsFile.exists() and all(Yq(M.Id) in DshModelsFile.read_text(encoding="utf-8") for M in Models)
        Add("dsh local model list", "ok" if Listed else "warn",
            f"{len(Models)} model(s) in provider '{DshProvider}'" if Listed else "written again at the next start",
            None if Listed else (lambda: WriteDshModels()))
    Add("dsh SearXNG plugin", "ok" if PluginInstalled() else "warn", "installed" if PluginInstalled() else "not installed (Installation)")
    Add("OGhidra", "ok" if (OghidraDir / "venv/bin/python").exists() else "warn", "optional")
    Add("Models", "ok" if Models else "warn",
        f"{len(Models)} model(s), {len(Mmprojs)} mmproj" if Models else "no .gguf files in " + ", ".join(str(D.relative_to(Root)) for D in SearchDirs()))
    Unreadable = [M.Base for M in Models if not M.Meta.get("Layers")]
    if Unreadable:
        Add("GGUF metadata readable", "warn", "unreadable: " + ", ".join(Unreadable[:4]))
    Used = {M.Mmproj for M in Models if M.Mmproj}
    Orphans = [P.name for P in Mmprojs if P not in Used]
    if Orphans:
        Add("mmproj without a model", "warn", ", ".join(Orphans[:3]) + " (assign it in the model menu)")
    DriverProblem = NvidiaDriverProblem()
    if DriverProblem:
        Add("NVIDIA driver", "fail", DriverProblem, StepVulkanDriver)
    Devices = GpuDevices(Force=True)
    if Devices:
        Add("GPU for llama.cpp", "ok", ", ".join(N for _I, N in Devices[:2]))
    elif Devices == [] and GpuVendor():
        Add("GPU for llama.cpp", "fail", "llama.cpp finds no real GPU (only a software renderer or none): "
            "every model runs on the CPU and they all feel equally slow", StepVulkanDriver)
    elif shutil.which("vulkaninfo"):
        Info_ = Out(["vulkaninfo", "--summary"], Timeout=15)
        Real = "deviceName" in Info_ and not re.search(r"(?i)deviceName\s*=\s*llvmpipe", Info_)
        Add("Vulkan device", "ok" if Real else "fail", "detected" if Real else "vulkaninfo sees no real GPU",
            None if Real or not GpuVendor() else StepVulkanDriver)
    else:
        Add("Vulkan device", "warn", "vulkaninfo missing (package vulkan-tools)")
    if GpuVendor() == "amd" and shutil.which("nvidia-smi"):
        Add("GPU monitor conflict", "warn", "nvidia-smi is installed but the GPU is AMD (llama-swap logs 'failed reading from gpuCh')")
    Swaps = Out(["swapon", "--show", "--noheadings"]).strip()
    Add("Swap active", "ok" if Swaps else "warn", Swaps.split()[0] if Swaps else "no swap (risk of OOM kills)",
        StepSwapFile if not Swaps else None)
    for Name in Services[:4]:
        Port = ServicePort(Name)
        State = ServiceState(Name)
        if State["State"] == "crashed":
            Add(f"{Labels[Name]}: stale PID file", "warn", "process is gone", (lambda N=Name: StopService(N)))
        if Port and PortOpen(Port) and State["State"] == "stopped":
            Owner = PortOwner(Port)
            Add(f"Port {Port} ({Labels[Name]})", "warn", f"in use by {Owner[1]} (pid {Owner[0]})" if Owner else "in use",
                (lambda P=Port: KillPort(P)))
    return Checks


# --------------------------------------------------------------------------
# Move programs from the old layout into ./Programs
# --------------------------------------------------------------------------
def MigrateLayout() -> list[str]:
    Messages: list[str] = []
    for Old, New in LegacyDirs.items():
        Source, Dest = Root / Old, ProgramsDir / New
        if not Source.is_dir() or Dest.exists():
            continue
        if not (Source / ".git").exists() and set(os.listdir(Source)) <= {"config.yaml"}:
            shutil.rmtree(Source, ignore_errors=True)         # leftover folder without a program inside
            continue
        ProgramsDir.mkdir(exist_ok=True)
        try:
            shutil.move(str(Source), str(Dest))
        except OSError as Error:
            Messages.append(f"could not move {Old}: {Error}")
            continue
        for Stale in ("venv",):                              # virtual envs hold absolute paths
            if New in ("Searxng", "OGhidra") and (Dest / Stale).is_dir():
                shutil.rmtree(Dest / Stale, ignore_errors=True)
        Messages.append(f"moved {Old} -> Programs/{New}")
    # model settings that used to sit next to the GGUF files -> Config/ModelConfigs
    Remap: dict = {}
    if ModelsDir.is_dir():
        for File in list(ModelsDir.rglob("*")):
            if File.is_file() and File.suffix[1:] in OverrideExt and File.with_suffix(".gguf").exists():
                Dest = ModelConfigDir / File.parent.relative_to(ModelsDir) / File.name
                if not Dest.exists():
                    Dest.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        shutil.move(str(File), str(Dest))
                        Remap[str(File)] = str(Dest)
                    except OSError:
                        pass
    if Remap:
        State = TuneState()
        if State.get("Files"):
            State["Files"] = {Remap.get(K, K): V for K, V in State["Files"].items()}
            AutotuneFile.write_text(json.dumps(State, indent=1))
        Messages.append(f"moved {len(Remap)} model setting file(s) into Config/ModelConfigs")
    if Messages:
        Log("layout migration: " + "; ".join(Messages))
    return Messages


# --------------------------------------------------------------------------
# Terminal handling (plain ANSI like the reference scripts, no curses)
# --------------------------------------------------------------------------
TermFd = -1
TermSaved = None


def Write(Text: str):
    sys.stdout.write(Text)
    sys.stdout.flush()


def TermInit():
    global TermFd, TermSaved
    TermFd = sys.stdin.fileno()
    TermSaved = termios.tcgetattr(TermFd)
    tty.setcbreak(TermFd)                       # no echo, keys arrive immediately, Ctrl+C still works
    Write("\x1b[?25l")
    atexit.register(TermRestore)


def TermRestore():
    if TermSaved is not None:
        try:
            termios.tcsetattr(TermFd, termios.TCSADRAIN, TermSaved)
        except termios.error:
            pass
    Write("\x1b[?25h\n")


class TermCooked:
    """Temporarily normal terminal mode (for password prompts and line editing)."""

    def __enter__(self):
        termios.tcsetattr(TermFd, termios.TCSADRAIN, TermSaved)
        Write("\x1b[?25h")

    def __exit__(self, *_):
        try:
            tty.setcbreak(TermFd)
            Write("\x1b[?25l")
        except (termios.error, OSError):
            pass                                    # the terminal is already gone (window closed)


def FlushInput():
    try:
        termios.tcflush(TermFd, termios.TCIFLUSH)
    except termios.error:
        pass


def ReadKey(Timeout=None) -> str:
    """-> Up Down Left Right Enter Space Quit (Esc / X) TabPrev (Q) TabNext (E) PageUp PageDown Home End Tick or the typed character"""
    if not select.select([TermFd], [], [], Timeout)[0]:
        return "Tick"
    Data = os.read(TermFd, 1)
    if Data == b"\x1b":
        if not select.select([TermFd], [], [], 0.05)[0]:
            return "Quit"
        if os.read(TermFd, 1) not in (b"[", b"O"):
            return "Quit"
        Seq = b""
        while select.select([TermFd], [], [], 0.05)[0]:
            Char = os.read(TermFd, 1)
            Seq += Char
            if Char.isalpha() or Char == b"~":
                break
        return {b"A": "Up", b"B": "Down", b"C": "Right", b"D": "Left", b"H": "Home", b"F": "End",
                b"5~": "PageUp", b"6~": "PageDown", b"1~": "Home", b"4~": "End"}.get(Seq, "Other")
    if Data in (b"\r", b"\n"):
        return "Enter"
    if Data == b" ":
        return "Space"
    if Data in (b"x", b"X"):
        return "Quit"                           # back (Esc does the same)
    if Data in (b"q", b"Q"):
        return "TabPrev"
    if Data in (b"e", b"E"):
        return "TabNext"
    if Data in (b"w", b"W"):
        return "Up"
    if Data in (b"s", b"S"):
        return "Down"
    if Data in (b"a", b"A"):
        return "Left"
    if Data in (b"d", b"D"):
        return "Right"
    try:
        return Data.decode()
    except UnicodeDecodeError:
        return "Other"


def Info(Text): Write(f"{Green}[*]{Reset} {Text}\n")
def Warn(Text): Write(f"{Yellow}[!]{Reset} {Text}\n")
def Fail(Text): Write(f"{Red}[x]{Reset} {Text}\n")
def Good(Text): Write(f"  {Green}{OkMark}{Reset} {Text}\n")
def Bad(Text): Write(f"  {Red}{BadMark}{Reset} {Text}\n")


def Header():
    Write("\x1b[H\x1b[2J")
    Write(f"{Bold} llmctl {Dim}| local LLM stack{Reset}\n")
    Write(f"{Dim}----------------------------------------------{Reset}\n\n")


def Pause():
    Write(f"\n{Dim}Press any key to continue...{Reset}")
    FlushInput()
    ReadKey()
    Write("\n")


def Clip(Text: str, Width: int) -> str:
    return Text if len(Text) <= Width else Text[:max(1, Width - 1)] + "…"


TabLeft, TabRight = -1, -2                      # Menu results when it has tab keys and Q/E (or Left/Right) was pressed


def Menu(Title: str, Items: list[str], Help: list[str] | None = None, Start=0, TitleFn=None,
         Footer="Up/Down or W/S: move   Enter or Space: select   Esc or X: back", TabKeys=False) -> int | None:
    """Arrow-key menu. Returns the chosen index or None (Esc / X). With TabKeys: TabLeft / TabRight for Q / E.
    TitleFn is re-evaluated every second."""
    if not Items:
        return None
    Count = len(Items)
    Selected = min(Start, Count - 1)
    Top = 0
    Redraw = True
    LastSize = None
    while True:
        Size = shutil.get_terminal_size((80, 24))
        if Redraw or Size != LastSize:
            LastSize = Size
            if TitleFn:
                Title = TitleFn()
            Header()
            if Title:
                Write(Title + "\n\n")
            TitleLines = (Title.count("\n") + 2) if Title else 0
            View = max(3, Size.lines - 3 - TitleLines - 2 - (3 if Help else 0) - 3)
            if Selected < Top:
                Top = Selected
            if Selected >= Top + View:
                Top = Selected - View + 1
            for Index in range(Top, min(Count, Top + View)):
                Text = Clip(Items[Index], Size.columns - 8)
                Write(f"  {Reverse}> {Text} {Reset}\n" if Index == Selected else f"    {Text}\n")
            if Count > View:
                Write(f"{Dim}    ({Selected + 1}/{Count}){Reset}\n")
            if Help and Help[Selected]:
                Wrapped = textwrap.wrap(Help[Selected], max(20, Size.columns - 8))[:3]
                Write(f"\n{Dim}" + "\n".join("    " + L for L in Wrapped) + f"{Reset}\n")
            Write(f"\n{Dim}  {Footer}{Reset}\n")
            Redraw = False
        Key = ReadKey(1.0 if TitleFn else None)
        if Key == "Up":
            Selected, Redraw = (Selected - 1) % Count, True
        elif Key == "Down":
            Selected, Redraw = (Selected + 1) % Count, True
        elif Key == "PageUp":
            Selected, Redraw = max(0, Selected - View), True
        elif Key == "PageDown":
            Selected, Redraw = min(Count - 1, Selected + View), True
        elif Key == "Home":
            Selected, Redraw = 0, True
        elif Key == "End":
            Selected, Redraw = Count - 1, True
        elif Key in ("Enter", "Space"):
            return Selected
        elif Key == "Quit":
            return None
        elif TabKeys and Key in ("TabPrev", "Left"):
            return TabLeft
        elif TabKeys and Key in ("TabNext", "Right"):
            return TabRight
        elif Key == "Tick" and TitleFn and TitleFn() != Title:
            Redraw = True


def Checklist(Title: str, Items: list[str], Initial: list[bool] | None = None) -> list[bool] | None:
    Count = len(Items)
    Checked = list(Initial) if Initial and len(Initial) == Count else [True] * Count
    Cursor = 0
    while True:
        Size = shutil.get_terminal_size((80, 24))
        Header()
        if Title:
            Write(Title + "\n\n")
        View = max(3, Size.lines - 3 - ((Title.count("\n") + 2) if Title else 0) - 4)
        Top = max(0, min(Cursor - View + 1, Count - View)) if Cursor >= View else 0
        for Index in range(Top, min(Count, Top + View)):
            Mark = "x" if Checked[Index] else " "
            Text = Clip(Items[Index], Size.columns - 12)
            Write(f"  {Reverse}> [{Mark}] {Text} {Reset}\n" if Index == Cursor else f"    [{Mark}] {Text}\n")
        Write(f"\n{Dim}  Up/Down or W/S: move   Space: toggle   Enter: confirm   Esc or X: back{Reset}\n")
        Key = ReadKey()
        if Key == "Up":
            Cursor = (Cursor - 1) % Count
        elif Key == "Down":
            Cursor = (Cursor + 1) % Count
        elif Key == "Space":
            Checked[Cursor] = not Checked[Cursor]
        elif Key == "Enter":
            return Checked
        elif Key == "Quit":
            return None


def PickOption(Title: str, Options: list[tuple], Current=None):
    """Options: (value, label[, help]). Returns the value or None."""
    Start = next((I for I, O in enumerate(Options) if O[0] == Current), 0)
    Choice = Menu(Title, [O[1] for O in Options], [O[2] if len(O) > 2 else "" for O in Options], Start=Start)
    return None if Choice is None else Options[Choice][0]


def AskYesNo(Message: str, Default=True) -> bool:
    Header()
    for Line in Message.split("\n"):
        Write(Line + "\n")
    Write(f"\n  {Dim}[{'Y/n' if Default else 'y/N'}]{Reset} ")
    FlushInput()
    while True:
        Key = ReadKey()
        if Key in ("y", "Y"):
            return True
        if Key in ("n", "N", "Quit"):
            return False
        if Key in ("Enter", "Space"):
            return Default


def AskText(Prompt: str, Default="") -> str:
    """Line input with the default prefilled and editable."""
    with TermCooked():
        try:
            import readline as ReadlineModule
            ReadlineModule.set_startup_hook(lambda: ReadlineModule.insert_text(str(Default)))
        except ImportError:
            ReadlineModule = None
        try:
            Answer = input(f"\n  {Prompt} ")
        except EOFError:
            Answer = str(Default)
        finally:
            if ReadlineModule:
                ReadlineModule.set_startup_hook(None)
    return Answer.strip()


def AskNumber(Prompt: str, Default: int) -> int:
    Answer = AskText(Prompt, Default)
    return int(Answer) if re.fullmatch(r"-?\d+", Answer) else Default


def ShowText(Title: str, Lines: list[str]):
    Header()
    Write(f"{Bold}{Title}{Reset}\n\n")
    Cols = shutil.get_terminal_size((80, 24)).columns
    for Line in Lines:
        for Part in textwrap.wrap(Line, Cols - 6, replace_whitespace=False, subsequent_indent="    ") or [""]:
            Write("  " + Part + "\n")
    Pause()


# --------------------------------------------------------------------------
# Dashboard and service screens
# --------------------------------------------------------------------------
def DashboardText() -> str:
    Avail, Total = RamGb()
    Lines = [f"{Dim}  Profile : {Cfg['Mode'] or 'not set'}{Reset}",
             f"{Dim}  Hardware: {HwSummary()}{Reset}",
             f"{Dim}  RAM     : {Total - Avail:.1f} / {Total:.1f} GB in use{Reset}"]
    States = {N: ServiceState(N)["State"] for N in Services}
    Bad = [N for N in Services if States[N] in ("crashed", "stuck")]
    Wait = [N for N in Services if States[N] == "starting"]
    if Bad or Wait or States["Dsh"] == "running":
        Lines.append("")
    for Name in Bad:
        Lines.append(f"  {Red}{Labels[Name]} is not working - see {(LogsDir / (Name + '.log')).relative_to(Root)}{Reset}")
    if States["Dsh"] == "running":
        Lines.append(f"  {Bold}dsh web UI{Reset}  {DshUrl()}")
    if Wait:
        Lines.append(f"  {Yellow}{DotWait} Starting {', '.join(Labels[N] for N in Wait)}...{Reset}")
    return "\n".join(Lines)


def StartMany(Names: list[str]):
    Errors: list[str] = []
    for Name in Names:
        State = ServiceState(Name)["State"]
        if State == "crashed":
            StopService(Name)
        elif State != "stopped":
            continue
        for Attempt in range(2):
            try:
                StartService(Name)
                break
            except ServiceError as Error:
                if Error.Port and Attempt == 0 and AskYesNo(f"{Labels[Name]}: {Error}.\n\nStop that process and try again?", False):
                    KillPort(Error.Port)
                    continue
                Errors.append(f"{Labels[Name]}: {Error}")
                break
    if Errors:
        Header()
        for Text in Errors:
            Fail(Text)
        Pause()


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
BackendOptions = [(None, "auto (delete overrides)", "Uses the machine profile defaults."),
                  ("Gpu", "llama.cpp (Vulkan / GPU)", "Normal build. GPU layers possible."),
                  ("Cpu", "DiskLLM, CPU only", "CPU only, very stable on iGPUs and low-RAM machines."),
                  ("KvSsd", "DiskLLM, KV cache on SSD", "CPU only; the KV cache lives on the SSD instead of in RAM.")]


def ChooseBackend(Title: str):
    Choice = Menu(Title, [O[1] for O in BackendOptions], [O[2] for O in BackendOptions])
    if Choice is None:
        return False, None
    Backend = BackendOptions[Choice][0]
    if Backend in ("Cpu", "KvSsd") and not DiskBin.exists():
        ShowText("DiskLLM fork missing", ["Please install the component 'DiskLLM fork' first (Installation)."])
        return False, None
    return True, Backend


def AutotuneMenu():
    Choice = Menu("Set up models automatically",
                  ["Set up (keeps values you changed by hand)", "Redo everything (overwrites ALL overrides)"],
                  ["Writes context size, GPU layers and backend for every model, based on this machine's GPU and RAM.",
                   "Same, but also replaces values you edited yourself."])
    if Choice is None:
        return
    Header()
    Info("Analysing models...")
    Report = AutotuneAll(Force=(Choice == 1))
    ShowText("Auto setup", Report)


def GpuLayersText(E: dict) -> str:
    """'12/48' = 12 of 48 layers run on the GPU."""
    Layers = E["Layers"]
    if E["Mode"] != "Gpu":
        return f"0/{Layers}" if Layers else "0"
    if E["Ngl"] < 0 or E["Ngl"] >= 999 or (Layers and E["Ngl"] >= Layers):
        return f"{Layers}/{Layers}" if Layers else "all"
    return f"{E['Ngl']}/{Layers}" if Layers else str(E["Ngl"])


def ExpectedSpeed(M: Model, E: dict, Hw: dict) -> tuple[str, str]:
    """-> (fast | medium | slow, plain-language reason). An estimate from sizes, not a measurement."""
    Need = M.Size / 1048576 + (M.Mmproj.stat().st_size / 1048576 if M.Mmproj else 0) + (0 if E["Mode"] == "KvSsd" else E["Kv"])
    HasGpu = Hw["GpuBudget"] > 0
    Pool = Hw["RamBudget"] if (Hw["Unified"] or not HasGpu) else Hw["GpuBudget"] + Hw["RamBudget"]
    Layers = E["Layers"]
    if Need > Pool * 0.92:
        return "slow", "does not fit into the free memory - parts are read from the SSD for every token"
    if E["Mode"] == "Gpu" and not HasGpu:
        return "medium", "runs on the CPU (no usable GPU memory)"
    if E["Mode"] != "Gpu":
        return "medium", "runs on the CPU (DiskLLM)" + (", KV cache on the SSD" if E["Mode"] == "KvSsd" else "")
    if E["Ngl"] < 0 or E["Ngl"] >= 999 or (Layers and E["Ngl"] >= Layers):
        return ("fast", "everything runs on the GPU") if not E.get("Moe") else ("medium", "attention on the GPU, experts partly on the CPU")
    if E["Ngl"] > 0:
        return "medium", f"{GpuLayersText(E)} layers on the GPU, the rest on the CPU"
    return "medium", "no layer on the GPU - runs on the CPU"


def SourceOf(M: Model, Exts: tuple, Tracked: dict) -> str:
    """Where a value comes from: default | auto setup | set by you"""
    Found = "default"
    for Ext in Exts:
        File = OverrideFile(M, Ext)
        if not File.exists():
            continue
        Mine = Tracked.get(str(File)) == File.read_text().strip()
        if not Mine:
            return "set by you"
        Found = "auto setup"
    return Found


def HandEdited(M: Model, Tracked: dict) -> list[str]:
    return [Ext for Ext in ("ctx", "ngl", "kvssd", "cpuonly", "ncpumoe", "nkvo", "mmprojcpu", "mmproj", "args")
            if SourceOf(M, (Ext,), Tracked) == "set by you"]


def ModelsMenu():
    Last = 0
    while True:
        Models, Mmprojs = DiscoverModels()
        if not Models:
            ShowText("Models", [f"No .gguf files found in: {', '.join(str(D) for D in SearchDirs())}",
                                "Get some from the Model store in the main menu, or copy them into Models/ChatBot."])
            return
        Hw = Hardware()
        Tracked = TuneState().get("Files", {})
        Entries = [BuildEntry(M, Hw["GpuBudget"]) for M in Models]
        Cols = shutil.get_terminal_size((80, 24)).columns
        W = max(14, min(40, Cols - 8 - 57))
        Names = {"Gpu": "GPU", "Cpu": "CPU", "KvSsd": "SSD-KV"}
        Row = lambda Name, Size, Backend, Ctx, Layers, Kv, Speed, Flags: \
            f"{Name:<{W}}  {Size:>8}  {Backend:<7}  {Ctx:>6}  {Layers:>7}  {Kv:>6}  {Speed:<6}  {Flags}"
        Items, Helps = [], []
        for M, E in zip(Models, Entries):
            Speed, Reason = ExpectedSpeed(M, E, Hw)
            Hand = HandEdited(M, Tracked)
            Ctx = f"{E['Ctx'] // 1024}k" if E["Ctx"] % 1024 == 0 else str(E["Ctx"])
            Flags = ("V" if M.Mmproj else "-") + ("*" if Hand else "-") + ("!" if E["Warn"] else "-")
            Name = M.Id if len(M.Id) <= W else M.Id[:W - 1] + "…"
            Items.append(Row(Name, Human(M.Size), Names[E["Mode"]], Ctx, GpuLayersText(E), f"{E['Kv'] / 1024:.1f}G", Speed, Flags))
            Helps.append(f"Expected {Speed}: {Reason}. Context {E['Ctx']} tokens." + (" " + " ".join(E["Warn"]) + "." if E["Warn"] else "")
                         + (f" Edited by you: {', '.join(Hand)}." if Hand else ""))
        Items += ["Set up all models automatically...", "Set the backend for ALL models..."]
        Helps += ["Chooses context, GPU layers and backend per model from this machine's hardware.",
                  "Switch every model between llama.cpp (GPU) and DiskLLM (CPU / KV cache on SSD)."]
        Title = (f"{Dim}  {HwSummary()}{Reset}\n"
                 f"{Dim}  On GPU = layers on the GPU / all layers   KV = memory for the context   Ctx = tokens (k = 1024){Reset}\n"
                 f"{Dim}  Speed: fast = all on the GPU, medium = partly GPU / CPU, slow = does not fit in memory (SSD){Reset}\n"
                 f"{Dim}  Flags: V = vision, * = edited by you, ! = warning (select the model to read it){Reset}\n\n"
                 f"{Bold}    {Row('Model', 'Size', 'Backend', 'Ctx', 'On GPU', 'KV', 'Speed', 'Flags')}{Reset}")
        Choice = Menu(Title, Items, Helps, Start=Last, Footer="Up/Down or W/S: move   Enter or Space: edit / select   Esc or X: back")
        if Choice is None:
            return
        Last = Choice
        if Choice < len(Models):
            EditModel(Models[Choice], Mmprojs)
        elif Choice == len(Models):
            AutotuneMenu()
        else:
            Ok, Backend = ChooseBackend("Backend for ALL models")
            if Ok and AskYesNo("Overwrite the backend of every model?", False):
                for M in Models:
                    SetBackend(M, Backend)
                WriteSwapConfig()


def EditModel(M: Model, Mmprojs: list[Path]):
    Last = 0
    while True:
        Hw = Hardware()
        E = BuildEntry(M, Hw["GpuBudget"])
        Get = lambda X: ReadOverride(M, X)
        Tracked = TuneState().get("Files", {})
        Src = lambda *Exts: SourceOf(M, Exts, Tracked)
        BackendName = {"Gpu": "llama.cpp (Vulkan / GPU)", "Cpu": "DiskLLM, CPU only", "KvSsd": "DiskLLM, KV cache on SSD"}[E["Mode"]]
        Speed, Reason = ExpectedSpeed(M, E, Hw)
        LayersText = (f"{GpuLayersText(E)} on the GPU" if E["Mode"] == "Gpu" else "none (CPU backend)")
        Items = [f"Backend             {BackendName}   [{Src('kvssd', 'cpuonly')}]",
                 f"Context size        {E['Ctx']} tokens   [{Src('ctx')}; model supports {M.Meta.get('Ctx') or '?'}]",
                 f"GPU layers          {LayersText}   [{Src('ngl') if E['Mode'] == 'Gpu' else 'not used'}]",
                 f"MoE experts on CPU  {Get('ncpumoe') or 'none'}   [{Src('ncpumoe')}]",
                 f"KV cache in RAM     {'yes' if Get('nkvo') == '1' else 'no'}   [{Src('nkvo') if E['Mode'] == 'Gpu' else 'not used'}]",
                 f"Vision on the CPU   {'yes' if Get('mmprojcpu') == '1' else 'no'}   [{Src('mmprojcpu') if M.Mmproj else 'no vision file'}]",
                 f"Vision projector    {M.Mmproj.name if M.Mmproj else '-'} ({M.MmSrc or 'none'})",
                 f"Extra arguments     {Get('args') or '-'}",
                 "Set up this model automatically",
                 "Show the start command",
                 "Delete all overrides of this model"]
        Helps = ["Which program runs this model.",
                 "Number of tokens the model can remember. Bigger = more memory. Enter a number, empty = delete the override.",
                 "How many layers run on the GPU. Enter a number (999 = all), empty = computed automatically at start.",
                 "--n-cpu-moe: for MoE models, how many layers keep their experts on the CPU.",
                 "--no-kv-offload: yes = the KV cache (the memory of the conversation) lives in RAM and the VRAM is only for the model's layers. Allows a huge context, but attention then runs on the CPU and generating gets slower the longer the chat is. no = KV cache in VRAM: fast, but only a small context fits.",
                 "--no-mmproj-offload: yes = the vision projector (reads images) runs on the CPU. It needs no VRAM, so the model start cannot fail with 'ErrorOutOfDeviceMemory'; reading an image takes a bit longer. Needed when the model fills the VRAM.",
                 "mmproj file that gives the model vision.",
                 "Extra llama-server arguments for this model only.",
                 "Picks context, layers and backend for this model from the hardware.",
                 "The exact command llama-swap uses.",
                 "Removes this model's files in Config/ModelConfigs (ctx, ngl, kvssd, cpuonly, ncpumoe, nkvo, mmprojcpu, mmproj, args)."]
        Title = (f"{Bold}{M.Id}{Reset}\n{Dim}  {Human(M.Size)} · {E['Layers'] or '?'} layers · KV cache {E['Kv'] / 1024:.1f} GB at this context{Reset}\n"
                 f"{Dim}  Expected {Speed}: {Reason}{Reset}"
                 + (f"\n{Yellow}  " + " | ".join(E["Warn"]) + Reset if E["Warn"] else ""))
        Choice = Menu(Title, Items, Helps, Start=Last)
        if Choice is None:
            return
        Last = Choice
        if Choice == 0:
            Ok, Backend = ChooseBackend("Backend")
            if Ok:
                SetBackend(M, Backend)
        elif Choice in (1, 2, 3):
            Ext = ("ctx", "ngl", "ncpumoe")[Choice - 1]
            Answer = AskText(f"{Ext} (empty = delete the override):", Get(Ext) or "")
            if Answer == "" or re.fullmatch(r"-?\d+", Answer):
                WriteOverride(M, Ext, Answer or None)
        elif Choice == 4:
            Now = Get("nkvo") == "1"
            WriteOverride(M, "nkvo", "1" if AskYesNo("Keep the KV cache in RAM (--no-kv-offload)?\nYes: huge context possible, slower while chatting.\nNo: KV cache in the VRAM, fast, but the context must fit there.", Now) else "0")
        elif Choice == 5:
            WriteOverride(M, "mmprojcpu", "1" if AskYesNo("Run the vision projector on the CPU (--no-mmproj-offload)?\nYes: no VRAM needed for images, the start cannot fail from a full VRAM, images are read more slowly.\nNo: on the GPU: faster, but needs free VRAM.", Get("mmprojcpu") == "1") else "0")
        elif Choice == 6:
            Names = ["auto", "none"] + [P.name for P in Mmprojs]
            Pick = Menu("Vision projector", Names)
            if Pick is not None:
                WriteOverride(M, "mmproj", (None, "none")[Pick] if Pick < 2 else Names[Pick])
                M.Mmproj, M.MmSrc = None, ""
                AssignMmproj([M], Mmprojs)
        elif Choice == 7:
            WriteOverride(M, "args", AskText("Extra arguments (empty = delete):", Get("args") or "") or None)
        elif Choice == 8:
            ShowText("Auto setup", AutotuneAll(Force=True, Only=M))
        elif Choice == 9:
            ShowText("Start command", [E["Cmd"]])
        elif Choice == 10 and AskYesNo("Delete all override files of this model?", False):
            for Ext in OverrideExt:
                WriteOverride(M, Ext, None)
        WriteSwapConfig()


# --------------------------------------------------------------------------
# Installation
# --------------------------------------------------------------------------
def InstallStatusText() -> str:
    Lines = [f"{Bold}  Components{Reset}"]
    for Key, Title, _Fn, IsInstalled, _Sudo in Components:
        Done = IsInstalled()
        Lines.append(f"    {(Green + OkMark) if Done else (Red + BadMark)}{Reset} {Title}")
    return "\n".join(Lines)


def InstallMenu():
    Choice = Menu("", ["Install everything (recommended)", "Choose components...",
                       "Update everything (git pull, then rebuild)"],
                  ["Installs whatever is missing, quietly, with one progress line per step. Safe to repeat.",
                   "Pick single components, for example only llama.cpp.",
                   "Pulls the newest version of every program and rebuilds it."],
                  TitleFn=InstallStatusText)
    if Choice is None:
        return
    Update = Choice == 2
    if Choice == 1:
        Marks = Checklist(f"{Bold}Which components?{Reset}", [C[1] for C in Components], [not C[3]() for C in Components])
        if Marks is None:
            return
        Keys = [C[0] for C, On in zip(Components, Marks) if On]
        Update = AskYesNo("Update existing programs (git pull) before building?", False)
    else:
        Keys = [C[0] for C in Components]
    if not Keys:
        return
    Header()
    Info("Installing..." if not Update else "Updating...")
    Write("\n")
    RunInstall(Keys, Update)
    Pause()
    StartupChecks()


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Model store: curated catalog + Hugging Face downloader
# --------------------------------------------------------------------------
CategoryDirs = {"ChatBot": ChatDir, "ImageGen": ImageDir, "VideoGen": VideoDir, "ETC": EtcDir}
CategoryHelp = {"ChatBot": "Language and vision models for the chat (llama.cpp / llama-swap).",
                "ImageGen": "Image generation models.",
                "VideoGen": "Video generation models with their VAE and text encoder.",
                "ETC": "Everything else."}
CatalogFile = ConfigDir / "ModelCatalog.json"
HfTokenFile = StateDir / "HfToken.txt"
HfHost = "huggingface.co"
HfBase = f"https://{HfHost}"

# Files: Repo (a name or a list of fallbacks), File (exact path in the repo) or Match (regex for the whole path), Dest (below the category folder).
# NeedMb = memory (RAM, plus VRAM on a dedicated GPU) the model needs to run; entries above what this PC has are hidden.
DefaultCatalog = [
    {"Id": "qwen3-vl-8b", "Title": "Qwen3-VL 8B Instruct (chat + vision, Q4_K_M)", "Category": "ChatBot", "SizeGb": 5.8, "NeedMb": 7500,
     "Notes": "Chat model that can also look at images. Good first choice and a vision model for the image/comic feedback.",
     "Files": [{"Repo": "unsloth/Qwen3-VL-8B-Instruct-GGUF", "File": "Qwen3-VL-8B-Instruct-Q4_K_M.gguf", "Dest": "Qwen3-VL-8B-Instruct-Q4_K_M.gguf"},
               {"Repo": "unsloth/Qwen3-VL-8B-Instruct-GGUF", "File": "mmproj-F16.gguf", "Dest": "mmproj-Qwen3-VL-8B-Instruct-F16.gguf"}]},
    {"Id": "qwen3-8b", "Title": "Qwen3 8B (chat, Q4_K_M)", "Category": "ChatBot", "SizeGb": 5.0, "NeedMb": 7000,
     "Notes": "Strong small all-rounder, text only.",
     "Files": [{"Repo": "Qwen/Qwen3-8B-GGUF", "File": "Qwen3-8B-Q4_K_M.gguf", "Dest": "Qwen3-8B-Q4_K_M.gguf"}]},
    {"Id": "qwen3-14b", "Title": "Qwen3 14B (chat, Q4_K_M)", "Category": "ChatBot", "SizeGb": 9.0, "NeedMb": 11500,
     "Notes": "Bigger and smarter, text only.",
     "Files": [{"Repo": "Qwen/Qwen3-14B-GGUF", "File": "Qwen3-14B-Q4_K_M.gguf", "Dest": "Qwen3-14B-Q4_K_M.gguf"}]},
    {"Id": "animagine-xl-4-opt", "Title": "Animagine XL 4.0 Opt (anime image, SDXL)", "Category": "ImageGen", "SizeGb": 6.9, "NeedMb": 9000,
     "Notes": "Clean anime style, booru tag prompts, weights like (tag:1.2) work. Single file.",
     "Files": [{"Repo": "cagliostrolab/animagine-xl-4.0", "File": "animagine-xl-4.0-opt.safetensors", "Dest": "checkpoints/animagine-xl-4.0-opt.safetensors"}]},
    {"Id": "wan22-ti2v-5b-q4", "Title": "Wan 2.2 TI2V 5B (video, text + image, Q4_K_M)", "Category": "VideoGen", "SizeGb": 8.5, "NeedMb": 12000,
     "Notes": "Text-to-video and image-to-video in one model. Needs the VAE and the text encoder (included).",
     "Files": [{"Repo": "QuantStack/Wan2.2-TI2V-5B-GGUF", "File": "Wan2.2-TI2V-5B-Q4_K_M.gguf", "Dest": "diffusion_models/Wan2.2-TI2V-5B-Q4_K_M.gguf"},
               {"Repo": "QuantStack/Wan2.2-TI2V-5B-GGUF", "File": "VAE/Wan2.2_VAE.safetensors", "Dest": "vae/Wan2.2_VAE.safetensors"},
               {"Repo": ["city96/umt5-xxl-encoder-gguf", "off-grid-ai/Video-Companions-GGUF"], "Match": "umt5-xxl-encoder-Q4_K_M\\.gguf", "Dest": "text_encoders/umt5-xxl-encoder-Q4_K_M.gguf"}]},
    {"Id": "wan22-ti2v-5b-q8", "Title": "Wan 2.2 TI2V 5B (video, text + image, Q8_0)", "Category": "VideoGen", "SizeGb": 13.0, "NeedMb": 18000,
     "Notes": "Higher quality than Q4_K_M, needs much more memory.",
     "Files": [{"Repo": "QuantStack/Wan2.2-TI2V-5B-GGUF", "File": "Wan2.2-TI2V-5B-Q8_0.gguf", "Dest": "diffusion_models/Wan2.2-TI2V-5B-Q8_0.gguf"},
               {"Repo": "QuantStack/Wan2.2-TI2V-5B-GGUF", "File": "VAE/Wan2.2_VAE.safetensors", "Dest": "vae/Wan2.2_VAE.safetensors"},
               {"Repo": "city96/umt5-xxl-encoder-gguf", "Match": "umt5-xxl-encoder-Q8_0\\.gguf", "Dest": "text_encoders/umt5-xxl-encoder-Q8_0.gguf"}]},
]


SdLayoutMoves = {                                # where the store put files before -> the folders sd-server looks in
    "Animagine-XL-4.0/animagine-xl-4.0-opt.safetensors": "checkpoints/animagine-xl-4.0-opt.safetensors",
    "Wan2.2-TI2V-5B/Wan2.2-TI2V-5B-Q4_K_M.gguf": "diffusion_models/Wan2.2-TI2V-5B-Q4_K_M.gguf",
    "Wan2.2-TI2V-5B/Wan2.2-TI2V-5B-Q8_0.gguf": "diffusion_models/Wan2.2-TI2V-5B-Q8_0.gguf",
    "Wan2.2-TI2V-5B/Wan2.2_VAE.safetensors": "vae/Wan2.2_VAE.safetensors",
    "Shared/umt5-xxl-encoder-Q4_K_M.gguf": "text_encoders/umt5-xxl-encoder-Q4_K_M.gguf",
    "Shared/umt5-xxl-encoder-Q8_0.gguf": "text_encoders/umt5-xxl-encoder-Q8_0.gguf",
}


def MoveToSdLayout():
    """Moves already downloaded image / video files into the sd-server folders and fixes the paths in the catalog."""
    for Base in (ImageDir, VideoDir):
        for Old, New in SdLayoutMoves.items():
            From, To = Base / Old, Base / New
            if From.is_file() and not To.exists():
                To.parent.mkdir(parents=True, exist_ok=True)
                From.rename(To)
                if From.parent != Base and not any(From.parent.iterdir()):
                    From.parent.rmdir()
    try:
        Text = CatalogFile.read_text(encoding="utf-8")
    except OSError:
        return
    Fixed = Text
    for Old, New in SdLayoutMoves.items():
        Fixed = Fixed.replace(json.dumps(Old), json.dumps(New))
    if Fixed != Text:
        CatalogFile.write_text(Fixed, encoding="utf-8")


class StoreError(Exception):
    pass


def LoadCatalog() -> tuple[list[dict], str]:
    """Config/ModelCatalog.json (written once, then yours to edit). -> (entries, error text)"""
    MoveToSdLayout()
    if not CatalogFile.exists():
        ConfigDir.mkdir(parents=True, exist_ok=True)
        CatalogFile.write_text(json.dumps(DefaultCatalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        Entries = json.loads(CatalogFile.read_text(encoding="utf-8"))
        for E in Entries:
            if E["Category"] not in CategoryDirs or not E["Files"]:
                raise ValueError(f"bad entry '{E.get('Id', '?')}'")
            E.setdefault("NeedMb", 0)
            E.setdefault("SizeGb", 0)
            E.setdefault("Notes", "")
        return Entries, ""
    except (OSError, ValueError, KeyError, TypeError) as Error:
        return [], f"{CatalogFile.relative_to(Root)} is not valid: {Error}"


def StoreDest(E: dict, Spec: dict) -> Path:
    return CategoryDirs[E["Category"]] / Spec["Dest"]


def StoreInstalled(E: dict) -> bool:
    return all(StoreDest(E, S).exists() for S in E["Files"])


def StoreFits(E: dict) -> bool:
    Hw = Hardware()
    Capacity = Hw["RamTotal"] - int(Cfg["RamReserveMb"]) + (0 if Hw["Unified"] else Hw["VramTotal"])
    return E["NeedMb"] <= Capacity


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *Args, **Kwargs):
        return None


def HfToken() -> str:
    Token = os.environ.get("HF_TOKEN", "").strip()
    if not Token:
        try:
            Token = HfTokenFile.read_text().strip()
        except OSError:
            pass
    return Token


def HfOpen(Url: str, Headers: dict | None = None, Timeout=30):
    """Opens a URL. Redirects are followed by hand so the token is only ever sent to huggingface.co."""
    Opener = urllib.request.build_opener(NoRedirect)
    for _ in range(8):
        Host = urllib.parse.urlparse(Url).hostname or ""
        Head = {"User-Agent": "llmctl"}
        Head.update(Headers or {})
        Token = HfToken()
        if Token and (Host == HfHost or Host.endswith("." + HfHost)):
            Head["Authorization"] = f"Bearer {Token}"
        try:
            return Opener.open(urllib.request.Request(Url, headers=Head), timeout=Timeout)
        except urllib.error.HTTPError as Error:
            if Error.code in (301, 302, 303, 307, 308) and Error.headers.get("Location"):
                Url = urllib.parse.urljoin(Url, Error.headers["Location"])
                continue
            raise
    raise OSError("too many redirects")


def HfTree(Repo: str) -> dict[str, dict]:
    """Every file of a repo: path -> {size, lfs...}."""
    Url = f"{HfBase}/api/models/{Repo}/tree/main?recursive=true"
    Files: dict[str, dict] = {}
    while Url:
        with HfOpen(Url) as Response:
            for Item in json.loads(Response.read().decode("utf-8")):
                if Item.get("type") == "file":
                    Files[Item["path"]] = Item
            Next = re.search(r'<([^>]+)>;\s*rel="next"', Response.headers.get("Link", ""))
        Url = Next.group(1) if Next else ""
    return Files


def ResolveFile(Spec: dict) -> dict:
    """Finds the file in its repo (the first repo of the list that has it). -> Url, Size, Sha, Name."""
    Repos = Spec["Repo"] if isinstance(Spec["Repo"], list) else [Spec["Repo"]]
    Errors = []
    for Repo in Repos:
        try:
            Tree = HfTree(Repo)
        except urllib.error.HTTPError as Error:
            Errors.append(f"{Repo}: HTTP {Error.code}" + (" (login needed: set HF_TOKEN)" if Error.code in (401, 403) else ""))
            continue
        except (OSError, ValueError) as Error:
            Errors.append(f"{Repo}: {Error}")
            continue
        if "File" in Spec:
            Hits = [P for P in Tree if P == Spec["File"]]
        else:
            Hits = [P for P in Tree if re.fullmatch(Spec["Match"], P)]
        if len(Hits) != 1:
            Errors.append(f"{Repo}: {'no file' if not Hits else 'several files'} matching {Spec.get('File') or Spec.get('Match')}")
            continue
        Item = Tree[Hits[0]]
        Size = (Item.get("lfs") or {}).get("size") or Item.get("size") or 0
        return {"Url": f"{HfBase}/{Repo}/resolve/main/{urllib.parse.quote(Hits[0])}", "Size": int(Size),
                "Sha": (Item.get("lfs") or {}).get("oid", ""), "Name": Path(Hits[0]).name}
    raise StoreError("; ".join(Errors))


def Sha256Of(File: Path, Label: str) -> str:
    import hashlib
    Hash, Total, Done, Last = hashlib.sha256(), File.stat().st_size, 0, 0.0
    with open(File, "rb") as Handle:
        while True:
            Chunk = Handle.read(1 << 22)
            if not Chunk:
                break
            Hash.update(Chunk)
            Done += len(Chunk)
            if time.time() - Last > 0.3:
                Write(f"\r\x1b[K  {Label}  verifying {Done * 100 // max(1, Total)}%")
                Last = time.time()
    return Hash.hexdigest()


def DownloadFile(Info_: dict, Dest: Path) -> bool:
    """Resumable download into <Dest>.part. False = cancelled with Esc/X (keeps the part file)."""
    Part = Dest.with_name(Dest.name + ".part")
    Dest.parent.mkdir(parents=True, exist_ok=True)
    Total = Info_["Size"]
    Have = Part.stat().st_size if Part.exists() else 0
    if Have > Total > 0:
        Part.unlink()
        Have = 0
    if Have < Total or Total == 0:
        try:
            Response = HfOpen(Info_["Url"], {"Range": f"bytes={Have}-"} if Have else None, Timeout=60)
        except urllib.error.HTTPError as Error:
            raise StoreError(f"{Info_['Name']}: HTTP {Error.code}" + (" (login needed: set HF_TOKEN)" if Error.code in (401, 403) else ""))
        if Have and Response.status != 206:
            Have = 0                                    # the server ignored the range: start over
        Done, Start, Last = Have, time.time(), 0.0
        try:
            with Response, open(Part, "ab" if Have else "wb") as Out:
                while True:
                    Chunk = Response.read(1 << 20)
                    if not Chunk:
                        break
                    Out.write(Chunk)
                    Done += len(Chunk)
                    Now = time.time()
                    if Now - Last > 0.3:
                        Last = Now
                        Rate = (Done - Have) / max(0.1, Now - Start)
                        Left = f"  ETA {int((Total - Done) / Rate // 60)} min" if Rate > 0 and Total else ""
                        Status = f"  {Info_['Name'][:40]}  {Human(Done)} / {Human(Total)}  {Done * 100 // max(1, Total)}%  {Human(Rate)}/s{Left}"
                        Write("\r\x1b[K" + Status[:shutil.get_terminal_size((80, 24)).columns - 1])
                        if ReadKey(0) == "Quit":
                            Write("\n")
                            return False
        except OSError as Error:
            Write("\n")
            raise StoreError(f"connection lost ({Error}); start the download again to resume")
        Write("\n")
    if Total and Part.stat().st_size != Total:
        raise StoreError(f"{Info_['Name']}: incomplete ({Human(Part.stat().st_size)} of {Human(Total)}); start the download again to resume")
    if Info_["Sha"]:
        Hash = Sha256Of(Part, Info_["Name"][:40])
        Write("\r\x1b[K")
        if Hash != Info_["Sha"]:
            Part.unlink(missing_ok=True)
            raise StoreError(f"{Info_['Name']}: checksum does not match, file deleted. Start the download again.")
    Part.replace(Dest)
    return True


def DownloadEntry(E: dict):
    Header()
    Info(f"Downloading: {E['Title']}")
    Write(f"{Dim}Esc or X cancels. A cancelled or broken download resumes the next time.{Reset}\n\n")
    if HfToken():
        Write(f"{Dim}Using your Hugging Face token.{Reset}\n")
    Plan = []
    try:
        for Spec in E["Files"]:
            Dest = StoreDest(E, Spec)
            if Dest.exists():
                continue
            Write(f"  looking up {Spec.get('File') or Spec.get('Match')} ...\n")
            Plan.append((ResolveFile(Spec), Dest))
        Need = sum(I["Size"] - (D.with_name(D.name + ".part").stat().st_size if D.with_name(D.name + ".part").exists() else 0) for I, D in Plan)
        ModelsDir.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(ModelsDir).free < Need + (1 << 30):
            raise StoreError(f"not enough disk space: {Human(Need)} needed, {Human(shutil.disk_usage(ModelsDir).free)} free")
        for Info_, Dest in Plan:
            if not DownloadFile(Info_, Dest):
                Warn("Cancelled.")
                Pause()
                return
    except StoreError as Error:
        Fail(str(Error))
        Pause()
        return
    except KeyboardInterrupt:
        Warn("Cancelled.")
        Pause()
        return
    Good(f"{E['Title']} is installed")
    if E["Category"] == "ChatBot":
        try:
            WriteSwapConfig()
            Write(f"\n{Dim}llama-swap config updated. Restart the services (Start) so llama-swap and dsh see the new model.{Reset}\n")
        except Exception as Error:
            Warn(f"could not update the llama-swap config: {Error}")
    Pause()


def DeleteEntry(E: dict, Catalog: list[dict]):
    Used = {StoreDest(O, S) for O in Catalog if O["Id"] != E["Id"] and StoreInstalled(O) for S in O["Files"]}
    for Spec in E["Files"]:
        Dest = StoreDest(E, Spec)
        if Dest in Used:
            continue                                    # a file another installed entry still needs
        Dest.unlink(missing_ok=True)
        Dest.with_name(Dest.name + ".part").unlink(missing_ok=True)
        Folder, Root_ = Dest.parent, CategoryDirs[E["Category"]]
        while Folder != Root_ and Folder.is_dir() and not any(Folder.iterdir()):
            Folder.rmdir()
            Folder = Folder.parent
    if E["Category"] == "ChatBot":
        try:
            WriteSwapConfig()
        except Exception:
            pass


def StoreMenu():
    """One screen with a tab per category: Q / E (or Left / Right) switch the tab."""
    Names = list(CategoryDirs)
    Tab, Last = 0, {}
    while True:
        Catalog, Error = LoadCatalog()
        if Error:
            ShowText("Model store", [Error])
            return
        Category = Names[Tab]
        Rows = [E for E in Catalog if E["Category"] == Category]
        Shown = [E for E in Rows if Cfg["StoreShowAll"] or StoreFits(E)]
        Hidden = len(Rows) - len(Shown)
        Cols = shutil.get_terminal_size((80, 24)).columns
        W = max(20, Cols - 8 - 12 - 10)
        Items, Helps = [], []
        for E in Shown:
            Mark = "[installed]" if StoreInstalled(E) else "[ ]"
            Items.append(f"{Mark:<12}{Clip(E['Title'], W):<{W}}{E['SizeGb']:>7.1f} GB")
            Fit = "" if StoreFits(E) else " This PC does not have enough memory for it."
            Helps.append(f"{E['Notes']}{Fit} Needs about {E['NeedMb'] / 1024:.1f} GB memory. Files: " + ", ".join(S_["Dest"] for S_ in E["Files"]))
        if not Shown:
            Items = ["(nothing to show in this tab)"]
            Helps = [f"{Hidden} model(s) need more memory than this PC has. Settings > 'Model store: show models that do not fit' shows them." if Hidden
                     else f"The catalog has no {Category} models yet. Add some to {CatalogFile.relative_to(Root)}."]
        Bar = "  ".join(f"{Reverse} {N} {Reset}" if I == Tab else f" {Dim}{N}{Reset} " for I, N in enumerate(Names))
        Title = (f"{Bold}Model store{Reset}   {Bar}\n{Dim}  {CategoryHelp[Category]}  {HwSummary()}{Reset}\n"
                 + (f"{Dim}  {Hidden} more hidden: they need more memory than this PC has.{Reset}\n" if Hidden and Shown else "")
                 + f"{Dim}  Private or gated models: put your token in the HF_TOKEN variable or in {HfTokenFile.relative_to(Root)}{Reset}")
        Choice = Menu(Title, Items, Helps, Start=Last.get(Category, 0), TabKeys=True,
                      Footer="Up/Down or W/S: move   Q/E: switch tab   Enter or Space: download / delete   Esc or X: back")
        if Choice is None:
            return
        if Choice == TabLeft:
            Tab = (Tab - 1) % len(Names)
            continue
        if Choice == TabRight:
            Tab = (Tab + 1) % len(Names)
            continue
        Last[Category] = Choice
        if not Shown:
            continue
        E = Shown[Choice]
        if StoreInstalled(E):
            if AskYesNo(f"Delete '{E['Title']}' from disk?\n(files that another installed model still needs are kept)", False):
                DeleteEntry(E, Catalog)
        elif AskYesNo(f"Download '{E['Title']}'?\nAbout {E['SizeGb']:.1f} GB, into {CategoryDirs[Category].relative_to(Root)}."):
            DownloadEntry(E)


SettingRows = [
    ("Mode", "Machine profile", "Presets for memory margin, idle unload time and swap size. 'auto' derives them from the detected hardware.", "profile"),
    ("VramSafetyMarginMb", "GPU memory safety margin (MB)", "Memory kept free before layers are assigned to the GPU. Bigger on iGPUs that share RAM.", "int"),
    ("TtlSeconds", "Unload idle models after (s)", "How long llama-swap keeps an unused model in memory.", "int"),
    ("KvSsdEnabled", "KV cache on SSD by default (0/1)", "Default for models without their own .kvssd override.", "int"),
    ("SwapSizeGb", "Swap file size (GB)", "Size of the swap file created by the installer.", "int"),
    ("CtxCapTokens", "Context limit for auto setup", "Auto setup never picks more context than this. 0 = no limit: the largest context that fits into memory, at most the model's maximum.", "int"),
    ("SwapShare", "Swap counted as memory (%)", "How much of the FREE swap auto setup may count as memory for the context (KV cache). 0 = ignore swap. Swap is slow, but it keeps the PC from crashing.", "int"),
    ("MmprojComputeMb", "VRAM kept free for images (MB)", "Extra GPU memory reserved for vision models: reading an image needs working memory on top of the model's vision file. Too small = 'ErrorOutOfDeviceMemory' when you send an image.", "int"),
    ("Parallel", "Parallel slots per model", "llama-server --parallel. 1 gives the full context to a single conversation.", "int"),
    ("AmdUseGtt", "AMD: count shared RAM as GPU memory", "Adds GTT (system RAM the GPU may use) to the VRAM of AMD GPUs.", "bool"),
    ("MemoryMode", "Memory type", "auto detects an iGPU that shares RAM (unified) or a GPU with its own VRAM (dedicated).", ("auto", "unified", "dedicated")),
    ("RamReserveMb", "RAM kept free (MB)", "RAM that stays free for the system, desktop and dsh.", "int"),
    ("VramBudgetMb", "Fixed GPU memory budget (MB)", "0 = detect automatically. Set a number to override the detection.", "int"),
    ("HealthTimeoutS", "Model load timeout (s)", "How long llama-swap waits for a model to finish loading. Big models that are read from the SSD need many minutes (default 1800).", "int"),
    ("LlamaSwapListen", "llama-swap address", "host:port of llama-swap (the DSH base URL).", "str"),
    ("SearxngPort", "SearXNG port", "", "int"),
    ("ProxyPort", "SearXNG proxy port", "", "int"),
    ("DshPort", "dsh web port", "Only used for the status display.", "int"),
    ("ExtraArgs", "Extra llama-server arguments", "Added to every model.", "str"),
    ("AutoStart", "Started by 'Start'", "Which services the 'Start' entry of the main menu starts.", "list"),
    ("DshDefaultModel", "dsh default model", "Model id that new dsh sessions start with (empty = first model). Set again on every start.", "str"),
    ("DshShellTimeout", "dsh command timeout (s)", "How long a shell command of the AI may run (default 390 = 6.5 min). Set again on every start.", "int"),
    ("KvSsdWindowTokens", "SSD KV: tokens kept in RAM", "Window of the SSD KV backend. A prompt longer than the window fails (log: 'failed to find a memory slot'). dsh needs at least about 12000. Costs RAM: the KV cache of that many tokens.", "int"),
    ("DshLlmTimeout", "dsh wait for the model (min)", "How long dsh waits for a model that is silent, for example while it reads a long prompt on a slow machine. dsh's own default is 5 minutes, then it cancels the request and tries again.", "int"),
    ("StoreShowAll", "Model store: show models that do not fit", "Off: the store only lists models this PC can run. On: shows all of them.", "bool"),
    ("OghidraModel", "OGhidra model", "Model id for OGhidra (empty = first model).", "str"),
    ("GhidraDir", "Ghidra folder", "Path of your Ghidra installation (empty = search automatically).", "str"),
    ("SwapPath", "Swap file path", "Empty = Root/.swapfile. Must be on ext4, xfs, f2fs or btrfs.", "str"),
    ("LlamaSwapPr1196", "Build llama-swap with PR #1196", "GPU monitor restarts after an nvidia-smi crash. Takes effect on the next llama-swap build.", "bool"),
]


def SettingValue(Key: str) -> str:
    Value = Cfg[Key]
    if isinstance(Value, bool):
        return "on" if Value else "off"
    if isinstance(Value, list):
        return ", ".join(Labels.get(V, V) for V in Value)
    return str(Value) if str(Value) != "" else "-"


def SettingsMenu():
    Last = 0
    while True:
        Items = [f"{Label:<40} {SettingValue(Key)}" for Key, Label, _H, _K in SettingRows]
        Choice = Menu("Settings", Items, [R[2] for R in SettingRows], Start=Last)
        if Choice is None:
            return
        Last = Choice
        Key, Label, _Help, Kind = SettingRows[Choice]
        if Kind == "profile":
            Mode = PickOption("Machine profile",
                              [("laptop", "laptop (AMD iGPU, little RAM)", "Large safety margin, short unload time, bigger swap."),
                               ("desktop", "desktop (dedicated GPU, lots of RAM)", "Small margin, long unload time, small swap."),
                               ("auto", "derive automatically from the hardware", HwSummary())], Cfg["Mode"])
            if Mode and AskYesNo(f"Apply profile '{Mode}'? This replaces the profile values."):
                ApplyPreset(Mode)
            continue
        if isinstance(Kind, tuple):
            Pick = PickOption(Label, [(V, V) for V in Kind], Cfg[Key])
            if Pick:
                Cfg[Key] = Pick
        elif Kind == "bool":
            Cfg[Key] = not Cfg[Key]
        elif Kind == "int":
            Cfg[Key] = AskNumber(f"{Label}:", Cfg[Key])
        elif Kind == "list":
            Marks = Checklist(f"{Bold}{Label}{Reset}", [Labels[S] for S in Services], [S in Cfg[Key] for S in Services])
            if Marks is not None:
                Cfg[Key] = [S for S, On in zip(Services, Marks) if On]
        else:
            Cfg[Key] = AskText(f"{Label}:", Cfg[Key])
        SaveSettings()


# --------------------------------------------------------------------------
# Check and repair
# --------------------------------------------------------------------------
def RunFix(C: Check):
    Header()
    Info(f"Fixing: {C.Name}\n")
    if C.Fix in (StepSwapFile, StepPackages, StepVulkanDriver):
        SudoAuthorize()
    try:
        Ok, Reason, StepNotes, Seconds = ExecuteStep(C.Name, C.Fix)
    except KeyboardInterrupt:
        Warn("Cancelled.")
        Pause()
        return
    SudoStop.set()
    PrintStepResult(C.Name, Ok, Reason, StepNotes, Seconds)
    Pause()


def DoctorMenu():
    Last = 0
    while True:
        Header()
        Info("Checking...")
        Checks = RunChecks()
        Marks = {"ok": f"{Green}{OkMark}{Reset}", "warn": f"{Yellow}!{Reset}", "fail": f"{Red}{BadMark}{Reset}"}
        Items = [f"{C.Name:<38}{C.Detail[:50]}" + ("  [fix available]" if C.Fix else "") for C in Checks]
        Choice = Menu("", Items, [("Press Enter to repair this. " if C.Fix else "") + C.Detail for C in Checks], Start=Last,
                      Footer="Up/Down or W/S: move   Enter or Space: repair / details   Esc or X: back")
        if Choice is None:
            return
        Last = Choice
        C = Checks[Choice]
        if C.Fix:
            if AskYesNo(f"Repair: {C.Name}\n\n{C.Detail}\n\nRun the fix now?"):
                RunFix(C)
        else:
            ShowText(C.Name, [f"Status: {C.Level}", C.Detail or "ok"])


# --------------------------------------------------------------------------
# Start-up flow and main menu
# --------------------------------------------------------------------------
def StartupChecks():
    if not Cfg["Mode"] and AskYesNo(f"No machine profile is set yet.\n\nDerive it from the detected hardware?\n  {HwSummary()}"):
        ApplyPreset("auto")
    Why = AutotuneReason()
    if Why and AskYesNo(f"{Why}\n\nSet up the models automatically now (context size, GPU layers, backend)?"):
        Header()
        Info("Analysing models...")
        ShowText("Auto setup", AutotuneAll())


def Safe(Fn, *Args):
    """Runs a screen; an unexpected error is logged and shown instead of crashing the program."""
    try:
        Fn(*Args)
    except KeyboardInterrupt:
        raise
    except Exception as Error:
        Log("error: " + traceback.format_exc())
        Header()
        Fail(f"Unexpected error: {type(Error).__name__}: {Error}")
        Write(f"{Dim}Details: {AppLog.relative_to(Root)}{Reset}\n")
        Pause()


# --------------------------------------------------------------------------
# Terminal chat: talks to llama-swap directly, without dsh. For speed tests and quick questions.
# --------------------------------------------------------------------------
def ChatUrl() -> str:
    return f"http://127.0.0.1:{Cfg['LlamaSwapListen'].rsplit(':', 1)[-1]}/v1/chat/completions"


def ChatStream(Model: str, Messages: list[dict], MaxTokens: int | None = None, Show=True) -> dict:
    """One streamed request. -> dict(Text, Think, Stats, Error). Ctrl-C stops the answer (the server stops generating)."""
    Body = {"model": Model, "messages": Messages, "stream": True, "stream_options": {"include_usage": True}}
    if MaxTokens:
        Body["max_tokens"] = MaxTokens
    Request = urllib.request.Request(ChatUrl(), data=json.dumps(Body).encode(), headers={"Content-Type": "application/json"})
    Text, Think, Timings, Usage = [], [], {}, {}
    Start, First, Last, Chunks = time.time(), None, None, 0
    Stop = threading.Event()

    def Waiter():
        while not Stop.wait(1.0):
            Write(f"\r\x1b[K  {Dim}waiting for the model (loading it or reading the prompt) ... {int(time.time() - Start)} s{Reset}")
    if Show:
        threading.Thread(target=Waiter, daemon=True).start()
    Error = ""
    try:
        with urllib.request.urlopen(Request, timeout=max(60, int(Cfg["DshLlmTimeout"]) * 60)) as Response:
            for Raw in Response:
                Line = Raw.decode("utf-8", "replace").strip()
                if not Line.startswith("data:") or Line == "data: [DONE]":
                    continue
                try:
                    Data = json.loads(Line[5:])
                except ValueError:
                    continue
                Timings = Data.get("timings") or Timings
                Usage = Data.get("usage") or Usage
                for Choice in Data.get("choices") or []:
                    Delta = Choice.get("delta") or {}
                    Piece, Thought = Delta.get("content") or "", Delta.get("reasoning_content") or ""
                    if not (Piece or Thought):
                        continue
                    if First is None:
                        First = time.time()
                        Stop.set()
                        if Show:
                            Write(f"\r\x1b[K")
                    Last, Chunks = time.time(), Chunks + 1
                    (Text if Piece else Think).append(Piece or Thought)
                    if Show:
                        Write(Piece if Piece else f"{Dim}{Thought}{Reset}")
    except KeyboardInterrupt:
        Error = "stopped (Ctrl-C)"
    except urllib.error.HTTPError as Fail_:
        Error = f"HTTP {Fail_.code}: {Fail_.read().decode('utf-8', 'replace')[:300]}"
    except (OSError, ValueError) as Fail_:
        Error = str(Fail_)
    finally:
        Stop.set()
    Stats = {}
    End = time.time()
    if Timings.get("predicted_n") is not None:                  # llama.cpp measures it itself, this is exact
        Stats = dict(PromptN=Timings.get("prompt_n", 0), PromptS=Timings.get("prompt_per_second", 0),
                     GenN=Timings.get("predicted_n", 0), GenS=Timings.get("predicted_per_second", 0),
                     CacheN=Timings.get("cache_n", 0))
    elif First is not None:                                      # fallback: measured here
        Gen = Usage.get("completion_tokens") or Chunks
        Stats = dict(PromptN=Usage.get("prompt_tokens", 0), PromptS=0, GenN=Gen,
                     GenS=(Gen - 1) / (Last - First) if Last and Last > First and Gen > 1 else 0, CacheN=0)
    if First is not None:
        Stats["FirstS"] = First - Start
    Stats["TotalS"] = End - Start
    return dict(Text="".join(Text), Think="".join(Think), Stats=Stats, Error=Error)


def ServerCrashReason() -> list[str]:
    """The error lines at the end of Logs/LlamaSwap.log (what the model server printed before it exited) plus a hint if known."""
    try:
        with open(LogsDir / "LlamaSwap.log", "rb") as Handle:
            Handle.seek(0, 2)
            Handle.seek(max(0, Handle.tell() - 200_000))
            Lines = Handle.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []
    Last = max((I for I, L in enumerate(Lines) if "load_model: loading model" in L), default=0)
    Found = [re.sub(r"^\d+\.\d+\.\d+\.\d+\s+", "", L).strip()[:220] for L in Lines[Last:]
             if re.search(r"\bE \w|GGML_ASSERT|ErrorOutOf|invalid ggml type|unknown model architecture|failed to allocate|out of memory", L)]
    Unique = list(dict.fromkeys(Found))[:5]
    Text = " ".join(Unique)
    if "invalid ggml type" in Text or "unknown model architecture" in Text:
        Unique.append("-> This program is too old for this model file. Update llama.cpp (Installation menu), use the llama.cpp backend "
                      "for this model (Models > model > Backend), and check the model page for the required build or file variant.")
    elif "ErrorOutOfDevice" in Text or "failed to allocate" in Text or "out of memory" in Text:
        Unique.append("-> Not enough memory: lower the context size or the GPU layers (Models > model).")
    return Unique


def ChatStatsLine(Stats: dict) -> str:
    if not Stats or "GenN" not in Stats:
        return ""
    Parts = []
    if Stats.get("PromptN"):
        Cached = f", {Stats['CacheN']} from cache" if Stats.get("CacheN") else ""
        Rate = f" = {Stats['PromptS']:.0f} tok/s" if Stats.get("PromptS") else ""
        Parts.append(f"prompt {Stats['PromptN']} tok{Rate}{Cached}")
    Parts.append(f"answer {Stats['GenN']} tok = {Bold}{Stats['GenS']:.1f} tok/s{Reset}{Dim}")
    Parts.append(f"first token after {Stats.get('FirstS', 0):.1f} s, total {Stats['TotalS']:.1f} s")
    return f"{Dim}  [" + " | ".join(Parts) + f"]{Reset}"


def ChatBench(Model: str, Tokens: int):
    """Two requests: a long prompt (prompt speed, like dsh's) and a short one with a long answer (generation speed)."""
    import uuid
    Filler = f"[{uuid.uuid4().hex}] " + "The quick brown fox jumps over the lazy dog. " * max(1, Tokens // 10)
    Write(f"\n  {Bold}1/2 prompt speed{Reset} ({Tokens} tokens, no cache) ...\n")
    One = ChatStream(Model, [{"role": "user", "content": Filler + "\n\nAnswer with the single word OK."}], MaxTokens=8, Show=False)
    Write((f"  {Red}{One['Error']}{Reset}\n" if One["Error"] else "") + ChatStatsLine(One["Stats"]) + "\n")
    Write(f"\n  {Bold}2/2 answer speed{Reset} (about 300 tokens) ...\n")
    Two = ChatStream(Model, [{"role": "user", "content": "Write a story of about 300 words about a robot who learns to paint."}],
                     MaxTokens=300, Show=False)
    Write((f"  {Red}{Two['Error']}{Reset}\n" if Two["Error"] else "") + ChatStatsLine(Two["Stats"]) + "\n")


def TerminalChat():
    Models, _ = DiscoverModels()
    if not Models:
        ShowText("Terminal chat", ["No models found. Get some from the Model store."])
        return
    Hw = Hardware()
    Items = []
    for M in Models:
        E = BuildEntry(M, Hw["GpuBudget"])
        Items.append(f"{M.Id[:44]:<46}{E['Mode']:<6} ctx {E['Ctx'] // 1024}k   {Human(M.Size)}")
    Choice = Menu(f"{Bold}Terminal chat{Reset}\n{Dim}  Talks to llama-swap directly, without dsh. Pick a model.{Reset}", Items)
    if Choice is None:
        return
    Model = Models[Choice].Id
    Started = False
    try:
        if not ServicePid("LlamaSwap"):
            Header()
            Write("  starting llama-swap ...\n")
            try:
                StartService("LlamaSwap")
            except ServiceError as Fail_:
                ShowText("Terminal chat", [str(Fail_)])
                return
            Started = True
        Port = int(Cfg["LlamaSwapListen"].rsplit(":", 1)[-1])
        for _ in range(60):
            if PortOpen(Port):
                break
            time.sleep(0.5)
        else:
            ShowText("Terminal chat", [f"llama-swap does not answer on port {Port}. See Logs/LlamaSwap.log"])
            return
        History: list[dict] = []
        with TermCooked():
            Write(f"\x1b[H\x1b[2J{Bold}  Terminal chat with {Model}{Reset}\n")
            Write(f"{Dim}  /new = new chat   /bench [tokens] = speed test (default 4000)   /agents = use AGENTS.md as system prompt   /system TEXT   /exit = leave   Ctrl-C = stop an answer{Reset}\n")
            while True:
                try:
                    Line = input(f"\n{Bold}you>{Reset} ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not Line:
                    continue
                if Line in ("/exit", "/quit"):
                    break
                if Line == "/new":
                    History = [M_ for M_ in History if M_["role"] == "system"][:1]
                    Write(f"{Dim}  chat cleared{Reset}\n")
                    continue
                if Line == "/agents":
                    try:
                        Text = (ConfigDir / "AGENTS.md").read_text(encoding="utf-8")
                    except OSError as Fail_:
                        Write(f"{Red}  cannot read Config/AGENTS.md: {Fail_}{Reset}\n")
                        continue
                    History = [{"role": "system", "content": Text}] + [M_ for M_ in History if M_["role"] != "system"]
                    Write(f"{Dim}  AGENTS.md is now the system prompt ({len(Text)} characters), like in dsh{Reset}\n")
                    continue
                if Line.startswith("/system"):
                    History = [{"role": "system", "content": Line[7:].strip()}] + [M_ for M_ in History if M_["role"] != "system"]
                    Write(f"{Dim}  system prompt set{Reset}\n")
                    continue
                if Line.startswith("/bench"):
                    Arg = Line[6:].strip()
                    ChatBench(Model, int(Arg) if Arg.isdigit() else 4000)
                    continue
                History.append({"role": "user", "content": Line})
                Write(f"\n{Bold}ai>{Reset} ")
                Result = ChatStream(Model, History)
                Write("\n")
                if Result["Error"]:
                    Write(f"{Red}  {Result['Error']}{Reset}\n")
                    if "HTTP 5" in Result["Error"]:
                        Write(f"{Dim}  The model server crashed or did not start. What it printed last (Logs/LlamaSwap.log):{Reset}\n")
                        for Reason in ServerCrashReason() or ["(nothing found, read the end of Logs/LlamaSwap.log)"]:
                            Write(f"{Dim}    {Reason}{Reset}\n")
                History.append({"role": "assistant", "content": Result["Text"]})
                Write(ChatStatsLine(Result["Stats"]) + "\n")
    finally:
        if Started:
            StopService("LlamaSwap")


def GeneratorMenu():
    """Starts llama-swap if needed and shows where the image / video generator is."""
    if not SdServerBin.exists():
        ShowText("Image / video generator", ["Not installed yet: Installation menu > 'stable-diffusion.cpp (image and video generation)'.",
                                            "Models: Model store, tabs ImageGen and VideoGen."])
        return
    MoveToSdLayout()
    if not ServicePid("LlamaSwap"):
        Header()
        Write("  starting llama-swap ...\n")
        try:
            StartService("LlamaSwap")
        except ServiceError as Fail_:
            ShowText("Image / video generator", [str(Fail_)])
            return
    Url = SdUrl()
    Choice = 0
    while Choice is not None:
        Choice = Menu(f"{Bold}Image / video generator{Reset}\n{Dim}  {Url}\n  In dsh: open the right sidebar, Browser tab, and enter this address.\n"
                      f"  Stays running until you quit llmctl. Using it unloads the chat model.{Reset}",
                      ["Open in the web browser", "Back (keeps it running)"], Start=Choice)
        if Choice == 0:
            try:
                subprocess.Popen(["xdg-open", Url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            except OSError as Fail_:
                ShowText("Image / video generator", [f"Cannot open a browser: {Fail_}", Url])
        elif Choice == 1:
            return


def MainMenu():
    Safe(StartupChecks)
    Last = 0
    Entries = [
        ("Start", "Starts the services chosen in Settings > Started by 'Start'. They stop again when you quit llmctl."),
        ("Models...", "Context size, GPU layers and backend (llama.cpp / DiskLLM) per model."),
        ("Terminal chat (no dsh)...", "Chat with a model in the terminal, with tokens per second. Good for speed tests: /bench measures prompt and answer speed."),
        ("Image / video generator...", "Create images and videos in a web page (also inside dsh), with reference images. Needs stable-diffusion.cpp and a model."),
        ("Model store...", "Downloads curated chat, image and video models from Hugging Face into the Models folders."),
        ("Installation...", "Installs or updates the programs into the Programs folder."),
        ("Settings...", "Machine profile, ports and limits."),
        ("Check and repair", "Finds common problems and fixes them."),
        ("Quit", "Stops all services and exits."),
    ]
    Actions = [lambda: Safe(StartMany, Cfg["AutoStart"]), lambda: Safe(ModelsMenu), lambda: Safe(TerminalChat), lambda: Safe(GeneratorMenu), lambda: Safe(StoreMenu), lambda: Safe(InstallMenu),
               lambda: Safe(SettingsMenu), lambda: Safe(DoctorMenu)]
    while True:
        Choice = Menu("", [E[0] for E in Entries], [E[1] for E in Entries], Start=Last, TitleFn=DashboardText,
                      Footer="Up/Down or W/S: move   Enter or Space: select   Esc or X: quit")
        if Choice is None or Choice == len(Entries) - 1:
            return
        Last = Choice
        Actions[Choice]()


def Main() -> int:
    locale.setlocale(locale.LC_ALL, "")
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("llmctl is an interactive program and needs a terminal.")
        return 1
    for Dir in (StateDir, RunDir, LogsDir, ConfigDir):
        Dir.mkdir(parents=True, exist_ok=True)
    LoadSettings()
    TermInit()

    def Terminate(_Signal, _Frame):
        raise SystemExit(0)                     # terminal closed or killed: still stop the services (finally below)

    signal.signal(signal.SIGTERM, Terminate)
    signal.signal(signal.SIGHUP, Terminate)
    try:
        if not any(ServicePid(N) for N in Services):
            Moved = MigrateLayout()
            if Moved:
                Header()
                for Text in Moved:
                    Info(Text)
                if any("->" in T for T in Moved):
                    Write(f"\n{Dim}Programs now live in the Programs folder. Run Installation once to rebuild what moved.{Reset}\n")
                Pause()
        for Text in MigrateModels():
            Log(Text)
        MainMenu()
    except KeyboardInterrupt:
        pass
    finally:
        StopAll()
    return 0


if __name__ == "__main__":
    sys.exit(Main())
