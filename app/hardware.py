"""이 PC 의 장치를 찾아, 없는 장치를 고른 설정을 쓸 수 있는 장치로 바꾼다 (다른 하드웨어에서도 돌게).

찾는 것
- OpenVINO 장치 (받아 적기, 요약, NPU 번역): NPU, Intel GPU (내장 또는 Arc 외장). NVIDIA, AMD GPU 는 OpenVINO 에서
  OpenCL 로만 돌아 아주 느려서(번역 문장당 13초) 쓰지 않는다.
- llama.cpp Vulkan 장치 (Gemma 4 번역): Intel, AMD, NVIDIA 의 내장, 외장 GPU. 이름으로 내장/외장을 가른다.
- 메모리 크기, CPU 이름, 운영체제와 칩 구조 (Apple Silicon 은 CPU 와 GPU 가 메모리를 함께 쓴다: 통합 메모리).
- 번역 엔진을 받기 전에도 (처음 화면의 권장): 운영체제에게 GPU 와 그 메모리를 묻는다 (cards).
  Windows 는 DXGI, Linux 는 /sys/class/drm 과 nvidia-smi, macOS 는 sysctl.

장치를 고르는 순서 (2026-12-09 이 PC 에서 잰 값: Core Ultra 7 356H, RTX 5070 노트북)
- 받아 적기 (Whisper): Intel GPU (0.27초) > NPU (1.8초) > CPU (3.0초)
- 번역 절전 (Gemma 4): 내장 GPU (0.8초) > NPU 의 A.X (1.3초) > CPU 의 Gemma 4 (2.6초)
- 번역 고성능: 외장 GPU (0.37초). 외장 GPU 가 없으면 고성능 모드를 쓸 수 없다
- 요약 (Qwen3-8B): NPU > Intel GPU > 번역과 같은 GPU 엔진(Gemma 4, 슬롯을 나눠 함께, MT_SHARED) > CPU
- NVIDIA, AMD, Apple GPU 만 있는 PC: 번역과 요약은 그 GPU (llama.cpp Vulkan, Metal), 받아 적기는 Apple 은 GPU(whisper.cpp),
  나머지는 CPU (OpenVINO 는 Intel 이 아닌 GPU 를 쓰지 못하고, whisper.cpp 는 Vulkan 빌드를 내놓지 않는다)
- 외장 GPU 는 저절로 고르지 않는다 (전력, 2026-12-09 사용자 결정). 쓸 만한 내장 GPU 가 없는 PC 는 처음 화면에서
  '이 PC 에서' 를 고를 때 그 화면이 보여 준 대로 외장 GPU(고성능 모드)로 시작한다 (app/welcome.py apply_choice)

시험할 때는 환경 변수 NPU_CAPTION_HIDE="NPU,IGPU,DGPU,OVGPU" 로 장치를 없는 것처럼 할 수 있다.
"""
from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# llama.cpp 가 보는 GPU 한 줄: "  Vulkan1: NVIDIA GeForce RTX 5070 Laptop GPU (7944 MiB, 7176 MiB free)"
# macOS 는 "  MTL0: Apple M2 Pro (21845 MiB, 21845 MiB free)" (Metal, 통합 메모리라 내장으로 본다)
_LIST_LINE = re.compile(r"^\s*((?:Vulkan|CUDA|MTL|Metal)\d+):\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)")
_SOFTWARE = re.compile(r"llvmpipe|swiftshader|basic render|microsoft basic", re.I)
# 이 크기보다 메모리가 작은 GPU 에는 번역 모델(Gemma 4 E4B, 약 5.2GB)을 다 올리지 못한다
MT_MIN_MB = 6000


@dataclass
class Gpu:
    name: str  # 장치가 알려 주는 이름
    vulkan: str  # llama.cpp 장치 이름 (Vulkan0 …)
    total_mb: int
    free_mb: int
    discrete: bool

    @property
    def vendor(self) -> str:
        n = self.name.lower()
        if "nvidia" in n or "geforce" in n or "quadro" in n:
            return "nvidia"
        if "amd" in n or "radeon" in n:
            return "amd"
        if "intel" in n:
            return "intel"
        if "apple" in n:
            return "apple"
        if "qualcomm" in n or "adreno" in n:
            return "qualcomm"
        return "other"

    @property
    def short(self) -> str:
        """화면에 보일 짧은 이름 (예: 'RTX 5070', 'RX 7800 XT', 'Arc A770', '내장 GPU')."""
        return short_name(self.name, self.discrete)


@dataclass
class Hardware:
    npu: bool = False
    ov_gpus: dict[str, tuple[str, bool]] = field(default_factory=dict)  # OpenVINO 의 Intel GPU: id -> (이름, 외장인가)
    gpus: list[Gpu] = field(default_factory=list)  # llama.cpp 가 쓸 수 있는 GPU
    ram_gb: float = 0.0
    cpu: str = ""  # CPU 이름 (예: 'AMD Ryzen 7 7840HS', 'Apple M3 Pro')
    cards: list[Gpu] = field(default_factory=list)  # 운영체제가 아는 GPU (번역 엔진이 없어도. 처음 화면의 권장에)
    os: str = sys.platform  # win32, darwin, linux
    arch: str = ""  # x64, arm64
    threads: int = 0  # CPU 스레드 수 (받아 적기를 CPU 로 할 때 빠르기)

    @property
    def apple_silicon(self) -> bool:
        return self.os == "darwin" and self.arch == "arm64"

    @property
    def local_supported(self) -> bool:
        """이 PC 엔진(받아 적기, 번역 모델)을 돌릴 수 있는 환경인가: Windows, Linux 의 x64 (Intel, AMD CPU),
        macOS 의 Apple Silicon. ARM Windows, ARM Linux, Intel Mac 은 OpenVINO 가 없어 클라우드만."""
        if self.os == "darwin":
            return self.arch == "arm64"
        return self.arch in ("x64", "")

    @property
    def gpu_list(self) -> list[Gpu]:
        """GPU 목록: 번역 엔진이 본 것 (있으면), 아니면 운영체제가 아는 것."""
        return self.gpus or self.cards

    @property
    def apple_gpu(self) -> Gpu | None:
        """Apple Silicon 의 GPU (Metal)."""
        return next((g for g in self.gpus if g.vendor == "apple"), None)

    @property
    def igpu(self) -> Gpu | None:
        """번역에 쓸 내장 GPU (번역 엔진이 본 것 중에서)."""
        return pick_igpu(self.gpus)

    @property
    def dgpu(self) -> Gpu | None:
        """번역에 쓸 외장 GPU (번역 엔진이 본 것 중에서)."""
        return pick_dgpu(self.gpus)

    @property
    def ov_gpu(self) -> str | None:
        """받아 적기·요약에 쓸 OpenVINO Intel GPU (내장 먼저: 외장 Arc 는 번역이 쓸 수 있게)."""
        if not self.ov_gpus:
            return None
        ids = sorted(self.ov_gpus, key=lambda d: (self.ov_gpus[d][1], d))
        return ids[0]

    def has(self, device: str) -> bool:
        """설정의 장치 값을 이 PC 에서 쓸 수 있는가."""
        from .gpu_llm import is_cpu_llama, is_igpu, is_nvidia

        d = (device or "").strip().upper()
        if d == "CPU" or is_cpu_llama(d):
            return True
        if d == "NPU":
            return self.npu
        if d == "METAL":
            return self.apple_gpu is not None
        if d == "CLOUD":  # 클라우드 API: 장치가 아니라 키가 있어야 한다 (올릴 때 확인)
            return True
        if d == MT_SHARED:  # 요약: 번역과 같은 엔진 (쓸 때 번역 장치로 정한다)
            return True
        if is_igpu(d):
            return self.igpu is not None
        if is_nvidia(d):
            return self.dgpu is not None
        if d == "GPU" or d.startswith("GPU."):
            key = "GPU" if d == "GPU" else d
            return key in self.ov_gpus or (d == "GPU.0" and "GPU" in self.ov_gpus)
        return False

    def describe(self) -> str:
        parts = []
        if self.ov_gpu:
            parts.append(f"Intel GPU({self.ov_gpus[self.ov_gpu][0]})")
        if self.npu:
            parts.append("NPU")
        for g in self.gpu_list:
            if g.vendor == "apple":
                parts.append(f"GPU({g.name}, {g.total_mb // 1024}GB)")
                continue
            if not g.discrete and g.vendor == "intel" and self.ov_gpu and not self.gpus:
                continue  # 위의 Intel GPU 와 같은 것
            parts.append(f"외장 {g.short}({g.total_mb // 1024}GB)" if g.discrete else f"내장 GPU({g.total_mb // 1024}GB)")
        return ", ".join(parts) + f", 메모리 {self.ram_gb:.0f}GB" if parts else f"CPU 만, 메모리 {self.ram_gb:.0f}GB"


def pick_igpu(gpus: list[Gpu]) -> Gpu | None:
    """번역에 쓸 내장 GPU (메모리가 넉넉한 것, 약한 것은 뒤로, 같으면 Intel 먼저).
    Apple GPU 는 CPU 와 같은 메모리를 쓰므로 CPU 로 돌려도 메모리가 줄지 않는다: 크기와 상관없이 쓴다."""
    cands = [g for g in gpus if not g.discrete and (g.total_mb >= MT_MIN_MB or g.vendor == "apple")]
    cands.sort(key=lambda g: (igpu_tier(g.name) == "weak", g.vendor != "intel", -g.total_mb))
    return cands[0] if cands else None


def pick_dgpu(gpus: list[Gpu]) -> Gpu | None:
    """번역에 쓸 외장 GPU (메모리 6GB 이상 중 가장 큰 것)."""
    cands = [g for g in gpus if g.discrete and g.total_mb >= MT_MIN_MB]
    cands.sort(key=lambda g: -g.total_mb)
    return cands[0] if cands else None


def short_name(name: str, discrete: bool = True) -> str:
    n = re.sub(r"\((?:R|TM)\)|®|™", "", name)
    for pat in (r"\b((?:RTX|GTX)\s*(?:PRO\s*)?\d{3,4}\s*(?:Ti|SUPER)?)", r"\b(RX\s*\d{3,4}\s*(?:XT|XTX|GRE)?)",
                r"\b(Arc\s+[AB]\d{3,4}M?)", r"\b(Quadro\s+\S+)", r"\b(Radeon\s+\d{3,4}M)"):
        m = re.search(pat, n, re.I)
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()
    return "외장 GPU" if discrete else "내장 GPU"


def is_discrete(name: str) -> bool:
    """llama.cpp 장치 이름으로 외장 GPU 인지 가른다 (Vulkan 목록에는 종류가 나오지 않는다)."""
    n = name.lower()
    if "nvidia" in n or "geforce" in n or "quadro" in n:
        return True
    if "radeon" in n or "amd" in n:  # Radeon RX / Pro W 는 외장, 'Radeon(TM) Graphics', '780M' 은 내장
        return bool(re.search(r"\brx\s*\d|\bpro\s*w\d|\binstinct\b", n))
    if "intel" in n:  # Arc A770, B580 은 외장, 'Intel(R) Graphics', 'Arc(TM) Graphics', Iris, UHD 는 내장
        return bool(re.search(r"arc\S*\s+[ab]\d{3}", n))
    return False


def is_vm_gpu(name: str) -> bool:
    """가상 머신의 GPU (macOS 가상 머신의 'Apple Paravirtual device' 등): 행렬 곱 가속이 없어 CPU 보다 느리다.
    2026-12-09 GitHub 의 macOS 가상 머신: 번역 생성이 Metal 1.4~2.6 토큰/초, CPU 9~18 토큰/초.
    시험할 때 NPU_CAPTION_ALLOW_VM_GPU=1 이면 그래도 쓴다."""
    return bool(re.search(r"paravirtual|virtio|vmware|virtualbox|parallels", name, re.I))


MT_SHARED = "MT"  # 요약 장치 값: 번역과 같은 llama.cpp 엔진 (app/gpu_llm.py 가 슬롯을 나눠 함께 돌린다)


def igpu_tier(name: str) -> str:
    """내장 GPU 로 번역 모델(Gemma 4 E4B)을 돌릴 만한가 (이름으로): strong, ok, weak.

    strong: Intel Arc 내장 (Core Ultra), Radeon 780M, 880M, 890M, 8050S, 8060S, Apple M 시리즈
    ok: Intel Iris Xe, Radeon 660M, 680M, 760M, 860M
    weak: Intel UHD, HD, Radeon Vega 와 데스크톱 CPU 의 2CU ('AMD Radeon(TM) Graphics'), 610M, 740M, Qualcomm Adreno
    """
    n = re.sub(r"\((?:R|TM)\)|®|™", "", name).lower()
    if "apple" in n:
        return "strong"
    if "qualcomm" in n or "adreno" in n:
        return "weak"
    if "intel" in n:
        if re.search(r"\b(?:uhd|hd)\s+graphics", n):
            return "weak"
        return "ok" if "iris" in n else "strong"  # 'Arc Graphics', 'Arc 140V', 'Intel Graphics' (Core Ultra)
    if "radeon" in n or "amd" in n or "ati" in n:
        m = re.search(r"\b(\d{3,4})([ms])\b", n)
        if m:
            num = int(m.group(1))
            if m.group(2) == "s" or num in (780, 880, 890):
                return "strong"
            return "ok" if num in (660, 680, 760, 860) else "weak"
        if re.search(r"phoenix|hawk|strix|krackan|gfx115", n):  # Linux RADV 의 칩 이름
            return "strong"
        if "rembrandt" in n:
            return "ok"
        return "weak"
    return "ok"


def short_cpu(name: str) -> str:
    """CPU 이름 다듬기: 'AMD Ryzen 7 7840HS w/ Radeon 780M Graphics' -> 'AMD Ryzen 7 7840HS'."""
    n = re.sub(r"\((?:R|TM)\)|®|™", "", name or "")
    n = re.sub(r"\s+(?:w/|with)\s+.*$", "", n, flags=re.I)
    n = re.sub(r"\s+\d+-Core Processor$|\s+Processor$|\s+CPU\s+@.*$|\s+@\s*[\d.]+\s*GHz$", "", n, flags=re.I)
    return re.sub(r"\s+", " ", n).strip()


def _arch() -> str:
    m = platform.machine().lower()
    return "arm64" if m in ("arm64", "aarch64") else "x64" if m in ("amd64", "x86_64") else m


def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=5)
            return out.stdout.strip()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith(("model name", "hardware")):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return platform.processor() or ""


def _dxgi_adapters() -> list[tuple[str, int, int, int, int, int]]:
    """Windows: DXGI 로 GPU 목록 (이름, 회사 번호, 전용 메모리, 공유 메모리, 플래그, 장치 번호 LUID).
    드라이버가 있는 장치만. 같은 GPU 가 화면마다 여러 번 나오기도 해서 LUID 로 하나만 남긴다."""
    import ctypes
    from ctypes import wintypes

    class _Guid(ctypes.Structure):
        _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]

    class _Desc1(ctypes.Structure):
        _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                    ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint),
                    ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                    ("SharedSystemMemory", ctypes.c_size_t), ("LuidLow", wintypes.DWORD),
                    ("LuidHigh", wintypes.LONG), ("Flags", ctypes.c_uint)]

    def method(obj: ctypes.c_void_p, index: int, *argtypes):
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[index])

    iid = _Guid(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
    factory = ctypes.c_void_p()
    if ctypes.WinDLL("dxgi").CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
        return []
    out = []
    try:
        for i in range(16):
            adapter = ctypes.c_void_p()
            # IDXGIFactory1::EnumAdapters1 (12번째 메서드). 더 없으면 DXGI_ERROR_NOT_FOUND
            if method(factory, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(factory, i, ctypes.byref(adapter)):
                break
            try:
                d = _Desc1()
                if method(adapter, 10, ctypes.POINTER(_Desc1))(adapter, ctypes.byref(d)) == 0:  # GetDesc1
                    luid = (d.LuidHigh << 32) | d.LuidLow
                    if all(x[5] != luid for x in out):
                        out.append((d.Description, d.VendorId, d.DedicatedVideoMemory, d.SharedSystemMemory, d.Flags,
                                    luid))
            finally:
                method(adapter, 2)(adapter)  # Release
    finally:
        method(factory, 2)(factory)
    return out


def _win_cards(ram_gb: float) -> list[Gpu]:
    cards: list[Gpu] = []
    seen = set()
    for name, vendor, dedicated, shared, flags, _ in _dxgi_adapters():
        if flags & 2 or vendor == 0x1414 or _SOFTWARE.search(name) or is_vm_gpu(name):  # 소프트웨어, 원격 화면
            continue
        if (name, dedicated) in seen:  # LUID 가 달라도 같은 GPU (화면 연결마다 하나씩 나오는 드라이버가 있다)
            continue
        seen.add((name, dedicated))
        disc = is_discrete(name)
        mb = (dedicated if disc else dedicated + shared) // 2 ** 20
        cards.append(Gpu(name.strip(), "", int(mb), int(mb), disc))
    return cards


def _nvidia_smi() -> list[Gpu]:
    import shutil

    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, creationflags=_no_window())
    except (OSError, subprocess.SubprocessError):
        return []
    cards = []
    for line in out.stdout.splitlines() if out.returncode == 0 else []:
        name, _, mb = line.rpartition(",")
        if name.strip() and mb.strip().isdigit():
            cards.append(Gpu(name.strip(), "", int(mb), int(mb), True))
    return cards


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _lspci_name(slot: str) -> str:
    """'03:00.0' -> 'AMD Navi 32 [Radeon RX 7700 XT / 7800 XT]' (lspci 가 있으면)."""
    import shlex
    import shutil

    exe = shutil.which("lspci")
    if not exe or not slot:
        return ""
    try:
        out = subprocess.run([exe, "-mm", "-s", slot], capture_output=True, text=True, timeout=5)
        f = shlex.split(out.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""
    if len(f) < 4:
        return ""
    maker = "AMD" if "amd" in f[2].lower() or "ati" in f[2].lower() else "Intel" if "intel" in f[2].lower() else f[2]
    return f"{maker} {f[3]}"


def _linux_cards(ram_gb: float, drm: Path = Path("/sys/class/drm")) -> list[Gpu]:
    cards = []
    for card in sorted(drm.glob("card[0-9]*")):
        if "-" in card.name:  # card0-HDMI-A-1 같은 화면 연결 단자
            continue
        dev = card / "device"
        vendor = _read(dev / "vendor").lower()
        if vendor not in ("0x1002", "0x8086"):  # NVIDIA 는 nvidia-smi 로
            continue
        slot = next((ln.split("=", 1)[1] for ln in _read(dev / "uevent").splitlines()
                     if ln.startswith("PCI_SLOT_NAME=")), "")
        named = _lspci_name(slot)
        name = named or ("AMD Radeon GPU" if vendor == "0x1002" else "Intel GPU")
        vram = int(_read(dev / "mem_info_vram_total") or 0) // 2 ** 20
        disc = is_discrete(name) if named else vendor == "0x1002" and vram >= 3072
        mb = vram if disc else max(vram, int(ram_gb * 1024 / 2))
        cards.append(Gpu(name, "", mb, mb, disc))
    return cards + _nvidia_smi()


def apple_gpu_mb(ram_gb: float) -> int:
    """Apple Silicon 에서 GPU 가 쓸 수 있는 통합 메모리 (macOS 기본 한도: 약 2/3, 64GB 이상은 약 3/4)."""
    return int(ram_gb * 1024 * (0.75 if ram_gb >= 64 else 0.67))


def probe_cards(hw: "Hardware") -> list[Gpu]:
    """운영체제에게 GPU 를 묻는다 (번역 엔진이 없어도)."""
    try:
        if hw.os == "win32":
            return _win_cards(hw.ram_gb)
        if hw.os == "darwin":
            if hw.arch == "arm64":
                mb = apple_gpu_mb(hw.ram_gb)
                return [Gpu(hw.cpu or "Apple GPU", "", mb, mb, False)]
            return []
        return _linux_cards(hw.ram_gb)
    except Exception:  # noqa: BLE001  찾지 못하면 없는 것으로 (권장만 달라진다)
        return []


def _hidden() -> set[str]:
    return {x.strip().upper() for x in os.environ.get("NPU_CAPTION_HIDE", "").split(",") if x.strip()}


def _no_window() -> int:
    return 0x08000000 if sys.platform == "win32" else 0


def list_llama_gpus(server_exe) -> list[Gpu]:
    """llama-server --list-devices 로 llama.cpp 가 쓸 수 있는 GPU 목록."""
    try:
        out = subprocess.run([str(server_exe), "--list-devices"], capture_output=True, text=True, timeout=60,
                             creationflags=_no_window(), encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in (out.stdout + out.stderr).splitlines():
        m = _LIST_LINE.match(line)
        if not m or _SOFTWARE.search(m.group(2)):
            continue
        name = m.group(2)
        gpus.append(Gpu(name, m.group(1), int(m.group(3)), int(m.group(4)), is_discrete(name)))
    return gpus


_cache: Hardware | None = None


def detect(refresh: bool = False) -> Hardware:
    """이 PC 의 장치 (한 번 찾으면 기억해 둔다)."""
    global _cache
    if _cache is not None and not refresh:
        return _cache
    hide = _hidden()
    hw = Hardware()
    try:
        import psutil

        hw.ram_gb = psutil.virtual_memory().total / 2 ** 30
    except Exception:  # noqa: BLE001
        pass
    hw.arch = _arch()
    hw.threads = os.cpu_count() or 0
    hw.cpu = short_cpu(cpu_name())
    if hw.os == "win32" and re.search(r"snapdragon|qualcomm|\barm", hw.cpu, re.I):
        hw.arch = "arm64"  # ARM Windows 에서 x64 파이썬(에뮬레이션)으로 돌면 platform 은 AMD64 라고 한다
    hw.cards = [g for g in probe_cards(hw)
                if not (("IGPU" in hide and not g.discrete) or ("DGPU" in hide and g.discrete))]
    try:
        import openvino as ov

        core = ov.Core()
        for dev in core.available_devices:
            if dev == "NPU":
                hw.npu = "NPU" not in hide
            elif dev.startswith("GPU") and "OVGPU" not in hide:
                name = str(core.get_property(dev, "FULL_DEVICE_NAME"))
                if "intel" not in name.lower():
                    continue  # NVIDIA, AMD 는 OpenVINO 에서 느리다
                kind = str(core.get_property(dev, "DEVICE_TYPE")).upper()
                hw.ov_gpus[dev] = (re.sub(r"\s*\((?:iGPU|dGPU)\)", "", name), "DISCRETE" in kind)
    except Exception:  # noqa: BLE001  OpenVINO 가 장치를 못 찾으면 CPU 만
        pass
    try:
        from .gpu_llm import SERVER_EXE

        if SERVER_EXE.exists():
            hw.gpus = [g for g in list_llama_gpus(SERVER_EXE)
                       if not (("IGPU" in hide and not g.discrete) or ("DGPU" in hide and g.discrete))
                       and not (is_vm_gpu(g.name) and os.environ.get("NPU_CAPTION_ALLOW_VM_GPU") != "1")]
    except Exception:  # noqa: BLE001
        pass
    _cache = hw
    return hw


def metal_stt_ready() -> bool:
    """macOS 에서 Metal 로 받아 적을 준비가 됐는가 (whisper.cpp 패키지와 모델)."""
    import importlib.util

    from .config import MODELS_DIR, STT_GGML

    return importlib.util.find_spec("pywhispercpp") is not None and (MODELS_DIR / STT_GGML).exists()


def fallback_mt_device(failed: str, cfg=None) -> str:
    """llama.cpp 번역 엔진(GPU)을 못 쓸 때 대신할 번역 장치: NPU 가 있으면 NPU(A.X), 없으면 CPU 의 llama.cpp."""
    from .gpu_llm import CPU_LLAMA, gguf_path, is_cpu_llama

    hw = detect()
    if (failed or "").strip().upper() == "CLOUD" and hw.igpu is not None and (cfg is None or gguf_path(cfg).exists()):
        from .gpu_llm import IGPU

        return IGPU  # 클라우드 API 가 안 되면 이 PC 의 GPU 로
    if hw.npu:
        return "NPU"
    if not is_cpu_llama(failed) and (cfg is None or gguf_path(cfg).exists()):
        return CPU_LLAMA
    return "NPU"


def fit_devices(cfg, hw: Hardware | None = None) -> list[str]:
    """설정의 장치 중 이 PC 에 없는 것을 쓸 수 있는 장치로 바꾼다 (설정 파일은 그대로: 장치가 돌아오면 다시 쓰게).
    바꾼 내용을 사람이 읽을 문장 목록으로 돌려준다."""
    from .gpu_llm import CPU_LLAMA, IGPU, NVIDIA, gguf_path, is_nvidia
    from .config import model_dir

    hw = hw or detect()
    notes: list[str] = []

    def ov_best(*order: str) -> str:
        for d in order:
            if d == "OVGPU" and hw.ov_gpu:
                return hw.ov_gpu
            if d == "NPU" and hw.npu:
                return "NPU"
        return "CPU"

    def change(key: str, new: str, why: str) -> None:
        old = getattr(cfg, key)
        if (old or "").upper() != new.upper():
            setattr(cfg, key, new)
            notes.append(f"{why}: {old} → {new}")

    def stt_best() -> str:
        best = ov_best("OVGPU", "NPU")
        if best == "CPU" and hw.apple_gpu is not None and metal_stt_ready():
            return "METAL"  # macOS: Apple GPU 에서 whisper.cpp
        return best

    gguf = gguf_path(cfg).exists()
    ax = model_dir(cfg.mt_model).exists()

    def summary_best(*order: str) -> str:
        best = ov_best(*order)
        if best == "CPU" and gguf:
            # NPU, Intel GPU 가 없으면 번역과 같은 엔진(Gemma 4, GPU 가 없으면 CPU)에서 슬롯을 나눠.
            # 이런 PC 에는 Qwen3-8B 를 받지 않는다 (scripts/download_models.py)
            return MT_SHARED
        return best

    if not hw.has(cfg.stt_device) or ((cfg.stt_device or "").upper() == "METAL" and not metal_stt_ready()):
        change("stt_device", stt_best(), "받아 적기")
    if not hw.has(cfg.diarize_device):
        change("diarize_device", hw.ov_gpu or "CPU", "사람 구분")
    if not hw.has(cfg.summary_device):
        change("summary_device", summary_best("NPU", "OVGPU"), "요약")
    if cfg.summary_device_fast and not hw.has(cfg.summary_device_fast):
        change("summary_device_fast", summary_best("NPU", "OVGPU"), "고성능 모드 요약")

    def saver_choice() -> str:
        if hw.igpu is not None and gguf:
            return IGPU
        if hw.npu and ax:
            return "NPU"
        if gguf:
            return CPU_LLAMA  # 절전 모드는 외장 GPU 를 쓰지 않는다
        return ov_best("OVGPU", "NPU") if ax else "NPU"

    saver = cfg.mt_device_saver or ""
    if not hw.has(saver) or ((saver.upper() == IGPU) and not gguf):
        change("mt_device_saver", saver_choice(), "절전 모드 번역")
    mt_ok = hw.has(cfg.mt_device) and not (is_nvidia(cfg.mt_device) and not gguf)
    if not mt_ok:
        change("mt_device", cfg.mt_device_saver if not is_nvidia(cfg.mt_device) or hw.dgpu is None else NVIDIA,
               "번역")
    return notes
