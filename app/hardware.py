"""이 PC 의 장치를 찾아, 없는 장치를 고른 설정을 쓸 수 있는 장치로 바꾼다 (다른 하드웨어에서도 돌게).

찾는 것
- OpenVINO 장치 (받아 적기, 요약, NPU 번역): NPU, Intel GPU (내장 또는 Arc 외장). NVIDIA, AMD GPU 는 OpenVINO 에서
  OpenCL 로만 돌아 아주 느려서(번역 문장당 13초) 쓰지 않는다.
- llama.cpp Vulkan 장치 (Gemma 4 번역): Intel, AMD, NVIDIA 의 내장, 외장 GPU. 이름으로 내장/외장을 가른다.
- 메모리 크기.

장치를 고르는 순서 (2026-12-09 이 PC 에서 잰 값: Core Ultra 7 356H, RTX 5070 노트북)
- 받아 적기 (Whisper): Intel GPU (0.27초) > NPU (1.8초) > CPU (3.0초)
- 번역 절전 (Gemma 4): 내장 GPU (0.8초) > NPU 의 A.X (1.3초) > CPU 의 Gemma 4 (2.6초)
- 번역 고성능: 외장 GPU (0.37초). 외장 GPU 가 없으면 고성능 모드를 쓸 수 없다
- 요약 (Qwen3-8B): NPU > Intel GPU > CPU

시험할 때는 환경 변수 NPU_CAPTION_HIDE="NPU,IGPU,DGPU,OVGPU" 로 장치를 없는 것처럼 할 수 있다.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field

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

    @property
    def apple_gpu(self) -> Gpu | None:
        """Apple Silicon 의 GPU (Metal)."""
        return next((g for g in self.gpus if g.vendor == "apple"), None)

    @property
    def igpu(self) -> Gpu | None:
        """번역에 쓸 내장 GPU (메모리가 넉넉한 것, 같으면 Intel 먼저).
        Apple GPU 는 CPU 와 같은 메모리를 쓰므로 CPU 로 돌려도 메모리가 줄지 않는다: 크기와 상관없이 쓴다."""
        cands = [g for g in self.gpus if not g.discrete and (g.total_mb >= MT_MIN_MB or g.vendor == "apple")]
        cands.sort(key=lambda g: (g.vendor != "intel", -g.total_mb))
        return cands[0] if cands else None

    @property
    def dgpu(self) -> Gpu | None:
        """번역에 쓸 외장 GPU (메모리가 가장 큰 것)."""
        cands = [g for g in self.gpus if g.discrete and g.total_mb >= MT_MIN_MB]
        cands.sort(key=lambda g: -g.total_mb)
        return cands[0] if cands else None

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
        for g in self.gpus:
            if g.vendor == "apple":
                parts.append(f"GPU({g.name}, {g.total_mb // 1024}GB)")
                continue
            parts.append(f"외장 {g.short}({g.total_mb // 1024}GB)" if g.discrete else f"내장 GPU({g.total_mb // 1024}GB)")
        return ", ".join(parts) + f", 메모리 {self.ram_gb:.0f}GB" if parts else f"CPU 만, 메모리 {self.ram_gb:.0f}GB"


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

    if not hw.has(cfg.stt_device) or ((cfg.stt_device or "").upper() == "METAL" and not metal_stt_ready()):
        change("stt_device", stt_best(), "받아 적기")
    if not hw.has(cfg.diarize_device):
        change("diarize_device", hw.ov_gpu or "CPU", "사람 구분")
    if not hw.has(cfg.summary_device):
        change("summary_device", ov_best("NPU", "OVGPU"), "요약")
    if cfg.summary_device_fast and not hw.has(cfg.summary_device_fast):
        change("summary_device_fast", ov_best("NPU", "OVGPU"), "고성능 모드 요약")

    gguf = gguf_path(cfg).exists()
    ax = model_dir(cfg.mt_model).exists()

    def saver_choice() -> str:
        if hw.igpu is not None and gguf:
            return IGPU
        if hw.npu and ax:
            return "NPU"
        if gguf:
            return CPU_LLAMA
        return ov_best("OVGPU", "NPU") if ax else "NPU"

    if not hw.has(cfg.mt_device_saver) or ((cfg.mt_device_saver or "").upper() == IGPU and not gguf):
        change("mt_device_saver", saver_choice(), "절전 모드 번역")
    mt_ok = hw.has(cfg.mt_device) and not (is_nvidia(cfg.mt_device) and not gguf)
    if not mt_ok:
        change("mt_device", cfg.mt_device_saver if not is_nvidia(cfg.mt_device) or hw.dgpu is None else NVIDIA,
               "번역")
    return notes
