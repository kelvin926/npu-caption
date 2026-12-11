"""이 PC 의 사양을 보고 이 PC 엔진을 돌릴 만한지 판정한다 (처음 화면의 권장).

- 받아 적기 (Whisper): Intel GPU, Intel NPU (OpenVINO), Apple GPU (whisper.cpp, Metal). 그 밖의 PC 는 CPU.
  OpenVINO 는 Intel 이 아닌 GPU 를 쓰지 못하고, whisper.cpp 는 Vulkan 빌드를 내놓지 않는다 (2026-11 기준).
- 번역, 요약 (Gemma 4 E4B, llama.cpp): GPU 회사와 상관없이 Vulkan (Windows, Linux), Metal (macOS) 으로.
  메모리 6GB 이상의 외장 GPU 나, 쓸 만한 내장 GPU (Intel Core Ultra, Radeon 780M 급, Apple M 시리즈).
- Apple Silicon 은 CPU 와 GPU 가 같은 메모리(통합 메모리)를 쓴다. GPU 가 쓸 수 있는 몫은 macOS 가 약 2/3 로 정한다.
  번역 모델 5GB 와 받아 적기 모델 1GB 를 GPU 에 올리고도 다른 프로그램이 돌려면 16GB 이상이 좋다.

결과는 level: good (충분히 빠름), ok (쓸 수 있음, 조금 늦을 수 있음), slow (늦음, 클라우드 권장), no (이 PC 엔진을 못 씀).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .hardware import MT_MIN_MB, Gpu, apple_gpu_mb, igpu_tier, pick_dgpu, pick_igpu, short_name

SPEC = ("권장 사양: 메모리 16GB 이상, 그리고 다음 중 하나. 메모리 6GB 이상의 외장 GPU (NVIDIA, AMD Radeon, Intel Arc), "
        "Intel Core Ultra 또는 AMD Ryzen 7040 이후 (Radeon 780M 급)의 내장 GPU, Apple M 시리즈 (통합 메모리 16GB 이상)")

# 받아 적기를 CPU 로 할 때 이만큼의 스레드면 쓸 만하다 (Whisper large-v3-turbo, 8비트)
_CPU_STT_THREADS = 12


@dataclass
class Row:
    name: str  # CPU, 메모리, GPU, NPU
    value: str
    level: str = "info"  # ok, warn, bad, info


@dataclass
class Assessment:
    level: str  # good, ok, slow, no
    recommend: str  # local, cloud
    verdict: str  # 한 문장 판정
    rows: list[Row] = field(default_factory=list)
    plan: list[tuple[str, str]] = field(default_factory=list)  # (작업, 장치) 이 PC 에서 할 때 (둘째 줄은 다른 모드)
    supported: bool = True  # 이 PC 엔진을 쓸 수 있는 환경인가 (Intel Mac, ARM Windows 는 아님)
    # '이 PC 에서' 를 고르면 번역을 시작할 장치 (설정 값). 쓸 만한 내장 GPU 가 없고 외장 GPU 가 있으면 NVIDIA (고성능 모드)
    mt_device: str = "IGPU"


def gpu_name(name: str) -> str:
    """화면에 보일 GPU 이름: 'Intel(R) Arc(TM) Graphics' -> 'Intel Arc Graphics'."""
    return re.sub(r"\s+", " ", re.sub(r"\((?:R|TM)\)|®|™", "", name)).strip()


def igpu_short(name: str) -> str:
    """내장 GPU 짧은 이름: 'AMD Radeon 780M Graphics' -> 'Radeon 780M', 'Intel(R) Graphics' -> 'Intel Graphics'."""
    n = re.sub(r"^AMD\s+", "", gpu_name(name))
    short = re.sub(r"\s+Graphics$", "", n)
    return short if " " in short else n


def _gb(mb: int) -> str:
    return f"{round(mb / 1024)}GB"


def _gpu_value(g: Gpu, apple: bool) -> str:
    if apple:
        return f"{gpu_name(g.name)} GPU (통합 메모리 중 최대 약 {_gb(g.total_mb)})"
    if g.discrete:
        return f"{gpu_name(g.name)} (외장, {_gb(g.total_mb)})"
    return f"{gpu_name(g.name)} (내장, 메모리 공유)"


def _gpu_level(g: Gpu, apple: bool) -> str:
    if apple:
        return "ok"
    if g.discrete:
        return "ok" if g.total_mb >= MT_MIN_MB else "warn"
    return {"strong": "ok", "ok": "ok", "weak": "warn"}[igpu_tier(g.name)]


def assess(hw) -> Assessment:
    if hw is None:
        return Assessment("ok", "local", "이 PC 의 장치를 확인하지 못했습니다.", [Row("장치", "확인하지 못함", "warn")])
    ram = float(hw.ram_gb or 0)
    apple = bool(hw.apple_silicon)
    gpus = list(hw.gpu_list)
    rows: list[Row] = []

    # ---------------------------------------------------------------- 사양 줄
    cpu = hw.cpu or "알 수 없음"
    threads = int(getattr(hw, "threads", 0) or 0)
    rows.append(Row("CPU", cpu + (f" ({threads}스레드)" if threads and not apple else ""),
                    "info" if hw.local_supported else "bad"))
    mem_level = "ok" if ram >= 15 else "warn" if ram >= 11 else "bad"
    if apple:
        rows.append(Row("메모리", f"통합 메모리 {ram:.0f}GB (CPU 와 GPU 가 함께 씀)", mem_level))
    else:
        rows.append(Row("메모리", f"{ram:.0f}GB", mem_level))
    if not gpus:
        rows.append(Row("GPU", "찾지 못함", "warn"))
    for i, g in enumerate(sorted(gpus, key=lambda g: (not g.discrete, -g.total_mb))):
        rows.append(Row("GPU" if i == 0 else "", _gpu_value(g, apple), _gpu_level(g, apple)))
    if hw.npu:
        rows.append(Row("NPU", "Intel NPU", "ok"))
    elif "ryzen ai" in cpu.lower():
        rows.append(Row("NPU", "AMD NPU (이 앱은 쓰지 않음, OpenVINO 는 Intel NPU 만)", "info"))
    elif not apple:
        rows.append(Row("NPU", "없음", "info"))

    # ---------------------------------------------------------------- 이 PC 엔진을 쓸 수 없는 환경
    if not hw.local_supported:
        if hw.os == "darwin":
            why = "Intel 프로세서 Mac 은 이 PC 엔진을 지원하지 않습니다 (Apple Silicon Mac 만)"
        else:
            why = "ARM 프로세서 PC 는 이 PC 엔진을 지원하지 않습니다 (Intel, AMD 프로세서만)"
        return Assessment("no", "cloud", f"{why}. Gemini Live 로 쓸 수 있습니다.", rows, [], supported=False)

    # ---------------------------------------------------------------- 작업마다 맡을 장치 (scripts 가 받는 모델 기준)
    ig, dg = pick_igpu(gpus), pick_dgpu(gpus)
    weak_ig = ig is not None and igpu_tier(ig.name) == "weak"
    if hw.ov_gpu:
        stt, stt_fast = "Intel GPU", True
    elif hw.npu:
        stt, stt_fast = "NPU", True
    elif apple:
        stt, stt_fast = "Apple GPU", True
    else:
        stt, stt_fast = "CPU", False
    mt_dev = "IGPU"
    if apple:
        mt, mt_speed = "Apple GPU", "fast"
    elif ig is not None and not weak_ig:
        mt, mt_speed = f"내장 GPU ({igpu_short(ig.name)})", "fast" if igpu_tier(ig.name) == "strong" else "ok"
    elif dg is not None:  # 절전 모드(외장 GPU 없이)로는 느리다: 고성능 모드로 시작한다
        saver = f"내장 GPU ({igpu_short(ig.name)})" if ig is not None else "CPU"
        mt, mt_speed, mt_dev = f"외장 GPU ({short_name(dg.name)})\n절전 모드: {saver}", "fast", "NVIDIA"
    elif ig is not None:
        mt, mt_speed = f"내장 GPU ({igpu_short(ig.name)})", "slow"
    else:
        mt, mt_speed, mt_dev = "CPU", "slow", "CPU_LLAMA"
    if hw.npu:
        summ = "NPU"
    elif hw.ov_gpu:
        summ = "Intel GPU"
    elif mt == "CPU":
        summ = "CPU (번역과 같은 모델)"
    else:
        summ = "번역과 같은 GPU\n(같은 모델, Gemma 4)"
    perf = f"외장 GPU ({short_name(dg.name)})" if dg is not None and mt_dev != "NVIDIA" else ""
    plan = [("받아 적기", stt), ("번역", mt + (f"\n고성능 모드: {perf}" if perf else "")), ("요약", summ)]

    # ---------------------------------------------------------------- 판정
    def result(level: str, rec: str, verdict: str) -> Assessment:
        return Assessment(level, rec, verdict, rows, plan, mt_device=mt_dev)

    def cloud(level: str, why: str) -> Assessment:
        return result(level, "cloud", f"{why} 이 PC 로도 쓸 수는 있지만 Gemini Live 를 권합니다.")

    if apple:
        gpu_mb = apple_gpu_mb(ram)
        if ram < 15:
            return cloud("slow", f"통합 메모리 {ram:.0f}GB 중 GPU 몫(약 {_gb(gpu_mb)})에 번역 모델(5GB)과 받아 적기 모델을 "
                                 "올리면 다른 프로그램이 쓸 메모리가 거의 남지 않습니다.")
        return result("good", "local", f"통합 메모리 {ram:.0f}GB 라 GPU 에 번역 모델(5GB)과 받아 적기 모델을 함께 "
                                       "올리고도 여유가 있습니다. 이 PC 로 충분히 빠르게 돌릴 수 있습니다.")
    if ram < 11 or (ram < 15 and dg is None):
        return cloud("slow", f"메모리가 {ram:.0f}GB 라 모델을 올리면 회의 프로그램과 함께 버벅일 수 있습니다.")
    if mt_speed == "slow":
        what = "쓸 만한 GPU 가 없어" if ig is None else f"내장 GPU({igpu_short(ig.name)})가 번역 모델에는 약해"
        return cloud("slow", f"{what} 번역이 문장마다 몇 초씩 늦습니다.")
    cpu_ok = threads >= _CPU_STT_THREADS
    if not stt_fast and not cpu_ok:
        return cloud("slow", f"받아 적기를 맡을 Intel GPU, NPU 가 없고 CPU 가 {threads or '?'}스레드라 자막이 많이 늦습니다.")
    notes = []
    if not stt_fast:
        notes.append("받아 적기는 CPU 가 맡아 자막이 1~2초 늦을 수 있습니다")
    if mt_speed == "ok":
        notes.append("번역은 문장마다 1초 남짓 걸립니다")
    if mt_dev == "NVIDIA":
        notes.append("번역은 외장 GPU 로 시작합니다 (전력을 더 씀, 메뉴 '모드' 에서 절전으로 바꿀 수 있음)")
    if not notes:
        return result("good", "local", "이 PC 로 충분히 빠르게 돌릴 수 있습니다.")
    return result("ok", "local", "이 PC 로 쓸 수 있습니다. " + ", ".join(notes) + ".")
