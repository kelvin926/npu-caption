"""macOS, Linux 의 소리 입력 (Windows 는 app/winaudio.py, app/audio_io.py).

Linux (PipeWire, PulseAudio 모두): parec 로 받는다 (pulseaudio-utils, Ubuntu 데스크톱에 기본으로 있음).
- PC 전체 소리: 기본 출력 장치의 모니터(@DEFAULT_MONITOR@). 기본 출력을 바꾸면(이어폰 연결) 3초 안에 따라간다
- 마이크: 기본 입력(@DEFAULT_SOURCE@)

macOS: app/mac_audio.py (ScreenCaptureKit) 가 PC 소리를 받고, 안 되면 BlackHole 같은 가상 오디오 장치를
입력으로 받는다 (find_loopback_input).

모두 (16 kHz mono float32 배열, 세션 시각) 을 콜백으로 넘긴다 (app/audio_io.py 와 같다).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from typing import Callable

import numpy as np

SR = 16000
LOOPBACK_NAMES = ("blackhole", "loopback audio", "soundflower", "vb-cable", "cable output", "background music")


def parec_available() -> bool:
    return shutil.which("parec") is not None and shutil.which("pactl") is not None


def _pactl(*args: str) -> str:
    try:
        r = subprocess.run(["pactl", *args], capture_output=True, text=True, timeout=5,
                           env={**os.environ, "LC_ALL": "C"})
        return r.stdout if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def default_pulse(kind: str) -> str:
    """지금 기본 출력(kind="sink") 또는 입력(kind="source") 장치 이름 (모르면 "")."""
    name = _pactl(f"get-default-{kind}").strip()
    if name:
        return name
    m = re.search(rf"^Default {kind.capitalize()}:\s*(\S+)", _pactl("info"), re.M)  # 예전 pactl
    return m.group(1) if m else ""


def pulse_description(kind: str, name: str) -> str:
    """장치의 사람이 읽을 이름 (예: 'Galaxy Buds4'). 모르면 장치 이름 그대로."""
    if not name:
        return ""
    block = None
    for chunk in _pactl("list", f"{kind}s").split("\n\n"):
        if re.search(rf"^\s*Name:\s*{re.escape(name)}\s*$", chunk, re.M):
            block = chunk
            break
    m = re.search(r"^\s*Description:\s*(.+)$", block or "", re.M)
    return m.group(1).strip() if m else name


class ParecCapture:
    """parec 로 PulseAudio/PipeWire 장치를 16 kHz mono float32 로 받는다."""

    def __init__(self, device: str, label: str, on_audio: Callable[[np.ndarray, float], None],
                 clock: Callable[[], float], on_status: Callable[[str], None] | None = None):
        self.device = device
        self.label = label
        self.on_audio = on_audio
        self.clock = clock
        self.on_status = on_status or (lambda s: None)
        self.paused = False
        self.device_name = label
        self._proc: subprocess.Popen | None = None
        self._t: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if not parec_available():
            raise RuntimeError("parec 가 없습니다. 터미널에서 'sudo apt install pulseaudio-utils' 로 설치하세요")
        cmd = ["parec", f"--device={self.device}", "--format=float32le", f"--rate={SR}", "--channels=1",
               "--latency-msec=40", "--client-name=Live Translator", f"--stream-name={self.label}"]
        self._stop.clear()
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self._t = threading.Thread(target=self._read, name="parec", daemon=True)
        self._t.start()

    def _read(self) -> None:
        fd = self._proc.stdout.fileno()
        rest = b""
        block = int(SR * 0.03) * 4
        while not self._stop.is_set():
            try:
                data = os.read(fd, block)
            except OSError:
                break
            if not data:
                break  # parec 가 끝났다 (장치가 사라짐 등): alive 가 False 가 되어 바깥에서 다시 연다
            data = rest + data
            cut = len(data) - len(data) % 4
            rest = data[cut:]
            if self.paused or cut == 0:
                continue
            self.on_audio(np.frombuffer(data[:cut], np.float32).copy(), self.clock())

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                try:
                    self._proc.kill()
                except Exception:  # noqa: BLE001
                    pass
            self._proc = None


def linux_system_capture(on_audio, clock, on_status) -> tuple[ParecCapture, str]:
    """Linux 의 PC 전체 소리: 기본 출력 장치의 모니터. (캡처, 받는 출력 장치 이름) 을 돌려준다."""
    sink = default_pulse("sink")
    desc = pulse_description("sink", sink)
    cap = ParecCapture(f"{sink}.monitor" if sink else "@DEFAULT_MONITOR@", "PC 전체 소리", on_audio, clock, on_status)
    cap.start()
    cap.device_name = f"PC 전체 소리 ({desc})" if desc else "PC 전체 소리"
    return cap, sink


def linux_mic_capture(on_audio, clock, on_status) -> ParecCapture:
    source = default_pulse("source")
    cap = ParecCapture(source or "@DEFAULT_SOURCE@", "마이크", on_audio, clock, on_status)
    cap.start()
    cap.device_name = pulse_description("source", source) or "마이크"
    return cap


def find_loopback_input() -> tuple[int, str] | None:
    """BlackHole 같은 가상 오디오 장치(다른 앱 소리를 입력으로 돌려주는 장치)의 (번호, 이름)."""
    try:
        import sounddevice as sd

        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0 and any(k in d["name"].lower() for k in LOOPBACK_NAMES):
                return i, d["name"]
    except Exception:  # noqa: BLE001
        pass
    return None
