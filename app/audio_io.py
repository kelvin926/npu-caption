"""오디오 입력.

- LoopbackCapture: Windows WASAPI 루프백으로 '지금 스피커/헤드셋으로 나가는 소리'를 받는다.
  (Zoom, Teams, Chrome 등 모든 앱 소리가 섞여 들어온다)
- FileSource: WAV 파일을 실시간처럼 흘려보낸다 (테스트, 녹음 파일 자막용).
- MicCapture: 기본 마이크 (PortAudio, Linux 는 parec). RoomMic: 대면 모드 마이크 (원음을 먼저 시도, 안 되면 MicCapture).
- SystemCapture: PC 소리. Windows 는 WASAPI (앱 단위, 장치 루프백), macOS 는 ScreenCaptureKit (app/mac_audio.py),
  Linux 는 PipeWire/PulseAudio 모니터 (app/posix_audio.py).

둘 다 콜백으로 (16 kHz mono float32 배열, 마지막 샘플의 세션 시각)을 넘긴다.
"""
from __future__ import annotations

import threading
import time
import wave
from typing import Callable

import numpy as np
import soxr

SR = 16000
AudioCallback = Callable[[np.ndarray, float], None]


def load_wav_16k(path: str) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, np.int32).astype(np.float32) / 2147483648.0
    elif width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"지원하지 않는 WAV 형식 (sample width {width})")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if rate != SR:
        x = soxr.resample(x, rate, SR)
    return x.astype(np.float32)


def same_device(a: str, b: str) -> bool:
    """두 장치 이름이 같은 장치인가 (Windows 이름과 PortAudio 이름은 길이, 꼬리표가 조금 다르다)."""
    a, b = (a or "").replace(" [Loopback]", "").strip(), (b or "").replace(" [Loopback]", "").strip()
    return bool(a and b) and (a[:20] in b or b[:20] in a)


class LoopbackCapture:
    """기본 출력 장치의 루프백을 캡처한다. 출력 장치가 바뀌면(헤드셋 연결 등) 자동으로 따라간다."""

    def __init__(self, on_audio: AudioCallback, clock: Callable[[], float], on_status: Callable[[str], None] | None = None):
        self.on_audio = on_audio
        self.clock = clock
        self.on_status = on_status or (lambda s: None)
        self._pa = None
        self._stream = None
        self._dev_name = ""
        self._ch = 2
        self._rs: soxr.ResampleStream | None = None
        self._stop = threading.Event()
        self._watch: threading.Thread | None = None
        self.paused = False

    @property
    def device_name(self) -> str:
        return self._dev_name

    def start(self) -> None:
        import pyaudiowpatch as pyaudio

        self._pa = pyaudio.PyAudio()
        self._open()
        self._stop.clear()
        self._watch = threading.Thread(target=self._watch_default, name="loopback-watch", daemon=True)
        self._watch.start()

    @property
    def alive(self) -> bool:
        try:
            return self._stream is not None and self._stream.is_active()
        except Exception:  # noqa: BLE001
            return False

    def _open(self) -> None:
        import pyaudiowpatch as pyaudio

        dev = self._pa.get_default_wasapi_loopback()
        rate = int(dev["defaultSampleRate"])
        self._ch = max(1, int(dev["maxInputChannels"]))
        self._rs = soxr.ResampleStream(rate, SR, 1, dtype="float32")
        self._stream = self._pa.open(
            format=pyaudio.paFloat32,
            channels=self._ch,
            rate=rate,
            input=True,
            input_device_index=dev["index"],
            frames_per_buffer=int(rate * 0.03),
            stream_callback=self._callback,
        )
        self._stream.start_stream()
        # 연 뒤에야 이름을 바꾼다: 열다 실패하면 다음 감시 때 다시 시도하게
        self._dev_name = dev["name"].replace(" [Loopback]", "")
        self.on_status(f"소리 입력: {self._dev_name}")

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _callback(self, in_data, frame_count, time_info, status):
        import pyaudiowpatch as pyaudio

        if not self.paused and in_data:
            x = np.frombuffer(in_data, np.float32)
            if self._ch > 1:
                x = x.reshape(-1, self._ch).mean(axis=1)
            y = self._rs.resample_chunk(x)
            if y.size:
                self.on_audio(y, self.clock())
        return (None, pyaudio.paContinue)

    def _watch_default(self) -> None:
        """기본 출력 장치가 바뀌었거나(이어폰 연결) 받던 장치가 사라졌으면 2초 안에 다시 연다.
        PortAudio 의 장치 목록은 PyAudio 를 만들 때 정해져서, 지금 기본 장치는 Windows 에 직접 묻고(pycaw),
        바뀌었을 때만 PyAudio 를 새로 만들어 연다."""
        while not self._stop.wait(2.0):
            self._check()

    def _check(self) -> None:
        import pyaudiowpatch as pyaudio

        from .speaker_relay import _default_output_name

        try:
            now = _default_output_name()
            if self.alive and (not now or same_device(now, self._dev_name)):
                return
            self._close_stream()
            if self._pa is not None:
                self._pa.terminate()
            self._pa = pyaudio.PyAudio()
            self._open()
        except Exception as e:  # noqa: BLE001  장치가 잠깐 사라지는 경우 등: 2초 뒤 다시
            self._close_stream()
            self._dev_name = ""
            self.on_status(f"소리 장치를 다시 찾는 중: {e}")

    def stop(self) -> None:
        self._stop.set()
        self._close_stream()
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None


class MicCapture:
    """기본 마이크 (WASAPI). 내 목소리를 '나' 로 기록하는 데 쓴다.

    받던 마이크가 사라지면(블루투스 이어폰 연결이 끊기는 등) 2초 안에 그때의 기본 마이크로 다시 연다.
    잘 받고 있는 동안에는 기본 마이크가 바뀌어도(이어폰을 새로 연결) 옮기지 않는다: 블루투스 이어폰 마이크를 열면
    이어폰이 통화용 낮은 음질로 바뀌어, 회의 소리를 듣는 음질이 나빠진다."""

    def __init__(self, on_audio: AudioCallback, clock: Callable[[], float], on_status: Callable[[str], None] | None = None,
                 device_index: int | None = None, label: str = ""):
        self.on_audio = on_audio
        self.clock = clock
        self.on_status = on_status or (lambda s: None)
        self.paused = False
        self.device_name = ""
        self.device_index = device_index  # 정해진 입력 장치 (macOS 의 BlackHole 등). None 이면 기본 마이크
        self.label = label
        self._pa = None
        self._stream = None
        self._parec = None  # Linux: parec 로 받는 중
        self._ch = 1
        self._rs: soxr.ResampleStream | None = None
        self._stop = threading.Event()
        self._watch: threading.Thread | None = None

    @property
    def alive(self) -> bool:
        if self._parec is not None:
            return self._parec.alive
        try:
            return self._stream is not None and self._stream.is_active()
        except Exception:  # noqa: BLE001
            return False

    def start(self) -> None:
        self._open()
        self._stop.clear()
        self._watch = threading.Thread(target=self._watch_dead, name="mic-watch", daemon=True)
        self._watch.start()

    def _open(self) -> None:
        from .osutil import IS_LINUX, IS_WIN
        from .osutil import pyaudio as pyaudio_module

        if IS_LINUX and self.device_index is None:
            from .posix_audio import linux_mic_capture, parec_available

            if parec_available():  # PipeWire, PulseAudio 의 기본 입력을 그대로 (ALSA 를 거치지 않게)
                self._parec = linux_mic_capture(self._feed, self.clock, self.on_status)
                self.device_name = self._parec.device_name
                self.on_status(f"마이크: {self.device_name}")
                return
        pyaudio = pyaudio_module()
        self._pa = pyaudio.PyAudio()
        if self.device_index is not None:
            dev = self._pa.get_device_info_by_index(self.device_index)
        elif IS_WIN:
            wasapi = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            dev = self._pa.get_device_info_by_index(wasapi["defaultInputDevice"])
        else:
            dev = self._pa.get_default_input_device_info()
        rate = int(dev["defaultSampleRate"])
        self._ch = max(1, min(2, int(dev["maxInputChannels"])))
        self._rs = soxr.ResampleStream(rate, SR, 1, dtype="float32")
        self._stream = self._pa.open(format=pyaudio.paFloat32, channels=self._ch, rate=rate, input=True,
                                     input_device_index=dev["index"], frames_per_buffer=int(rate * 0.03),
                                     stream_callback=self._callback)
        self._stream.start_stream()
        self.device_name = self.label or dev["name"]
        self.on_status(("입력: " if self.label else "마이크: ") + self.device_name)

    def _feed(self, x: np.ndarray, t: float) -> None:
        if not self.paused:
            self.on_audio(x, t)

    def _close(self) -> None:
        if self._parec is not None:
            self._parec.stop()
            self._parec = None
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:  # noqa: BLE001
                pass
            self._pa = None

    def _watch_dead(self) -> None:
        while not self._stop.wait(2.0):
            self._check()

    def _check(self) -> None:
        if self.alive:
            return
        try:
            self._close()
            self._open()
        except Exception as e:  # noqa: BLE001  마이크가 아직 없으면 2초 뒤 다시
            self._close()
            self.on_status(f"마이크를 다시 찾는 중: {e}")

    def _callback(self, in_data, frame_count, time_info, status):
        if not self.paused and in_data:
            x = np.frombuffer(in_data, np.float32)
            if self._ch > 1:
                x = x.reshape(-1, self._ch).mean(axis=1)
            y = self._rs.resample_chunk(x)
            if y.size:
                self.on_audio(y, self.clock())
        return (None, 0)  # paContinue (PyAudio, app/pa_compat.py 모두 0)

    def stop(self) -> None:
        self._stop.set()
        self._close()


class RoomMic:
    """마이크만(대면) 모드의 마이크.

    raw 면 Windows 소리 보정 없는 원음(winaudio.RawMicCapture, WASAPI RAW)으로 받는다. 장치가 원음을 지원하지 않으면
    RawMicCapture 가 보정된 소리로 받고, 그 방식 자체가 안 되면 지금까지 쓰던 MicCapture 로 받는다."""

    def __init__(self, on_audio: AudioCallback, clock: Callable[[], float],
                 on_status: Callable[[str], None] | None = None, raw: bool = True):
        self.on_audio = on_audio
        self.clock = clock
        self.on_status = on_status or (lambda s: None)
        self.want_raw = raw
        self.inner = None
        self._paused = False
        self._stop = threading.Event()
        self._watch: threading.Thread | None = None

    @property
    def paused(self) -> bool:
        return self._paused

    @paused.setter
    def paused(self, value: bool) -> None:
        self._paused = value
        if self.inner is not None:
            self.inner.paused = value

    @property
    def device_name(self) -> str:
        return self.inner.device_name if self.inner is not None else ""

    @property
    def raw(self) -> bool:
        """지금 원음으로 받고 있는가."""
        return bool(getattr(self.inner, "raw", False))

    def start(self) -> None:
        self._start_inner()
        self._stop.clear()
        self._watch = threading.Thread(target=self._watch_dead, name="roommic-watch", daemon=True)
        self._watch.start()

    def _watch_dead(self) -> None:
        """원음 마이크가 사라지면(이어폰 연결, 해제로 장치가 바뀌는 등) 2초 안에 그때의 기본 마이크로 다시 연다.
        보통 방식(MicCapture)은 스스로 다시 연다."""
        while not self._stop.wait(2.0):
            self._check()

    def _check(self) -> None:
        inner = self.inner
        if inner is None or getattr(inner, "alive", True):
            return
        try:
            inner.stop()
            self._start_inner()
        except Exception as e:  # noqa: BLE001
            self.on_status(f"마이크를 다시 찾는 중: {e}")

    def _start_inner(self) -> None:
        import sys

        if self.want_raw and sys.platform == "win32":
            try:
                from .winaudio import RawMicCapture

                src = RawMicCapture(self.on_audio, self.clock, on_status=self.on_status, raw=True)
                src.paused = self._paused
                src.start()
                self.inner = src
                return
            except Exception as e:  # noqa: BLE001
                self.on_status(f"마이크 원음으로 받지 못해 기본 방식으로 받습니다: {e}")
        src = MicCapture(self.on_audio, self.clock, on_status=self.on_status)
        src.paused = self._paused
        src.start()
        self.inner = src

    def stop(self) -> None:
        self._stop.set()
        if self.inner is not None:
            self.inner.stop()


class SystemCapture:
    """PC 소리 입력. 모드에 따라 알맞은 방식을 고르고, 실패하면 한 단계씩 물러난다.

    - mode "app"   : 지정한 앱(예: zoom.exe)과 그 하위 프로세스 소리만 (프로세스 루프백 INCLUDE)
                     앱이 꺼졌다 다시 켜지면 3초 안에 다시 붙는다.
                     새 Teams 처럼 앱 단위로 소리가 잡히지 않는 앱(winaudio.NO_PROCESS_LOOPBACK)은 그 앱이 소리를 내는
                     출력 장치를 통째로 받고, 앱이 장치를 바꾸면(예: 스피커 → 가상 케이블) 따라간다.
    - mode "system": PC 전체 소리, 단 이 프로그램이 내는 소리(녹음 재생)는 제외 (프로세스 루프백 EXCLUDE)
                     단 새 Teams 가 켜져 있으면 EXCLUDE 에도 Teams 소리가 빠지므로, Teams 가 소리를 내는 출력 장치를
                     통째로 받고 Teams 가 장치를 바꾸면 따라간다. 녹음 중에 Teams 가 켜져도 3초 안에 바꾼다.
    - 위 방식이 안 되면: 기본 출력 장치 루프백 (LoopbackCapture, 기본 장치가 바뀌면 따라감)

    블루투스 이어폰(버즈 등)을 중간에 연결, 해제해도 이어지게: 3초마다 받던 장치가 살아 있는지 보고, 사라졌으면
    (장치가 없어져 읽기가 끝남) 그때 알맞은 장치로 다시 연다. 회의 앱이 이어폰으로 소리를 옮기면 그 장치로 따라간다.
    """

    def __init__(self, mode: str, app_exe: str, on_audio: AudioCallback, clock: Callable[[], float],
                 on_status: Callable[[str], None] | None = None):
        self.mode = mode
        self.app_exe = app_exe
        self.on_audio = on_audio
        self.clock = clock
        self.on_status = on_status or (lambda s: None)
        self.inner = None
        self.excludes_self = False  # 재생 소리가 다시 캡처되지 않는지
        self._paused = False
        self._stop = threading.Event()
        self._watch: threading.Thread | None = None
        self._pid: int | None = None  # 고른 앱(앱 모드)의 프로세스
        self._device: str | None = None  # 장치 루프백으로 받는 중이면 그 장치 id
        self._follow_pid: int | None = None  # 소리 내는 장치를 따라가는 앱 (새 Teams 등)

    @property
    def device_name(self) -> str:
        return self.inner.device_name if self.inner is not None else ""

    @property
    def paused(self) -> bool:
        return self._paused

    @paused.setter
    def paused(self, v: bool) -> None:
        self._paused = v
        if self.inner is not None:
            self.inner.paused = v

    def _start_inner(self) -> None:
        import os

        from .osutil import IS_WIN

        self.excludes_self = False
        self._device = None
        self._pid = None
        self._follow_pid = None
        if not IS_WIN:
            self._start_posix()
            return
        from . import winaudio

        if self.mode == "app" and self.app_exe and winaudio.is_supported():
            exe = self.app_exe.lower()
            pid = winaudio.find_app_pid(exe)
            name = winaudio.KNOWN_APPS.get(exe, self.app_exe)
            if pid is not None:
                try:
                    if exe in winaudio.NO_PROCESS_LOOPBACK:
                        dev_id, dev_name = winaudio.app_output_device(pid)
                        cap = winaudio.EndpointLoopbackCapture(dev_id, self.on_audio, self.clock,
                                                               label=f"{name} 소리 ({dev_name})",
                                                               on_status=self.on_status)
                        cap.start()
                        self.inner, self._pid, self._device, self._follow_pid = cap, pid, dev_id, pid
                        return
                    cap = winaudio.ProcessLoopbackCapture(pid, False, self.on_audio, self.clock,
                                                          label=f"{name} 소리만", on_status=self.on_status)
                    cap.start()
                    self.inner, self._pid, self.excludes_self = cap, pid, True
                    return
                except Exception as e:  # noqa: BLE001
                    self.on_status(f"{name} 소리 캡처 실패, 전체 소리로 전환: {e}")
            else:
                self.on_status(f"{name} 이(가) 실행 중이 아닙니다. 켜지면 자동으로 연결합니다 (그동안 전체 소리)")
        supported = winaudio.is_supported()
        blind = self._blind_pid() if supported else None
        if blind is not None:
            # 새 Teams 처럼 앱 단위로 소리가 잡히지 않는 앱이 켜져 있으면, 그 앱이 소리를 내는 장치를 통째로 받고
            # 앱이 장치를 바꾸면(이어폰 연결 → 이어폰, 통화용 장치 등) 따라간다
            try:
                dev_id, dev_name = winaudio.app_output_device(blind)
                cap = winaudio.EndpointLoopbackCapture(dev_id, self.on_audio, self.clock,
                                                       label=f"PC 소리 ({dev_name})", on_status=self.on_status)
                cap.start()
                self.inner, self._device, self._follow_pid = cap, dev_id, blind
                return
            except Exception as e:  # noqa: BLE001
                self.on_status(f"회의 앱 장치 소리를 받지 못해 기본 출력 장치로 받습니다: {e}")
        elif supported:
            try:
                cap = winaudio.ProcessLoopbackCapture(os.getpid(), True, self.on_audio, self.clock,
                                                      label="PC 전체 소리", on_status=self.on_status)
                cap.start()
                self.inner, self.excludes_self = cap, True
                return
            except Exception as e:  # noqa: BLE001
                self.on_status(f"앱 소리 캡처를 쓸 수 없어 기본 루프백 사용: {e}")
        cap = LoopbackCapture(self.on_audio, self.clock, on_status=self.on_status)
        cap.start()
        self.inner = cap

    def _start_posix(self) -> None:
        """macOS: ScreenCaptureKit (안 되면 BlackHole 같은 가상 장치), Linux: 기본 출력 장치의 모니터."""
        from .osutil import IS_MAC

        if IS_MAC:
            from .mac_audio import ScreenAudioCapture
            from .posix_audio import find_loopback_input

            try:
                cap = ScreenAudioCapture(self.on_audio, self.clock, on_status=self.on_status)
                cap.start()
                self.inner, self.excludes_self = cap, True
                return
            except Exception as e:  # noqa: BLE001
                why = str(e)
            lb = find_loopback_input()
            if lb is None:
                raise RuntimeError(f"{why} (또는 BlackHole 같은 가상 오디오 장치를 설치해 회의 앱 소리를 그리로 보내세요)")
            cap = MicCapture(self.on_audio, self.clock, on_status=self.on_status, device_index=lb[0],
                             label=f"PC 소리 ({lb[1]})")
            cap.start()
            self.inner = cap
            self.on_status(f"PC 소리를 바로 받지 못해 {lb[1]} 로 받습니다: {why}")
            return
        from .posix_audio import linux_system_capture

        cap, sink = linux_system_capture(self.on_audio, self.clock, self.on_status)
        self.inner, self._device = cap, sink
        self.on_status(f"소리 입력: {cap.device_name}")

    @staticmethod
    def _blind_pid() -> int | None:
        """켜져 있는, 앱 단위로 소리가 잡히지 않는 앱(새 Teams 등)의 프로세스."""
        from . import winaudio

        for exe in winaudio.NO_PROCESS_LOOPBACK:
            pid = winaudio.find_app_pid(exe)
            if pid is not None:
                return pid
        return None

    def start(self) -> None:
        self._stop.clear()
        self._start_inner()
        self.inner.paused = self._paused
        self._watch = threading.Thread(target=self._watch_loop, name="capture-watch", daemon=True)
        self._watch.start()

    def _switch(self) -> None:
        old = self.inner
        if old is not None:  # 같은 장치를 다시 열 수 있게 먼저 닫는다
            try:
                old.stop()
            except Exception:  # noqa: BLE001
                pass
        self._start_inner()
        self.inner.paused = self._paused
        self.on_status(f"입력: {self.device_name}")

    def _tick(self) -> None:
        """3초마다: 받던 장치가 사라졌거나, 회의 앱이 켜졌거나, 앱이 소리 내는 장치를 바꿨으면(이어폰 연결) 다시 연다."""
        from .osutil import IS_LINUX, IS_WIN

        inner = self.inner
        if inner is not None and not getattr(inner, "alive", True):
            self.on_status("소리 장치가 바뀌어 다시 연결합니다")
            self._switch()
            return
        if not IS_WIN:
            if IS_LINUX and self._device is not None:  # 기본 출력을 바꿨다 (이어폰 연결 등): 그 장치의 모니터로
                from .posix_audio import default_pulse

                now = default_pulse("sink")
                if now and now != self._device:
                    self._switch()
            return
        import psutil

        from . import winaudio
        if self.mode == "app" and self.app_exe:
            pid = winaudio.find_app_pid(self.app_exe)
            if pid is not None and pid != self._pid:
                self._switch()  # 고른 앱이 (다시) 켜졌다 → 그 앱 소리로
                return
        if self._follow_pid is not None:
            if not psutil.pid_exists(self._follow_pid):
                self._switch()  # 따라가던 앱이 꺼졌다 → 다시 고른다
                return
            # 앱이 소리 내는 장치를 바꿨으면 (스피커 → 이어폰, 스피커 → CABLE Input 등) 그 장치로 갈아탄다
            now = winaudio.app_output_device(self._follow_pid, active_only=True)
            if now is not None and now[0] != self._device:
                self._switch()
        elif self._pid is None and self.excludes_self and winaudio.is_supported() and self._blind_pid() is not None:
            self._switch()  # PC 전체 소리 중에 새 Teams 가 켜졌다: 앱 단위 방식으로는 Teams 소리가 안 잡혀 장치째로

    def _watch_loop(self) -> None:
        com = False
        try:
            import comtypes

            comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)  # 장치, 세션 조회 (app_output_device)
            com = True
        except Exception:  # noqa: BLE001
            pass
        try:
            while not self._stop.wait(3.0):
                try:
                    self._tick()
                except Exception as e:  # noqa: BLE001
                    self.on_status(f"소리 입력 감시 오류: {e}")
        finally:
            if com:
                import comtypes

                comtypes.CoUninitialize()

    def stop(self) -> None:
        self._stop.set()
        if self.inner is not None:
            self.inner.stop()
            self.inner = None


class FileSource:
    """WAV 파일을 실제 시간 속도(speed=1)로 흘려보낸다."""

    def __init__(self, path: str, on_audio: AudioCallback, speed: float = 1.0, on_done: Callable[[], None] | None = None):
        self.audio = load_wav_16k(path)
        self.on_audio = on_audio
        self.speed = speed
        self.on_done = on_done or (lambda: None)
        self.paused = False
        self._stop = threading.Event()
        self._t: threading.Thread | None = None
        self.device_name = f"파일: {path}"

    def start(self) -> None:
        self._t = threading.Thread(target=self._run, name="file-source", daemon=True)
        self._t.start()

    def _run(self) -> None:
        step = int(SR * 0.05)
        pos = 0
        t0 = time.perf_counter()
        while pos < self.audio.size and not self._stop.is_set():
            if self.paused:
                time.sleep(0.05)
                t0 += 0.05
                continue
            chunk = self.audio[pos:pos + step]
            pos += chunk.size
            self.on_audio(chunk, pos / SR)
            target = t0 + pos / SR / self.speed
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        if not self._stop.is_set():  # 기록을 직접 끝내 멈춘 것이면 '파일이 끝났다' 고 알리지 않는다
            self.on_done()

    def stop(self) -> None:
        self._stop.set()
