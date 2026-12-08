"""오디오 입력.

- LoopbackCapture: Windows WASAPI 루프백으로 '지금 스피커/헤드셋으로 나가는 소리'를 받는다.
  (Zoom, Teams, Chrome 등 모든 앱 소리가 섞여 들어온다)
- FileSource: WAV 파일을 실시간처럼 흘려보낸다 (테스트, 녹음 파일 자막용).
- MicCapture: 기본 마이크 (PortAudio). RoomMic: 대면 모드 마이크 (원음을 먼저 시도, 안 되면 MicCapture).

둘 다 콜백으로 (16 kHz mono float32 배열, 마지막 샘플의 세션 시각) 을 넘긴다.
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

    def _open(self) -> None:
        import pyaudiowpatch as pyaudio

        dev = self._pa.get_default_wasapi_loopback()
        rate = int(dev["defaultSampleRate"])
        self._ch = max(1, int(dev["maxInputChannels"]))
        self._dev_name = dev["name"].replace(" [Loopback]", "")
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
        while not self._stop.wait(2.0):
            try:
                dev = self._pa.get_default_wasapi_loopback()
                name = dev["name"].replace(" [Loopback]", "")
                if name != self._dev_name:
                    self._close_stream()
                    self._open()
            except Exception as e:  # 장치가 잠깐 사라지는 경우 등
                self.on_status(f"소리 장치 오류: {e}")

    def stop(self) -> None:
        self._stop.set()
        self._close_stream()
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None


class MicCapture:
    """기본 마이크 (WASAPI). 내 목소리를 '나' 로 기록하는 데 쓴다."""

    def __init__(self, on_audio: AudioCallback, clock: Callable[[], float], on_status: Callable[[str], None] | None = None):
        self.on_audio = on_audio
        self.clock = clock
        self.on_status = on_status or (lambda s: None)
        self.paused = False
        self.device_name = ""
        self._pa = None
        self._stream = None
        self._ch = 1
        self._rs: soxr.ResampleStream | None = None

    def start(self) -> None:
        import pyaudiowpatch as pyaudio

        self._pa = pyaudio.PyAudio()
        wasapi = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        dev = self._pa.get_device_info_by_index(wasapi["defaultInputDevice"])
        rate = int(dev["defaultSampleRate"])
        self._ch = max(1, min(2, int(dev["maxInputChannels"])))
        self.device_name = dev["name"]
        self._rs = soxr.ResampleStream(rate, SR, 1, dtype="float32")
        self._stream = self._pa.open(format=pyaudio.paFloat32, channels=self._ch, rate=rate, input=True,
                                     input_device_index=dev["index"], frames_per_buffer=int(rate * 0.03),
                                     stream_callback=self._callback)
        self._stream.start_stream()
        self.on_status(f"마이크: {self.device_name}")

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

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None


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
        if self.inner is not None:
            self.inner.stop()


class SystemCapture:
    """PC 소리 입력. 모드에 따라 알맞은 방식을 고르고, 실패하면 한 단계씩 물러난다.

    - mode "app"   : 지정한 앱(예: zoom.exe)과 그 하위 프로세스 소리만 (프로세스 루프백 INCLUDE)
                     앱이 꺼졌다 다시 켜지면 3초 안에 다시 붙는다.
                     새 Teams 처럼 앱 단위로 소리가 잡히지 않는 앱(winaudio.NO_PROCESS_LOOPBACK)은 그 앱이 소리를 내는
                     출력 장치를 통째로 받고, 앱이 장치를 바꾸면(예: 스피커 → 가상 케이블) 따라간다.
    - mode "system": PC 전체 소리, 단 이 프로그램이 내는 소리(녹음 재생)는 제외 (프로세스 루프백 EXCLUDE)
                     단 새 Teams 가 켜져 있으면 EXCLUDE 에도 Teams 소리가 빠지므로 기본 출력 장치 루프백으로 받는다.
    - 위 방식이 안 되면: 기본 출력 장치 루프백 (LoopbackCapture)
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
        self._pid: int | None = None
        self._device: str | None = None  # 장치 루프백으로 받는 중이면 그 장치 id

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

        from . import winaudio

        self.excludes_self = False
        self._device = None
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
                        self.inner, self._pid, self._device = cap, pid, dev_id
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
        blind = supported and any(winaudio.find_app_pid(e) is not None for e in winaudio.NO_PROCESS_LOOPBACK)
        if supported and not blind:
            try:
                cap = winaudio.ProcessLoopbackCapture(os.getpid(), True, self.on_audio, self.clock,
                                                      label="PC 전체 소리", on_status=self.on_status)
                cap.start()
                self.inner, self._pid, self.excludes_self = cap, None, True
                return
            except Exception as e:  # noqa: BLE001
                self.on_status(f"앱 소리 캡처를 쓸 수 없어 기본 루프백 사용: {e}")
        cap = LoopbackCapture(self.on_audio, self.clock, on_status=self.on_status)
        cap.start()
        self.inner, self._pid = cap, None

    def start(self) -> None:
        self._stop.clear()
        self._start_inner()
        self.inner.paused = self._paused
        if self.mode == "app" and self.app_exe:
            self._watch = threading.Thread(target=self._watch_app, name="app-watch", daemon=True)
            self._watch.start()

    def _switch(self) -> None:
        old = self.inner
        self._start_inner()
        self.inner.paused = self._paused
        if old is not None and old is not self.inner:
            old.stop()
        self.on_status(f"입력: {self.device_name}")

    def _watch_app(self) -> None:
        import psutil

        from . import winaudio

        com = False
        try:
            import comtypes

            comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)  # 장치·세션 조회 (app_output_device)
            com = True
        except Exception:  # noqa: BLE001
            pass
        try:
            while not self._stop.wait(3.0):
                try:
                    if self._pid is not None and psutil.pid_exists(self._pid):
                        if self._device is None:
                            continue
                        # 앱이 소리 내는 장치를 바꿨으면 (예: 스피커 → CABLE Input) 그 장치로 갈아탄다
                        now = winaudio.app_output_device(self._pid, active_only=True)
                        if now is None or now[0] == self._device:
                            continue
                    else:
                        pid = winaudio.find_app_pid(self.app_exe)
                        if pid is None or pid == self._pid:
                            continue
                        # 앱이 (다시) 켜졌다 → 그 앱 소리로 갈아탄다
                    self._switch()
                except Exception as e:  # noqa: BLE001
                    self.on_status(f"앱 감시 오류: {e}")
        finally:
            if com:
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
