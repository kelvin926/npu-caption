"""회의 소리를 스피커, 이어폰으로 흘려보내기 (켜고 끄기).

Teams, Zoom 의 스피커를 가상 오디오 장치 'CABLE Input'(VB-CABLE)으로 한 번 정해 두면, 회의 소리는 스피커로 나가지
않고 자막 프로그램만 받는다 (소리 없이 자막만). 들으면서 보고 싶을 때는 이 중계를 켜면 'CABLE Output' 으로 들어온
소리를 Windows 기본 출력(이어폰, 스피커)으로 그대로 내보낸다. Teams 설정을 회의 때마다 바꿀 필요가 없다.

- 지연: 10ms 단위로 옮겨 50ms 안팎 (말소리를 듣기에는 느끼기 어렵다)
- 기본 출력을 바꾸면 (이어폰을 꽂는 등) 3초 안에 따라간다
- 이 프로그램이 내는 소리이므로 'PC 전체 소리(이 프로그램 제외)' 캡처에 다시 들어가지 않는다
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Callable

import numpy as np

_VIRTUAL = ("cable", "vb-audio", "virtual", "voicemeeter")
_BLOCK = 480  # 48 kHz 에서 10ms


def is_virtual(name: str) -> bool:
    n = (name or "").lower()
    return any(k in n for k in _VIRTUAL)


def find_devices(pa_mod, p) -> tuple[dict | None, dict | None]:
    """(가상 케이블의 녹음 쪽 'CABLE Output', 내보낼 실제 출력 장치). 없으면 None."""
    w = p.get_host_api_info_by_type(pa_mod.paWASAPI)
    devs = [p.get_device_info_by_host_api_device_index(w["index"], i) for i in range(w["deviceCount"])]
    source = next((d for d in devs if d["maxInputChannels"] > 0 and not d.get("isLoopbackDevice")
                   and "cable output" in d["name"].lower()), None)
    default = p.get_device_info_by_index(w["defaultOutputDevice"]) if w["defaultOutputDevice"] >= 0 else None
    if default is not None and not is_virtual(default["name"]):
        return source, default
    real = [d for d in devs if d["maxOutputChannels"] > 0 and not is_virtual(d["name"])]
    return source, (real[0] if real else None)


def _default_output_name() -> str:
    """Windows 기본 출력 장치 이름 (실패하면 "", Windows 가 아니면 늘 "")."""
    import sys

    if sys.platform != "win32":
        return ""
    try:
        import comtypes

        comtypes.CoInitialize()
        from .winaudio import default_output_device

        return default_output_device()[1] or ""
    except Exception:  # noqa: BLE001
        return ""


def cable_installed() -> bool:
    """VB-CABLE(가상 오디오 장치)이 있는가. 회의 소리 켬/끔은 Windows 에서만 쓴다."""
    import sys

    if sys.platform != "win32":
        return False
    try:
        import pyaudiowpatch as pa
    except ImportError:
        return False
    p = pa.PyAudio()
    try:
        return find_devices(pa, p)[0] is not None
    finally:
        p.terminate()


class SpeakerRelay:
    """CABLE Output → 기본 출력 장치. start()/stop() 은 화면 스레드에서, 옮기기는 자체 스레드에서."""

    def __init__(self, on_status: Callable[[str], None] = lambda m: None, output_name: str | None = None):
        self.on_status = on_status
        self.output_name = output_name  # 시험용: 이 이름의 출력으로 (없으면 Windows 기본 출력)
        self.device_name = ""
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._t is not None and self._t.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._t = threading.Thread(target=self._run, name="speaker-relay", daemon=True)
        self._t.start()

    def stop(self) -> None:
        self._stop.set()
        if self._t is not None:
            self._t.join(2.0)
        self._t = None

    def _pick(self, pa, p):
        source, out = find_devices(pa, p)
        if self.output_name:
            w = p.get_host_api_info_by_type(pa.paWASAPI)
            for i in range(w["deviceCount"]):
                d = p.get_device_info_by_host_api_device_index(w["index"], i)
                if d["maxOutputChannels"] > 0 and self.output_name.lower() in d["name"].lower():
                    out = d
                    break
        return source, out

    def _run(self) -> None:
        import pyaudiowpatch as pa

        while not self._stop.is_set():
            p = pa.PyAudio()
            try:
                source, out = self._pick(pa, p)
                if source is None:
                    self.on_status("가상 오디오 장치(VB-CABLE)가 없어 스피커로 들려줄 수 없습니다")
                    return
                if out is None:
                    self.on_status("소리를 내보낼 스피커, 이어폰을 찾지 못했습니다")
                    return
                self._relay(pa, p, source, out)
            except Exception as e:  # noqa: BLE001
                self.on_status(f"스피커로 들려주기 오류: {e}")
                self._stop.wait(2.0)
            finally:
                p.terminate()

    def _relay(self, pa, p, source: dict, out: dict) -> None:
        """기본 출력이 바뀌거나 멈출 때까지 옮긴다 (바뀌면 돌아가서 새 장치로 다시)."""
        rate_in, rate_out = int(source["defaultSampleRate"]), int(out["defaultSampleRate"])
        ch_in = min(2, int(source["maxInputChannels"]))
        ch_out = min(2, int(out["maxOutputChannels"]))
        q: queue.Queue[bytes] = queue.Queue(maxsize=50)

        def on_input(data, frames, info, status):
            try:
                q.put_nowait(data)
            except queue.Full:  # 내보내기가 밀리면 오래된 소리는 버린다 (지연이 쌓이지 않게)
                pass
            return (None, pa.paContinue)

        inp = p.open(format=pa.paInt16, channels=ch_in, rate=rate_in, input=True,
                     input_device_index=source["index"], frames_per_buffer=_BLOCK, stream_callback=on_input)
        outp = p.open(format=pa.paInt16, channels=ch_out, rate=rate_out, output=True,
                      output_device_index=out["index"], frames_per_buffer=_BLOCK)
        resampler = None
        if rate_in != rate_out:
            import soxr

            resampler = soxr.ResampleStream(rate_in, rate_out, ch_out, dtype="int16")
        self.device_name = out["name"]
        self.on_status(f"스피커로 들려주는 중: {out['name']}")
        checked = time.monotonic()
        try:
            while not self._stop.is_set():
                try:
                    data = q.get(timeout=0.2)
                except queue.Empty:
                    data = None
                if data is not None:
                    x = np.frombuffer(data, np.int16).reshape(-1, ch_in)
                    if ch_out != ch_in:
                        x = np.repeat(x[:, :1], ch_out, axis=1) if ch_out > ch_in else x[:, :ch_out]
                    if resampler is not None:
                        x = resampler.resample_chunk(x)
                    if len(x):
                        outp.write(np.ascontiguousarray(x, np.int16).tobytes())
                if time.monotonic() - checked > 3.0 and not self.output_name:
                    # 이어폰을 꽂는 등 Windows 기본 출력이 바뀌었으면 새 장치로 (PortAudio 목록은 새로 열어야 바뀐다)
                    checked = time.monotonic()
                    now = _default_output_name()
                    if now and not is_virtual(now) and now[:20] not in out["name"] and out["name"][:20] not in now:
                        return
        finally:
            for s in (inp, outp):
                try:
                    s.stop_stream()
                    s.close()
                except Exception:  # noqa: BLE001
                    pass
