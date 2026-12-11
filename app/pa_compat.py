"""macOS, Linux 용: PyAudio(PyAudioWPatch) 의 쓰는 부분만 sounddevice 로 흉내 낸다.

Windows 코드(app/audio_io.py 의 MicCapture, app/player.py)를 그대로 쓰기 위한 얇은 층이다.
쓰는 것: PyAudio().open(...) (입력 콜백, 출력 write), get_default_input_device_info(),
get_default_output_device_info(), get_device_info_by_index(), get_device_count(), terminate(),
paFloat32, paContinue.

sounddevice 는 macOS 에서는 PortAudio 를 함께 가져오고, Linux 에서는 시스템의 libportaudio2 를 쓴다
(install.sh 가 설치한다).
"""
from __future__ import annotations

from typing import Callable

paFloat32 = 1
paInt16 = 8
paContinue = 0
paComplete = 1


def _sd():
    import sounddevice

    return sounddevice


def _info(index: int) -> dict:
    sd = _sd()
    d = sd.query_devices(index)
    return {
        "index": index,
        "name": d["name"],
        "maxInputChannels": int(d["max_input_channels"]),
        "maxOutputChannels": int(d["max_output_channels"]),
        "defaultSampleRate": float(d["default_samplerate"]),
        "hostApi": int(d["hostapi"]),
    }


class Stream:
    """PyAudio 의 Stream 과 같은 모양 (start_stream, stop_stream, close, is_active, write)."""

    def __init__(self, fmt: int, channels: int, rate: int, input: bool = False, output: bool = False,  # noqa: A002
                 input_device_index: int | None = None, output_device_index: int | None = None,
                 frames_per_buffer: int = 0, stream_callback: Callable | None = None):
        sd = _sd()
        dtype = "float32" if fmt == paFloat32 else "int16"
        self._cb = stream_callback
        self._closed = False
        kw = dict(samplerate=rate, channels=channels, dtype=dtype, blocksize=frames_per_buffer or 0)
        if input:
            self._s = sd.RawInputStream(device=input_device_index, callback=self._on_input if stream_callback else None,
                                        **kw)
        else:
            # PyAudio 처럼 열자마자 시작한다 (sounddevice 는 시작하지 않은 출력에 write 하면 'Stream is stopped')
            self._s = sd.RawOutputStream(device=output_device_index, **kw)
            self._s.start()

    def _on_input(self, indata, frames, time_info, status):
        res = self._cb(bytes(indata), frames, time_info, status)
        if isinstance(res, tuple) and len(res) > 1 and res[1] == paComplete:
            raise _sd().CallbackStop

    def start_stream(self) -> None:
        if not self._s.active:  # 이미 시작한 것을 다시 시작하면 sounddevice 는 오류를 낸다 (PyAudio 는 그냥 지나감)
            self._s.start()

    def stop_stream(self) -> None:
        if not self._closed:
            self._s.stop()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._s.close()

    def is_active(self) -> bool:
        return not self._closed and bool(self._s.active)

    def write(self, data: bytes) -> None:
        self._s.write(data)


class PyAudio:
    def __init__(self):
        _sd()  # 라이브러리가 없으면 여기서 알린다 (Linux: sudo apt install libportaudio2)

    def open(self, format: int = paFloat32, channels: int = 1, rate: int = 16000, input: bool = False,  # noqa: A002
             output: bool = False, input_device_index: int | None = None, output_device_index: int | None = None,
             frames_per_buffer: int = 0, stream_callback: Callable | None = None, **_kw) -> Stream:
        return Stream(format, channels, rate, input, output, input_device_index, output_device_index,
                      frames_per_buffer, stream_callback)

    def get_device_count(self) -> int:
        return len(_sd().query_devices())

    def get_device_info_by_index(self, index: int) -> dict:
        return _info(index)

    @staticmethod
    def _default(kind: str) -> dict:
        sd = _sd()
        try:
            d = sd.query_devices(kind=kind)  # PortAudio 가 고른 기본 장치
        except Exception as e:  # noqa: BLE001
            raise OSError(("마이크(입력 장치)" if kind == "input" else "출력 장치") + f"가 없습니다: {e}") from e
        idx = d.get("index")
        if idx is None:
            idx = next(i for i, x in enumerate(sd.query_devices()) if x["name"] == d["name"])
        return _info(int(idx))

    def get_default_input_device_info(self) -> dict:
        return self._default("input")

    def get_default_output_device_info(self) -> dict:
        return self._default("output")

    def terminate(self) -> None:
        pass
