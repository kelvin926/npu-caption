"""녹음 재생 (타임스탬프를 누르면 그 시점부터 듣기).

녹음 중인 파일도 재생할 수 있도록 끝에 닿으면 파일을 다시 열어 늘어난 부분을 이어서 읽는다.
이 프로그램이 내는 소리는 '앱 소리 캡처(자기 제외)' 에서 빠지므로 다시 받아 적히지 않는다.
"""
from __future__ import annotations

import threading
import time
import wave
from pathlib import Path
from typing import Callable

import numpy as np
import soxr


class Player:
    def __init__(self, on_position: Callable[[float], None] | None = None,
                 on_state: Callable[[bool], None] | None = None):
        self.on_position = on_position or (lambda t: None)
        self.on_state = on_state or (lambda p: None)
        self._stop = threading.Event()
        self._t: threading.Thread | None = None
        self.path: Path | None = None
        self.position = 0.0
        self.speed = 1.0

    @property
    def playing(self) -> bool:
        return self._t is not None and self._t.is_alive()

    def play(self, path: Path, start: float) -> None:
        self.stop()
        self.path = Path(path)
        self.position = max(0.0, start)
        self._stop.clear()
        self._t = threading.Thread(target=self._run, name="player", daemon=True)
        self._t.start()

    def stop(self) -> None:
        if self._t is not None:
            self._stop.set()
            self._t.join(timeout=1.5)
            self._t = None

    def _run(self) -> None:
        from .osutil import pyaudio as pyaudio_module

        pyaudio = pyaudio_module()
        pa = pyaudio.PyAudio()
        stream = None
        self.on_state(True)
        try:
            dev = pa.get_default_output_device_info()
            out_rate = int(dev["defaultSampleRate"])
            stream = pa.open(format=pyaudio.paFloat32, channels=1, rate=out_rate, output=True,
                             frames_per_buffer=int(out_rate * 0.05))
            w = wave.open(str(self.path), "rb")
            sr = w.getframerate()
            rs = soxr.ResampleStream(sr, out_rate, 1, dtype="float32")
            pos = int(self.position * sr)
            idle = 0
            while not self._stop.is_set():
                if pos >= w.getnframes():
                    # 녹음 중이면 파일이 늘어났을 수 있다 → 다시 열어 본다
                    w.close()
                    w = wave.open(str(self.path), "rb")
                    if pos >= w.getnframes():
                        idle += 1
                        if idle > 10:
                            break
                        time.sleep(0.1)
                        continue
                idle = 0
                w.setpos(pos)
                raw = w.readframes(int(sr * 0.1))
                n = len(raw) // 2
                if n == 0:
                    continue
                x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
                pos += n
                y = rs.resample_chunk(x)
                if y.size:
                    stream.write(y.astype(np.float32).tobytes())
                self.position = pos / sr
                self.on_position(self.position)
            w.close()
        except Exception as e:  # noqa: BLE001
            print(f"[재생 오류] {e}", flush=True)
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            pa.terminate()
            self.on_state(False)
