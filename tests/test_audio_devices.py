"""소리 장치가 바뀌어도(블루투스 이어폰을 중간에 연결, 해제) 받아 적기가 이어지는지: 가짜 장치로 확인한다.

  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.platform != "win32":
    raise unittest.SkipTest("Windows 소리 장치(WASAPI) 시험")

from app import audio_io, winaudio  # noqa: E402


class FakeCapture:
    """winaudio 의 캡처 대신: 연 장치를 기억하고, alive 로 '장치가 사라짐' 을 흉내 낸다."""

    made: list["FakeCapture"] = []

    def __init__(self, *args, label: str = "", on_status=None, **kw):
        self.args = args
        self.device_name = label
        self.alive = True
        self.paused = False
        self.stopped = False
        FakeCapture.made.append(self)

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self.stopped = True
        self.alive = False


class FakeEndpoint(FakeCapture):
    @property
    def device_id(self):
        return self.args[0]


class FakeProcess(FakeCapture):
    pass


class SystemCaptureDeviceTest(unittest.TestCase):
    """PC 소리 입력: 회의 앱이 소리 내는 장치를 따라가고, 받던 장치가 사라지면 다시 연다."""

    def setUp(self):
        FakeCapture.made = []
        self.running: dict[str, int] = {}  # exe -> pid
        self.active: dict[int, tuple[str, str]] = {}  # pid -> 지금 소리 내는 장치 (id, 이름)
        self.status: list[str] = []
        patches = [
            mock.patch.object(winaudio, "is_supported", lambda: True),
            mock.patch.object(winaudio, "find_app_pid", lambda exe: self.running.get(exe.lower())),
            mock.patch.object(winaudio, "app_output_device",
                              lambda pid, active_only=False: self.active.get(pid) if active_only
                              else self.active.get(pid, ("{default}", "스피커"))),
            mock.patch.object(winaudio, "EndpointLoopbackCapture", FakeEndpoint),
            mock.patch.object(winaudio, "ProcessLoopbackCapture", FakeProcess),
            mock.patch("psutil.pid_exists", lambda pid: pid in self.running.values()),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def make(self, mode: str, app: str = "") -> audio_io.SystemCapture:
        cap = audio_io.SystemCapture(mode, app, lambda x, t: None, lambda: 0.0, on_status=self.status.append)
        cap._start_inner()
        return cap

    def test_teams_moves_to_bluetooth_earbuds(self):
        self.running["ms-teams.exe"] = 100
        self.active[100] = ("{speaker}", "스피커")
        cap = self.make("system")
        self.assertIsInstance(cap.inner, FakeEndpoint)
        self.assertEqual(cap.inner.device_id, "{speaker}")
        self.active[100] = ("{buds}", "헤드셋(Galaxy Buds4)")  # 버즈를 연결해 Teams 가 이어폰으로 소리를 옮김
        cap._tick()
        self.assertEqual(cap.inner.device_id, "{buds}")
        self.assertTrue(FakeCapture.made[0].stopped)  # 예전 장치는 닫는다

    def test_dead_device_is_reopened(self):
        cap = self.make("system")
        self.assertIsInstance(cap.inner, FakeProcess)
        cap.inner.alive = False  # 장치가 사라져 읽기가 끝남
        cap._tick()
        self.assertTrue(cap.inner.alive)
        self.assertEqual(len(FakeCapture.made), 2)
        self.assertTrue(any("다시 연결" in s for s in self.status))

    def test_teams_started_during_whole_pc_capture(self):
        cap = self.make("system")
        self.assertIsInstance(cap.inner, FakeProcess)  # PC 전체 소리 (앱 단위)
        self.running["ms-teams.exe"] = 200  # 녹음 중에 Teams 를 켬: 앱 단위 방식으로는 Teams 소리가 안 잡힌다
        cap._tick()
        self.assertIsInstance(cap.inner, FakeEndpoint)

    def test_teams_app_mode_follows_device_and_survives_device_loss(self):
        self.running["ms-teams.exe"] = 300
        self.active[300] = ("{cable}", "CABLE Input")
        cap = self.make("app", "ms-teams.exe")
        self.assertEqual(cap.inner.device_id, "{cable}")
        cap._tick()  # 그대로면 다시 열지 않는다
        self.assertEqual(len(FakeCapture.made), 1)
        cap.inner.alive = False
        del self.active[300]  # 장치가 사라졌고 Teams 는 잠시 조용함 → 기본 출력 장치로라도 다시 연다
        cap._tick()
        self.assertTrue(cap.inner.alive)
        self.assertEqual(cap.inner.device_id, "{default}")

    def test_zoom_restart_reattaches(self):
        self.running["zoom.exe"] = 400
        cap = self.make("app", "zoom.exe")
        self.assertIsInstance(cap.inner, FakeProcess)
        self.running["zoom.exe"] = 401  # 회의를 나갔다 다시 들어와 프로세스가 바뀜
        cap._tick()
        self.assertEqual(cap._pid, 401)


class FakeStream:
    def __init__(self):
        self.active = True

    def is_active(self):
        return self.active

    def start_stream(self):
        pass

    def stop_stream(self):
        pass

    def close(self):
        self.active = False


def fake_pyaudio(names: list[str]):
    """기본 마이크, 기본 출력 루프백 이름을 차례로 돌려주는 가짜 pyaudiowpatch."""
    opened: list[str] = []

    class PyAudio:
        def __init__(self):
            self.name = names[0]

        def get_host_api_info_by_type(self, t):
            return {"defaultInputDevice": 0}

        def get_device_info_by_index(self, i):
            return {"name": self.name, "defaultSampleRate": 48000, "maxInputChannels": 1, "index": 0}

        def get_default_wasapi_loopback(self):
            return {"name": self.name + " [Loopback]", "defaultSampleRate": 48000, "maxInputChannels": 2, "index": 1}

        def open(self, **kw):
            opened.append(self.name)
            return FakeStream()

        def terminate(self):
            pass

    mod = types.SimpleNamespace(PyAudio=PyAudio, paFloat32=1, paWASAPI=13, paContinue=0)
    return mod, opened


class MicAndLoopbackTest(unittest.TestCase):
    def test_mic_reopens_when_earbuds_mic_disappears(self):
        names = ["헤드셋(Galaxy Buds4)"]
        mod, opened = fake_pyaudio(names)
        with mock.patch.dict(sys.modules, {"pyaudiowpatch": mod}):
            mic = audio_io.MicCapture(lambda x, t: None, lambda: 0.0)
            mic._open()
            mic._check()
            self.assertEqual(opened, ["헤드셋(Galaxy Buds4)"])  # 잘 받고 있으면 그대로
            mic._stream.active = False  # 버즈 연결이 끊겨 마이크가 사라짐
            names[0] = "마이크 배열(노트북)"
            mic._check()
            self.assertEqual(opened[-1], "마이크 배열(노트북)")
            self.assertTrue(mic.alive)

    def test_loopback_follows_new_default_output(self):
        names = ["스피커(Realtek)"]
        mod, opened = fake_pyaudio(names)
        current = {"name": "스피커(Realtek)"}
        with mock.patch.dict(sys.modules, {"pyaudiowpatch": mod}), \
                mock.patch("app.speaker_relay._default_output_name", lambda: current["name"]):
            lb = audio_io.LoopbackCapture(lambda x, t: None, lambda: 0.0)
            lb._pa = mod.PyAudio()
            lb._open()
            lb._check()
            self.assertEqual(opened, ["스피커(Realtek)"])
            names[0] = current["name"] = "헤드폰(Galaxy Buds4)"  # 버즈를 연결해 기본 출력이 바뀜
            lb._check()
            self.assertEqual(opened[-1], "헤드폰(Galaxy Buds4)")
            self.assertEqual(lb.device_name, "헤드폰(Galaxy Buds4)")

    def test_same_device_names(self):
        self.assertTrue(audio_io.same_device("헤드폰(Galaxy Buds4 Pro)", "헤드폰(Galaxy Buds4 Pro) [Loopback]"))
        self.assertFalse(audio_io.same_device("스피커(Realtek(R) Audio)", "헤드폰(Galaxy Buds4)"))
        self.assertFalse(audio_io.same_device("", "스피커"))


if __name__ == "__main__":
    unittest.main()
