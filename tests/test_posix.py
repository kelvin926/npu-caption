"""macOS, Linux 이식 부분 시험 (어느 OS 에서나 도는 것: 가짜 명령, 가짜 장치로).

  python -m unittest tests.test_posix -v
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from app import hardware, hotkeys, osutil, posix_audio  # noqa: E402


class MetalDeviceTest(unittest.TestCase):
    def test_metal_line_is_integrated_apple_gpu(self):
        out = ("ggml_metal_init: found device: Apple M2 Pro\nAvailable devices:\n"
               "  MTL0: Apple M2 Pro (21845 MiB, 21845 MiB free)\n")
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout=out, stderr="")):
            gpus = hardware.list_llama_gpus("llama-server")
        self.assertEqual(len(gpus), 1)
        g = gpus[0]
        self.assertEqual((g.vulkan, g.discrete, g.vendor), ("MTL0", False, "apple"))
        hw = hardware.Hardware(gpus=gpus, ram_gb=32)
        self.assertIs(hw.igpu, g)  # 번역은 Apple GPU (Metal) 로
        self.assertIsNone(hw.dgpu)  # 고성능(외장 GPU) 모드는 없음
        self.assertIn("Apple M2 Pro", hw.describe())

    def test_small_mac_falls_back_to_cpu_translation(self):
        out = "  MTL0: Apple M1 (5461 MiB, 5461 MiB free)\n"  # 8GB 맥: 번역 모델이 다 올라가지 않는다
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout=out, stderr="")):
            gpus = hardware.list_llama_gpus("llama-server")
        self.assertIsNone(hardware.Hardware(gpus=gpus).igpu)


class PulseTest(unittest.TestCase):
    def test_default_sink_from_get_default(self):
        with mock.patch.object(posix_audio, "_pactl", side_effect=lambda *a: "bluez_output.AA_BB.1\n"
                               if a == ("get-default-sink",) else ""):
            self.assertEqual(posix_audio.default_pulse("sink"), "bluez_output.AA_BB.1")

    def test_default_sink_from_old_pactl_info(self):
        info = "Server Name: pulseaudio\nDefault Sink: alsa_output.pci.analog-stereo\nDefault Source: x\n"
        with mock.patch.object(posix_audio, "_pactl", side_effect=lambda *a: info if a == ("info",) else ""):
            self.assertEqual(posix_audio.default_pulse("sink"), "alsa_output.pci.analog-stereo")

    def test_description(self):
        listing = ("Sink #1\n\tState: RUNNING\n\tName: alsa_output.analog\n\tDescription: Built-in Audio\n\n"
                   "Sink #2\n\tName: bluez_output.AA\n\tDescription: Galaxy Buds4\n")
        with mock.patch.object(posix_audio, "_pactl", return_value=listing):
            self.assertEqual(posix_audio.pulse_description("sink", "bluez_output.AA"), "Galaxy Buds4")
            self.assertEqual(posix_audio.pulse_description("sink", "none"), "none")

    @unittest.skipIf(sys.platform == "win32", "os.read 로 파이프 읽기 (POSIX)")
    def test_parec_reader_streams_float32(self):
        """parec 대신 같은 형식(float32)을 내보내는 파이썬 프로세스로: 받은 소리가 그대로 넘어오는지."""
        got = []
        cap = posix_audio.ParecCapture("@DEFAULT_MONITOR@", "PC 전체 소리", lambda x, t: got.append(x), time.monotonic)
        script = ("import sys, numpy as np; sys.stdout.buffer.write(np.arange(1600, dtype=np.float32).tobytes()); "
                  "sys.stdout.flush()")
        real = __import__("subprocess").Popen
        with mock.patch.object(posix_audio, "parec_available", return_value=True), \
                mock.patch.object(posix_audio.subprocess, "Popen",
                                  lambda cmd, **kw: real([sys.executable, "-c", script], **kw)):
            cap.start()
            end = time.monotonic() + 5
            while time.monotonic() < end and sum(x.size for x in got) < 1600:
                time.sleep(0.05)
        cap.stop()
        x = np.concatenate(got)
        self.assertEqual(x.size, 1600)
        self.assertTrue(np.array_equal(x, np.arange(1600, dtype=np.float32)))


class HotkeyTest(unittest.TestCase):
    def test_to_qt(self):
        self.assertEqual(hotkeys.to_qt("ctrl+alt+c"), "Ctrl+Alt+C")
        self.assertEqual(hotkeys.to_qt("ctrl+shift+f9"), "Ctrl+Shift+F9")
        self.assertEqual(hotkeys.to_qt("win+space"), "Meta+Space")


class FontTest(unittest.TestCase):
    def test_windows_font_is_replaced_elsewhere(self):
        with mock.patch.object(osutil, "IS_WIN", False), mock.patch.object(osutil, "UI_FONT", "Apple SD Gothic Neo"):
            self.assertEqual(osutil.ui_font("Malgun Gothic"), "Apple SD Gothic Neo")
            self.assertEqual(osutil.ui_font("Pretendard"), "Pretendard")
        with mock.patch.object(osutil, "IS_WIN", True):
            self.assertEqual(osutil.ui_font("Malgun Gothic"), "Malgun Gothic")


class EngineAssetTest(unittest.TestCase):
    def test_pick_asset_per_os(self):
        import setup_dgpu

        cases = [("win32", "AMD64", None, "win-vulkan"), ("darwin", "arm64", None, "macos-arm64"),
                 ("linux", "x86_64", "libvulkan.so.1", "linux-vulkan"), ("linux", "x86_64", None, "linux-cpu")]
        for plat, machine, vulkan, want in cases:
            with mock.patch.object(setup_dgpu.sys, "platform", plat), \
                    mock.patch("platform.machine", return_value=machine), \
                    mock.patch("ctypes.util.find_library", return_value=vulkan):
                kind, name, sha = setup_dgpu.pick_asset()
            self.assertEqual(kind, want)
            self.assertEqual(len(sha), 64)
            self.assertIn(setup_dgpu.LLAMA_TAG, name)
        with mock.patch.object(setup_dgpu.sys, "platform", "darwin"), mock.patch("platform.machine", return_value="x86_64"):
            with self.assertRaises(setup_dgpu.SetupError):  # 인텔 맥은 지원하지 않는다
                setup_dgpu.pick_asset()


class FallbackDeviceTest(unittest.TestCase):
    def test_translation_falls_back_to_cpu_without_npu(self):
        from app.config import Config
        from app.gpu_llm import CPU_LLAMA

        cfg = Config()
        with mock.patch.object(hardware, "detect", return_value=hardware.Hardware(npu=False)), \
                mock.patch("app.gpu_llm.gguf_path", return_value=mock.Mock(exists=lambda: True)):
            self.assertEqual(hardware.fallback_mt_device("IGPU", cfg), CPU_LLAMA)
            self.assertEqual(hardware.fallback_mt_device(CPU_LLAMA, cfg), "NPU")  # 더 물러날 곳이 없다
        with mock.patch.object(hardware, "detect", return_value=hardware.Hardware(npu=True)):
            self.assertEqual(hardware.fallback_mt_device("IGPU", cfg), "NPU")


class PaCompatTest(unittest.TestCase):
    def test_shape_without_device(self):
        from app import pa_compat

        self.assertEqual(pa_compat.paContinue, 0)
        fake = mock.Mock()
        fake.query_devices.side_effect = lambda *a, **k: (
            {"name": "Mic", "index": 3, "max_input_channels": 1, "max_output_channels": 0,
             "default_samplerate": 48000.0, "hostapi": 0})
        with mock.patch.object(pa_compat, "_sd", return_value=fake):
            info = pa_compat.PyAudio().get_default_input_device_info()
        self.assertEqual((info["index"], info["maxInputChannels"], info["defaultSampleRate"]), (3, 1, 48000.0))


@unittest.skipUnless(sys.platform == "darwin", "macOS ScreenCaptureKit")
class MacFrameworkTest(unittest.TestCase):
    def test_selftest(self):
        from app import mac_audio

        self.assertTrue(mac_audio.selftest().startswith("ok"))


if __name__ == "__main__":
    unittest.main()
