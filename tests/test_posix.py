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

    def test_small_mac_still_uses_metal(self):
        """Apple GPU 는 CPU 와 같은 메모리: 8GB 맥(Metal 작업 공간 5.3GB)도 CPU 대신 Metal 로 번역한다."""
        out = "  MTL0: Apple M1 (5461 MiB, 5461 MiB free)\n"
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout=out, stderr="")):
            gpus = hardware.list_llama_gpus("llama-server")
        hw = hardware.Hardware(gpus=gpus)
        self.assertIsNotNone(hw.igpu)
        self.assertTrue(hw.has("METAL"))
        from app.gpu_llm import device_name

        with mock.patch.object(hardware, "detect", return_value=hw):
            self.assertEqual(device_name("IGPU"), "Apple GPU")

    def test_fit_devices_on_mac(self):
        """macOS: 받아 적기는 Metal(whisper.cpp), 번역은 Apple GPU (IGPU). 준비가 안 됐으면 CPU."""
        from app.config import Config

        gpus = [hardware.Gpu("Apple M3 Pro", "MTL0", 27648, 27648, False)]
        for ready, want in ((True, "METAL"), (False, "CPU")):
            cfg = Config()
            with mock.patch.object(hardware, "metal_stt_ready", return_value=ready), \
                    mock.patch("app.gpu_llm.gguf_path", return_value=mock.Mock(exists=lambda: True)):
                hardware.fit_devices(cfg, hardware.Hardware(gpus=gpus, ram_gb=36))
            self.assertEqual(cfg.stt_device, want)
            self.assertEqual(cfg.mt_device, "IGPU")

    def test_vm_gpu_is_skipped_unless_allowed(self):
        """가상 머신의 Metal(행렬 곱 가속 없음)은 CPU 보다 느려서 쓰지 않는다. 시험에서는 환경 변수로 쓰게 한다."""
        out = "  MTL0: Apple Paravirtual device (4778 MiB, 4778 MiB free)\n"
        self.assertTrue(hardware.is_vm_gpu("Apple Paravirtual device"))
        self.assertFalse(hardware.is_vm_gpu("Apple M2 Pro"))
        for allow, want in (("", 0), ("1", 1)):
            with mock.patch("subprocess.run", return_value=mock.Mock(stdout=out, stderr="")), \
                    mock.patch("app.gpu_llm.SERVER_EXE", mock.Mock(exists=lambda: True)), \
                    mock.patch.dict("os.environ", {"NPU_CAPTION_ALLOW_VM_GPU": allow}):
                hw = hardware.detect(refresh=True)
            self.assertEqual(len(hw.gpus), want)
        hardware.detect(refresh=True)  # 다음 시험을 위해 이 PC 의 장치로 되돌림

    def test_metal_shares_chip_with_apple_translation(self):
        from app.pipeline import Pipeline

        self.assertEqual(Pipeline._chip("METAL"), Pipeline._chip("IGPU"))


class WhisperCppTest(unittest.TestCase):
    """macOS 받아 적기 엔진(whisper.cpp): 가짜 pywhispercpp 로 언어, 힌트, 결과 잇기를 확인."""

    def test_engine_passes_language_and_prompt(self):
        import tempfile
        import types

        from app import config as C
        from app.stt import SpeechRecognizer

        calls = []

        class FakeModel:
            def __init__(self, path, **kw):
                self.kw = kw

            def transcribe(self, audio, **params):
                calls.append(params)
                return [types.SimpleNamespace(text=" Good morning,"), types.SimpleNamespace(text=" everyone.")]

        fake = types.ModuleType("pywhispercpp.model")
        fake.Model = FakeModel
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(sys.modules, {"pywhispercpp": types.ModuleType("pywhispercpp"),
                                              "pywhispercpp.model": fake}), \
                mock.patch.object(C, "MODELS_DIR", Path(d)):
            (Path(d) / C.STT_GGML).write_bytes(b"x")
            cfg = C.Config()
            cfg.stt_device = "METAL"
            cfg.source_language = "en"
            stt = SpeechRecognizer(cfg)
            self.assertIsNotNone(stt.engine)
            self.assertEqual(stt.engine.model.kw["context_params"], {"use_gpu": True})
            res = stt.transcribe(np.zeros(16000 * 2, np.float32) + 0.01, context="Today we talk")
        self.assertEqual(res.text, "Good morning, everyone.")
        self.assertEqual(calls[0]["language"], "en")
        self.assertIn("Today we talk", calls[0]["initial_prompt"])
        self.assertTrue(calls[0]["no_context"])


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

    def test_output_starts_on_open_like_pyaudio(self):
        from app import pa_compat

        fake = mock.Mock()
        out = fake.RawOutputStream.return_value
        out.active = True
        with mock.patch.object(pa_compat, "_sd", return_value=fake):
            s = pa_compat.PyAudio().open(format=pa_compat.paFloat32, channels=2, rate=48000, output=True)
            out.start.assert_called_once()  # 시작하지 않은 출력에 쓰면 sounddevice 는 오류
            s.start_stream()  # 이미 시작했으면 다시 시작하지 않는다
            out.start.assert_called_once()
            s.write(b"\0" * 16)
            out.write.assert_called_once()


@unittest.skipUnless(sys.platform == "darwin", "macOS ScreenCaptureKit")
class MacFrameworkTest(unittest.TestCase):
    def test_selftest(self):
        from app import mac_audio

        self.assertTrue(mac_audio.selftest().startswith("ok"))


if __name__ == "__main__":
    unittest.main()
