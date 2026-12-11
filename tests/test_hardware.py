"""다른 PC 구성에서도 쓸 수 있는 장치를 고르는지 (가짜 장치 목록으로 확인)."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import gpu_llm, hardware  # noqa: E402
from app.config import MT_GGUF, Config  # noqa: E402
from app.hardware import Gpu, Hardware, fit_devices, is_discrete, short_name  # noqa: E402


def gpu(name: str, mb: int = 8000, vk: str = "Vulkan0") -> Gpu:
    return Gpu(name, vk, mb, mb, is_discrete(name))


class NameTest(unittest.TestCase):
    def test_discrete_or_integrated(self):
        for name, disc in (("NVIDIA GeForce RTX 5070 Laptop GPU", True), ("NVIDIA GeForce GTX 1660 Ti", True),
                           ("AMD Radeon RX 7800 XT", True), ("AMD Radeon(TM) Graphics", False),
                           ("AMD Radeon 780M Graphics", False), ("Intel(R) Arc(TM) A770 Graphics", True),
                           ("Intel(R) Arc(TM) B580 Graphics", True), ("Intel(R) Arc(TM) Graphics", False),
                           ("Intel(R) Graphics", False), ("Intel(R) Iris(R) Xe Graphics", False)):
            self.assertEqual(is_discrete(name), disc, name)

    def test_short_names(self):
        self.assertEqual(short_name("NVIDIA GeForce RTX 5070 Laptop GPU"), "RTX 5070")
        self.assertEqual(short_name("NVIDIA GeForce RTX 4070 Ti SUPER"), "RTX 4070 Ti")
        self.assertEqual(short_name("AMD Radeon RX 7800 XT"), "RX 7800 XT")
        self.assertEqual(short_name("Intel(R) Arc(TM) A770 Graphics"), "Arc A770")
        self.assertEqual(short_name("Some Future GPU"), "외장 GPU")

    def test_list_parsing(self):
        out = ("Available devices:\n  Vulkan0: Intel(R) Graphics (18320 MiB, 17552 MiB free)\n"
               "  Vulkan1: NVIDIA GeForce RTX 5070 Laptop GPU (7944 MiB, 7176 MiB free)\n"
               "  Vulkan2: llvmpipe (LLVM 17.0.6, 256 bits) (1024 MiB, 1024 MiB free)\n")
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout=out, stderr="")):
            gpus = hardware.list_llama_gpus("llama-server.exe")
        self.assertEqual([(g.vulkan, g.discrete) for g in gpus], [("Vulkan0", False), ("Vulkan1", True)])


class FitDevicesTest(unittest.TestCase):
    """설정에 적힌 장치가 이 PC 에 없으면 쓸 수 있는 장치로 바꾼다."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        (self.dir / MT_GGUF).write_bytes(b"x")  # Gemma 4 GGUF 는 있다
        for p in (mock.patch.object(gpu_llm, "MODELS_DIR", self.dir),
                  mock.patch("app.config.MODELS_DIR", self.dir)):  # NPU 용 A.X 는 없다 (model_dir 이 빈 폴더를 본다)
            p.start()
            self.addCleanup(p.stop)

    def test_this_laptop_keeps_everything(self):
        hw = Hardware(npu=True, ov_gpus={"GPU.0": ("Intel(R) Graphics", False)},
                      gpus=[gpu("Intel(R) Graphics", 18000), gpu("NVIDIA GeForce RTX 5070 Laptop GPU", 7944, "Vulkan1")])
        cfg = Config()
        self.assertEqual(fit_devices(cfg, hw), [])
        self.assertEqual(hw.dgpu.short, "RTX 5070")

    def test_cpu_only_pc(self):
        cfg = Config()
        cfg.mt_device = "NVIDIA"
        notes = fit_devices(cfg, Hardware(ram_gb=16))
        # 요약은 번역과 같은 Gemma 4 엔진(CPU)에서: 이런 PC 에는 Qwen3-8B 를 받지 않는다
        self.assertEqual((cfg.stt_device, cfg.summary_device, cfg.diarize_device), ("CPU", "MT", "CPU"))
        self.assertEqual(cfg.mt_device_saver, "CPU_LLAMA")  # GPU 도 NPU 도 없으면 CPU 에서 Gemma 4
        self.assertEqual(cfg.mt_device, "CPU_LLAMA")
        self.assertTrue(notes)

    def test_amd_laptop_without_npu(self):
        hw = Hardware(gpus=[gpu("AMD Radeon 780M Graphics", 16000)])
        cfg = Config()
        fit_devices(cfg, hw)
        self.assertEqual(cfg.stt_device, "CPU")  # OpenVINO 는 AMD GPU 에서 느리다
        self.assertEqual(cfg.mt_device, "IGPU")  # 번역은 Vulkan 으로 AMD 내장 GPU
        self.assertEqual((cfg.summary_device, cfg.summary_device_fast), ("MT", "MT"))  # 요약도 그 GPU 의 Gemma 4
        self.assertIsNone(hw.dgpu)

    def test_mac_summary_on_apple_gpu(self):
        hw = Hardware(gpus=[Gpu("Apple M3 Pro", "MTL0", 12000, 12000, False)], os="darwin", arch="arm64")
        cfg = Config()
        with mock.patch.object(hardware, "metal_stt_ready", return_value=True):
            fit_devices(cfg, hw)
        self.assertEqual((cfg.stt_device, cfg.mt_device, cfg.summary_device), ("METAL", "IGPU", "MT"))

    def test_weak_igpu_desktop_keeps_saver_off_discrete(self):
        """약한 내장 GPU + 외장 GPU 데스크톱: 절전 모드는 그래도 외장 GPU 를 쓰지 않는다 (저절로 고르지 않음)."""
        hw = Hardware(gpus=[gpu("Intel(R) UHD Graphics 770", 16000), gpu("NVIDIA GeForce RTX 3060", 12288, "Vulkan1")])
        cfg = Config()
        fit_devices(cfg, hw)
        self.assertEqual((cfg.mt_device, cfg.mt_device_saver), ("IGPU", "IGPU"))

    def test_desktop_with_nvidia_only(self):
        hw = Hardware(gpus=[gpu("NVIDIA GeForce RTX 4060", 8188)])
        cfg = Config()
        fit_devices(cfg, hw)
        self.assertEqual(cfg.mt_device_saver, "CPU_LLAMA")  # 절전(외장 GPU 없이) = CPU
        cfg.mt_device = "NVIDIA"
        fit_devices(cfg, hw)
        self.assertEqual(cfg.mt_device, "NVIDIA")  # 고성능은 그대로 외장 GPU
        self.assertEqual(hw.dgpu.short, "RTX 4060")

    def test_small_gpu_is_not_used_for_translation(self):
        hw = Hardware(npu=True, gpus=[gpu("NVIDIA GeForce GTX 1650", 4096)])
        self.assertIsNone(hw.dgpu)  # 4GB 에는 번역 모델이 다 들어가지 않는다

    def test_intel_arc_desktop(self):
        hw = Hardware(ov_gpus={"GPU.0": ("Intel(R) Arc(TM) A770 Graphics", True)},
                      gpus=[gpu("Intel(R) Arc(TM) A770 Graphics", 16000)])
        cfg = Config()
        fit_devices(cfg, hw)
        self.assertEqual(cfg.stt_device, "GPU.0")  # Intel GPU 면 받아 적기는 OpenVINO
        self.assertEqual(hw.dgpu.short, "Arc A770")


if __name__ == "__main__":
    unittest.main()
