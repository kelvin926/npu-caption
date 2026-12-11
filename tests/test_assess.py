"""여러 PC (Intel, AMD, Apple, NVIDIA, AMD Radeon) 에서 사양을 읽고 판정하는지, 번역 엔진을 함께 쓰는지.
가짜 장치 목록, 가짜 운영체제 응답으로 확인한다.

  python -m unittest tests.test_assess -v
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import gpu_llm, hardware  # noqa: E402
from app.assess import assess, gpu_name, igpu_short  # noqa: E402
from app.config import Config  # noqa: E402
from app.hardware import Gpu, Hardware, apple_gpu_mb, igpu_tier, is_discrete, short_cpu  # noqa: E402


def card(name: str, mb: int) -> Gpu:
    return Gpu(name, "", mb, mb, is_discrete(name))


def pc(cpu: str, ram: float, *cards: Gpu, threads: int = 16, os: str = "win32", arch: str = "x64",
       npu: bool = False, ov: str = "") -> Hardware:
    return Hardware(npu=npu, ov_gpus={"GPU.0": (ov, False)} if ov else {}, ram_gb=ram, cpu=cpu, cards=list(cards),
                    os=os, arch=arch, threads=threads)


class NameTest(unittest.TestCase):
    def test_igpu_tiers(self):
        for name, tier in (("Intel(R) Arc(TM) Graphics", "strong"), ("Intel(R) Graphics", "strong"),
                           ("Intel(R) Iris(R) Xe Graphics", "ok"), ("Intel(R) UHD Graphics 770", "weak"),
                           ("AMD Radeon 780M Graphics", "strong"), ("AMD Radeon 890M Graphics", "strong"),
                           ("AMD Radeon(TM) 8060S Graphics", "strong"), ("AMD Radeon 680M", "ok"),
                           ("AMD Radeon(TM) Graphics", "weak"), ("AMD Radeon 610M", "weak"),
                           ("AMD Radeon Graphics (RADV PHOENIX)", "strong"), ("Apple M2", "strong"),
                           ("Qualcomm(R) Adreno(TM) X1-85 GPU", "weak")):
            self.assertEqual(igpu_tier(name), tier, name)

    def test_names(self):
        self.assertEqual(short_cpu("AMD Ryzen 7 7840HS w/ Radeon 780M Graphics"), "AMD Ryzen 7 7840HS")
        self.assertEqual(short_cpu("AMD Ryzen 7 5800X 8-Core Processor"), "AMD Ryzen 7 5800X")
        self.assertEqual(short_cpu("Intel(R) Core(TM) i5-12400 CPU @ 2.50GHz"), "Intel Core i5-12400")
        self.assertEqual(short_cpu("Intel(R) Core(TM) Ultra 7 356H"), "Intel Core Ultra 7 356H")
        self.assertEqual(gpu_name("Intel(R) Arc(TM) Graphics"), "Intel Arc Graphics")
        self.assertEqual(igpu_short("AMD Radeon 780M Graphics"), "Radeon 780M")
        self.assertEqual(igpu_short("Intel(R) Graphics"), "Intel Graphics")

    def test_apple_gpu_share(self):
        self.assertEqual(apple_gpu_mb(16) // 1024, 10)  # 약 2/3
        self.assertEqual(apple_gpu_mb(64) // 1024, 48)  # 64GB 이상은 3/4


class ProbeTest(unittest.TestCase):
    def test_windows_dxgi(self):
        # 같은 GPU 가 화면마다 여러 번, 소프트웨어 렌더러, 원격 화면은 뺀다. 내장 GPU 는 공유 메모리까지
        rows = [("Intel(R) Graphics", 0x8086, 128 << 20, 18323 << 20, 0, 1),
                ("NVIDIA GeForce RTX 5070 Laptop GPU", 0x10DE, 7944 << 20, 18323 << 20, 0, 2),
                ("Intel(R) Graphics", 0x8086, 128 << 20, 18323 << 20, 0, 3),
                ("Microsoft Basic Render Driver", 0x1414, 0, 18323 << 20, 2, 4),
                ("Microsoft Remote Display Adapter", 0x1414, 0, 0, 0, 5)]
        with mock.patch.object(hardware, "_dxgi_adapters", return_value=rows):
            cards = hardware._win_cards(32)
        self.assertEqual([(g.name, g.total_mb, g.discrete) for g in cards],
                         [("Intel(R) Graphics", 18451, False), ("NVIDIA GeForce RTX 5070 Laptop GPU", 7944, True)])

    def test_linux_sysfs(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        for n, vendor, vram, slot in (("card0", "0x1002", 0, "0000:c5:00.0"), ("card1", "0x1002", 16368 << 20,
                                                                                "0000:03:00.0")):
            dev = d / n / "device"
            dev.mkdir(parents=True)
            (dev / "vendor").write_text(vendor + "\n")
            (dev / "uevent").write_text(f"DRIVER=amdgpu\nPCI_SLOT_NAME={slot}\n")
            if vram:
                (dev / "mem_info_vram_total").write_text(str(vram))
        (d / "card1-DP-1").mkdir()  # 화면 단자는 건너뛴다
        names = {"0000:c5:00.0": "AMD Phoenix1", "0000:03:00.0": "AMD Navi 32 [Radeon RX 7700 XT / 7800 XT]"}
        with mock.patch.object(hardware, "_lspci_name", side_effect=lambda s: names[s]), \
                mock.patch.object(hardware, "_nvidia_smi", return_value=[]):
            cards = hardware._linux_cards(32, d)
        self.assertEqual([(g.name, g.discrete) for g in cards], [("AMD Phoenix1", False),
                                                                ("AMD Navi 32 [Radeon RX 7700 XT / 7800 XT]", True)])
        self.assertEqual(cards[0].total_mb, 16384)  # 내장 GPU 는 메모리 절반까지
        self.assertEqual(igpu_tier(cards[0].name), "strong")

    def test_apple_unified_memory(self):
        hw = Hardware(ram_gb=24, cpu="Apple M4 Pro", os="darwin", arch="arm64")
        cards = hardware.probe_cards(hw)
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0].name, "Apple M4 Pro")
        self.assertEqual(cards[0].total_mb, apple_gpu_mb(24))
        self.assertEqual(hardware.probe_cards(Hardware(ram_gb=16, os="darwin", arch="x64")), [])  # Intel Mac

    def test_describe_before_engine(self):
        hw = pc("AMD Ryzen 7 7840HS", 16, card("AMD Radeon 780M Graphics", 8000),
                card("NVIDIA GeForce RTX 4060 Laptop GPU", 8188))
        self.assertIn("외장 RTX 4060(7GB)", hw.describe())  # 번역 엔진을 받기 전에도 GPU 가 보인다
        self.assertIsNone(hw.dgpu)  # 장치 고르기는 엔진이 본 GPU 로만 (Vulkan 번호가 있어야)


class AssessTest(unittest.TestCase):
    def check(self, hw, level, rec):
        a = assess(hw)
        self.assertEqual((a.level, a.recommend), (level, rec), a.verdict)
        return a

    def test_intel_core_ultra_with_rtx(self):  # 이 PC
        a = self.check(pc("Intel Core Ultra 7 356H", 32, card("Intel(R) Graphics", 18451),
                          card("NVIDIA GeForce RTX 5070 Laptop GPU", 7944), npu=True, ov="Intel(R) Graphics"),
                       "good", "local")
        self.assertEqual(dict(a.plan)["받아 적기"], "Intel GPU")
        self.assertEqual(dict(a.plan)["번역"], "내장 GPU (Intel Graphics)\n고성능 모드: 외장 GPU (RTX 5070)")
        self.assertEqual(a.mt_device, "IGPU")  # 외장 GPU 는 고를 때만

    def test_amd_laptops(self):
        a = self.check(pc("AMD Ryzen 7 7840HS", 16, card("AMD Radeon 780M Graphics", 8000),
                          card("NVIDIA GeForce RTX 4060 Laptop GPU", 8188)), "ok", "local")
        self.assertEqual(dict(a.plan)["받아 적기"], "CPU")  # OpenVINO 는 AMD GPU 를 쓰지 못한다
        self.assertTrue(dict(a.plan)["요약"].startswith("번역과 같은 GPU"))
        a = self.check(pc("AMD Ryzen AI 9 HX 370", 32, card("AMD Radeon 890M Graphics", 16000), threads=24),
                       "ok", "local")
        self.assertTrue(any("AMD NPU" in r.value for r in a.rows))
        self.check(pc("AMD Ryzen 5 5500U", 16, card("AMD Radeon(TM) Graphics", 8000), threads=12), "slow", "cloud")

    def test_desktops(self):
        a = self.check(pc("AMD Ryzen 5 5600", 32, card("AMD Radeon RX 7800 XT", 16368), threads=12), "ok", "local")
        self.assertEqual(a.mt_device, "NVIDIA")  # 내장 GPU 가 없으면 외장 GPU (화면에 그렇게 보인다)
        self.assertEqual(dict(a.plan)["번역"], "외장 GPU (RX 7800 XT)\n절전 모드: CPU")
        a = self.check(pc("Intel Core i5-12400", 16, card("Intel(R) UHD Graphics 730", 8000),
                          card("NVIDIA GeForce RTX 3060", 12288), threads=12, ov="Intel(R) UHD Graphics 730"),
                       "ok", "local")
        self.assertEqual(a.mt_device, "NVIDIA")
        self.check(pc("Intel Core i5-8400", 16, card("NVIDIA GeForce GTX 1650", 4096), threads=6), "slow", "cloud")

    def test_low_end(self):
        self.check(pc("Intel Celeron N5105", 8, card("Intel(R) UHD Graphics", 4000), threads=4,
                      ov="Intel(R) UHD Graphics"), "slow", "cloud")
        a = self.check(pc("Intel Core i5-1135G7", 16, card("Intel(R) Iris(R) Xe Graphics", 8000), threads=8,
                          ov="Intel(R) Iris(R) Xe Graphics"), "ok", "local")
        self.assertIn("1초 남짓", a.verdict)

    def test_apple(self):
        m2 = pc("Apple M2", 8, card("Apple M2", apple_gpu_mb(8)), os="darwin", arch="arm64")
        a = self.check(m2, "slow", "cloud")
        self.assertIn("통합 메모리 8GB", a.verdict)
        self.assertEqual(dict(a.plan)["받아 적기"], "Apple GPU")
        pro = pc("Apple M3 Pro", 18, card("Apple M3 Pro", apple_gpu_mb(18)), os="darwin", arch="arm64")
        a = self.check(pro, "good", "local")
        self.assertEqual(a.rows[1].value, "통합 메모리 18GB (CPU 와 GPU 가 함께 씀)")

    def test_unsupported(self):
        a = self.check(pc("Intel Core i7-9750H", 16, os="darwin"), "no", "cloud")
        self.assertFalse(a.supported)
        a = self.check(pc("Snapdragon X Elite", 16, card("Qualcomm(R) Adreno(TM) X1-85 GPU", 8000), arch="arm64"),
                       "no", "cloud")
        self.assertIn("ARM", a.verdict)


class _FakeEngine:
    instances: list = []

    def __init__(self, cfg, on_status=None, device="", slots=1):
        self.device, self.slots, self.proc, self._closed, self.closed = device, slots, object(), False, 0
        self.lock = threading.Lock()
        self.fast, self.label, self.where = True, "Gemma 4", device
        self.calls = []
        _FakeEngine.instances.append(self)

    def chat(self, system, user, max_new_tokens=256, on_partial=None, should_stop=None, history=(), slot=None,
             lock=None, timeout=None):
        self.calls.append((slot, timeout, lock is self.lock))
        return "ok"

    def close(self):
        self.closed += 1
        self._closed = True


class SharedEngineTest(unittest.TestCase):
    def setUp(self):
        _FakeEngine.instances = []
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        for p in (mock.patch.object(gpu_llm, "GpuLLM", _FakeEngine), mock.patch.object(gpu_llm, "_engines", {}),
                  mock.patch.object(gpu_llm, "MODELS_DIR", self.dir)):
            p.start()
            self.addCleanup(p.stop)

    def test_translation_and_summary_share_one_engine(self):
        cfg = Config()
        cfg.summary_device_fast = "MT"
        mt = gpu_llm.acquire(cfg, "NVIDIA", role="mt")
        summ = gpu_llm.acquire(cfg, "NVIDIA", role="summary")
        self.assertEqual(len(_FakeEngine.instances), 1)  # 모델은 한 벌만
        eng = _FakeEngine.instances[0]
        self.assertEqual(eng.slots, 2)  # 요약을 함께 쓰도록 되어 있으면 슬롯 둘
        mt.chat("s", "u")
        summ.chat("s", "u")
        self.assertEqual(eng.calls[0][:2], (0, None))  # 번역 0번 슬롯, 짧은 시간 제한
        self.assertEqual(eng.calls[1][:2], (1, 180.0))  # 요약 1번 슬롯
        self.assertFalse(eng.calls[1][2])  # 슬롯마다 따로 잠가 번역이 요약을 기다리지 않는다
        from app.llm import release_llm

        release_llm(summ)  # 요약을 끄면 놓기만
        self.assertEqual(eng.closed, 0)
        release_llm(summ)  # 두 번 놓아도 한 번만 센다
        mt.close()  # 마지막이 놓으면 엔진을 끝낸다 (GPU 를 쉬게)
        self.assertEqual(eng.closed, 1)

    def test_translation_alone_uses_one_slot(self):
        cfg = Config()  # 이 PC: 요약은 NPU
        mt = gpu_llm.acquire(cfg, "IGPU")
        self.assertEqual(_FakeEngine.instances[0].slots, 1)
        mt.chat("s", "u")
        self.assertEqual(_FakeEngine.instances[0].calls[0][2], True)  # 엔진 하나의 잠금 그대로
        other = gpu_llm.acquire(cfg, "NVIDIA")
        self.assertEqual(len(_FakeEngine.instances), 2)  # 장치가 다르면 엔진도 따로
        mt.close()
        other.close()

    def test_dead_engine_is_replaced(self):
        cfg = Config()
        a = gpu_llm.acquire(cfg, "IGPU")
        a.engine._closed = True  # 죽어 내린 엔진은 다시 쓰지 않는다
        b = gpu_llm.acquire(cfg, "IGPU")
        self.assertIsNot(a.engine, b.engine)
        a.close()
        self.assertEqual(b.engine.closed, 0)
        b.close()

    def test_resolve_summary_device(self):
        self.assertEqual(gpu_llm.resolve_summary_device("NPU", "IGPU"), "NPU")
        self.assertEqual(gpu_llm.resolve_summary_device("MT", "NVIDIA"), "NVIDIA")
        self.assertEqual(gpu_llm.resolve_summary_device("mt", "CPU_LLAMA"), "CPU_LLAMA")
        with mock.patch("app.hardware.detect", return_value=Hardware(gpus=[Gpu("NVIDIA GeForce RTX 4060", "Vulkan0",
                                                                               8188, 8000, True)])):
            # Gemini Live 로 번역 중: 외장 GPU 는 저절로 고르지 않는다
            self.assertEqual(gpu_llm.resolve_summary_device("MT", "CLOUD"), "CPU_LLAMA")

    def test_summarizer_uses_translation_engine(self):
        from app.summarizer import Summarizer

        cfg = Config()
        cfg.mt_device = "IGPU"
        s = Summarizer(cfg, device="MT")
        self.assertEqual(s.device, "IGPU")
        self.assertTrue(getattr(s.llm, "shared_engine", False))
        self.assertEqual(s.llm.slot, 1)


if __name__ == "__main__":
    unittest.main()
