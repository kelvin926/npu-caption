"""처음 화면 테스트 (app/welcome.py): 모델이 있는지, 권장, 고른 뒤의 설정, 키 확인, 모델 받기, 설정 이전.

  python -m unittest tests.test_welcome -v
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtWidgets import QApplication  # noqa: E402

from app import welcome as W  # noqa: E402
from app.config import Config  # noqa: E402
from app.hardware import Gpu, Hardware  # noqa: E402


def PC(**kw) -> Hardware:
    """Windows x64 PC (시험이 macOS, Linux 기계에서 돌아도 같은 판정이 나오게)."""
    kw.setdefault("os", "win32")
    kw.setdefault("arch", "x64")
    return Hardware(**kw)

_app = QApplication.instance() or QApplication([])

KEY = "AQ.Ab8RN6Kexampleexampleexample0123"  # 모양만 키 (진짜 키가 아니다)


def wait(cond, timeout=10.0):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        _app.processEvents()
        time.sleep(0.02)
    _app.processEvents()
    return cond()


class FakeModels:
    """모델 폴더를 임시 폴더로 바꿔 둔다."""

    def __init__(self, case: unittest.TestCase):
        self.root = Path(tempfile.mkdtemp())
        case.addCleanup(shutil.rmtree, self.root, True)
        self.models = self.root / "models"
        self.models.mkdir()
        self.vad = self.models / "silero_vad.onnx"
        self.server = self.root / "llama" / "llama-server.exe"
        self.gguf = self.models / "gemma.gguf"
        for target, value in (("app.welcome.MODELS_DIR", self.models), ("app.welcome.VAD_PATH", self.vad),
                              ("app.welcome.PENDING", self.models / ".setup-pending"),
                              ("app.welcome.model_dir", lambda name: self.models / name),
                              ("app.gpu_llm.SERVER_EXE", self.server),
                              ("app.gpu_llm.gguf_path", lambda cfg: self.gguf)):
            p = mock.patch(target, value)
            p.start()
            case.addCleanup(p.stop)

    def fill(self, cfg: Config) -> None:
        self.vad.write_bytes(b"x")
        d = self.models / cfg.stt_model
        d.mkdir(parents=True, exist_ok=True)
        (d / "openvino_encoder_model.xml").write_text("x")
        self.server.parent.mkdir(parents=True, exist_ok=True)
        self.server.write_bytes(b"x")
        self.gguf.write_bytes(b"x")


class HelperTest(unittest.TestCase):
    def test_local_missing(self):
        fm = FakeModels(self)
        cfg = Config()
        missing = W.local_missing(cfg)
        self.assertEqual(len(missing), 3)  # 소리 구간, 받아 적기, 번역
        fm.fill(cfg)
        self.assertEqual(W.local_missing(cfg), [])
        (fm.models / ".setup-pending").write_text("x")  # 받다가 멈춤: 다 받지 못한 것으로
        self.assertEqual(W.local_missing(cfg), ["지난번에 다 받지 못한 모델"])
        (fm.models / ".setup-pending").unlink()
        cfg.mt_device = "CLOUD"  # 클라우드 API 로 번역하면 번역 모델은 없어도 된다
        fm.gguf.unlink()
        self.assertEqual(W.local_missing(cfg), [])

    def test_estimate(self):
        self.assertEqual(W.download_estimate(PC()), (6.0, 6.0))
        get, keep = W.download_estimate(PC(npu=True))
        self.assertGreater(get, keep)  # A.X 원본을 받아 줄인다
        self.assertAlmostEqual(keep, 6.0 + 4.5 + 3.8)

    def test_recommend(self):
        self.assertEqual(W.recommend(PC(ram_gb=8))[0], "cloud")
        self.assertEqual(W.recommend(Hardware(ram_gb=32, os="win32", arch="x64"))[0], "cloud")  # GPU, NPU 가 없는 PC
        arc = Gpu("Intel(R) Arc(TM) Graphics", "", 16000, 16000, False)
        strong = PC(npu=True, ov_gpus={"GPU.0": (arc.name, False)}, ram_gb=32, cards=[arc])
        self.assertEqual(W.recommend(strong)[0], "local")
        # 번역 엔진을 받기 전 (운영체제가 알려 준 GPU 만): 외장 GPU 로 번역, 받아 적기는 CPU
        rtx = PC(ram_gb=32, threads=16, cards=[Gpu("NVIDIA GeForce RTX 3060", "", 12288, 12288, True)])
        self.assertEqual(W.recommend(rtx)[0], "local")
        self.assertEqual(W.recommend(PC(npu=True, ram_gb=8))[0], "cloud")  # 메모리가 모자라면 클라우드
        self.assertEqual(W.recommend(Hardware(ram_gb=16, os="darwin", arch="x64"))[0], "cloud")  # Intel Mac

    def test_clean_key(self):
        self.assertEqual(W.clean_key(f"  {KEY}\n"), KEY)
        self.assertEqual(W.clean_key(f'"{KEY}"'), KEY)
        self.assertEqual(W.clean_key(f"GEMINI_API_KEY={KEY}"), KEY)
        self.assertEqual(W.clean_key(""), "")

    def test_apply_choice_starts_on_discrete_gpu_only_when_shown(self):
        from app.assess import assess

        FakeModels(self)
        desk = PC(ram_gb=32, threads=16, cards=[Gpu("NVIDIA GeForce RTX 4060", "", 8188, 8188, True)])
        cfg = Config()
        W.apply_choice(cfg, "local", assess(desk))  # 내장 GPU 가 없는 데스크톱: 화면에 보인 대로 외장 GPU
        self.assertEqual(cfg.mt_device, "NVIDIA")
        laptop = PC(ram_gb=32, threads=16, cards=[Gpu("AMD Radeon 780M Graphics", "", 16000, 16000, False),
                                                       Gpu("NVIDIA GeForce RTX 4060 Laptop GPU", "", 8188, 8188, True)])
        cfg = Config()
        W.apply_choice(cfg, "local", assess(laptop))  # 쓸 만한 내장 GPU 가 있으면 외장 GPU 는 고를 때만
        self.assertEqual(cfg.mt_device, Config().mt_device)

    def test_apply_choice(self):
        fm = FakeModels(self)
        cfg = Config()
        W.apply_choice(cfg, "cloud")  # 설치 직후 (모델 없음): 요약도 Gemini 로
        self.assertTrue(cfg.cloud_live and cfg.cloud_consent and cfg.setup_done)
        self.assertEqual((cfg.summary_device, cfg.cloud_summary_provider, cfg.summary_device_fast),
                         ("CLOUD", "gemini", ""))
        cfg.mt_device = "CLOUD"
        W.apply_choice(cfg, "local")  # 이 PC 를 고르면 아무것도 밖으로 보내지 않는다
        base = Config()
        self.assertFalse(cfg.cloud_live)
        self.assertEqual((cfg.mt_device, cfg.summary_device, cfg.summary_device_fast),
                         (base.mt_device, base.summary_device, base.summary_device_fast))
        cfg2 = Config()
        fm.fill(cfg2)
        W.apply_choice(cfg2, "cloud")  # 이 PC 에 모델이 있으면 요약은 이 PC 그대로
        self.assertEqual(cfg2.summary_device, base.summary_device)

    def test_explain_error(self):
        from app.cloud_live import explain_error

        self.assertTrue(explain_error(Exception("1008 None. API key not valid. Please pass a valid API key."))
                        .startswith("키가 맞지 않습니다"))
        self.assertIn("한도", explain_error(Exception("429 RESOURCE_EXHAUSTED")))
        self.assertIn("인터넷", explain_error(Exception("[Errno 11001] getaddrinfo failed")))
        self.assertIn("Google", explain_error(TimeoutError()))
        self.assertTrue(explain_error(Exception("something else")).startswith("연결하지 못했습니다"))

    def test_config_migration(self):
        from app import config as C

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            old = (C.CONFIG_PATH, C.PROJECT_CONFIG)
            C.CONFIG_PATH, C.PROJECT_CONFIG = path, Path(d) / "none.json"
            try:
                self.assertFalse(C.Config.load().setup_done)  # 처음 설치: 처음 화면을 띄운다
                path.write_text(json.dumps({"config_version": 9}), encoding="utf-8")
                self.assertTrue(C.Config.load().setup_done)  # 이미 쓰던 사람: 고른 것으로
                path.write_text(json.dumps({"config_version": C.CONFIG_VERSION}), encoding="utf-8")
                self.assertFalse(C.Config.load().setup_done)
            finally:
                C.CONFIG_PATH, C.PROJECT_CONFIG = old


class DialogTest(unittest.TestCase):
    def setUp(self):
        self.fm = FakeModels(self)
        self.cfg = Config()
        self.cfg.save = mock.Mock()
        self.saved: dict[str, str] = {}
        for target, value in (("app.cloud.get_key", lambda name: ""),
                              ("app.cloud.set_key", lambda name, key: self.saved.__setitem__(name, key))):
            p = mock.patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def make(self, **kw):
        d = W.WelcomeDialog(self.cfg, hw=kw.pop("hw", PC(ram_gb=8)), **kw)
        self.addCleanup(d.deleteLater)
        return d

    def test_starts_on_recommended(self):
        d = self.make()
        self.assertEqual(d.choice_view, "cloud")  # 메모리 8GB: 클라우드 권장
        self.assertEqual(d.card_cloud.tag.text(), "이 PC 에 권장")
        self.assertFalse(d.btn_go.isEnabled())  # 키가 없으면 시작할 수 없다
        d._pick("local")
        self.assertTrue(d.btn_go.text().startswith("모델 받기"))
        self.assertTrue(d.btn_go.isEnabled())
        self.assertEqual(self.make(reason="models").choice_view, "local")

    def test_spec_rows_and_unsupported_pc(self):
        d = self.make(hw=Hardware(ram_gb=16, os="darwin", arch="x64", cpu="Intel Core i7-9750H"))
        self.assertEqual(d.assessment.level, "no")
        self.assertFalse(d.card_local.isEnabled())  # Intel Mac: 이 PC 엔진은 못 쓴다
        self.assertEqual(d.card_local.tag.text(), "이 PC 는 지원 안 함")
        d._pick("local")
        self.assertEqual(d.choice_view, "cloud")
        mac = Hardware(ram_gb=18, os="darwin", arch="arm64", cpu="Apple M3 Pro",
                       cards=[Gpu("Apple M3 Pro", "", 12000, 12000, False)])
        d = self.make(hw=mac, reason="models")
        self.assertEqual(d.assessment.level, "good")
        texts = [w.text() for w in d.findChildren(W.QLabel)]
        self.assertTrue(any("통합 메모리 18GB" in t for t in texts))
        self.assertIn("받아 적기", texts)  # 작업마다 맡을 장치 (이 PC 에서 고를 때 보이는 칸)
        self.assertIn("Apple GPU", texts)

    def test_good_key(self):
        d = self.make()
        with mock.patch("app.cloud_live.probe_key", return_value=None) as probe:
            d.key_edit.setText(KEY)
            self.assertTrue(wait(lambda: d._key_state == "ok"))
            probe.assert_called_once()
            self.assertEqual(probe.call_args[0][0], KEY)
        self.assertTrue(d.btn_go.isEnabled())
        d._go()
        self.assertEqual(self.saved, {"gemini": KEY})
        self.assertEqual(d.choice, "cloud")
        self.assertTrue(self.cfg.cloud_live and self.cfg.setup_done)
        self.cfg.save.assert_called_once()

    def test_bad_key(self):
        d = self.make()
        err = Exception("1007 None. API key not valid. Please pass a valid API key.")
        with mock.patch("app.cloud_live.probe_key", side_effect=err):
            d.key_edit.setText(KEY)
            self.assertTrue(wait(lambda: d._key_state == "bad"))
        self.assertIn("키가 맞지 않습니다", d.key_state.text())
        self.assertFalse(d.btn_go.isEnabled())

    def test_network_error_still_starts(self):
        d = self.make()
        with mock.patch("app.cloud_live.probe_key", side_effect=Exception("getaddrinfo failed")):
            d.key_edit.setText(KEY)
            self.assertTrue(wait(lambda: d._key_state == "warn"))
        self.assertTrue(d.btn_go.isEnabled())  # 인터넷이 잠깐 안 될 수도: 키는 저장해 두고 시작

    def test_key_shape(self):
        d = self.make()
        with mock.patch("app.cloud_live.probe_key") as probe:
            d.key_edit.setText("AQ.short")
            self.assertIn("짧습니다", d.key_state.text())
            d.key_edit.setText("AQ.Ab8RN6 Kexampleexampleexample0123")
            self.assertIn("빈칸", d.key_state.text())
            self.assertFalse(d.btn_go.isEnabled())
            wait(lambda: False, 0.8)
            probe.assert_not_called()

    def test_local_ready(self):
        self.fm.fill(self.cfg)
        self.cfg.cloud_live = True
        d = self.make(reason="menu")
        d._pick("local")
        self.assertEqual(d.btn_go.text(), "시작하기")
        d._go()
        self.assertEqual(d.choice, "local")
        self.assertFalse(self.cfg.cloud_live)


class DownloaderTest(unittest.TestCase):
    def setUp(self):
        self.fm = FakeModels(self)
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)

    def script(self, name: str, body: str) -> str:
        p = self.dir / name
        p.write_text(body, encoding="utf-8")
        return str(p)

    def run_steps(self, steps):
        bus = W._Bus()
        lines, done = [], []
        bus.line.connect(lines.append)
        bus.finished.connect(lambda ok, why: done.append((ok, why)))
        dl = W.Downloader(bus, steps=steps, python=sys.executable)
        dl.start()
        self.assertTrue((self.fm.models / ".setup-pending").exists())
        self.assertTrue(wait(lambda: bool(done), 30))
        return dl, lines, done[0]

    def test_success(self):
        a = self.script("a.py", "import sys\nprint('받는 중 1/2')\nsys.stdout.write('10%\\r50%\\r100%\\n')\n")
        b = self.script("b.py", "print('끝')\n")
        _, lines, (ok, why) = self.run_steps([("첫째", [a]), ("둘째", [b])])
        self.assertTrue(ok, why)
        self.assertIn("[첫째]", lines)
        self.assertIn("받는 중 1/2", lines)
        self.assertIn("끝", lines)
        self.assertFalse((self.fm.models / ".setup-pending").exists())

    def test_failure_keeps_marker(self):
        a = self.script("a.py", "import sys\nprint('인터넷 연결 오류')\nsys.exit(3)\n")
        b = self.script("b.py", "print('여기까지 오면 안 된다')\n")
        _, lines, (ok, why) = self.run_steps([("첫째", [a]), ("둘째", [b])])
        self.assertFalse(ok)
        self.assertIn("인터넷 연결 오류", why)
        self.assertNotIn("[둘째]", lines)
        self.assertTrue((self.fm.models / ".setup-pending").exists())  # 다음에 처음 화면을 다시 띄운다

    def test_stop(self):
        a = self.script("a.py", "import time\nprint('시작', flush=True)\ntime.sleep(60)\n")
        bus = W._Bus()
        done, lines = [], []
        bus.line.connect(lines.append)
        bus.finished.connect(lambda ok, why: done.append((ok, why)))
        dl = W.Downloader(bus, steps=[("첫째", [a])], python=sys.executable)
        dl.start()
        self.assertTrue(wait(lambda: "시작" in lines, 15))
        t = time.time()
        dl.stop()
        self.assertTrue(wait(lambda: bool(done), 15))
        self.assertLess(time.time() - t, 10)
        self.assertFalse(done[0][0])
        self.assertIn("멈췄습니다", done[0][1])


if __name__ == "__main__":
    unittest.main()
