"""외장 GPU 번역 모델 고르기 테스트: Gemma 4 GGUF, 없으면 예전 A.X, MTP 머리 짝, 생각 블록 지우기, 설정 옮기기.

  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config as config_mod  # noqa: E402
from app import gpu_llm  # noqa: E402
from app.config import MT_GGUF, MT_GGUF_DRAFT, Config  # noqa: E402
from app.llm import strip_think  # noqa: E402


class GgufChoiceTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        patcher = mock.patch.object(gpu_llm, "MODELS_DIR", self.dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def touch(self, name: str) -> Path:
        p = self.dir / name
        p.write_bytes(b"x")
        return p

    def test_new_model_preferred_and_legacy_fallback(self):
        cfg = Config()
        self.touch(gpu_llm.LEGACY_GGUF)
        self.assertEqual(gpu_llm.gguf_path(cfg).name, gpu_llm.LEGACY_GGUF)  # Gemma 4 를 아직 안 받았으면 A.X
        self.touch(MT_GGUF)
        self.assertEqual(gpu_llm.gguf_path(cfg).name, MT_GGUF)

    def test_draft_only_with_matching_model(self):
        cfg = Config()
        model = self.touch(MT_GGUF)
        self.assertIsNone(gpu_llm.draft_path(cfg, model))  # MTP 파일이 없으면 끔
        self.touch(MT_GGUF_DRAFT)
        self.assertEqual(gpu_llm.draft_path(cfg, model).name, MT_GGUF_DRAFT)
        self.assertIsNone(gpu_llm.draft_path(cfg, self.touch(gpu_llm.LEGACY_GGUF)))  # A.X 와는 짝이 아니다
        cfg.mt_gguf_draft = ""
        self.assertIsNone(gpu_llm.draft_path(cfg, model))

    def test_labels(self):
        self.assertEqual(gpu_llm.model_label(Path(MT_GGUF)), "Gemma 4")
        self.assertEqual(gpu_llm.model_label(Path("gemma-4-12b-it-qat-q4_0.gguf")), "Gemma 4 12B")
        self.assertEqual(gpu_llm.model_label(Path(gpu_llm.LEGACY_GGUF)), "A.X")


class ThinkingTest(unittest.TestCase):
    def test_gemma_thought_channel_removed(self):
        self.assertEqual(strip_think("<|channel>thought 생각…<channel|>안녕하세요."), "안녕하세요.")
        self.assertEqual(strip_think("<|channel>thought Thinking Process: 1."), "")  # 아직 생각 중 (스트리밍)
        self.assertEqual(strip_think("<think>음</think>번역"), "번역")


class ChipShareTest(unittest.TestCase):
    """중간 결과를 늦출지는 번역과 인식이 같은 칩을 쓰는지로 정한다 (내장 GPU 끼리만)."""

    def test_same_chip(self):
        from types import SimpleNamespace

        from app.pipeline import Pipeline

        p = Pipeline.__new__(Pipeline)
        p.cfg = Config()
        p.cfg.stt_device = "GPU.0"
        for mt, shared in (("IGPU", True), ("GPU.0", True), ("NPU", False), ("NVIDIA", False)):
            p.translator = SimpleNamespace(device=mt)
            self.assertEqual(p._mt_shares_stt_chip(), shared, mt)


class ConfigMigrationTest(unittest.TestCase):
    def test_old_default_gguf_moves_to_gemma(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        path = d / "config.json"
        path.write_text(json.dumps({"config_version": 6, "mt_gguf": gpu_llm.LEGACY_GGUF}), encoding="utf-8")
        with mock.patch.object(config_mod, "CONFIG_PATH", path), \
                mock.patch.object(config_mod, "PROJECT_CONFIG", d / "none.json"):
            cfg = Config.load()
        self.assertEqual(cfg.mt_gguf, MT_GGUF)
        self.assertTrue(getattr(cfg, "migrated", False))

    def test_custom_gguf_kept(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        path = d / "config.json"
        path.write_text(json.dumps({"config_version": 6, "mt_gguf": "my-model.gguf"}), encoding="utf-8")
        with mock.patch.object(config_mod, "CONFIG_PATH", path), \
                mock.patch.object(config_mod, "PROJECT_CONFIG", d / "none.json"):
            cfg = Config.load()
        self.assertEqual(cfg.mt_gguf, "my-model.gguf")


if __name__ == "__main__":
    unittest.main()
