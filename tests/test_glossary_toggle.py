"""용어집 쓰기 켜기/끄기 (기본 끔): 끄면 적어 둔 용어가 받아 적기, 번역, 요약 어디에도 넘어가지 않는다.

  python -m unittest tests.test_glossary_toggle -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Config  # noqa: E402
from app.glossary import Glossary  # noqa: E402


def _glossary(enabled: bool) -> Glossary:
    d = Path(tempfile.mkdtemp())
    p = d / "glossary.txt"
    p.write_text("LiDAR = 라이다\nSimLingo\n", encoding="utf-8")
    return Glossary(p, enabled=enabled)


class GlossaryToggleTest(unittest.TestCase):
    def test_default_is_off(self):
        self.assertFalse(Config().glossary_enabled)

    def test_off_means_nothing_is_used(self):
        g = _glossary(False)
        self.assertEqual(len(g.terms), 2)  # 적어 둔 내용은 남는다
        self.assertFalse(g)  # 받아 적기, 번역, 요약은 모두 bool(glossary) 로 판단한다

        from app.translator import Translator

        t = Translator.__new__(Translator)
        t.glossary = g
        self.assertEqual(t._glossary_block("The LiDAR sees it"), "")

        from app.stt import SpeechRecognizer

        s = SpeechRecognizer.__new__(SpeechRecognizer)
        s.glossary = g
        self.assertEqual(s._prompt("we talked about", hint=True), "we talked about")

    def test_on_uses_terms(self):
        g = _glossary(True)
        self.assertTrue(g)
        from app.translator import Translator

        t = Translator.__new__(Translator)
        t.glossary = g
        self.assertIn("LiDAR = 라이다", t._glossary_block("The LiDAR sees it"))

        from app.stt import SpeechRecognizer

        s = SpeechRecognizer.__new__(SpeechRecognizer)
        s.glossary = g
        self.assertIn("SimLingo", s._prompt("", hint=True))

    def test_settings_checkbox(self):
        from PySide6.QtWidgets import QApplication

        QApplication.instance() or QApplication([])
        from app import cloud
        from app.settings_dialog import SettingsDialog

        cfg = Config()
        with mock.patch.object(cloud, "key_source", return_value=""), mock.patch.object(cloud, "get_key", return_value=""):
            dlg = SettingsDialog(cfg, _glossary(False))
        self.assertFalse(dlg.gloss_on.isChecked())
        dlg.gloss_on.setChecked(True)
        self.assertTrue(dlg.result_config().glossary_enabled)
        dlg.deleteLater()


if __name__ == "__main__":
    unittest.main()
