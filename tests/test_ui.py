"""화면 부품 테스트: 지난 기록 창(목록, 삭제), 노트 창 대기 상태, 요약 끄기, 자막 창 '● 기록 시작' 단추.

  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from app.config import Config  # noqa: E402
from app.session import Session  # noqa: E402

_app = QApplication.instance() or QApplication([])


class HistoryWindowTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.a = Session.new(root=self.root)
        self.a.title = "연구실 주간 회의"
        self.a.add_final(1, "Hello everyone.", "en", 0.0, 1.0)
        self.a.add_translation(1, "안녕하세요 여러분.")
        self.a.save_meta()
        self.b = Session.new(root=self.root)
        self.b.title = "세미나"
        self.b.save_meta()
        p = mock.patch("app.history.SESSIONS_DIR", self.root)
        p.start()
        self.addCleanup(p.stop)
        from app.history import HistoryWindow

        self.w = HistoryWindow()
        self.addCleanup(self.w.deleteLater)

    def test_lists_sessions_newest_first_and_filters(self):
        self.w.refresh()
        self.assertEqual(self.w.list_table.rowCount(), 2)
        self.assertIn("세미나", self.w.list_table.item(0, 1).text())  # 나중에 만든 것이 위
        self.assertEqual(self.w.list_table.item(1, 3).text(), "1")  # 문장 수
        self.assertTrue(self.w.btn_open_s.isEnabled())  # 맨 위 기록을 골라 둔다
        self.w.filter.setText("연구실")
        self.assertEqual(self.w.list_table.rowCount(), 1)

    def test_delete_moves_selected_and_protects_live_session(self):
        removed = []

        def fake_bin(folders):  # 진짜 휴지통 대신 지우기만
            for f in folders:
                removed.append(f)
                shutil.rmtree(f)
            return []

        self.w.why_keep = lambda f: "기록 중" if f == self.b.folder else ""
        released = []
        self.w.release = released.extend
        deleted = []
        self.w.deleted.connect(deleted.extend)
        self.w.refresh()
        self.w.list_table.selectAll()
        with mock.patch("app.history.move_to_recycle_bin", fake_bin), \
                mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.w._delete_selected()
        self.assertEqual(removed, [self.a.folder])  # 기록 중인 것은 남긴다
        self.assertEqual(released, [self.a.folder])  # 지우기 전에 열린 창, 재생 정리
        self.assertEqual(deleted, [self.a.folder])
        self.assertEqual(self.w.list_table.rowCount(), 1)

    def test_search_tab_finds_translation(self):
        self.w.query.setText("여러분")
        self.w.search()
        self.assertEqual(len(self.w._rows), 1)
        self.assertEqual(self.w._rows[0]["folder"], self.a.folder)


class DisplayRowsTest(unittest.TestCase):
    def test_merged_fragment_shown_with_its_sentence(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        s = Session.new(root=root)
        s.add_final(11, "Then by doing so, we get the global context of", "en", 47.0, 50.0)
        s.add_final(13, "the region.", "en", 55.0, 56.0)
        s.merge([11], 13)
        s.add_translation(13, "그렇게 하면 지역의 전체 맥락을 얻습니다.")
        rows = s.display_rows()
        self.assertEqual(len(rows), 1)  # 앞 조각이 따로 (번역 없이) 보이지 않는다
        t0, text, e = rows[0]
        self.assertEqual(t0, 47.0)
        self.assertEqual(text, "Then by doing so, we get the global context of the region.")
        self.assertEqual(e.ko, "그렇게 하면 지역의 전체 맥락을 얻습니다.")


class PanelIdleTest(unittest.TestCase):
    def test_idle_locks_memo_and_summary_toggle(self):
        from app.panel import NotePanel

        p = NotePanel(None, "idle")
        self.addCleanup(p.deleteLater)
        self.assertTrue(p.memo.isReadOnly())  # 기록 전 메모는 받을 곳이 없다
        self.assertTrue(p.btn_new.isVisible() or not p.isVisible())
        self.assertEqual(p.btn_new.text(), "● 기록 시작")
        wanted = []
        p.summary_toggled.connect(wanted.append)
        p.set_summary_enabled(False)
        self.assertEqual(p.tabs.tabText(NotePanel.TAB_SUMMARY), "요약 (꺼짐)")
        self.assertEqual(p.btn_sum_onoff.text(), "요약 켜기")
        p.btn_sum_onoff.click()
        self.assertEqual(wanted, [True])
        p.set_summary_enabled(True, loading=True)
        self.assertFalse(p.btn_sum_onoff.isEnabled())
        s = Session.new(root=Path(tempfile.mkdtemp()))
        self.addCleanup(shutil.rmtree, s.folder.parent, True)
        p.set_session(s)
        p.set_mode("live")
        self.assertFalse(p.memo.isReadOnly())


class KoreanMeetingTest(unittest.TestCase):
    """한국어 회의(영어 80%, 한국어 20% 중 20%): 번역이 없으니 한국어 원문이 번역과 같은 크기의 주인공."""

    def test_korean_line_is_main_text(self):
        from app.panel import TEXT, _log_row, is_korean

        self.assertTrue(is_korean("다음 주까지 시나리오 3개를 더 만들겠습니다."))
        self.assertTrue(is_korean("LiDAR 정확도", "ko"))
        self.assertFalse(is_korean("We have two different views."))
        row = _log_row(10.0, "", "질문 있으시면 말씀해 주세요.", "", native=True)
        self.assertIn(f"color:{TEXT};font-size:15px", row)
        foreign = _log_row(10.0, "", "Any questions?", "")  # 번역 전 외국어 원문은 작게
        self.assertNotIn("font-size:15px", foreign)

    def test_console_language_cell_and_menu(self):
        from PySide6.QtWidgets import QMenu

        from app.panel import NotePanel

        p = NotePanel(None, "idle")
        self.addCleanup(p.deleteLater)
        menu = QMenu()
        p.set_console_menus(None, None, menu)
        self.assertIs(p.btn_lang.menu(), menu)
        p.set_console("PC 소리", "쉼, 한국어 회의", language="한국어, 받아 적기만")
        self.assertIn("한국어, 받아 적기만", p.btn_lang.text())

    def test_overlay_shows_korean_partial_in_target_mode(self):
        from app.overlay import CaptionOverlay

        cfg = Config()
        cfg.overlay_mode = "target"  # 번역만: 외국어 미완성 문장은 '…' 지만 한국어는 그대로 보여야 한다
        o = CaptionOverlay(cfg)
        self.addCleanup(o.deleteLater)
        o.on_partial(1, "오늘 실험 결과부터", 0.0)
        row = o.rows[1]
        fonts = {"tgt": "T", "src": "S", "src_i": "I"}
        colors = {"tgt": "c1", "tgt_pending": "c2", "src": "c3", "src_partial": "c4"}
        self.assertEqual(o._blocks(row, fonts, colors)[0][2], "오늘 실험 결과부터")


class LiveOnlyAndRestartTest(unittest.TestCase):
    """'자막만'(녹음, 저장 안 함), '새 녹음' 단추가 상태마다 알맞게 보이는지."""

    def test_panel_buttons_per_mode(self):
        from app.panel import NotePanel

        p = NotePanel(None, "idle")
        self.addCleanup(p.deleteLater)
        p.show()
        self.addCleanup(p.hide)
        self.assertTrue(p.btn_live_only.isVisible())  # 기록 전: '● 기록 시작' 옆에 '자막만'
        self.assertFalse(p.btn_restart.isVisible())
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        p.set_session(Session.new(root=root))
        p.set_mode("live")  # 보통 기록
        self.assertTrue(p.btn_restart.isVisible())
        self.assertFalse(p.btn_live_only.isVisible())
        self.assertEqual(p.btn_end.text(), "기록 종료")
        self.assertFalse(p.memo.isReadOnly())
        p.live_only = True  # 자막만: 새 녹음 없음, '끝내기', 메모, 요약 탭 잠금
        p.set_mode("live")
        self.assertFalse(p.btn_restart.isVisible())
        self.assertEqual(p.btn_end.text(), "끝내기")
        self.assertTrue(p.memo.isReadOnly())
        self.assertFalse(p.tabs.isTabEnabled(NotePanel.TAB_SUMMARY))
        p.set_paused(False)
        self.assertIn("자막만", p.rec.text())
        p.clear_session()  # 끝내면 빈 화면, 다음 기록은 보통 기록으로
        self.assertFalse(p.live_only)
        self.assertTrue(p.tabs.isTabEnabled(NotePanel.TAB_SUMMARY))
        self.assertIsNone(p.session)

    def test_overlay_offers_live_only_and_labels_it(self):
        from app.overlay import CaptionOverlay

        o = CaptionOverlay(Config())
        self.addCleanup(o.deleteLater)
        got = []
        o.live_requested.connect(lambda: got.append("live"))
        o.set_idle(True)
        o._press_button("live")
        self.assertEqual(got, ["live"])


class OverlayNoTopGapTest(unittest.TestCase):
    """창 높이에 다 들어가지 않는 맨 위 문장도 잘린 채 보여서, 위에 빈 여백이 남지 않는지."""

    def test_partial_top_row_fills_space(self):
        from app.overlay import CaptionOverlay

        o = CaptionOverlay(Config())
        self.addCleanup(o.deleteLater)
        for i in range(1, 13):
            o.on_final(i, f"Sentence number {i} is long enough to wrap when the window is narrow. " * 2, "en",
                       i * 5.0, i * 5.0 + 4, "other", True)
            o.on_translation(i, f"{i}번째 문장은 창이 좁으면 여러 줄로 나뉠 만큼 깁니다. " * 2, True)
        o.set_idle(False)
        for w, h in ((700, 230), (900, 330), (1300, 430)):
            o.resize(w, h)
            o.grab()
            body = o._body_rect()
            tops = [rect.top() for rect, _ in o._row_rects]
            self.assertTrue(tops, (w, h))
            # 맨 위에 그린 문장이 본문 위 끝에 닿거나 넘어야 한다 (빈 여백 없음)
            self.assertLessEqual(min(tops), body.top() + o._gap_rows(), (w, h))
            self.assertEqual(o._row_rects[0][1], 12)  # 최신 문장은 맨 아래 그대로


class OverlayStartButtonTest(unittest.TestCase):
    def test_start_button_only_while_idle(self):
        from app.overlay import CaptionOverlay

        ov = CaptionOverlay(Config())
        self.addCleanup(ov.deleteLater)
        ov.resize(700, 200)
        hits = []
        ov.start_requested.connect(lambda: hits.append(1))
        ov.set_idle(True)
        ov.grab()
        self.assertIn("start", [b[0] for b in ov._buttons])
        ov._press_button("start")
        self.assertEqual(hits, [1])
        ov.set_idle(False)
        ov.grab()
        self.assertNotIn("start", [b[0] for b in ov._buttons])


if __name__ == "__main__":
    unittest.main()
