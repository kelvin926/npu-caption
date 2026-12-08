"""노트 창: 실시간 요약 · 전체 기록 · 타임스탬프 메모 · 녹음 재생.

mode
  "idle"   : 프로그램을 켜고 아직 기록을 시작하지 않음 ('● 기록 시작' 버튼)
  "live"   : 지금 기록 중인 세션
  "ended"  : 방금 끝난 세션 (새 기록 시작 버튼)
  "review" : 지난 기록 열어 보기
"""
from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QGuiApplication, QKeySequence, QShortcut, QTextBlockFormat, QTextCursor
from PySide6.QtWidgets import (
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMenu, QPushButton, QSplitter, QTabWidget, QTextBrowser,
    QToolButton, QVBoxLayout, QWidget,
)

from .memo_edit import MemoEdit
from .session import Session, fmt_ts, person_color, person_label

STYLE = """
QWidget#NotePanel { background: #12151b; }
QWidget { color: #d7dce4; font-family: 'Malgun Gothic'; font-size: 13px; }
QLabel#Clock { font-size: 18px; font-weight: 600; color: #ffffff; }
QLabel#Rec { color: #ff5f56; font-size: 13px; font-weight: 700; }
QLabel#Muted { color: #8a93a3; font-size: 12px; }
QLabel#Engines { color: #6f7a8c; font-size: 11px; }
QLabel#SectionTitle { color: #aeb7c6; font-size: 12px; font-weight: 700; letter-spacing: 0.5px; }
QLineEdit#Title { background: transparent; border: none; color: #ffffff; font-size: 15px; font-weight: 600; padding: 0; }
QLineEdit#Title:focus { border-bottom: 1px solid #3b82f6; }
QPushButton, QToolButton { background: #1f2430; border: 1px solid #2c3342; border-radius: 6px; padding: 5px 10px; color: #e6e9ef; }
QPushButton:hover, QToolButton:hover { background: #283042; }
QPushButton:disabled { color: #5b6372; }
QPushButton#Primary { background: #2563eb; border-color: #2563eb; color: white; }
QPushButton#Primary:hover { background: #3b74f0; }
QPushButton#Primary:disabled { background: #1c2a4a; border-color: #1c2a4a; color: #6b7a99; }
QPushButton#Danger { background: #3a1f24; border-color: #5a2a31; color: #ffb4ab; }
QToolButton::menu-indicator { image: none; }
QTabWidget::pane { border: none; }
QTabBar::tab { background: transparent; color: #8a93a3; padding: 6px 12px; border: none; font-weight: 600; }
QTabBar::tab:selected { color: #ffffff; border-bottom: 2px solid #3b82f6; }
QTextBrowser, QPlainTextEdit { background: #171b22; border: 1px solid #232a36; border-radius: 8px; padding: 6px;
    selection-background-color: #2b4a85; }
QSplitter::handle { background: #12151b; height: 8px; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { background: #1f2430; border: 1px solid #2c3342; border-radius: 6px;
    padding: 5px 8px; color: #e6e9ef; selection-background-color: #2b4a85; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus { border-color: #3b82f6; }
QComboBox::drop-down { border: none; background: transparent; width: 20px; }
QComboBox QAbstractItemView { background: #1b2029; border: 1px solid #2c3342; selection-background-color: #2b4a85; }
QLineEdit#Title { background: transparent; border: none; border-radius: 0; color: #ffffff; font-size: 15px;
    font-weight: 600; padding: 0; }
QMenu { background: #1b2029; border: 1px solid #2c3342; padding: 4px; }
QMenu::item { padding: 6px 22px 6px 14px; border-radius: 4px; }
QMenu::item:selected { background: #2b4a85; }
QMenu::separator { height: 1px; background: #2c3342; margin: 4px 8px; }
QWidget#PlayerBar { background: #1a2333; border: 1px solid #2a3a57; border-radius: 8px; }
"""

_TS_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]")


def _ts_to_sec(m: re.Match) -> float:
    a, b, c = m.group(1), m.group(2), m.group(3)
    return int(a) * 3600 + int(b) * 60 + int(c) if c else int(a) * 60 + int(b)


def _link_timestamps_md(md: str) -> str:
    """요약 속 [mm:ss] 를 누를 수 있는 링크로."""
    return _TS_RE.sub(lambda m: f"[{m.group(0)[1:-1]}](t:{_ts_to_sec(m)})", md)


def _tidy_markdown(doc) -> None:
    """마크다운 요약 다듬기: 제목 위아래 여백, 글머리표 들여쓰기 줄이기, 한글 줄 간격 넉넉히."""
    doc.setIndentWidth(14)
    block = doc.begin()
    first = True
    while block.isValid():
        cur = QTextCursor(block)
        fmt = block.blockFormat()
        if fmt.headingLevel() > 0:
            fmt.setTopMargin(0 if first else 14)
            fmt.setBottomMargin(4)
        else:
            fmt.setLineHeight(140, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
            fmt.setBottomMargin(5)
        cur.setBlockFormat(fmt)
        first = False
        block = block.next()


class NotePanel(QWidget):
    play_requested = Signal(float)
    stop_requested = Signal()
    summarize_requested = Signal()
    summary_toggled = Signal(bool)  # 실시간 요약 켜기(True)/끄기(False) — 끄면 요약 모델을 내린다
    history_requested = Signal()  # '지난 기록' 단추
    pause_toggled = Signal(bool)
    end_requested = Signal()
    new_requested = Signal()
    memo_saved = Signal()
    names_changed = Signal()  # 화자 이름을 바꿈 (자막 창 이름표도 바꾸게)

    def __init__(self, session: Session | None, mode: str = "live",
                 clock: Callable[[], float | None] | None = None, menu: QMenu | None = None):
        super().__init__(None)
        self.session = session
        self.mode = mode
        self.clock = clock or (lambda: None)
        self.settings = QSettings("NpuCaption", "Panel")
        self.setObjectName("NotePanel")
        self.setStyleSheet(STYLE)
        self.setWindowTitle("NPU 노트")
        self._dirty_transcript = True
        self._recent_dirty = False
        self._summary_text = session.summary if session else ""
        self._summary_busy = False
        self._summary_at = ""
        self._summary_on = True
        self._summary_loading = False
        self._paused = False
        self._playing = False
        self._play_pos = 0.0
        self._partial: tuple[int, str, str] | None = None  # (id, 화자, 원문)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # ---- 머리: 제목 + 시계 + 버튼
        self.title = QLineEdit(session.title if session else "")
        self.title.setObjectName("Title")
        self.title.editingFinished.connect(self._title_changed)
        root.addWidget(self.title)

        head = QHBoxLayout()
        self.rec = QLabel("● REC")
        self.rec.setObjectName("Rec")
        self.clock_label = QLabel("00:00")
        self.clock_label.setObjectName("Clock")
        head.addWidget(self.rec)
        head.addWidget(self.clock_label)
        head.addStretch(1)
        self.btn_pause = QPushButton("일시정지")
        self.btn_pause.clicked.connect(self._toggle_pause)
        self.btn_end = QPushButton("기록 종료")
        self.btn_end.setObjectName("Danger")
        self.btn_end.clicked.connect(self.end_requested.emit)
        self.btn_new = QPushButton("새 기록 시작")
        self.btn_new.setObjectName("Primary")
        self.btn_new.clicked.connect(self.new_requested.emit)
        self.btn_history = QPushButton("지난 기록")
        self.btn_history.setToolTip("기록 목록 · 열기 · 이름 바꾸기 · 삭제 · 내용 검색")
        self.btn_history.clicked.connect(self.history_requested.emit)
        self.btn_play0 = QPushButton("▶ 처음부터 듣기")
        self.btn_play0.setToolTip("녹음을 처음부터 재생합니다 (기록의 시각을 누르면 그 자리부터)")
        self.btn_play0.clicked.connect(lambda: self.play_requested.emit(0.0))
        self.btn_play0.setVisible(False)
        self.btn_menu = QToolButton()
        self.btn_menu.setText("⋯")
        self.btn_menu.setStyleSheet("font-size: 18px; padding: 1px 10px;")
        self.btn_menu.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        if menu is not None:
            self.btn_menu.setMenu(menu)
        for w in (self.btn_history, self.btn_play0, self.btn_pause, self.btn_end, self.btn_new, self.btn_menu):
            head.addWidget(w)
        root.addLayout(head)

        self.status = QLabel("")
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        self.status.linkActivated.connect(self._open_saved)
        root.addWidget(self.status)
        # 어떤 모델이 어디서 도는지 한 줄 (인식 · 번역 · 요약)
        self.engines = QLabel("")
        self.engines.setObjectName("Engines")
        self.engines.setWordWrap(True)
        self.engines.setVisible(False)
        root.addWidget(self.engines)

        # ---- 재생 바 (재생 중에만 보임)
        self.player_bar = QWidget()
        self.player_bar.setObjectName("PlayerBar")
        pb = QHBoxLayout(self.player_bar)
        pb.setContentsMargins(10, 6, 10, 6)
        self.play_label = QLabel("▶ 00:00 재생 중")
        b_back = QPushButton("-5초")
        b_back.clicked.connect(lambda: self.play_requested.emit(max(0.0, self._play_pos - 5)))
        b_fwd = QPushButton("+5초")
        b_fwd.clicked.connect(lambda: self.play_requested.emit(self._play_pos + 5))
        b_stop = QPushButton("■ 정지")
        b_stop.clicked.connect(self.stop_requested.emit)
        pb.addWidget(self.play_label)
        pb.addStretch(1)
        for b in (b_back, b_fwd, b_stop):
            pb.addWidget(b)
        self.player_bar.hide()
        root.addWidget(self.player_bar)

        # ---- 가운데: 요약 / 전체 기록 탭  +  아래: 메모
        split = QSplitter(Qt.Orientation.Vertical)
        split.setChildrenCollapsible(False)
        self.tabs = QTabWidget()

        sum_box = QWidget()
        sl = QVBoxLayout(sum_box)
        sl.setContentsMargins(0, 6, 0, 0)
        sh = QHBoxLayout()
        self.summary_info = QLabel("")
        self.summary_info.setObjectName("Muted")
        self.btn_summary = QPushButton("지금 요약")
        self.btn_summary.clicked.connect(self.summarize_requested.emit)
        self.btn_sum_onoff = QPushButton("요약 끄기")
        self.btn_sum_onoff.setToolTip("실시간 요약을 끄면 요약 모델을 메모리에서 내려 그래픽 자원·전력을 아낍니다")
        self.btn_sum_onoff.clicked.connect(lambda: self.summary_toggled.emit(not self._summary_on))
        sh.addWidget(self.summary_info, 1)
        sh.addWidget(self.btn_summary)
        sh.addWidget(self.btn_sum_onoff)
        sl.addLayout(sh)
        self.summary_view = QTextBrowser()
        self.summary_view.setOpenLinks(False)
        pal = self.summary_view.palette()  # 요약 속 시각 링크를 전체 기록의 시각과 같은 색으로
        pal.setColor(pal.ColorRole.Link, QColor("#7aa2f7"))
        self.summary_view.setPalette(pal)
        self.summary_view.anchorClicked.connect(self._anchor)
        sl.addWidget(self.summary_view)
        self.tabs.addTab(sum_box, "요약")

        tr_box = QWidget()
        tl = QVBoxLayout(tr_box)
        tl.setContentsMargins(0, 6, 0, 0)
        self.find = QLineEdit()
        self.find.setPlaceholderText("기록에서 찾기 (원문·번역)")
        self.find.setClearButtonEnabled(True)
        self.find.textChanged.connect(lambda _: self._render_transcript())
        tl.addWidget(self.find)
        self.transcript = QTextBrowser()
        self.transcript.setOpenLinks(False)
        self.transcript.anchorClicked.connect(self._anchor)
        tl.addWidget(self.transcript)
        self.tabs.addTab(tr_box, "전체 기록")
        split.addWidget(self.tabs)

        memo_box = QWidget()
        ml = QVBoxLayout(memo_box)
        ml.setContentsMargins(0, 0, 0, 0)
        mh = QHBoxLayout()
        t = QLabel("메모")
        t.setObjectName("SectionTitle")
        self.btn_star = QPushButton("★ 지금 중요")
        self.btn_star.setToolTip("현재 시각에 '★ 중요' 줄을 추가합니다 (Ctrl+Alt+B)")
        self.btn_star.clicked.connect(lambda: self.add_bookmark())
        mh.addWidget(t)
        mh.addStretch(1)
        mh.addWidget(self.btn_star)
        ml.addLayout(mh)
        self.memo = MemoEdit(clock=self.clock)
        self.memo.timestamp_clicked.connect(self.play_requested.emit)
        self.memo.memo_changed.connect(self._save_memo)
        ml.addWidget(self.memo)
        split.addWidget(memo_box)
        split.setSizes([520, 300])
        root.addWidget(split, 1)

        sc = QShortcut(QKeySequence("Ctrl+S"), self)
        sc.activated.connect(self._save_memo)

        if session is not None:
            self.memo.set_lines(session.memo)
        self._render_summary()
        self._render_transcript()

        self._tick = QTimer(self)
        self._tick.timeout.connect(self._on_tick)
        self._tick.start(500)
        self.set_mode(mode)
        self._restore_geometry()
        self.memo.setFocus()  # 제목 칸이 아니라 메모에 바로 쓸 수 있게

    # ------------------------------------------------------------------ 창 위치
    def _restore_geometry(self) -> None:
        geo = self.settings.value(f"geometry_{'review' if self.mode == 'review' else 'live'}")
        if geo is not None and self.restoreGeometry(geo):
            if any(s.availableGeometry().intersects(self.frameGeometry()) for s in QGuiApplication.screens()):
                return
        scr = QGuiApplication.primaryScreen().availableGeometry()
        w = 460
        off = 30 if self.mode == "review" else 0
        self.setGeometry(scr.right() - w - 16 - off, scr.top() + 40 + off, w, scr.height() - 120)

    def save_geometry(self) -> None:
        self.settings.setValue(f"geometry_{'review' if self.mode == 'review' else 'live'}", self.saveGeometry())
        self.settings.sync()

    def set_always_on_top(self, on: bool) -> None:
        geo = self.geometry()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, on)
        self.setGeometry(geo)
        self.show()

    # ------------------------------------------------------------------ 상태
    def set_mode(self, mode: str) -> None:
        self.mode = mode
        live = mode == "live"
        self.rec.setVisible(live)
        self.btn_pause.setVisible(live)
        self.btn_end.setVisible(live)
        self.btn_new.setVisible(mode in ("ended", "idle"))
        self.btn_new.setText("● 기록 시작")  # 자막 창·메뉴와 같은 말
        self.btn_star.setVisible(live)
        has_sum = bool(self._summary_text.strip())
        self.btn_summary.setText("지금 요약" if live else ("요약 다시 만들기" if has_sum else "요약 만들기"))
        self.btn_summary.updateGeometry()  # 글이 길어져도 잘리지 않게 자리를 다시 잡는다
        self.btn_play0.setVisible(mode in ("review", "ended") and self.session is not None
                                  and self.session.audio_path.exists())
        self.btn_summary.setVisible(mode != "idle")
        self.btn_history.setVisible(mode in ("idle", "ended"))
        self._update_sum_onoff_visible()
        if mode == "review" and self.session is not None:
            s = self.session
            self.setWindowTitle(f"NPU 노트 — {s.title} (지난 기록)")
            self.clock_label.setText(fmt_ts(s.duration))
            day = "월화수목금토일"[s.started.weekday()]
            self.status.setText(f"{s.started:%Y-%m-%d} ({day}) {s.started:%H:%M} · 길이 {fmt_ts(s.duration)}"
                                + (f" · {s.source}" if s.source else ""))
        elif mode == "ended":
            self.status.setText("기록이 끝났습니다. 타임스탬프를 누르면 녹음을 들을 수 있습니다.")
        elif mode == "idle":
            self.setWindowTitle("NPU 노트")
            self.clock_label.setText("00:00")
            self.title.setPlaceholderText("기록을 시작하면 제목이 생깁니다")
        # 기록 전에는 메모를 받을 곳이 없다 (쓴 글이 사라지지 않게 잠근다)
        idle = mode == "idle" or self.session is None
        self.memo.setReadOnly(idle)
        self.title.setReadOnly(idle)
        self.memo.setPlaceholderText(
            "'● 기록 시작'을 누르면 여기에 메모할 수 있습니다. 줄마다 녹음 시각이 자동으로 붙습니다." if idle else
            "이 기록에 메모를 더할 수 있습니다 (녹음을 들으며 쓰면 그 시각이 붙습니다)." if mode == "review" else
            "여기에 메모하세요. 줄마다 녹음 시각이 자동으로 붙습니다.\n"
            "Ctrl+Alt+B: 다른 창을 보면서도 '★ 중요' 표시 추가")
        self._render_summary()
        self._update_summary_info()

    def set_session(self, session: Session) -> None:
        self.session = session
        self.title.setText(session.title)
        self._summary_text = session.summary
        self._partial = None
        self.memo.set_lines(session.memo)
        self._dirty_transcript = True
        self._render_summary()
        self._render_transcript()
        self.memo.setFocus()  # 창을 열면 바로 메모를 쓸 수 있게 (제목 칸이 아니라)

    def clear_session(self) -> None:
        """보던 기록이 지워졌을 때: 빈 화면으로 ('● 기록 시작' 을 기다린다)."""
        self.session = None
        self.title.setText("")
        self._summary_text = ""
        self._summary_at = ""
        self._partial = None
        self.memo.set_lines([])
        self.transcript.setHtml("")
        self.set_mode("idle")

    def _update_sum_onoff_visible(self) -> None:
        # 기록 중·대기 중에는 늘, 끝난 기록에서는 요약이 꺼져 있을 때만 ('요약 켜기' 를 눌러야 '요약 만들기' 가 된다)
        self.btn_sum_onoff.setVisible(self.mode in ("live", "idle")
                                      or (self.mode == "ended" and not self._summary_on))

    def set_summary_enabled(self, on: bool, loading: bool = False) -> None:
        """실시간 요약이 켜졌는지(요약 모델이 올라가 있는지) 보여 준다."""
        self._summary_on = on
        self._summary_loading = loading
        self.btn_sum_onoff.setText("요약 켜는 중…" if loading else ("요약 끄기" if on else "요약 켜기"))
        self.btn_sum_onoff.setEnabled(not loading)
        self.btn_summary.setEnabled(on and not loading and not self._summary_busy)
        self.tabs.setTabText(0, "요약" if on or loading else "요약 (꺼짐)")
        self._update_sum_onoff_visible()
        self._render_summary()
        self._update_summary_info()

    def set_saved(self, path: str) -> None:
        """기록을 저장한 뒤: 긴 경로 대신 '폴더 열기' 링크 (경로는 말풍선)."""
        self._saved_folder = str(Path(path).parent) if Path(path).suffix else str(path)
        self.status.setText("저장했습니다 · <a href='open' style='color:#7aa2f7;text-decoration:none'>폴더 열기</a>")
        self.status.setToolTip(str(path))

    def _open_saved(self, _link: str) -> None:
        import os

        folder = getattr(self, "_saved_folder", "")
        if folder and Path(folder).exists():
            os.startfile(folder)

    def set_engines(self, text: str) -> None:
        self.engines.setText(text)
        self.engines.setVisible(bool(text) and self.mode != "review")

    def set_status(self, text: str) -> None:
        self.status.setText(text)
        self.status.setToolTip("")

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        self.btn_pause.setText("▶ 계속" if paused else "일시정지")
        self.rec.setText("❚❚ 일시정지" if paused else "● REC")
        self.rec.setStyleSheet("color: #f0aa3c;" if paused else "color: #ff5f56;")

    def _toggle_pause(self) -> None:
        self.pause_toggled.emit(not self._paused)

    def _on_tick(self) -> None:
        if self.mode == "live":
            t = self.clock()
            if t is not None:
                self.clock_label.setText(fmt_ts(t))
            if not self._paused:  # 글은 늘 빨강, 점만 깜빡인다 (어두운 쪽에서 '녹음 안 함' 으로 읽히지 않게)
                on = int(t or 0) % 2 == 0
                self.rec.setText(f"<span style='color:{'#ff5f56' if on else '#5a2a2a'}'>●</span> REC")
        if self._dirty_transcript and self.tabs.currentIndex() == 1:
            self._render_transcript()
        elif (self._recent_dirty and self.tabs.currentIndex() == 0 and self.mode == "live"
              and not self._summary_text.strip() and self._summary_on):
            self._render_summary()  # 첫 요약 전: 최근 받아 적은 내용 갱신
        self._recent_dirty = False
        self._update_summary_info()

    # ------------------------------------------------------------------ 기록 (전체 기록 탭)
    def mark_transcript_dirty(self) -> None:
        self._dirty_transcript = True
        self._recent_dirty = True

    def set_partial(self, seg_id: int, speaker: str, text: str) -> None:
        self._partial = (seg_id, speaker, text) if text else None
        self._dirty_transcript = True

    def clear_partial(self, seg_id: int) -> None:
        if self._partial and self._partial[0] == seg_id:
            self._partial = None
            self._dirty_transcript = True

    def _render_transcript(self) -> None:
        self._dirty_transcript = False
        if self.session is None:
            return
        sb = self.transcript.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 30
        old = sb.value()
        query = self.find.text().strip()
        pat = re.compile(re.escape(query), re.I) if query else None

        def mark(text: str) -> str:
            t = html.escape(text)
            if pat is None:
                return t
            q = re.compile(re.escape(html.escape(query)), re.I)
            return q.sub(lambda m: f"<span style='background:#6b5a14;color:#ffffff'>{m.group(0)}</span>", t)

        parts = []
        hits = 0
        multi = self.session.multi_people()
        names = self.session.speaker_names
        # 한 사람(상대)뿐이고 내 마이크도 없으면 줄마다 '상대' 를 붙이지 않는다
        show_who = multi or bool(names) or any(e.speaker == "me" for e in self.session.entries.values())
        for t0, text, e in self.session.display_rows():
            if pat is not None and not (pat.search(text) or pat.search(e.ko or "")):
                continue
            hits += 1
            who = html.escape(self.session.who(e, multi))
            if not show_who:
                who_html = ""
            elif e.speaker == "me":
                who_html = f"<span style='color:#78c8be;font-size:12px'>{who}</span>"
            elif e.person > 0 and (multi or str(e.person) in names):
                # 누르면 이름 붙이기 (화자 1 → 김 교수)
                who_html = (f"<a href='p:{e.person}' style='color:{person_color(e.person)};font-size:12px;"
                            f"font-weight:600;text-decoration:none'>{who}</a>")
            else:
                who_html = f"<span style='color:#8a93a3;font-size:12px'>{who}</span>"
            parts.append(
                f"<p style='margin:0 0 9px 0'>"
                f"<a href='t:{t0}' style='color:#7aa2f7;text-decoration:none'>{fmt_ts(t0)}</a>"
                + (f"&nbsp;{who_html}" if who_html else "") + "<br>"
                f"<span style='color:#8a93a3;font-size:12px'>{mark(text)}</span>"
                + (f"<br><span style='color:#f2f4f8;font-size:15px'>{mark(e.ko)}</span>" if e.ko else "")
                + "</p>"
            )
        if self._partial is not None and pat is None:
            _, sp, text = self._partial
            parts.append(f"<p style='margin:0'><span style='color:#6b7385'><i>{html.escape(text)} …</i></span></p>")
        if multi and pat is None:
            parts.insert(0, "<p style='color:#6b7385;font-size:12px'>목소리로 사람을 나눴습니다. "
                            "'화자' 이름을 누르면 이름을 붙일 수 있습니다.</p>")
        if pat is not None:
            parts.insert(0, f"<p style='color:#8a93a3;font-size:12px'>‘{html.escape(query)}’ — {hits}개 문장</p>")
            at_bottom = False
            old = 0
        if not parts:
            parts.append("<p style='color:#6b7385'>아직 인식된 내용이 없습니다.</p>")
        self.transcript.setHtml("".join(parts))
        sb.setValue(sb.maximum() if at_bottom else old)

    # ------------------------------------------------------------------ 요약 탭
    def set_summary(self, text: str, busy: bool | None = None, at: float | None = None) -> None:
        self._summary_text = text
        if busy is not None:
            self._summary_busy = busy
        if at is not None:
            self._summary_at = fmt_ts(at)
        self._render_summary()

    def set_summary_busy(self, busy: bool) -> None:
        self._summary_busy = busy
        self.btn_summary.setEnabled(not busy and self._summary_on and not self._summary_loading)
        self._update_summary_info()

    def _render_summary(self) -> None:
        sb = self.summary_view.verticalScrollBar()
        old = sb.value()
        if self.mode in ("live", "idle") and not self._summary_on and not self._summary_loading:
            msg = ("실시간 요약이 꺼져 있습니다. 요약 모델을 내려 두어 내장 그래픽을 쓰지 않습니다.<br>"
                   "'요약 켜기'를 누르면 다시 켭니다 (켜면 그때까지의 내용부터 요약합니다).")
            self.summary_view.setHtml(f"<p style='color:#6b7385'>{msg}</p>")
        elif self._summary_text.strip():
            self.summary_view.setMarkdown(_link_timestamps_md(self._summary_text))
            _tidy_markdown(self.summary_view.document())
        else:
            msg = {"live": "요약은 내용이 조금 쌓이면 자동으로 만들어집니다.",
                   "idle": "기록을 시작하면 들은 내용이 쌓이는 대로 여기에 요약합니다."}.get(
                       self.mode, "요약이 없습니다. '요약 만들기'를 누르면 이 기록 전체를 요약합니다.")
            html_ = f"<p style='color:#6b7385'>{msg}</p>"
            if self.mode == "live":  # 첫 요약이 나오기 전에는 빈 칸 대신 최근 받아 적은 내용을
                html_ += self._recent_html(6)
            self.summary_view.setHtml(html_)
            if self.mode == "live":
                sb.setValue(sb.maximum())
                return
        sb.setValue(old)

    def _recent_html(self, n: int) -> str:
        if self.session is None:
            return ""
        rows = [r for r in self.session.display_rows() if r[1]][-n:]
        if not rows:
            return ""
        out = ["<p style='color:#6b7385;font-size:12px;margin-top:10px'>최근 받아 적은 내용</p>"]
        for t0, text, e in rows:
            out.append(f"<p style='margin:0 0 9px 0'><a href='t:{t0}' style='color:#7aa2f7;text-decoration:none'>"
                       f"{fmt_ts(t0)}</a><br><span style='color:#8a93a3;font-size:12px'>{html.escape(text)}</span>"
                       + (f"<br><span style='color:#f2f4f8;font-size:15px'>{html.escape(e.ko)}</span>" if e.ko else "")
                       + "</p>")
        return "".join(out)

    next_summary_in: Callable[[], float | None] = staticmethod(lambda: None)
    summary_interval_s = 60  # 요약 갱신 간격 (설정 값을 화면에 맞춰 보여 준다)

    def _update_summary_info(self) -> None:
        if self._summary_loading:
            self.summary_info.setText("요약 모델을 올리는 중…")
            return
        if not self._summary_on and self.mode != "review":
            self.summary_info.setText("요약 꺼짐")
            return
        if self._summary_busy:
            self.summary_info.setText("요약 정리 중…")
            return
        parts = []
        if self._summary_at:
            parts.append(f"{self._summary_at} 기준")
        if self.mode == "live":  # 초를 세는 글은 회의 중 눈을 끌어서 고정된 말로
            n = int(self.summary_interval_s)
            parts.append(f"{n}초마다 자동 갱신" if n < 60 else f"약 {round(n / 60)}분마다 자동 갱신")
        self.summary_info.setText(" · ".join(parts))

    # ------------------------------------------------------------------ 재생
    def set_playing(self, playing: bool) -> None:
        self._playing = playing
        self.player_bar.setVisible(playing)

    def set_play_position(self, t: float) -> None:
        self._play_pos = t
        self.play_label.setText(f"▶ {fmt_ts(t)} 재생 중")

    def _anchor(self, url: QUrl) -> None:
        s = url.toString()
        if s.startswith("t:"):
            try:
                self.play_requested.emit(max(0.0, float(s[2:]) - 1.0))
            except ValueError:
                pass
        elif s.startswith("p:") and s[2:].isdigit():
            self.rename_person(int(s[2:]))

    def rename_person(self, person: int) -> None:
        """화자 N 에 이름 붙이기 (이 기록의 자막·기록·내보내기에 모두 반영)."""
        if self.session is None:
            return
        cur = self.session.speaker_names.get(str(person), "")
        name, ok = QInputDialog.getText(self if self.isVisible() else None, "화자 이름",
                                        f"화자 {person} 의 이름 (비워 두면 '화자 {person}'):", text=cur)
        if not ok:
            return
        self.session.rename_speaker(person, name)
        self.set_status(f"{person_label(person)} → {person_label(person, self.session.speaker_names)}")
        self._render_transcript()
        self.names_changed.emit()

    # ------------------------------------------------------------------ 메모
    def add_bookmark(self, text: str = "★ 중요") -> None:
        self.memo.add_line(text)

    def _save_memo(self) -> None:
        if self.session is not None:
            self.session.set_memo(self.memo.lines())
            self.memo_saved.emit()

    def _title_changed(self) -> None:
        if self.session is not None and self.title.text().strip():
            self.session.title = self.title.text().strip()
            self.session.save_meta()

    def closeEvent(self, e) -> None:  # noqa: N802
        self._save_memo()
        self.save_geometry()
        if self.mode == "review" or getattr(self, "quitting", False):
            if self.mode == "review":
                self.stop_requested.emit()
            super().closeEvent(e)
        else:
            # 실시간 노트 창은 닫지 않고 숨긴다 (트레이·단축키로 다시 열기)
            e.ignore()
            self.hide()
