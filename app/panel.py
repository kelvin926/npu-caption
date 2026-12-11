"""노트 창: 실시간 요약, 전체 기록, 타임스탬프 메모, 녹음 재생.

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

from PySide6.QtCore import QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor, QGuiApplication, QIcon, QKeySequence, QShortcut, QTextBlockFormat, QTextCharFormat, QTextCursor,
    QTextFormat,
)
from PySide6.QtWidgets import (
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMenu, QPushButton, QSizePolicy, QSplitter, QTabWidget,
    QTextBrowser, QToolButton, QVBoxLayout, QWidget,
)

from .config import APP_NAME
from .osutil import MONO_FONT, UI_FONT
from .memo_edit import MemoEdit
from .session import Session, fmt_ts, person_color, person_label

# 디자인 (unslop): 밤의 동시통역 부스. 화면 틀은 조용한 흑연색, 색은 한국어 번역(주인공)과 콘솔 표시등에만.
# 색 단계 하나 (graphite): 가장 깊은 면 #0f0f10, 바탕 #141415, 카드 #19191b, 올린 면 #232325, 가는 선 8%
# 글자 세 단계: 주 #ededed, 보조 #a1a1a6, 흐림 #85858b. 강조색 하나 (코발트 #3b82f6), 녹음은 빨강 #e5484d.
BG, DEEP, CARD, RAISED = "#141415", "#0f0f10", "#19191b", "#232325"
LINE = "rgba(237,237,237,0.08)"
TEXT, TEXT2, MUTED = "#ededed", "#a1a1a6", "#85858b"
ACCENT, REC_RED, OK_GREEN = "#3b82f6", "#e5484d", "#4cc38a"
AMBER = "#d9a441"  # 주의 (처음 화면의 사양 판정)
MONO = MONO_FONT
# 펼침 화살표 그림 (scripts/make_ui_arrows.py 로 만든 밝은 선 화살표. Qt 기본 화살표는 어두운 바탕에서 거의 안 보인다)
ASSETS = Path(__file__).resolve().parent / "assets"


def asset(name: str) -> str:
    """스타일시트의 url() 에 넣을 그림 경로 (빈칸, 한글이 든 경로도 되게 '/' 로, 따옴표 안에)."""
    return '"' + (ASSETS / f"{name}.png").as_posix() + '"'

STYLE = f"""
QWidget#NotePanel {{ background: {BG}; }}
QWidget {{ color: {TEXT}; font-family: '{UI_FONT}'; font-size: 13px; }}
QLabel#Clock {{ font-family: '{MONO}'; font-size: 22px; color: {TEXT}; }}
QLabel#Rec {{ color: {REC_RED}; font-size: 12px; font-weight: 600; }}
QLabel#Muted {{ color: {MUTED}; font-size: 12px; }}
QLabel#Engines {{ color: {MUTED}; font-size: 11px; }}
QLabel#SectionTitle {{ color: {TEXT2}; font-size: 12px; font-weight: 600; }}
QLineEdit#Title {{ background: transparent; border: none; border-radius: 0; color: {TEXT}; font-size: 17px;
    font-weight: 600; padding: 0; }}
QLineEdit#Title:focus {{ border-bottom: 1px solid {ACCENT}; }}
QPushButton, QToolButton {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 8px; padding: 6px 12px;
    color: {TEXT}; }}
QPushButton:hover, QToolButton:hover {{ background: #2c2c2f; }}
QPushButton:pressed, QToolButton:pressed {{ background: #1f1f21; }}
QPushButton:disabled, QToolButton:disabled {{ color: #5c5c61; }}
QPushButton#Primary {{ background: {TEXT}; border-color: {TEXT}; color: {BG}; font-weight: 600; }}
QPushButton#Primary:hover {{ background: #ffffff; }}
QPushButton#Primary:disabled {{ background: #3a3a3d; border-color: #3a3a3d; color: #77777c; }}
QPushButton#Danger {{ background: #2a1a1b; border-color: rgba(229,72,77,0.35); color: #ff9592; }}
QPushButton#Danger:hover {{ background: #351e20; }}
QPushButton#Quiet, QToolButton#Quiet {{ background: transparent; border-color: transparent; color: {TEXT2}; }}
QPushButton#Quiet:hover, QToolButton#Quiet:hover {{ background: {RAISED}; color: {TEXT}; }}
QToolButton#Console {{ background: transparent; border: none; border-radius: 8px; padding: 6px 8px; text-align: left; }}
QToolButton#Console:hover {{ background: {RAISED}; }}
QWidget#ConsoleBar {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 12px; }}
QToolButton::menu-indicator {{ image: none; }}
QTabWidget::pane {{ border: none; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 6px 0 8px 0; margin-right: 20px; border: none;
    border-bottom: 2px solid transparent; border-radius: 0; font-weight: 600; }}
QTabBar::tab:hover {{ color: {TEXT2}; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom-color: {TEXT}; }}
QTextBrowser, QPlainTextEdit {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 12px; padding: 8px 10px;
    selection-background-color: #24406e; }}
QSplitter::handle {{ background: {BG}; height: 12px; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 8px;
    padding: 6px 10px; color: {TEXT}; selection-background-color: #24406e; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {ACCENT}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: #5c5c61; }}
QComboBox {{ padding-right: 34px; }}
QComboBox:hover {{ border-color: rgba(237,237,237,0.22); }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: top right; width: 28px; border: none;
    border-left: 1px solid rgba(237,237,237,0.14); border-top-right-radius: 8px; border-bottom-right-radius: 8px;
    background: rgba(237,237,237,0.06); }}
QComboBox::drop-down:hover {{ background: rgba(237,237,237,0.12); }}
QComboBox::down-arrow {{ image: url({asset("chevron-down")}); width: 12px; height: 12px; }}
QComboBox::down-arrow:on {{ image: url({asset("chevron-up")}); }}
QComboBox::down-arrow:disabled {{ image: url({asset("chevron-down-disabled")}); }}
QComboBox QAbstractItemView {{ background: {CARD}; border: 1px solid rgba(237,237,237,0.16); padding: 4px;
    outline: 0; selection-background-color: #24406e; selection-color: {TEXT}; }}
QComboBox QAbstractItemView::item {{ min-height: 26px; padding: 2px 8px; }}
QComboBox QAbstractItemView::item:hover {{ background: {RAISED}; }}
QSpinBox, QDoubleSpinBox {{ padding-right: 30px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right;
    width: 26px; border: none; border-left: 1px solid rgba(237,237,237,0.14);
    border-bottom: 1px solid rgba(237,237,237,0.10); border-top-right-radius: 8px;
    background: rgba(237,237,237,0.06); }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right;
    width: 26px; border: none; border-left: 1px solid rgba(237,237,237,0.14); border-bottom-right-radius: 8px;
    background: rgba(237,237,237,0.06); }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::up-button:hover,
QDoubleSpinBox::down-button:hover {{ background: rgba(237,237,237,0.12); }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({asset("spin-up")}); width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({asset("spin-down")}); width: 10px; height: 10px; }}
QSpinBox::up-arrow:disabled, QSpinBox::up-arrow:off, QDoubleSpinBox::up-arrow:disabled,
QDoubleSpinBox::up-arrow:off {{ image: url({asset("spin-up-disabled")}); }}
QSpinBox::down-arrow:disabled, QSpinBox::down-arrow:off, QDoubleSpinBox::down-arrow:disabled,
QDoubleSpinBox::down-arrow:off {{ image: url({asset("spin-down-disabled")}); }}
QMenu {{ background: {CARD}; border: 1px solid rgba(237,237,237,0.12); border-radius: 10px; padding: 6px; }}
QMenu::item {{ padding: 7px 24px 7px 12px; border-radius: 6px; color: {TEXT}; }}
QMenu::item:selected {{ background: {RAISED}; }}
QMenu::item:disabled {{ color: #5c5c61; }}
QMenu::separator {{ height: 1px; background: rgba(237,237,237,0.08); margin: 6px 8px; }}
QWidget#PlayerBar {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 12px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 4px 2px; }}
QScrollBar::handle:vertical {{ background: #3a3a3d; border-radius: 3px; min-height: 32px; }}
QScrollBar::handle:vertical:hover {{ background: #4a4a4e; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical, QScrollBar::add-page:vertical,
QScrollBar::sub-page:vertical {{ background: none; height: 0; }}
QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid rgba(237,237,237,0.12); padding: 4px 6px; }}
"""

# 트레이, 자막 창 메뉴와 말풍선도 같은 모양으로 (프로그램 전체에 입힌다)
MENU_STYLE = f"""
QMenu {{ background: {CARD}; border: 1px solid rgba(237,237,237,0.12); border-radius: 10px; padding: 6px;
    color: {TEXT}; font-family: '{UI_FONT}'; font-size: 13px; }}
QMenu::item {{ padding: 7px 24px 7px 12px; border-radius: 6px; }}
QMenu::item:selected {{ background: {RAISED}; }}
QMenu::item:disabled {{ color: #5c5c61; }}
QMenu::separator {{ height: 1px; background: rgba(237,237,237,0.08); margin: 6px 8px; }}
QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid rgba(237,237,237,0.12); padding: 4px 6px; }}
"""

ICON_FONT = "Segoe Fluent Icons"  # Windows 11 의 선 아이콘 (한 벌, 같은 굵기)
ICONS = {"more": 0xE712, "history": 0xE81C, "sound": 0xE767, "mute": 0xE74F, "play": 0xE768, "pause": 0xE769,
         "stop": 0xE71A, "mic": 0xE720, "star": 0xE734, "refresh": 0xE72C, "caption": 0xE7F0}


_has_icon_font: bool | None = None


def _icon_font_available() -> bool:
    global _has_icon_font
    if _has_icon_font is None:
        from PySide6.QtGui import QFontDatabase

        _has_icon_font = ICON_FONT in QFontDatabase.families()
    return _has_icon_font


def _draw_line_icon(p, name: str, s: float) -> None:
    """Segoe Fluent Icons 가 없는 OS(macOS, Linux)에서 같은 뜻의 선 아이콘을 직접 그린다 (s: 한 변 길이)."""
    from PySide6.QtCore import QPointF, QRectF
    from PySide6.QtGui import QPainterPath, QPolygonF

    u = s / 16.0  # 16 칸 격자

    def pt(x, y):
        return QPointF(x * u, y * u)

    if name == "more":
        for x in (4, 8, 12):
            p.drawEllipse(pt(x, 8), 0.9 * u, 0.9 * u)
    elif name == "history":
        p.drawEllipse(pt(8, 8), 6 * u, 6 * u)
        p.drawPolyline([pt(8, 4.5), pt(8, 8), pt(10.5, 9.5)])
    elif name in ("sound", "mute"):
        body = QPolygonF([pt(2, 6), pt(5, 6), pt(8.5, 3), pt(8.5, 13), pt(5, 10), pt(2, 10)])
        p.drawPolygon(body)
        if name == "sound":
            p.drawArc(QRectF(pt(7, 5), pt(12, 11)), -60 * 16, 120 * 16)
            p.drawArc(QRectF(pt(7, 2.5), pt(15, 13.5)), -60 * 16, 120 * 16)
        else:
            p.drawLine(pt(10.5, 6), pt(14.5, 10))
            p.drawLine(pt(14.5, 6), pt(10.5, 10))
    elif name == "play":
        p.drawPolygon(QPolygonF([pt(4.5, 2.5), pt(13, 8), pt(4.5, 13.5)]))
    elif name == "pause":
        p.drawLine(pt(5.5, 3), pt(5.5, 13))
        p.drawLine(pt(10.5, 3), pt(10.5, 13))
    elif name == "stop":
        p.drawRect(QRectF(pt(3.5, 3.5), pt(12.5, 12.5)))
    elif name == "mic":
        p.drawRoundedRect(QRectF(pt(6, 1.5), pt(10, 10)), 2 * u, 2 * u)
        p.drawArc(QRectF(pt(3.5, 4), pt(12.5, 12)), 180 * 16, 180 * 16)
        p.drawLine(pt(8, 12), pt(8, 14.5))
    elif name == "star":
        import math

        pts = []
        for k in range(10):
            r = 6.5 if k % 2 == 0 else 2.8
            a = math.radians(-90 + k * 36)
            pts.append(pt(8 + r * math.cos(a), 8.5 + r * math.sin(a)))
        p.drawPolygon(QPolygonF(pts))
    elif name == "refresh":
        p.drawArc(QRectF(pt(2.5, 2.5), pt(13.5, 13.5)), 30 * 16, 300 * 16)
        path = QPainterPath(pt(13.6, 2.2))
        path.lineTo(pt(13.2, 5.8))
        path.lineTo(pt(9.8, 5.2))
        p.drawPath(path)
    elif name == "caption":
        p.drawRoundedRect(QRectF(pt(1.5, 3), pt(14.5, 13)), 1.5 * u, 1.5 * u)
        p.drawLine(pt(4, 9.5), pt(8, 9.5))
        p.drawLine(pt(9.5, 9.5), pt(12, 9.5))


def glyph_icon(name: str, color: str = TEXT2, size: int = 16):
    """Segoe Fluent Icons 의 글자를 아이콘으로. 그 글꼴이 없는 OS 면 같은 뜻의 선 아이콘을 그린다."""
    from PySide6.QtGui import QFont, QIcon, QPainter, QPen, QPixmap

    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    if _icon_font_available():
        f = QFont(ICON_FONT)
        f.setPixelSize(size * 2 - 4)
        p.setFont(f)
        p.setPen(QColor(color))
        p.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, chr(ICONS[name]) if name in ICONS else "")
    else:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(color), max(1.6, size * 2 / 16 * 1.25))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        _draw_line_icon(p, name, size * 2)
    p.end()
    pm.setDevicePixelRatio(2.0)
    return QIcon(pm)


def lamp(color: str, on: bool = True) -> str:
    """콘솔 표시등: 작은 점 (켜짐 = 색, 꺼짐 = 어두운 회색)."""
    return f"<span style='color:{color if on else '#4a4a4e'}'>●</span>"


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
            fmt.setTopMargin(0 if first else 24)
            fmt.setBottomMargin(8)
            cur.setBlockFormat(fmt)
            cur.select(QTextCursor.SelectionType.BlockUnderCursor)
            ch = QTextCharFormat()
            ch.setProperty(QTextFormat.Property.FontPixelSize, 12)  # 제목은 본문(14px)보다 작고 흐린 꼬리표처럼
            ch.setFontWeight(600)
            ch.setForeground(QColor(TEXT2))
            cur.mergeCharFormat(ch)
        else:
            fmt.setLineHeight(130, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
            fmt.setBottomMargin(8)
            cur.setBlockFormat(fmt)
        first = False
        block = block.next()


class ConsoleCell(QToolButton):
    """콘솔 한 칸: 위에 작은 이름(흐림), 아래에 지금 값과 표시등. 누르면 메뉴(있으면) 또는 clicked."""

    def __init__(self, label: str, value: str):
        super().__init__()
        self.setObjectName("Console")
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(48)
        self.setCursor(Qt.CursorShape.PointingHandCursor)  # 누를 수 있는 칸
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 6, 10, 6)
        lay.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(4)
        self._label = QLabel(label)
        self._label.setStyleSheet(f"color: {MUTED}; font-size: 11px; background: transparent;")
        # 펼침 표시 (메뉴가 있는 칸만): 밝은 선 화살표 그림 (글꼴 기호는 작고 흐려 목록인지 알아보기 어려웠다)
        self._chevron = QLabel()
        self._chevron.setPixmap(QIcon(str(ASSETS / "chevron-down.png")).pixmap(QSize(12, 12)))
        self._chevron.setStyleSheet("background: transparent;")
        self._chevron.setToolTip("누르면 목록이 열립니다")
        self._chevron.setVisible(False)
        top.addWidget(self._label)
        top.addStretch(1)
        top.addWidget(self._chevron)
        self._value = QLabel(value)
        self._value.setStyleSheet(f"color: {TEXT}; font-size: 13px; background: transparent;")
        for w in (self._label, self._chevron, self._value):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay.addLayout(top)
        lay.addWidget(self._value)

    def setMenu(self, menu) -> None:  # noqa: N802
        super().setMenu(menu)
        self._chevron.setVisible(menu is not None)

    def set_value(self, value: str, lamp_color: str | None = None) -> None:
        """값 글. lamp_color 가 있으면 앞에 그 색 표시등 (켜짐 = 색, 꺼짐 = 어두운 회색)."""
        dot = f"<span style='color:{lamp_color}'>●</span>&nbsp;" if lamp_color else ""
        self._value.setText(f"{dot}{html.escape(value)}")

    def text(self) -> str:  # 시험, 접근성용: 보이는 글
        return f"{self._label.text()} {self._value.text()}"


def is_korean(text: str, lang: str = "") -> bool:
    """한국어 문장인지 (한국어 회의: 번역 없이 원문이 곧 주인공)."""
    if lang == "ko":
        return True
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum("가" <= c <= "힣" for c in letters) / len(letters) > 0.5


def _log_row(t0: float | None, who_html: str, source: str, ko: str, partial: bool = False,
             native: bool = False) -> str:
    """기록 한 줄: 왼쪽 칸에 시각(누르면 그 자리부터 재생), 화자, 오른쪽에 한국어 번역(주인공)과 원문(작게).
    native: 한국어로 말한 문장. 번역이 없으니 원문을 번역과 같은 크기, 밝기로."""
    when = (f"<a href='t:{t0}' style='color:{MUTED};text-decoration:none;font-family:{MONO};font-size:11px'>"
            f"{fmt_ts(t0)}</a>" if t0 is not None else "")
    if native:
        color = TEXT2 if partial else TEXT
        body = f"<div style='color:{color};font-size:15px;line-height:120%'>{source}{' …' if partial else ''}</div>"
    elif ko:
        body = (f"<div style='color:{TEXT};font-size:15px;line-height:120%'>{ko}</div>"
                f"<div style='color:{MUTED};font-size:12px;margin-top:4px'>{source}</div>")
    else:  # 아직 번역 전 (또는 번역하지 않는 문장): 원문을 조금 크게
        body = f"<div style='color:{TEXT2};font-size:13px'>{source}{' …' if partial else ''}</div>"
    side = when + ((("<br>" if when else "") + who_html) if who_html else "")
    return ("<table width='100%' cellspacing='0' cellpadding='0' style='margin-bottom:20px'><tr>"
            f"<td width='52' valign='top' style='padding-top:3px'>{side}</td><td valign='top'>{body}</td></tr></table>")


class NotePanel(QWidget):
    TAB_LOG, TAB_SUMMARY = 0, 1  # 탭 순서: 기록, 요약
    play_requested = Signal(float)
    sound_toggled = Signal(bool)  # 회의 소리 듣기 켬(True)/끔(False)
    stop_requested = Signal()
    summarize_requested = Signal()
    summary_toggled = Signal(bool)  # 실시간 요약 켜기(True)/끄기(False) — 끄면 요약 모델을 내린다
    history_requested = Signal()  # '지난 기록' 단추
    pause_toggled = Signal(bool)
    end_requested = Signal()
    new_requested = Signal()
    restart_requested = Signal()  # '새 녹음': 지금 기록을 버리고 바로 새로
    live_only_requested = Signal()  # '자막만': 녹음, 저장 없이 실시간 받아 적기, 번역만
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
        self.setWindowTitle(f"{APP_NAME} 노트")
        self._dirty_transcript = True
        self._recent_dirty = False
        self._summary_text = session.summary if session else ""
        self._summary_busy = False
        self._summary_at = ""
        self._summary_on = True
        self._summary_loading = False
        self._sound_on = False
        self._paused = False
        self._playing = False
        self._play_pos = 0.0
        self._partial: tuple[int, str, str] | None = None  # (id, 화자, 원문)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 12)
        root.setSpacing(12)

        # ---- 머리: 녹음 표시등 + 시계 / 기록 단추, 메뉴  (아래 줄에 제목)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.rec = QLabel("● REC")
        self.rec.setObjectName("Rec")
        self.clock_label = QLabel("00:00")
        self.clock_label.setObjectName("Clock")
        head.addWidget(self.rec)
        head.addWidget(self.clock_label)
        head.addStretch(1)
        self.btn_history = QToolButton()
        self.btn_history.setObjectName("Quiet")
        self.btn_history.setText("지난 기록")
        self.btn_history.setIcon(glyph_icon("history"))
        self.btn_history.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_history.setToolTip("기록 목록, 열기, 이름 바꾸기, 삭제, 내용 검색")
        self.btn_history.clicked.connect(self.history_requested.emit)
        self.btn_play0 = QPushButton("처음부터 듣기")
        self.btn_play0.setIcon(glyph_icon("play"))
        self.btn_play0.setToolTip("녹음을 처음부터 재생합니다 (기록의 시각을 누르면 그 자리부터)")
        self.btn_play0.clicked.connect(lambda: self.play_requested.emit(0.0))
        self.btn_play0.setVisible(False)
        self.btn_pause = QPushButton("일시정지")
        self.btn_pause.setIcon(glyph_icon("pause"))
        self.btn_pause.clicked.connect(self._toggle_pause)
        self.btn_end = QPushButton("기록 종료")
        self.btn_end.setObjectName("Danger")
        self.btn_end.setIcon(glyph_icon("stop", "#ff9592"))
        self.btn_end.clicked.connect(self.end_requested.emit)
        self.btn_new = QPushButton("● 기록 시작")
        self.btn_new.setObjectName("Primary")
        self.btn_new.clicked.connect(self.new_requested.emit)
        self.btn_restart = QToolButton()
        self.btn_restart.setObjectName("Quiet")
        self.btn_restart.setText("새 녹음")
        self.btn_restart.setIcon(glyph_icon("refresh"))
        self.btn_restart.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_restart.setToolTip("지금 기록을 저장하지 않고 버린 뒤 바로 새로 기록합니다 (버린 기록은 휴지통으로)")
        self.btn_restart.clicked.connect(self.restart_requested.emit)
        self.btn_live_only = QToolButton()
        self.btn_live_only.setObjectName("Quiet")
        self.btn_live_only.setText("자막만")
        self.btn_live_only.setIcon(glyph_icon("caption"))
        self.btn_live_only.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_live_only.setToolTip("녹음, 저장, 요약 없이 실시간으로 받아 적고 번역만 합니다 (끝내면 아무것도 남지 않음)")
        self.btn_live_only.clicked.connect(self.live_only_requested.emit)
        self.live_only = False
        self._rec_word = "REC"
        self.btn_menu = QToolButton()
        self.btn_menu.setObjectName("Quiet")
        self.btn_menu.setIcon(glyph_icon("more", TEXT2, 18))
        self.btn_menu.setToolTip("메뉴")
        self.btn_menu.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        if menu is not None:
            self.btn_menu.setMenu(menu)
        for w in (self.btn_history, self.btn_play0, self.btn_restart, self.btn_pause, self.btn_end, self.btn_live_only,
                  self.btn_new, self.btn_menu):
            head.addWidget(w)
        root.addLayout(head)

        self.title = QLineEdit(session.title if session else "")
        self.title.setObjectName("Title")
        self.title.editingFinished.connect(self._title_changed)
        root.addWidget(self.title)

        # ---- 콘솔: 회의 중에 바로 바꾸는 네 가지 (입력, 회의 소리, 회의 언어, 번역 장치). 표시등은 지금 상태
        self.console = QWidget()
        self.console.setObjectName("ConsoleBar")
        cl = QHBoxLayout(self.console)
        cl.setContentsMargins(4, 4, 4, 4)
        cl.setSpacing(0)
        self.btn_source = self._console_button("입력", "PC 소리")
        self.btn_sound = self._console_button("회의 소리", "끔")
        self.btn_sound.clicked.connect(lambda: self.sound_toggled.emit(not self._sound_on))
        self.btn_sound.setToolTip("끔 = 회의 소리를 내지 않고 글로만 보기, 켬 = 이어폰이나 스피커로도 듣기\n"
                                  "(Teams, Zoom 의 스피커를 'CABLE Input' 으로 정해 두었을 때)")
        self.btn_lang = self._console_button("언어", "영어 → 한국어")
        self.btn_lang.setToolTip("회의에서 쓰는 말\n영어 = 한국어로 번역해서 보여 줌, 한국어 = 번역 없이 받아 적기만")
        self.btn_device = self._console_button("모드", "절전")
        self.btn_device.setToolTip("절전 = 외장 GPU 없이 번역 (요약 끔)\n"
                                   "고성능 = 외장 GPU 로 번역 + 요약 켬 (말하는 도중에도 매번 미리 번역)")
        for i, b in enumerate((self.btn_source, self.btn_sound, self.btn_lang, self.btn_device)):
            if i:  # 칸 사이 가는 세로선 (위아래 8px 띄움)
                div = QWidget()
                div.setFixedWidth(1)
                div.setStyleSheet(f"background: {LINE}; margin: 8px 0;")
                cl.addWidget(div)
            cl.addWidget(b, 1)
        root.addWidget(self.console)

        # ---- 재생 바 (재생 중에만 보임)
        self.player_bar = QWidget()
        self.player_bar.setObjectName("PlayerBar")
        pb = QHBoxLayout(self.player_bar)
        pb.setContentsMargins(12, 8, 8, 8)
        self.play_label = QLabel("00:00 재생 중")
        b_back = QPushButton("-5초")
        b_back.clicked.connect(lambda: self.play_requested.emit(max(0.0, self._play_pos - 5)))
        b_fwd = QPushButton("+5초")
        b_fwd.clicked.connect(lambda: self.play_requested.emit(self._play_pos + 5))
        b_stop = QPushButton("정지")
        b_stop.setIcon(glyph_icon("stop"))
        b_stop.clicked.connect(self.stop_requested.emit)
        pb.addWidget(self.play_label)
        pb.addStretch(1)
        for b in (b_back, b_fwd, b_stop):
            pb.addWidget(b)
        self.player_bar.hide()
        root.addWidget(self.player_bar)

        # ---- 가운데: 기록 / 요약  +  아래: 메모
        split = QSplitter(Qt.Orientation.Vertical)
        split.setChildrenCollapsible(False)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)

        tr_box = QWidget()
        tl = QVBoxLayout(tr_box)
        tl.setContentsMargins(0, 8, 0, 0)
        tl.setSpacing(8)
        # 찾기 칸은 탭 줄 오른쪽에 (기록 탭에서만): 회의 중에 한 줄을 아낀다
        self.find = QLineEdit()
        self.find.setPlaceholderText("기록에서 찾기")
        self.find.setClearButtonEnabled(True)
        self.find.setFixedWidth(180)
        self.find.textChanged.connect(lambda _: self._render_transcript())
        self.transcript = QTextBrowser()
        self.transcript.setOpenLinks(False)
        self.transcript.anchorClicked.connect(self._anchor)
        tl.addWidget(self.transcript)

        sum_box = QWidget()
        sl = QVBoxLayout(sum_box)
        sl.setContentsMargins(0, 8, 0, 0)
        sl.setSpacing(8)
        sh = QHBoxLayout()
        sh.setSpacing(8)
        self.summary_info = QLabel("")
        self.summary_info.setObjectName("Muted")
        self.btn_summary = QPushButton("지금 요약")
        self.btn_summary.clicked.connect(self.summarize_requested.emit)
        self.btn_sum_onoff = QPushButton("요약 끄기")
        self.btn_sum_onoff.setObjectName("Quiet")
        self.btn_sum_onoff.setToolTip("실시간 요약을 끄면 요약 모델을 메모리에서 내려 그래픽 자원, 전력을 아낍니다")
        self.btn_sum_onoff.clicked.connect(lambda: self.summary_toggled.emit(not self._summary_on))
        sh.addWidget(self.summary_info, 1)
        sh.addWidget(self.btn_sum_onoff)
        sh.addWidget(self.btn_summary)
        sl.addLayout(sh)
        self.summary_view = QTextBrowser()
        self.summary_view.setOpenLinks(False)
        self.summary_view.setStyleSheet("font-size: 14px;")  # 한국어 요약은 본문 글보다 작지 않게
        pal = self.summary_view.palette()  # 요약 속 시각 링크를 기록의 시각과 같은 색으로
        pal.setColor(pal.ColorRole.Link, QColor(ACCENT))
        self.summary_view.setPalette(pal)
        self.summary_view.anchorClicked.connect(self._anchor)
        sl.addWidget(self.summary_view)

        # 회의 중 주로 보는 것은 기록이므로 '기록' 을 먼저 (TAB_LOG = 0, TAB_SUMMARY = 1)
        self.tabs.addTab(tr_box, "기록")
        self.tabs.addTab(sum_box, "요약")
        # 모서리 자리는 탭 줄 높이에 딱 맞춰 잘리므로, 여백 상자에 넣어 오른쪽 테두리, 아래 간격이 살아 있게
        corner = QWidget()
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 0, 2, 6)
        cl.addWidget(self.find)
        self.tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)
        self.tabs.currentChanged.connect(lambda i: corner.setVisible(i == self.TAB_LOG))
        split.addWidget(self.tabs)

        memo_box = QWidget()
        ml = QVBoxLayout(memo_box)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(8)
        mh = QHBoxLayout()
        t = QLabel("메모")
        t.setObjectName("SectionTitle")
        self.btn_star = QPushButton("중요 표시")
        self.btn_star.setObjectName("Quiet")
        self.btn_star.setIcon(glyph_icon("star"))
        self.btn_star.setToolTip("지금 시각에 '★ 중요' 줄을 추가합니다 (Ctrl+Alt+B)")
        self.btn_star.clicked.connect(lambda: self.add_bookmark())
        mh.addWidget(t)
        mh.addStretch(1)
        mh.addWidget(self.btn_star)
        ml.addLayout(mh)
        self.memo = MemoEdit(clock=self.clock)
        self.memo.timestamp_clicked.connect(self.play_requested.emit)
        self.memo.memo_changed.connect(self._save_memo)
        ml.addWidget(self.memo)
        self.memo.setMinimumHeight(88)
        split.addWidget(memo_box)
        split.setStretchFactor(0, 1)
        split.setSizes([720, 120])
        self._split = split
        state = self.settings.value(f"split_{'review' if mode == 'review' else 'live'}")
        if state is not None:
            split.restoreState(state)
        root.addWidget(split, 1)

        # ---- 바닥: 상태 한 줄 + 어떤 모델이 어디서 도는지 (한 덩어리로 붙여서)
        foot = QVBoxLayout()
        foot.setSpacing(2)
        self.status = QLabel("")
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        self.status.linkActivated.connect(self._open_saved)
        foot.addWidget(self.status)
        self.engines = QLabel("")
        self.engines.setObjectName("Engines")
        self.engines.setWordWrap(True)
        self.engines.setVisible(False)
        foot.addWidget(self.engines)
        root.addLayout(foot)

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

    # ------------------------------------------------------------------ 콘솔 (입력, 회의 소리, 번역 장치)
    def _console_button(self, label: str, value: str) -> "ConsoleCell":
        return ConsoleCell(label, value)

    def set_console(self, source: str, device: str, fast: bool = False, language: str | None = None) -> None:
        self.btn_source.set_value(source)
        self.btn_device.set_value(device, OK_GREEN if fast else None)
        if language is not None:
            self.btn_lang.set_value(language)

    def set_console_menus(self, source_menu: QMenu | None, device_menu: QMenu | None,
                          language_menu: QMenu | None = None) -> None:
        for btn, menu in ((self.btn_source, source_menu), (self.btn_device, device_menu), (self.btn_lang, language_menu)):
            if menu is not None:
                btn.setMenu(menu)

    def set_sound(self, on: bool) -> None:
        self._sound_on = on
        self.btn_sound.set_value("켬 (이어폰으로 듣기)" if on else "끔 (소리 내지 않음)", OK_GREEN if on else "#4a4a4e")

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
        key = "review" if self.mode == "review" else "live"
        self.settings.setValue(f"geometry_{key}", self.saveGeometry())
        self.settings.setValue(f"split_{key}", self._split.saveState())  # 기록, 메모 나눔 비율도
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
        self.btn_new.setText("● 기록 시작")  # 자막 창, 메뉴와 같은 말
        self.btn_live_only.setVisible(mode in ("ended", "idle"))
        if not live:
            self.live_only = False
        self.btn_restart.setVisible(live and not self.live_only)
        self.btn_end.setText("끝내기" if self.live_only else "기록 종료")
        self._rec_word = "자막만" if self.live_only else "REC"
        self.tabs.setTabEnabled(self.TAB_SUMMARY, not self.live_only)
        if self.live_only:
            self.tabs.setCurrentIndex(self.TAB_LOG)
        self.btn_star.setVisible(live)
        has_sum = bool(self._summary_text.strip())
        self.btn_summary.setText("지금 요약" if live else ("요약 다시 만들기" if has_sum else "요약 만들기"))
        self.btn_summary.updateGeometry()  # 글이 길어져도 잘리지 않게 자리를 다시 잡는다
        self.btn_play0.setVisible(mode in ("review", "ended") and self.session is not None
                                  and self.session.audio_path.exists())
        self.btn_summary.setVisible(mode != "idle" and not self.live_only)
        self.btn_history.setVisible(mode in ("idle", "ended"))
        # 기록 중이 아닐 때 큰 시계는 뜻이 없다: 작고 흐리게
        self.clock_label.setStyleSheet("" if live else f"font-family: '{UI_FONT}'; font-size: 12px; color: {MUTED};")
        self.console.setVisible(mode != "review")  # 지난 기록 창에는 회의 중 조작이 필요 없다
        self._update_sum_onoff_visible()
        if mode == "review" and self.session is not None:
            s = self.session
            self.setWindowTitle(f"{APP_NAME} 노트 — {s.title} (지난 기록)")
            self.clock_label.setText(f"길이 {fmt_ts(s.duration)}")
            day = "월화수목금토일"[s.started.weekday()]
            self.status.setText(f"{s.started:%Y-%m-%d} ({day}) {s.started:%H:%M}, 길이 {fmt_ts(s.duration)}"
                                + (f", {s.source}" if s.source else ""))
        elif mode == "ended":
            self.status.setText("기록이 끝났습니다. 타임스탬프를 누르면 녹음을 들을 수 있습니다.")
        elif mode == "idle":
            self.setWindowTitle(f"{APP_NAME} 노트")
            self.clock_label.setText("00:00")
            self.title.setPlaceholderText("기록을 시작하면 제목이 생깁니다")
        # 기록 전에는 메모를 받을 곳이 없다 (쓴 글이 사라지지 않게 잠근다)
        idle = mode == "idle" or self.session is None
        self.memo.setReadOnly(idle)
        self.title.setReadOnly(idle)
        if self.live_only:  # 자막만: 메모, 제목은 저장되지 않으니 받지 않는다
            self.memo.setReadOnly(True)
            self.title.setReadOnly(True)
            self.btn_star.setVisible(False)
        self.memo.setPlaceholderText(
            "자막만 보는 중입니다. 녹음, 기록, 메모, 요약을 저장하지 않습니다 ('● 기록 시작' 을 누르면 저장하며 기록)."
            if self.live_only else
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
        # 기록 중, 대기 중에는 늘, 끝난 기록에서는 요약이 꺼져 있을 때만 ('요약 켜기' 를 눌러야 '요약 만들기' 가 된다)
        self.btn_sum_onoff.setVisible(not self.live_only and (self.mode in ("live", "idle")
                                      or (self.mode == "ended" and not self._summary_on)))

    def set_summary_enabled(self, on: bool, loading: bool = False) -> None:
        """실시간 요약이 켜졌는지(요약 모델이 올라가 있는지) 보여 준다."""
        self._summary_on = on
        self._summary_loading = loading
        self.btn_sum_onoff.setText("요약 켜는 중…" if loading else ("요약 끄기" if on else "요약 켜기"))
        self.btn_sum_onoff.setEnabled(not loading)
        self.btn_summary.setEnabled(on and not loading and not self._summary_busy)
        self.tabs.setTabText(self.TAB_SUMMARY, "요약" if on or loading else "요약 (꺼짐)")
        self._update_sum_onoff_visible()
        self._render_summary()
        self._update_summary_info()

    def set_saved(self, path: str) -> None:
        """기록을 저장한 뒤: 긴 경로 대신 '폴더 열기' 링크 (경로는 말풍선)."""
        self._saved_folder = str(Path(path).parent) if Path(path).suffix else str(path)
        self.status.setText(f"저장했습니다, <a href='open' style='color:{ACCENT};text-decoration:none'>폴더 열기</a>")
        self.status.setToolTip(str(path))

    def _open_saved(self, _link: str) -> None:
        import os

        from .osutil import open_path

        folder = getattr(self, "_saved_folder", "")
        if folder and Path(folder).exists():
            open_path(folder)

    def set_engines(self, text: str) -> None:
        self.engines.setText(text)
        self.engines.setVisible(bool(text) and self.mode != "review")

    def set_status(self, text: str) -> None:
        self.status.setText(text)
        self.status.setToolTip("")

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        self.btn_pause.setText("계속" if paused else "일시정지")
        self.btn_pause.setIcon(glyph_icon("play" if paused else "pause"))
        self.rec.setText("일시정지" if paused else f"● {self._rec_word}")
        self.rec.setStyleSheet(f"color: {TEXT2};" if paused else f"color: {ACCENT if self.live_only else REC_RED};")

    def _toggle_pause(self) -> None:
        self.pause_toggled.emit(not self._paused)

    def _on_tick(self) -> None:
        if self.mode == "live":
            t = self.clock()
            if t is not None:
                self.clock_label.setText(fmt_ts(t))
            if not self._paused:  # 글은 늘 빨강, 점만 깜빡인다 (어두운 쪽에서 '녹음 안 함' 으로 읽히지 않게)
                on = int(t or 0) % 2 == 0
                lamp = ACCENT if self.live_only else REC_RED  # 자막만(저장 안 함)은 파랑, 녹음은 빨강
                self.rec.setText(f"<span style='color:{lamp if on else '#4a4a4e'}'>●</span> {self._rec_word}")
        if self._dirty_transcript and self.tabs.currentIndex() == self.TAB_LOG:
            self._render_transcript()
        elif (self._recent_dirty and self.tabs.currentIndex() == self.TAB_SUMMARY and self.mode == "live"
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
                who_html = f"<span style='color:#78c8be;font-size:11px'>{who}</span>"
            elif e.person > 0 and (multi or str(e.person) in names):
                # 누르면 이름 붙이기 (화자 1 → 김 교수)
                who_html = (f"<a href='p:{e.person}' style='color:{person_color(e.person)};font-size:11px;"
                            f"font-weight:600;text-decoration:none'>{who}</a>")
            else:
                who_html = f"<span style='color:{MUTED};font-size:11px'>{who}</span>"
            parts.append(_log_row(t0, who_html, mark(text), mark(e.ko) if e.ko else "",
                                  native=not e.ko and is_korean(text, e.lang)))
        if self._partial is not None and pat is None:
            _, sp, text = self._partial
            parts.append(_log_row(None, f"<span style='color:{ACCENT};font-size:11px'>말하는 중</span>",
                                  html.escape(text), "", partial=True, native=is_korean(text)))
        if multi and pat is None:
            parts.insert(0, f"<p style='color:{MUTED};font-size:12px;margin:0 0 12px 0'>목소리로 사람을 나눴습니다. "
                            "'화자' 이름을 누르면 이름을 붙일 수 있습니다</p>")
        if pat is not None:
            parts.insert(0, f"<p style='color:{MUTED};font-size:12px;margin:0 0 12px 0'>‘{html.escape(query)}’, {hits}개 문장</p>")
            at_bottom = False
            old = 0
        if not parts:
            parts.append(f"<p style='color:{MUTED}'>{'기록을 시작하면 들은 말과 번역이 여기에 쌓입니다' if self.mode == 'idle' else '아직 인식된 내용이 없습니다'}</p>")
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
            msg = ("요약을 꺼 두었습니다. 요약 모델을 내려 그래픽, NPU 를 쓰지 않습니다.<br>"
                   "'요약 켜기'를 누르면 꺼 둔 동안의 내용까지 이어서 요약합니다.")
            self.summary_view.setHtml(f"<p style='color:{MUTED}'>{msg}</p>")
        elif self._summary_text.strip():
            self.summary_view.setMarkdown(_link_timestamps_md(self._summary_text))
            _tidy_markdown(self.summary_view.document())
        else:
            msg = {"live": "요약은 내용이 조금 쌓이면 자동으로 만들어집니다.",
                   "idle": "기록을 시작하면 들은 내용이 쌓이는 대로 여기에 요약합니다."}.get(
                       self.mode, "요약이 없습니다. '요약 만들기'를 누르면 이 기록 전체를 요약합니다.")
            html_ = f"<p style='color:{MUTED}'>{msg}</p>"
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
        out = [f"<p style='color:{MUTED};font-size:12px;margin:16px 0 8px 0'>최근 받아 적은 내용</p>"]
        for t0, text, e in rows:
            out.append(_log_row(t0, "", html.escape(text), html.escape(e.ko) if e.ko else ""))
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
        self.summary_info.setText(", ".join(parts))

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
        """화자 N 에 이름 붙이기 (이 기록의 자막, 기록, 내보내기에 모두 반영)."""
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
            # 실시간 노트 창은 닫지 않고 숨긴다 (트레이, 단축키로 다시 열기)
            e.ignore()
            self.hide()
