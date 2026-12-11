"""반투명 자막 창 (항상 위, 테두리 없음, 클릭 통과 전환 가능).

- 이번 기록의 문장을 모두(최대 MAX_ROWS 개) 들고 있어서, 마우스 휠로 지난 문장을 거슬러 올라가 볼 수 있다.
  올려 보는 동안에는 새 문장이 와도 화면이 움직이지 않고, 아래에 '최신 문장으로' 단추가 뜬다.
- 창 높이만큼 문장을 채워 보여 준다 (설정의 '표시할 문장 수'로 줄일 수 있다).
- 네 변, 모서리 어디를 끌어도 크기가 바뀐다. 마우스를 올리면 위쪽에 조절 단추가 나타난다.
- 문장을 더블클릭하면 그 문장(원문과 번역)을 복사한다.
- 목소리로 두 사람 이상을 나눴으면 문장 앞에 사람마다 다른 색으로 '화자 1, ' (또는 붙인 이름)을 단다.
"""
from __future__ import annotations

import re
import time
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor, QCursor, QFont, QFontMetrics, QFontMetricsF, QGuiApplication, QImage, QLinearGradient, QPainter,
    QPainterPath, QPen, QTextLayout, QTextOption,
)
from PySide6.QtWidgets import QMenu, QToolTip, QWidget

from .config import APP_NAME, Config, fmt_hotkey
from .session import person_color, person_label

MAX_ROWS = 500  # 화면 기록 (넘치면 오래된 것부터 지운다. 노트 창의 '전체 기록' 에는 모두 남는다)
EDGE = 7  # 가장자리에서 이만큼 안쪽을 끌면 크기 조절
CORNER = 16  # 오른쪽 아래 모서리는 넓게 잡는다

TEXT_COLORS = {"#FFFFFF": "흰색", "#FFE45C": "노랑", "#A6F07A": "연두", "#7FD8FF": "하늘색", "#FFB3D9": "분홍"}
BG_COLORS = {"#0E1016": "검정", "#14213D": "남색", "#2B2F36": "회색", "#103A2E": "짙은 초록"}
MODES = {"both": "원문+번역", "target": "번역만", "source": "원문만"}
OPACITY_STEPS = (0.0, 0.2, 0.4, 0.6, 0.78, 0.95)
OUTLINES = {0: "없음", 1: "얇게", 2: "보통", 3: "굵게"}
BOLD = {"target": "번역만 굵게", "both": "모두 굵게", "none": "굵게 안 함"}

C_HEADER = QColor(255, 255, 255, 150)
LAG_COLORS = {1: QColor(245, 180, 60), 2: QColor(255, 105, 97)}  # 번역 밀림: 주황, 빨강
C_ME = QColor(120, 200, 190)  # 내 마이크 문장 표시
# 상태 점: 기록 중 = 빨강(노트 창 ● REC 와 같은 색), 일시정지, 경고 = 주황, 대기, 정리 = 회색
DOT = {"loading": QColor(240, 180, 60), "live": QColor(235, 70, 60), "paused": QColor(240, 170, 60),
       "warn": QColor(240, 170, 60), "idle": QColor(150, 150, 150), "error": QColor(235, 90, 80)}
C_REC = QColor("#e5484d")  # 노트 창 REC 와 같은 빨강
C_LIVE = QColor("#3b82f6")  # 자막만 (저장 안 함): 노트 창 파랑
_HANGUL = re.compile(r"[가-힣]")


def _mix(a: QColor, b: QColor, t: float) -> QColor:
    return QColor(int(a.red() * (1 - t) + b.red() * t), int(a.green() * (1 - t) + b.green() * t),
                  int(a.blue() * (1 - t) + b.blue() * t))


def _korean(text: str, lang: str) -> bool:
    if lang == "ko":
        return True
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and len(_HANGUL.findall(text)) / len(letters) > 0.5


def _fmt_clock(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:02d}:{sec % 60:02d}"


@dataclass
class Row:
    source: str = ""
    target: str = ""
    partial: bool = True  # 원문이 아직 중간 결과인지
    translating: bool = False  # 번역 생성 중인지 (임시 번역 포함)
    korean: bool = False  # 원문이 이미 한국어라 번역하지 않음 (번역 글꼴로 크게)
    no_mt: bool = False  # 번역하지 않는 문장 (번역 멈춤, 내 말 번역 끔 등)
    speaker: str = "other"
    person: int = 0  # 목소리로 나눈 사람 (0 = 모름)

    def copy_text(self) -> str:
        return "\n".join(t for t in (self.source, self.target) if t)


class CaptionOverlay(QWidget):
    toggled_click_through = Signal(bool)
    start_requested = Signal()  # 기록을 시작하지 않았을 때 가운데 '● 기록 시작' 단추
    live_requested = Signal()  # 그 옆 '자막만' 단추 (녹음, 저장 없이 실시간 자막만)
    device_requested = Signal()  # 머리줄 '번역 장치' 단추 (번역이 밀릴 때 빠른 장치로 바꾸기)
    language_requested = Signal()  # 머리줄 회의 언어 단추 (영어 ↔ 한국어)
    pause_requested = Signal()  # 머리줄 '일시정지 / 계속'
    end_requested = Signal()  # 머리줄 '■ 종료'
    sound_requested = Signal()  # 머리줄 '소리 켬/끔' (회의 소리를 이어폰, 스피커로)
    style_changed = Signal()  # 글자 크기, 배경, 표시 내용을 바꿈 → 설정 저장

    def __init__(self, cfg: Config):
        super().__init__(None)
        self.cfg = cfg
        self.settings = QSettings("NpuCaption", "Overlay")
        self.rows: OrderedDict[int, Row] = OrderedDict()
        self.state = "loading"
        self.status_text = "준비 중…"
        self.stats_text = ""
        self.click_through = False
        self.idle = False  # 기록 전 (가운데에 '● 기록 시작' 단추)
        self.lag = 0  # 번역 밀림 정도: 0 괜찮음, 1 조금 밀림(주황), 2 많이 밀림(빨강)
        self.level_db = -90.0  # 들어오는 소리 크기 (머리줄 막대)
        self.device_label = ""  # 머리줄 모드 단추 글 ("절전", "고성능")
        self.clock = None  # 기록 중이면 세션 시계 (머리줄 'REC 12:34')
        self.live_only = False  # 자막만 (녹음, 저장 안 함): 머리줄에 'REC' 대신 '자막' (파랑)
        self.sound_on = False  # 회의 소리를 이어폰, 스피커로 듣는 중
        self.lang_label = ""  # 회의 언어 단추 글 (예: 영어→한국어, 한국어)
        self.paused = False
        self._last_sec = -1
        # 마우스를 잠깐 지나가기만 해도 단추가 번쩍이지 않게 0.4초 머물렀을 때만 단추를 보인다
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(400)
        self._hover_timer.timeout.connect(self._show_hover)
        self.font_scale = float(self.settings.value("font_scale", 1.0))
        self._migrate_qsettings()
        self.menu: QMenu | None = None
        # 스크롤: None 이면 최신 문장을 따라간다. 아니면 이 문장(id)의 아래쪽이 창 아래 끝에서 offset 만큼 내려가 있다
        self._anchor: int | None = None
        self._offset = 0
        self._hover = False
        self._buttons: list[tuple[str, QRect, str]] = []
        self._row_rects: list[tuple[QRect, int]] = []
        self._latest_rect: QRect | None = None
        self._toast = ""
        self._toast_until = 0.0
        self._drag_from: QPoint | None = None
        self._lines_cache: dict[tuple, tuple[list[tuple[str, float]], int]] = {}
        self.names: dict[str, str] = {}  # 화자 이름 (노트 창에서 붙인 것)
        self._people: set[int] = set()  # 이번 기록에서 나온 사람들 (두 사람 이상이면 이름표를 단다)

        self.setWindowTitle(f"{APP_NAME} 자막")
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
        if cfg.overlay_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        # macOS: 도구 창은 다른 앱(Zoom 등)을 누르면 숨는다. 자막은 늘 보이게
        self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
        self.setMouseTracking(True)
        self.setMinimumSize(360, 90)
        self._restore_geometry()

    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
        self._mac_all_spaces()

    def _mac_all_spaces(self) -> None:
        """macOS: 모든 데스크톱(Spaces)과 전체 화면 앱(전체 화면 Zoom, Teams) 위에도 자막이 보이게."""
        import sys

        if sys.platform != "darwin":
            return
        try:
            import objc

            view = objc.objc_object(c_void_p=int(self.winId()))
            win = view.window()
            if win is not None:
                # NSWindowCollectionBehaviorCanJoinAllSpaces(1) | FullScreenAuxiliary(256)
                win.setCollectionBehavior_(win.collectionBehavior() | 1 | 256)
        except Exception:  # noqa: BLE001  (화면 없는 시험 환경 등)
            pass

    def _migrate_qsettings(self) -> None:
        """예전에는 불투명도, 원문 표시를 QSettings 에 따로 두었다 → 설정(config.json)으로 옮긴다."""
        s = self.settings
        if s.contains("show_source"):
            if s.value("show_source") in (False, "false", "0", 0) and self.cfg.overlay_mode == "both":
                self.cfg.overlay_mode = "target"
            s.remove("show_source")
        if s.contains("opacity"):
            try:
                self.cfg.overlay_opacity = float(s.value("opacity"))
            except (TypeError, ValueError):
                pass
            s.remove("opacity")

    # ------------------------------------------------------------------ 위치/크기
    def _restore_geometry(self) -> None:
        geo = self.settings.value("geometry")
        if geo is not None and self.restoreGeometry(geo):
            # 저장된 위치가 지금 연결된 화면 밖이면 기본 위치로
            if any(s.availableGeometry().intersects(self.frameGeometry()) for s in QGuiApplication.screens()):
                return
        screen = QGuiApplication.primaryScreen().availableGeometry()
        w, h = self.cfg.overlay_width, self.cfg.overlay_height
        w = min(w, screen.width() - 40)
        self.setGeometry(screen.x() + (screen.width() - w) // 2, screen.bottom() - h - 30, w, h)

    def save_settings(self) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("font_scale", self.font_scale)
        self.settings.sync()

    # ------------------------------------------------------------------ 상태 표시
    def set_status(self, text: str, state: str | None = None) -> None:
        self.status_text = text
        if state:
            self.state = state
        self.update()

    def set_stats(self, stt_q: int, mt_q: int, stt_s: float, mt_s: float) -> None:
        parts = []
        if stt_s:
            parts.append(f"인식 {stt_s:.1f}s")
        if mt_s:
            parts.append(f"번역 {mt_s:.1f}s")
        backlog = stt_q + mt_q
        if backlog >= 2:
            parts.append(f"대기 {backlog}")
        self.stats_text = ", ".join(parts)
        # 번역이 밀리면 지연 표시를 주황, 빨강으로 (마우스를 올리면 '번역 장치' 단추로 빠른 장치를 고를 수 있다)
        self.lag = 2 if (mt_s > 5 or backlog >= 6) else 1 if (mt_s > 2.5 or backlog >= 3) else 0
        self.update()

    def set_level(self, db: float) -> None:
        """들어오는 소리 크기 (dB). 머리줄 상태 점 옆 막대로 보인다 (소리가 실제로 들어오는지 확인용)."""
        sec = int(self.clock()) if self.clock is not None else -1
        if abs(db - self.level_db) >= 2 or (db < -60) != (self.level_db < -60) or sec != self._last_sec:
            self.level_db = db
            self._last_sec = sec
            self.update()

    def toast(self, text: str, seconds: float = 1.6) -> None:
        """머리줄에 잠깐 알림 ("복사했습니다")."""
        self._toast = text
        self._toast_until = time.monotonic() + seconds
        self.update()
        QTimer.singleShot(int(seconds * 1000) + 50, self.update)

    # ------------------------------------------------------------------ 자막 데이터
    def _row(self, seg_id: int) -> Row:
        if seg_id not in self.rows:
            out_of_order = bool(self.rows) and seg_id < next(reversed(self.rows))
            self.rows[seg_id] = Row()
            if out_of_order:  # 마이크, PC 소리 문장이 엇갈려 끝나면: 순서 보장 (seg_id 오름차순)
                self.rows = OrderedDict(sorted(self.rows.items()))
            while len(self.rows) > MAX_ROWS:
                self.rows.popitem(last=False)
        return self.rows.get(seg_id) or Row()

    def on_partial(self, seg_id: int, text: str, t0: float, speaker: str = "other") -> None:
        if speaker == "me" and not self.cfg.show_mic_in_overlay:
            return
        if seg_id in self.rows and not self.rows[seg_id].partial:
            return  # 이미 확정된 문장
        if self.rows and seg_id < next(iter(self.rows)):
            return  # 기록에서 밀려난 오래된 문장
        row = self._row(seg_id)
        row.source = text
        row.speaker = speaker
        self.update()

    def on_final(self, seg_id: int, text: str, lang: str, t0: float, t1: float, speaker: str,
                 will_translate: bool, person: int = 0) -> None:
        if speaker == "me" and not self.cfg.show_mic_in_overlay:
            return
        if not text:
            if seg_id in self.rows:
                del self.rows[seg_id]
                self.update()
            return
        row = self._row(seg_id)
        row.source = text
        row.partial = False
        row.speaker = speaker
        row.person = person
        if person > 0 and person not in self._people:
            self._people.add(person)
            self._lines_cache.clear()  # 두 번째 사람이 나오면 앞 문장들에도 이름표가 붙는다
        row.translating = will_translate
        if not will_translate:
            row.target = ""  # 말하는 도중 띄운 미리 번역이 남지 않게 (번역 멈춤, 한국어 문장)
        row.korean = not will_translate and _korean(text, lang)
        row.no_mt = not will_translate and not row.korean
        self.update()

    def on_translation(self, seg_id: int, text: str, done: bool) -> None:
        if seg_id not in self.rows:
            return
        row = self.rows[seg_id]
        row.target = text
        row.translating = not done
        self.update()

    def on_merged(self, old_ids: list, into_id: int) -> None:
        """짧은 조각 문장들을 뒤 문장 한 줄로 합친다 (번역이 한 번에 나오므로)."""
        if into_id not in self.rows:
            return
        old = [self.rows.pop(i) for i in old_ids if i in self.rows]
        row = self.rows[into_id]
        row.source = " ".join([r.source for r in old] + [row.source]).strip()
        drafts = " ".join(r.target for r in old if r.target).strip()
        if drafts and not row.target:  # 앞 조각에 띄워 둔 임시 번역은 합친 줄에서 새 번역이 나올 때까지 보여 준다
            row.target, row.translating = drafts, True
        self.update()

    def clear(self) -> None:
        self.lag, self.stats_text = 0, ""
        self.rows.clear()
        self._people.clear()
        self._anchor, self._offset = None, 0
        self.update()

    def set_names(self, names: dict) -> None:
        """화자 이름이 바뀌면 (노트 창에서 이름 붙이기) 자막의 이름표도 바꾼다."""
        self.names = dict(names)
        self.update()

    def _label(self, row: Row) -> tuple[str, QColor] | None:
        """문장 앞 이름표 ('화자 2, ', 색): 두 사람 이상 나왔거나 이름을 붙인 사람만."""
        if row.person <= 0 or row.speaker == "me":
            return None
        if len(self._people) < 2 and str(row.person) not in self.names:
            return None
        return person_label(row.person, self.names) + ", ", QColor(person_color(row.person))

    # ------------------------------------------------------------------ 모양 바꾸기 (단추, 메뉴, 설정 창)
    def _changed(self) -> None:
        self._lines_cache.clear()
        self.update()
        self.style_changed.emit()

    def set_opacity(self, value: float) -> None:
        self.cfg.overlay_opacity = min(max(value, 0.0), 1.0)
        self._changed()

    def cycle_opacity(self) -> None:
        cur = self.cfg.overlay_opacity
        nxt = next((v for v in OPACITY_STEPS if v > cur + 0.01), OPACITY_STEPS[0])
        self.set_opacity(nxt)
        self.toast(f"배경 {round(nxt * 100)}%")

    def scale_font(self, factor: float) -> None:
        self.font_scale = min(max(self.font_scale * factor, 0.5), 3.0)
        self._changed()

    def set_mode(self, mode: str) -> None:
        self.cfg.overlay_mode = mode if mode in MODES else "both"
        self._changed()

    def cycle_mode(self) -> None:
        keys = list(MODES)
        self.set_mode(keys[(keys.index(self.cfg.overlay_mode) + 1) % len(keys)] if self.cfg.overlay_mode in keys
                      else "both")
        self.toast(MODES[self.cfg.overlay_mode])

    def set_style(self, **kw) -> None:
        """overlay_text_color, overlay_bg_color, overlay_outline, overlay_bold, overlay_fade, … 를 바꾼다."""
        for k, v in kw.items():
            setattr(self.cfg, k, v)
        self._changed()

    def set_on_top(self, on: bool) -> None:
        self.cfg.overlay_on_top = on
        geo = self.geometry()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, on)
        self.setGeometry(geo)
        self.show()
        self._changed()

    def apply_config(self) -> None:
        """설정 창에서 바꾼 값을 반영한다."""
        if bool(self.windowFlags() & Qt.WindowType.WindowStaysOnTopHint) != self.cfg.overlay_on_top:
            self.set_on_top(self.cfg.overlay_on_top)
        self._lines_cache.clear()
        self.update()

    def set_click_through(self, enabled: bool) -> None:
        if enabled == self.click_through:
            return
        self.click_through = enabled
        self._hover = False
        geo = self.geometry()
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, enabled)
        self.setGeometry(geo)
        self.show()
        self.toggled_click_through.emit(enabled)
        self.update()

    # ------------------------------------------------------------------ 복사
    def copy_row(self, seg_id: int) -> None:
        row = self.rows.get(seg_id)
        if row is None or not row.copy_text():
            return
        QGuiApplication.clipboard().setText(row.copy_text())
        self.toast("복사했습니다")

    def copy_latest(self) -> None:
        for seg_id, row in reversed(self.rows.items()):
            if not row.partial and row.copy_text():
                self.copy_row(seg_id)
                return

    # ------------------------------------------------------------------ 스크롤
    @property
    def following(self) -> bool:
        return self._anchor is None

    def follow_latest(self) -> None:
        self._anchor, self._offset = None, 0
        self.update()

    def scroll_by(self, px: int) -> None:
        """px > 0 이면 지난 문장 쪽(위)으로."""
        ids = list(self.rows)
        if not ids:
            return
        last = len(ids) - 1
        bi = last if self._anchor is None else max(0, bisect_right(ids, self._anchor) - 1)
        off = (0 if self._anchor is None else self._offset) + px
        gap = self._gap_rows()
        while bi > 0 and off > self._row_height(ids[bi]) + gap:
            off -= self._row_height(ids[bi]) + gap
            bi -= 1
        while off < 0:
            if bi >= last:
                off = 0
                break
            bi += 1
            off += self._row_height(ids[bi]) + gap
        # 맨 위 문장 위로 빈 공간이 생기지 않게
        above = sum(self._row_height(i) + gap for i in ids[:bi + 1]) - gap
        view = self._body_rect().height()
        if above - off < view:
            off = max(0, above - view)
        if bi >= last and off <= 0:
            self.follow_latest()
            return
        self._anchor, self._offset = ids[bi], int(off)
        self.update()

    def newer_count(self) -> int:
        if self._anchor is None:
            return 0
        return sum(1 for i, r in self.rows.items() if i > self._anchor and (r.source or r.target))

    # ------------------------------------------------------------------ 마우스
    def _edges(self, pos: QPoint):
        w, h = self.width(), self.height()
        if pos.x() >= w - CORNER and pos.y() >= h - CORNER:
            return Qt.Edge.RightEdge | Qt.Edge.BottomEdge
        e = Qt.Edge(0)
        if pos.x() <= EDGE:
            e |= Qt.Edge.LeftEdge
        elif pos.x() >= w - EDGE:
            e |= Qt.Edge.RightEdge
        if pos.y() <= EDGE:
            e |= Qt.Edge.TopEdge
        elif pos.y() >= h - EDGE:
            e |= Qt.Edge.BottomEdge
        return e

    @staticmethod
    def _edge_cursor(e) -> Qt.CursorShape:
        lr = bool(e & (Qt.Edge.LeftEdge | Qt.Edge.RightEdge))
        tb = bool(e & (Qt.Edge.TopEdge | Qt.Edge.BottomEdge))
        if lr and tb:
            main = (e & Qt.Edge.LeftEdge and e & Qt.Edge.TopEdge) or (e & Qt.Edge.RightEdge and e & Qt.Edge.BottomEdge)
            return Qt.CursorShape.SizeFDiagCursor if main else Qt.CursorShape.SizeBDiagCursor
        if lr:
            return Qt.CursorShape.SizeHorCursor
        if tb:
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.ArrowCursor

    def _button_at(self, pos: QPoint) -> tuple[str, QRect, str] | None:
        return next((b for b in self._buttons if b[1].contains(pos)), None)

    def _press_button(self, key: str) -> None:
        if key == "smaller":
            self.scale_font(1 / 1.1)
        elif key == "bigger":
            self.scale_font(1.1)
        elif key == "bg":
            self.cycle_opacity()
        elif key == "mode":
            self.cycle_mode()
        elif key == "copy":
            self.copy_latest()
        elif key == "lock":
            self.set_click_through(True)
        elif key == "start":
            self.start_requested.emit()
        elif key == "live":
            self.live_requested.emit()
        elif key == "device":
            self.device_requested.emit()
        elif key == "sound":
            self.sound_requested.emit()
        elif key == "lang":
            self.language_requested.emit()
        elif key == "pause":
            self.pause_requested.emit()
        elif key == "end":
            self.end_requested.emit()
        elif key == "menu" and self.menu is not None:
            self.menu.exec(QCursor.pos())

    def mousePressEvent(self, e) -> None:  # noqa: N802
        pos = e.position().toPoint()
        if e.button() == Qt.MouseButton.LeftButton:
            b = self._button_at(pos)
            if b is not None:
                self._press_button(b[0])
                return
            if self._latest_rect is not None and self._latest_rect.contains(pos):
                self.follow_latest()
                return
            edges = self._edges(pos)
            if edges and self.windowHandle() is not None and self.windowHandle().startSystemResize(edges):
                return
            self._drag_from = e.globalPosition().toPoint() - self.frameGeometry().topLeft()
        elif e.button() == Qt.MouseButton.RightButton and self.menu is not None:
            self.menu.exec(e.globalPosition().toPoint())

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        pos = e.position().toPoint()
        if self._drag_from is not None and e.buttons() & Qt.MouseButton.LeftButton:
            self.move(e.globalPosition().toPoint() - self._drag_from)
            return
        b = self._button_at(pos)
        if b is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            QToolTip.showText(e.globalPosition().toPoint(), b[2], self)
            return
        QToolTip.hideText()
        if self._latest_rect is not None and self._latest_rect.contains(pos):
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            return
        self.setCursor(self._edge_cursor(self._edges(pos)))

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        self._drag_from = None

    def mouseDoubleClickEvent(self, e) -> None:  # noqa: N802
        pos = e.position().toPoint()
        if self._button_at(pos) is not None:
            return
        for rect, seg_id in self._row_rects:
            if rect.contains(pos):
                self.copy_row(seg_id)
                return

    def wheelEvent(self, e) -> None:  # noqa: N802
        dy = e.angleDelta().y() or e.angleDelta().x()
        if not dy:
            return
        mods = e.modifiers()
        if mods & Qt.KeyboardModifier.ControlModifier:
            self.scale_font(1.08 if dy > 0 else 1 / 1.08)
        elif mods & Qt.KeyboardModifier.ShiftModifier:
            self.set_opacity(self.cfg.overlay_opacity + (0.05 if dy > 0 else -0.05))
            self.toast(f"배경 {round(self.cfg.overlay_opacity * 100)}%")
        else:
            self.scroll_by(int(dy / 120 * 56 * self.font_scale))

    def enterEvent(self, e) -> None:  # noqa: N802
        if not self.click_through:
            self._hover_timer.start()

    def _show_hover(self) -> None:
        if not self.click_through and self.underMouse():
            self._hover = True
            self.update()

    def leaveEvent(self, e) -> None:  # noqa: N802
        self._hover_timer.stop()
        self._hover = False
        QToolTip.hideText()
        self.unsetCursor()
        self.update()

    # ------------------------------------------------------------------ 배치 계산
    def _font(self, px: float, weight: QFont.Weight = QFont.Weight.Normal, italic: bool = False) -> QFont:
        from .osutil import ui_font

        f = QFont(ui_font(self.cfg.font_family))
        f.setPixelSize(max(8, int(round(px))))
        f.setWeight(weight)
        f.setItalic(italic)
        return f

    def _fonts(self) -> dict[str, QFont]:
        bold = self.cfg.overlay_bold
        w_tgt = QFont.Weight.DemiBold if bold in ("target", "both") else QFont.Weight.Normal
        w_src = QFont.Weight.DemiBold if bold == "both" else QFont.Weight.Normal
        s, t = self.cfg.font_size_source * self.font_scale, self.cfg.font_size_target * self.font_scale
        return {"src": self._font(s, w_src), "src_i": self._font(s, w_src, italic=True), "tgt": self._font(t, w_tgt)}

    def _colors(self) -> dict[str, QColor]:
        base = QColor(self.cfg.overlay_text_color)
        if not base.isValid():
            base = QColor(255, 255, 255)
        gray = QColor(150, 158, 170)
        # 아직 쓰는 중(임시, 미리 번역)인 번역은 확정된 것보다 확실히 흐리게
        return {"tgt": base, "tgt_pending": _mix(base, gray, 0.5), "src": _mix(base, gray, 0.3),
                "src_partial": _mix(base, gray, 0.55)}

    def _header_height(self) -> int:
        return QFontMetrics(self._font(12 * min(self.font_scale, 1.3))).height()

    def _body_rect(self) -> QRect:
        r = self.rect().adjusted(1, 1, -1, -1)
        inner = r.adjusted(16, 8, -16, -10)
        top = inner.top() + self._header_height() + 6
        return QRect(inner.left(), top, inner.width() - 6, inner.bottom() - top)

    def _gap_rows(self) -> int:
        return int(10 * self.font_scale)

    def _gap_lines(self) -> int:
        return int(3 * self.font_scale)

    def _blocks(self, row: Row, fonts: dict, colors: dict, last: bool = True) -> list[tuple[QFont, QColor, str]]:
        """한 문장(줄)을 이루는 글 덩어리들: (글꼴, 색, 글).

        last: 맨 아래(최신) 문장인지. 번역을 기다리는 앞 조각들("Um," "Well, if that is so abundant,")은
        뒤 문장과 함께 번역되므로 조각마다 '…' 줄을 두지 않는다 (자리만 차지해서)."""
        if row.partial and not self.cfg.overlay_show_partial:
            return []  # 미확정 문장 숨기기: 문장이 끝나 확정되면 나타난다
        # 한국어 원문은 번역 글꼴로 크게. 말하는 중인 한국어도 ('번역만' 표시에서 '…' 로 가리지 않게)
        if row.korean or (row.partial and row.source and _korean(row.source, "")):
            color = colors["tgt_pending"] if row.partial else colors["tgt"]
            blocks = [(fonts["tgt"], color, row.source)] if row.source else []
        else:
            blocks = self._foreign_blocks(row, fonts, colors, last)
        if blocks and row.speaker == "me":  # 내 말은 앞에 '나' 를 붙이고 색을 달리한다
            f0, _, t0 = blocks[0]
            blocks[0] = (f0, C_ME, "나, " + t0)
        label = self._label(row) if blocks else None
        if label is not None:  # 이름표 글자는 _draw_lines 가 사람 색으로 칠한다
            f0, c0, t0 = blocks[0]
            blocks[0] = (f0, c0, label[0] + t0)
        return blocks

    def _foreign_blocks(self, row: Row, fonts: dict, colors: dict, last: bool) -> list[tuple[QFont, QColor, str]]:
        """번역할(또는 번역하지 않는) 외국어 문장: 표시 방식(원문+번역 / 번역만 / 원문만)에 따라."""
        mode = self.cfg.overlay_mode
        src = []
        if row.source:
            src = [(fonts["src_i"] if row.partial else fonts["src"],
                    colors["src_partial"] if row.partial else colors["src"], row.source)]
        tgt = []
        if row.target:
            tgt = [(fonts["tgt"], colors["tgt_pending"] if row.translating else colors["tgt"], row.target)]
        elif row.translating and last:
            tgt = [(fonts["tgt"], colors["tgt_pending"], "…")]
        if mode == "source":
            blocks = src
        elif mode == "target":
            if tgt:
                blocks = tgt
            elif row.partial:
                blocks = [(fonts["tgt"], colors["src_partial"], "…")] if row.source else []
            elif row.translating:
                blocks = []  # 뒤 문장과 함께 번역될 앞 조각
            else:
                blocks = src  # 번역하지 않는 문장(번역 멈춤 등)은 원문이라도
        else:
            blocks = tgt + src if self.cfg.overlay_target_first else src + tgt
        return blocks

    def _lines(self, font: QFont, text: str, width: int) -> tuple[list[tuple[str, float]], int]:
        """글을 너비에 맞춰 줄로 나눈다: ([(줄 글, 기준선 y)], 높이). 같은 입력은 다시 계산하지 않는다."""
        key = (font.family(), font.pixelSize(), int(font.weight().value) if hasattr(font.weight(), "value")
               else int(font.weight()), font.italic(), text, width)
        hit = self._lines_cache.get(key)
        if hit is not None:
            return hit
        layout = QTextLayout(text, font)
        opt = QTextOption()
        opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        layout.setTextOption(opt)
        layout.beginLayout()
        y = 0.0
        out: list[tuple[str, float]] = []
        while True:
            line = layout.createLine()
            if not line.isValid():
                break
            line.setLineWidth(max(10, width))
            line.setPosition(QPointF(0, y))
            out.append((text[line.textStart(): line.textStart() + line.textLength()].rstrip(), y + line.ascent()))
            y += line.height()
        layout.endLayout()
        if len(self._lines_cache) > 4000:
            self._lines_cache.clear()
        res = (out, int(round(y)))
        self._lines_cache[key] = res
        return res

    def _row_height(self, seg_id: int) -> int:
        row = self.rows.get(seg_id)
        if row is None:
            return 0
        width = self._body_rect().width()
        blocks = self._blocks(row, self._fonts(), self._colors(), last=seg_id == next(reversed(self.rows)))
        if not blocks:
            return 0
        hs = [self._lines(f, t, width)[1] for f, _, t in blocks]
        return sum(hs) + self._gap_lines() * (len(hs) - 1)

    # ------------------------------------------------------------------ 그리기
    def _draw_lines(self, p: QPainter, font: QFont, lines, x: int, y: int, color: QColor, alpha: float,
                    label: tuple[str, QColor] | None = None) -> None:
        """label: 첫 줄 맨 앞의 이름표 글자와 그 색 (나머지 글은 color)."""
        outline = int(self.cfg.overlay_outline)
        c = QColor(color)
        c.setAlphaF(c.alphaF() * alpha)
        pieces: list[tuple[str, QColor, float, float]] = []  # (글, 색, x, 기준선 y)
        for n, (text, base) in enumerate(lines):
            if n == 0 and label is not None and text.startswith(label[0]):
                lc = QColor(label[1])
                lc.setAlphaF(lc.alphaF() * alpha)
                w = QFontMetricsF(font).horizontalAdvance(label[0])
                pieces += [(label[0], lc, x, y + base), (text[len(label[0]):], c, x + w, y + base)]
            else:
                pieces.append((text, c, x, y + base))
        if outline > 0:  # 글자 테두리: 배경을 투명하게 해도 영상 위에서 읽히게
            pen = QPen(QColor(0, 0, 0, int(235 * alpha)), outline * 2.2)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            paths = []
            for text, col, px, py in pieces:
                path = QPainterPath()
                path.addText(QPointF(px, py), font, text)
                paths.append((path, col))
            for path, _ in paths:
                p.strokePath(path, pen)
            for path, col in paths:
                p.fillPath(path, col)
            return
        p.setFont(font)
        shadow = QColor(0, 0, 0, int(170 * alpha))
        for text, col, px, py in pieces:
            p.setPen(shadow)
            p.drawText(QPointF(px + 1, py + 1), text)
            p.setPen(col)
            p.drawText(QPointF(px, py), text)

    def set_idle(self, idle: bool) -> None:
        self.idle = idle
        if idle:  # 지난 기록의 '번역 밀림' 경고, 시간을 다음 기록까지 들고 가지 않는다
            self.lag, self.stats_text = 0, ""
        self.update()

    def _draw_start_button(self, p: QPainter, body: QRect, font: QFont) -> None:
        """기록 전: 자막 자리 가운데에 '● 기록 시작' 단추 (마우스를 올리지 않아도 보인다)."""
        f = self._font(font.pixelSize() * 1.25, QFont.Weight.DemiBold)
        fm = QFontMetrics(f)
        label = "     기록 시작"  # 앞 칸에 빨간 녹음 점을 그린다
        hint = fmt_hotkey(self.cfg.hotkey_pause)
        w = fm.horizontalAdvance(label) + 40
        h = fm.height() + 16
        rect = QRect(body.center().x() - w // 2, body.center().y() - h // 2, w, h)
        hot = rect.contains(self.mapFromGlobal(QCursor.pos()))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(59, 116, 240, 245) if hot else QColor(37, 99, 235, 225))
        p.drawRoundedRect(rect, 8, 8)
        p.setFont(f)
        p.setPen(QColor(255, 255, 255))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
        tw = fm.horizontalAdvance(label)
        dot_r = max(4, fm.height() // 4)
        cx = rect.center().x() - tw // 2 + fm.horizontalAdvance("  ")
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 80, 80))
        p.drawEllipse(QPoint(cx, rect.center().y() + 1), dot_r, dot_r)
        # 옆에 '자막만' (녹음, 저장 없이): 조용한 단추
        lf = self._font(font.pixelSize() * 1.1, QFont.Weight.DemiBold)
        live_label = "자막만"
        lw = QFontMetrics(lf).horizontalAdvance(live_label) + 28
        live_rect = QRect(rect.right() + 10, rect.top(), lw, h)
        hot2 = live_rect.contains(self.mapFromGlobal(QCursor.pos()))
        p.setPen(QPen(QColor(255, 255, 255, 70), 1))
        p.setBrush(QColor(70, 76, 92, 235) if hot2 else QColor(28, 31, 38, 215))
        p.drawRoundedRect(live_rect, 8, 8)
        p.setFont(lf)
        p.setPen(QColor(255, 255, 255, 235))
        p.drawText(live_rect, Qt.AlignmentFlag.AlignCenter, live_label)
        self._buttons.append(("live", live_rect, "녹음, 저장 없이 실시간으로 받아 적고 번역만 합니다"))
        p.setFont(font)
        hw = QFontMetrics(font).horizontalAdvance(hint) + 16
        hint_rect = QRect(live_rect.right() + 8, rect.center().y() - QFontMetrics(font).height() // 2 - 3, hw,
                          QFontMetrics(font).height() + 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(14, 16, 22, 200))
        p.drawRoundedRect(hint_rect, 9, 9)
        p.setPen(QColor(255, 255, 255, 200))
        p.drawText(hint_rect, Qt.AlignmentFlag.AlignCenter, hint)
        self._buttons.append(("start", rect, "녹음과 받아 적기를 시작합니다"))

    def _draw_buttons(self, p: QPainter, right: int, top: int, h: int, font: QFont,
                      only: tuple[str, ...] | None = None) -> int:
        """머리줄 오른쪽에 조절 단추들을 그리고, 가장 왼쪽 단추의 x 를 돌려준다."""
        fm = QFontMetrics(font)
        items = [
            ("menu", "⋯", "메뉴 (오른쪽 클릭과 같음)"),
        ]
        if self.idle:
            items.insert(0, ("start", "● 기록 시작", "녹음과 받아 적기를 시작합니다"))
            items.insert(1, ("live", "자막만", "녹음, 저장 없이 실시간으로 받아 적고 번역만 합니다"))
        elif self.clock is not None:
            items += [("end", "■ 끝내기" if self.live_only else "■ 기록 종료",
                       "자막만 보기를 끝냅니다 (저장하지 않음)" if self.live_only else "기록을 끝내고 회의록을 저장합니다"),
                      ("pause", "▶ 계속" if self.paused else "❚❚ 일시정지",
                       f"듣기를 잠시 멈춥니다 ({fmt_hotkey(self.cfg.hotkey_pause)})")]
        items.append(("sound", "소리 켬" if self.sound_on else "소리 끔",
                      "회의 소리를 이어폰이나 스피커로 듣기 / 소리 내지 않기 (Teams, Zoom 스피커가 'CABLE Input' 일 때)"))
        if self.lang_label:
            items.append(("lang", self.lang_label, "회의 언어 바꾸기 (영어 = 한국어로 번역, 한국어 = 받아 적기만)"))
        if self.device_label:
            warn = ", 번역이 밀립니다" if self.lag else ""
            label = self.device_label if self.device_label.endswith("…") else f"{self.device_label} 모드"
            items.append(("device", label, f"모드 바꾸기 (절전 = 외장 GPU 없이, 고성능 = 외장 GPU 로 번역){warn}"))
        items += [
            ("lock", "클릭 통과", f"자막 뒤 창을 누를 수 있게 합니다 ({fmt_hotkey(self.cfg.hotkey_click_through)}로 해제)"),
            ("mode", MODES.get(self.cfg.overlay_mode, "원문+번역"), "표시 내용: 원문+번역 → 번역만 → 원문만"),
            ("bg", f"배경 {round(self.cfg.overlay_opacity * 100)}%", "배경 진하기 (Shift+휠)"),
            ("bigger", "가+", "글자 크게 (Ctrl+휠)"),
            ("smaller", "가−", "글자 작게 (Ctrl+휠)"),
        ]
        if only is not None:
            items = [it for it in items if it[0] in only]
        self._buttons = []
        x = right
        mouse = self.mapFromGlobal(QCursor.pos())
        p.setFont(font)
        for key, label, tip in items:
            w = fm.horizontalAdvance(label) + 14
            rect = QRect(x - w, top - 2, w, h + 4)
            hot = rect.contains(mouse)
            p.setPen(Qt.PenStyle.NoPen)
            bg = QColor(70, 76, 92, 225) if hot else QColor(28, 31, 38, 190)
            if key == "start":
                bg = QColor(59, 116, 240, 245) if hot else QColor(37, 99, 235, 225)
            elif key == "end":  # 노트 창 '기록 종료' 와 같은 붉은 단추
                bg = QColor(90, 42, 49, 240) if hot else QColor(58, 31, 36, 225)
            if key == "device" and self.lag:
                bg = LAG_COLORS[self.lag].darker(160 if not hot else 120)
            p.setBrush(bg)
            p.drawRoundedRect(rect, 5, 5)
            p.setPen(QColor(255, 180, 171) if key == "end" else QColor(255, 255, 255, 235))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
            self._buttons.append((key, rect, tip))
            x -= w + (12 if key == "end" else 4)  # '기록 종료' 는 다른 단추와 조금 떨어뜨린다
        return x

    def paintEvent(self, e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        r = self.rect().adjusted(1, 1, -1, -1)

        # 배경 (0% 여도 아주 옅게 칠한다: 완전히 투명한 곳은 마우스가 통과해 창을 잡을 수 없다)
        path = QPainterPath()
        path.addRoundedRect(r, 14, 14)
        bg = QColor(self.cfg.overlay_bg_color)
        if not bg.isValid():
            bg = QColor(14, 16, 22)
        alpha = max(3, int(self.cfg.overlay_opacity * 255))
        if self.idle and not self.rows:
            # 기록 전: 반투명 (설정한 불투명도의 60%, 기본 0.78 이면 약 47%). 다 투명하면 창이 어디 있는지 안 보였다
            # (2026-12-11 요청). 마우스를 올리면 설정한 불투명도 그대로
            alpha = alpha if self._hover else max(60, int(alpha * 0.6))
        bg.setAlpha(alpha)
        p.fillPath(path, bg)
        edge_alpha = 14 if self.click_through else (60 if self._hover else 26)
        p.setPen(QPen(QColor(255, 255, 255, edge_alpha), 1))
        p.drawPath(path)

        inner = r.adjusted(16, 8, -16, -10)

        # 머리줄: 상태 점 + 상태 문구 / 오른쪽에 지연 시간 (마우스를 올리면 조절 단추)
        hfont = self._font(12 * min(self.font_scale, 1.3))
        p.setFont(hfont)
        hfm = QFontMetrics(hfont)
        hh = hfm.height()
        dot = DOT.get(self.state, DOT["loading"])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(dot)
        p.drawEllipse(QPoint(inner.left() + 4, inner.top() + hh // 2), 4, 4)
        left = inner.left() + 14
        if self.clock is not None and not self.idle:  # 기록 중: 'REC 12:34' (노트 창과 같은 빨강)
            rf = self._font(hfont.pixelSize(), QFont.Weight.DemiBold)
            p.setFont(rf)
            word = "자막 " if self.live_only else "REC "
            rec = ("❚❚ " if self.paused else word) + _fmt_clock(self.clock())
            p.setPen(DOT["paused"] if self.paused else (C_LIVE if self.live_only else C_REC))
            p.drawText(QRect(left, inner.top(), 200, hh), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       rec)
            left += QFontMetrics(rf).horizontalAdvance(rec) + 8
            p.setFont(hfont)
            p.setPen(Qt.PenStyle.NoPen)
        if self.state == "live":  # 들어오는 소리 크기: 막대 4개 (-50, -40, -30, -20 dB 를 넘으면 하나씩)
            bw, gap = 3, 2
            for i, th in enumerate((-50, -40, -30, -20)):
                bh = int(hh * (0.35 + 0.15 * i))
                on = self.level_db > th
                p.setBrush(QColor(120, 220, 150, 230) if on else QColor(255, 255, 255, 45))
                p.drawRect(QRect(left + i * (bw + gap), inner.top() + (hh + bh) // 2 - bh + 1, bw, bh))
            left += 4 * (bw + gap) + 6
        status = self.status_text
        if time.monotonic() < self._toast_until:
            status = self._toast
        elif self.click_through:
            status += f", 클릭 통과 중 ({fmt_hotkey(self.cfg.hotkey_click_through)}로 해제)"
        if self._hover and not self.click_through:
            right_end = self._draw_buttons(p, inner.right(), inner.top(), hh, hfont)
        elif self.idle and not self.click_through and self.rows:
            # 기록이 끝난 뒤(자막이 남아 있을 때)에도 머리줄 오른쪽에서 바로 새 기록을 시작할 수 있게
            self._buttons = []
            right_end = self._draw_buttons(p, inner.right(), inner.top(), hh, hfont, only=("start", "live"))
        else:
            self._buttons = []
            # 인식, 번역 시간은 늘 보이면 눈을 끈다: 켜 두었거나 번역이 밀릴 때만 (주황, 빨강)
            stats = self.stats_text if (self.cfg.overlay_show_stats or self.lag) else ""
            right_end = inner.right() - (hfm.horizontalAdvance(stats) + 8 if stats else 0)
            if stats:
                p.setPen(LAG_COLORS.get(self.lag, C_HEADER))
                p.drawText(QRect(left, inner.top(), inner.right() - left, hh),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, stats)
        p.setFont(hfont)
        status_rect = QRect(left, inner.top(), max(0, right_end - left - 6), hh)
        status = hfm.elidedText(status, Qt.TextElideMode.ElideRight, max(0, right_end - left - 6))
        if self.idle and not self.rows and not self._hover:  # 바탕이 투명한 대기 화면: 글 뒤에만 어두운 바탕
            pill = QRect(inner.left() - 6, inner.top() - 3, left - inner.left() + hfm.horizontalAdvance(status) + 14,
                         hh + 6)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(14, 16, 22, 200))
            p.drawRoundedRect(pill, 9, 9)
        p.setPen(QColor(0, 0, 0, 150))  # 배경을 투명하게 해도 읽히게 옅은 그림자
        p.drawText(status_rect.translated(1, 1), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, status)
        p.setPen(C_HEADER)
        p.drawText(status_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, status)

        # 자막: 최신 문장을 맨 아래에, 위로 쌓는다. 스크롤했으면 그 문장이 맨 아래.
        body = self._body_rect()
        fonts, colors = self._fonts(), self._colors()
        gap_rows, gap_lines = self._gap_rows(), self._gap_lines()
        ids = list(self.rows)
        self._row_rects = []
        self._latest_rect = None
        p.save()
        clip = body.adjusted(-12, -2, 4, 2)  # 왼쪽은 '쓰는 중' 막대 자리
        p.setClipRect(clip)
        if not ids and self.state == "live":
            lines, h = self._lines(fonts["src_i"], "소리를 기다리는 중…", body.width())
            self._draw_lines(p, fonts["src_i"], lines, body.left(), body.bottom() - h, colors["src_partial"], 0.8)
        if not ids and self.idle and not self.click_through:
            self._draw_start_button(p, body, hfont)
        following = self._anchor is None
        latest_pending = False
        if ids:
            bi = len(ids) - 1 if following else max(0, bisect_right(ids, self._anchor) - 1)
            y = body.bottom() + (0 if following else self._offset)
            limit = self.cfg.overlay_lines if following else 0
            shown = 0
            first_idx = bi
            # 먼저 무엇을 어디에 그릴지 정한다. 창 높이에 다 들어가지 않는 맨 위 문장도 들어가는 만큼 보여 준다
            # (통째로 빼면 그 자리가 빈 여백으로 남는다). 잘린 위 끝은 아래에서 부드럽게 흐려진다.
            plan = []  # (줄 id, 문장, 배치, 높이, y, 흐림, 쓰는 중, 이름표)
            for idx in range(bi, -1, -1):
                row = self.rows[ids[idx]]
                blocks = self._blocks(row, fonts, colors, last=idx == len(ids) - 1)
                if not blocks:
                    continue
                laid = [(f, c, self._lines(f, t, body.width())) for f, c, t in blocks]
                total = sum(h for _, _, (_, h) in laid) + gap_lines * (len(laid) - 1)
                y -= total
                pending = row.partial or row.translating
                if shown == 0:
                    latest_pending = pending
                # 화면에 그린 순서 (건너뛴 조각은 세지 않는다). 맨 아래가 아직 쓰는 중이면 그 위의 확정 문장부터 흐려진다
                age = max(0, shown - 1) if latest_pending else shown
                if not self.cfg.overlay_fade:
                    alpha = 1.0
                elif following:
                    alpha = (1.0, 0.78, 0.6, 0.48)[min(age, 3)]
                else:
                    alpha = 0.92
                plan.append((ids[idx], row, laid, total, y, alpha, pending, self._label(row)))
                first_idx = idx
                shown += 1
                y -= gap_rows
                if y < body.top() or (limit and shown >= limit):
                    break
            # 위가 잘리는 문장이 있으면 따로 그린 뒤 위 끝을 투명하게 흐려서 얹는다 (글자가 칼로 자른 듯 끊기지 않게)
            cut = bool(plan) and plan[-1][4] < clip.top()
            layer = lp = None
            dst = p
            if cut:
                dpr = self.devicePixelRatioF()
                size = QSize(int(clip.width() * dpr) + 1, int(clip.height() * dpr) + 1)
                layer = getattr(self, "_layer", None)
                if layer is None or layer.size() != size or layer.devicePixelRatio() != dpr:
                    # 소리 막대, 미리 번역으로 초당 여러 번 다시 그리므로 창 크기가 그대로면 같은 판을 다시 쓴다
                    layer = QImage(size, QImage.Format.Format_ARGB32_Premultiplied)
                    layer.setDevicePixelRatio(dpr)
                    self._layer = layer
                layer.fill(Qt.GlobalColor.transparent)
                lp = QPainter(layer)
                lp.setRenderHint(QPainter.RenderHint.Antialiasing)
                lp.setRenderHint(QPainter.RenderHint.TextAntialiasing)
                lp.translate(-clip.left(), -clip.top())
                dst = lp
            for seg_id, row, laid, total, top, alpha, pending, label in plan:
                if pending:  # 아직 바뀔 수 있는 줄: 왼쪽에 가는 파란 막대
                    dst.setPen(Qt.PenStyle.NoPen)
                    dst.setBrush(QColor(59, 130, 246, 170))
                    dst.drawRoundedRect(QRect(body.left() - 9, top + 2, 3, max(6, total - 4)), 1.5, 1.5)
                yy = top
                for k, (font, color, (lines, h)) in enumerate(laid):
                    self._draw_lines(dst, font, lines, body.left(), yy, color, alpha, label if k == 0 else None)
                    yy += h + gap_lines
                self._row_rects.append((QRect(body.left(), top, body.width(), total), seg_id))
            if cut:
                fade = max(8, min(QFontMetrics(fonts["tgt"]).height(), clip.height() // 3))
                lp.resetTransform()
                lp.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
                grad = QLinearGradient(0, 0, 0, fade)
                grad.setColorAt(0.0, QColor(0, 0, 0, 0))
                grad.setColorAt(1.0, QColor(0, 0, 0, 255))
                lp.fillRect(QRectF(0, 0, clip.width() + 1, fade), grad)
                lp.end()
                p.drawImage(clip.topLeft(), layer)
        p.restore()
        if ids:
            # 오른쪽 스크롤 표시: 지난 문장이 더 있거나 올려 보는 중일 때
            if first_idx > 0 or not following:
                n = len(ids)
                track = QRect(r.right() - 9, body.top(), 3, body.height())
                top_f, bot_f = first_idx / n, (bi + 1) / n
                thumb_h = max(14, int(track.height() * (bot_f - top_f)))
                thumb_y = min(track.bottom() - thumb_h, track.top() + int(track.height() * top_f))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255, 255, 255, 22))
                p.drawRoundedRect(track, 1.5, 1.5)
                p.setBrush(QColor(255, 255, 255, 110 if self._hover or not following else 60))
                p.drawRoundedRect(QRect(track.left(), thumb_y, 3, thumb_h), 1.5, 1.5)

        # 올려 보는 중이면: 아래에 '최신 문장으로' 단추
        if not following:
            n_new = self.newer_count()
            label = f"↓ 최신 문장으로  (새 문장 {n_new})" if n_new else "↓ 최신 문장으로"
            f = self._font(12)
            fm = QFontMetrics(f)
            w, h = fm.horizontalAdvance(label) + 22, fm.height() + 8
            rect = QRect(r.center().x() - w // 2, r.bottom() - h - 6, w, h)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(60, 130, 230, 230))
            p.drawRoundedRect(rect, h // 2, h // 2)
            p.setFont(f)
            p.setPen(QColor(255, 255, 255))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
            self._latest_rect = rect

        # 오른쪽 아래 크기 조절 표시
        if not self.click_through:
            p.setPen(QPen(QColor(255, 255, 255, 70 if self._hover else 40), 1.2))
            br = r.bottomRight()
            for k in (4, 8, 12):
                p.drawLine(br.x() - k, br.y() - 3, br.x() - 3, br.y() - k)
        p.end()
