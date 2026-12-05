"""반투명 자막 창 (항상 위, 테두리 없음, 클릭 통과 전환 가능)."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from PySide6.QtCore import QPoint, QRect, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QMenu, QSizeGrip, QWidget

from .config import Config

# 색 (어두운 반투명 배경 위)
C_SOURCE = QColor(200, 207, 217)
C_SOURCE_PARTIAL = QColor(165, 172, 184)
C_TARGET = QColor(255, 255, 255)
C_TARGET_PENDING = QColor(205, 212, 222)
C_HEADER = QColor(255, 255, 255, 140)
C_SHADOW = QColor(0, 0, 0, 170)
C_ME = QColor(120, 200, 190)  # 내 마이크 문장 표시
DOT = {"loading": QColor(240, 180, 60), "live": QColor(80, 200, 120), "paused": QColor(150, 150, 150),
       "error": QColor(235, 90, 80)}


@dataclass
class Row:
    source: str = ""
    target: str = ""
    partial: bool = True  # 원문이 아직 중간 결과인지
    translating: bool = False  # 번역 생성 중인지
    skip_translation: bool = False  # 원문이 이미 한국어라 번역하지 않음
    speaker: str = "other"


class CaptionOverlay(QWidget):
    toggled_click_through = Signal(bool)

    def __init__(self, cfg: Config):
        super().__init__(None)
        self.cfg = cfg
        self.settings = QSettings("NpuCaption", "Overlay")
        self.rows: OrderedDict[int, Row] = OrderedDict()
        self.state = "loading"
        self.status_text = "준비 중…"
        self.stats_text = ""
        self.click_through = False
        self.opacity = float(self.settings.value("opacity", cfg.overlay_opacity))
        self.font_scale = float(self.settings.value("font_scale", 1.0))
        self.show_source = self.settings.value("show_source", True) in (True, "true", "1", 1)
        self._drag_from: QPoint | None = None
        self.menu: QMenu | None = None

        self.setWindowTitle("NPU 실시간 자막")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setMinimumSize(420, 110)
        self.grip = QSizeGrip(self)
        self.grip.setFixedSize(16, 16)
        self._restore_geometry()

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
        self.settings.setValue("opacity", self.opacity)
        self.settings.setValue("font_scale", self.font_scale)
        self.settings.setValue("show_source", self.show_source)
        self.settings.sync()

    def resizeEvent(self, e) -> None:  # noqa: N802
        self.grip.move(self.width() - self.grip.width() - 4, self.height() - self.grip.height() - 4)
        super().resizeEvent(e)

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
        self.stats_text = " · ".join(parts)
        self.update()

    # ------------------------------------------------------------------ 자막 데이터
    def _row(self, seg_id: int) -> Row:
        if seg_id not in self.rows:
            self.rows[seg_id] = Row()
            # 순서 보장 (seg_id 오름차순)
            self.rows = OrderedDict(sorted(self.rows.items()))
            while len(self.rows) > max(1, self.cfg.overlay_lines):
                self.rows.popitem(last=False)
        return self.rows[seg_id]

    def on_partial(self, seg_id: int, text: str, t0: float, speaker: str = "other") -> None:
        if speaker == "me" and not self.cfg.show_mic_in_overlay:
            return
        if seg_id in self.rows and not self.rows[seg_id].partial:
            return  # 이미 확정된 문장
        if self.rows and seg_id < next(iter(self.rows)):
            return  # 화면에서 밀려난 오래된 문장
        row = self._row(seg_id)
        row.source = text
        row.speaker = speaker
        self.update()

    def on_final(self, seg_id: int, text: str, lang: str, t0: float, t1: float, speaker: str,
                 will_translate: bool) -> None:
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
        row.translating = will_translate
        row.skip_translation = not will_translate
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
        self.rows.clear()
        self.update()

    # ------------------------------------------------------------------ 설정 변경
    def set_opacity(self, value: float) -> None:
        self.opacity = min(max(value, 0.05), 1.0)
        self.update()

    def scale_font(self, factor: float) -> None:
        self.font_scale = min(max(self.font_scale * factor, 0.6), 2.5)
        self.update()

    def set_show_source(self, show: bool) -> None:
        self.show_source = show
        self.update()

    def set_click_through(self, enabled: bool) -> None:
        if enabled == self.click_through:
            return
        self.click_through = enabled
        geo = self.geometry()
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, enabled)
        self.grip.setVisible(not enabled)
        self.setGeometry(geo)
        self.show()
        self.toggled_click_through.emit(enabled)
        self.update()

    # ------------------------------------------------------------------ 마우스
    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag_from = e.globalPosition().toPoint() - self.frameGeometry().topLeft()
        elif e.button() == Qt.MouseButton.RightButton and self.menu is not None:
            self.menu.exec(e.globalPosition().toPoint())

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._drag_from is not None and e.buttons() & Qt.MouseButton.LeftButton:
            self.move(e.globalPosition().toPoint() - self._drag_from)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        self._drag_from = None

    def wheelEvent(self, e) -> None:  # noqa: N802
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.scale_font(1.08 if e.angleDelta().y() > 0 else 1 / 1.08)

    # ------------------------------------------------------------------ 그리기
    def _font(self, px: float, weight: QFont.Weight = QFont.Weight.Normal, italic: bool = False) -> QFont:
        f = QFont(self.cfg.font_family)
        f.setPixelSize(max(8, int(round(px))))
        f.setWeight(weight)
        f.setItalic(italic)
        return f

    def _draw_text(self, p: QPainter, rect: QRect, flags, text: str, color: QColor, alpha: float) -> None:
        shadow = QColor(C_SHADOW)
        shadow.setAlphaF(shadow.alphaF() * alpha)
        p.setPen(shadow)
        p.drawText(rect.translated(1, 1), flags, text)
        c = QColor(color)
        c.setAlphaF(c.alphaF() * alpha)
        p.setPen(c)
        p.drawText(rect, flags, text)

    def paintEvent(self, e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        r = self.rect().adjusted(1, 1, -1, -1)

        # 배경
        path = QPainterPath()
        path.addRoundedRect(r, 14, 14)
        p.fillPath(path, QColor(14, 16, 22, int(self.opacity * 255)))
        p.setPen(QPen(QColor(255, 255, 255, 26 if not self.click_through else 14), 1))
        p.drawPath(path)

        pad = 18
        inner = r.adjusted(pad, 10, -pad, -12)

        # 머리줄: 상태 점 + 상태 문구 / 오른쪽에 지연 시간
        hfont = self._font(12 * min(self.font_scale, 1.3))
        p.setFont(hfont)
        hfm = QFontMetrics(hfont)
        hh = hfm.height()
        dot = DOT.get(self.state, DOT["loading"])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(dot)
        p.drawEllipse(QPoint(inner.left() + 4, inner.top() + hh // 2), 4, 4)
        status = self.status_text
        if self.click_through:
            status += f"   ·   클릭 통과 중 ({self.cfg.hotkey_click_through.upper()} 로 해제)"
        left_rect = QRect(inner.left() + 14, inner.top(), inner.width() - 14, hh)
        p.setPen(C_HEADER)
        stats_w = hfm.horizontalAdvance(self.stats_text) + 8 if self.stats_text else 0
        p.drawText(left_rect.adjusted(0, 0, -stats_w, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   hfm.elidedText(status, Qt.TextElideMode.ElideRight, left_rect.width() - stats_w))
        if self.stats_text:
            p.drawText(left_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self.stats_text)

        # 자막: 최신 문장을 맨 아래에, 위로 쌓으며 넘치면 오래된 것부터 잘린다
        body = QRect(inner.left(), inner.top() + hh + 8, inner.width(), inner.bottom() - (inner.top() + hh + 8))
        p.save()
        p.setClipRect(body)
        f_src = self._font(self.cfg.font_size_source * self.font_scale)
        f_src_i = self._font(self.cfg.font_size_source * self.font_scale, italic=True)
        f_tgt = self._font(self.cfg.font_size_target * self.font_scale, QFont.Weight.DemiBold)
        flags = Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap
        y = body.bottom()
        gap_rows = int(10 * self.font_scale)
        gap_lines = int(3 * self.font_scale)
        rows = list(self.rows.values())
        if not rows and self.state == "live":
            p.setFont(f_src_i)
            self._draw_text(p, body, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
                            "소리를 기다리는 중…", C_SOURCE_PARTIAL, 0.8)
        for age, row in enumerate(reversed(rows)):
            alpha = (1.0, 0.72, 0.5, 0.38)[min(age, 3)]
            blocks: list[tuple[QFont, QColor, str]] = []
            if self.show_source or row.skip_translation:
                if row.source:
                    if row.skip_translation:  # 한국어 원문은 번역 글꼴로 크게
                        blocks.append((f_tgt, C_TARGET, row.source))
                    else:
                        blocks.append((f_src_i if row.partial else f_src,
                                       C_SOURCE_PARTIAL if row.partial else C_SOURCE, row.source))
            if not row.skip_translation:
                if row.target:
                    blocks.append((f_tgt, C_TARGET_PENDING if row.translating else C_TARGET, row.target))
                elif row.translating:
                    blocks.append((f_tgt, C_TARGET_PENDING, "…"))
            if not blocks:
                continue
            if row.speaker == "me":  # 내 말은 앞에 '나' 를 붙이고 색을 달리한다
                f0, _, t0 = blocks[0]
                blocks[0] = (f0, C_ME, "나 · " + t0)
            heights = [QFontMetrics(f).boundingRect(QRect(0, 0, body.width(), 100000), flags, t).height()
                       for f, _, t in blocks]
            total = sum(heights) + gap_lines * (len(blocks) - 1)
            y -= total
            yy = y
            for (font, color, text), h in zip(blocks, heights):
                p.setFont(font)
                self._draw_text(p, QRect(body.left(), yy, body.width(), h), flags, text, color, alpha)
                yy += h + gap_lines
            y -= gap_rows
            if y < body.top():
                break
        p.restore()
        p.end()
