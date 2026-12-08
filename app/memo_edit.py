"""타임스탬프 메모 편집기.

각 줄(문단)을 처음 쓰기 시작한 순간의 녹음 시각을 줄 왼쪽에 표시한다 (클로바노트 방식).
시각은 QTextBlock.userState 에 0.1초 단위 정수로 저장한다 (-1 = 아직 없음).
왼쪽 시각을 누르면 timestamp_clicked(초) 신호가 나간다 → 그 시점부터 녹음 재생.
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QTextCursor
from PySide6.QtWidgets import QPlainTextEdit, QWidget

from .session import MemoLine, fmt_ts

C_TS = QColor(133, 133, 139)  # 시각: 흐린 글자 (노트 창 기록의 시각과 같은 색)
C_TS_NONE = QColor(74, 74, 78)
C_GUTTER_BG = QColor(25, 25, 27)  # 메모 칸(카드)과 같은 색 #19191b
C_GUTTER_LINE = QColor(237, 237, 237, 20)


class _Gutter(QWidget):
    def __init__(self, editor: "MemoEdit"):
        super().__init__(editor)
        self.editor = editor
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("누르면 이 시점부터 녹음을 재생합니다")

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.editor.gutter_width(), 0)

    def paintEvent(self, e) -> None:  # noqa: N802
        self.editor.paint_gutter(e)

    def mousePressEvent(self, e) -> None:  # noqa: N802
        self.editor.gutter_clicked(int(e.position().y()))


class MemoEdit(QPlainTextEdit):
    timestamp_clicked = Signal(float)
    memo_changed = Signal()  # 입력이 멈추고 0.8초 뒤 한 번 (저장용)

    def __init__(self, clock: Callable[[], float | None] | None = None, parent=None):
        super().__init__(parent)
        self.clock = clock or (lambda: None)
        self._gutter = _Gutter(self)
        self._loading = False
        self.setPlaceholderText("여기에 메모하세요. 줄마다 녹음 시각이 자동으로 붙습니다.\n"
                                "Ctrl+Alt+B: 다른 창을 보면서도 '★ 중요' 표시 추가")
        f = QFont("Malgun Gothic")
        f.setPixelSize(14)
        self.setFont(f)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.blockCountChanged.connect(self._update_margins)
        self.updateRequest.connect(self._update_gutter)
        self.document().contentsChange.connect(self._on_contents_change)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(800)
        self._save_timer.timeout.connect(self.memo_changed.emit)
        self._update_margins()

    # ------------------------------------------------------------------ 여백(시각 칸)
    def gutter_width(self) -> int:
        # 보통은 'mm:ss' 만 들어가게 좁게, 1시간이 넘는 시각이 생기면 넓힌다
        long = any(b.userState() >= 36000 for b in self._blocks())
        return self.fontMetrics().horizontalAdvance("0:00:00" if long else "00:00") + 16

    def _blocks(self):
        b = self.document().begin()
        while b.isValid():
            yield b
            b = b.next()

    def _update_margins(self, *_):
        self.setViewportMargins(self.gutter_width(), 0, 0, 0)

    def _update_gutter(self, rect, dy):
        if dy:
            self._gutter.scroll(0, dy)
        else:
            self._gutter.update(0, rect.y(), self._gutter.width(), rect.height())

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        cr = self.contentsRect()
        self._gutter.setGeometry(QRect(cr.left(), cr.top(), self.gutter_width(), cr.height()))

    def paint_gutter(self, e) -> None:
        p = QPainter(self._gutter)
        p.fillRect(e.rect(), C_GUTTER_BG)
        p.setPen(C_GUTTER_LINE)  # 시각 칸과 글 사이 가는 줄
        p.drawLine(self._gutter.width() - 1, e.rect().top(), self._gutter.width() - 1, e.rect().bottom())
        small = QFont(self.font())
        small.setPixelSize(max(10, self.font().pixelSize() - 2))
        p.setFont(small)
        block = self.firstVisibleBlock()
        top = int(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        lh = self.fontMetrics().height()
        while block.isValid() and top <= e.rect().bottom():
            bottom = top + int(self.blockBoundingRect(block).height())
            if block.isVisible() and bottom >= e.rect().top():
                st = block.userState()
                if st >= 0:
                    p.setPen(C_TS)
                    p.drawText(0, top, self._gutter.width() - 8, lh, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                               fmt_ts(st / 10))
                elif block.text().strip():
                    p.setPen(C_TS_NONE)
                    p.drawText(0, top, self._gutter.width() - 8, lh, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                               "--:--")
            block = block.next()
            top = bottom
        p.end()

    def gutter_clicked(self, y: int) -> None:
        block = self.firstVisibleBlock()
        top = int(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        while block.isValid():
            bottom = top + int(self.blockBoundingRect(block).height())
            if top <= y < bottom:
                if block.userState() >= 0:
                    self.timestamp_clicked.emit(block.userState() / 10)
                return
            block = block.next()
            top = bottom

    # ------------------------------------------------------------------ 시각 붙이기
    def _on_contents_change(self, pos: int, removed: int, added: int) -> None:
        if self._loading:
            return
        doc = self.document()
        block = doc.findBlock(pos)
        end = doc.findBlock(pos + added)
        stamped = False
        while block.isValid():
            if block.text().strip() and block.userState() < 0:
                t = self.clock()
                if t is not None:
                    block.setUserState(int(t * 10))
                    stamped = True
            if block == end:
                break
            block = block.next()
        if stamped:
            self._gutter.update()
        self._save_timer.start()

    # ------------------------------------------------------------------ 불러오기/내보내기
    def set_lines(self, lines: list[MemoLine]) -> None:
        self._loading = True
        try:
            self.setPlainText("\n".join(m.text for m in lines))
            block = self.document().firstBlock()
            for m in lines:
                if not block.isValid():
                    break
                block.setUserState(int(m.t * 10) if m.t >= 0 else -1)
                block = block.next()
        finally:
            self._loading = False
        self._gutter.update()

    def lines(self) -> list[MemoLine]:
        out = []
        block = self.document().firstBlock()
        while block.isValid():
            text = block.text()
            if text.strip():
                st = block.userState()
                out.append(MemoLine(st / 10 if st >= 0 else -1.0, text))
            block = block.next()
        return out

    def add_line(self, text: str, t: float | None = None) -> None:
        """끝에 시각이 붙은 줄을 하나 추가한다 (북마크 단축키 등)."""
        t = self.clock() if t is None else t
        cur = QTextCursor(self.document())
        cur.movePosition(QTextCursor.MoveOperation.End)
        self._loading = True
        try:
            if self.document().lastBlock().text().strip():
                cur.insertBlock()
            cur.insertText(text)
            if t is not None:
                cur.block().setUserState(int(t * 10))
        finally:
            self._loading = False
        self._gutter.update()
        self.ensureCursorVisible()
        self._save_timer.start()
