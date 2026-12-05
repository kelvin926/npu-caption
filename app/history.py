"""기록 검색: 저장된 모든 기록(세션)의 원문·번역에서 낱말을 찾아 표로 보여 준다.

- 줄을 더블클릭하면 그 기록을 열고 '전체 기록' 탭에서 찾은 낱말을 표시한다 (시각을 누르면 그 자리부터 재생).
- 찾은 결과를 CSV(엑셀에서 바로 열림)로 내보낼 수 있다.
"""
from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .config import SESSIONS_DIR
from .panel import STYLE
from .session import Session, fmt_ts

MAX_RESULTS = 3000
PERIODS = {"전체 기간": None, "최근 7일": 7, "최근 30일": 30}


class HistorySearch(QWidget):
    open_requested = Signal(object, str)  # (세션 폴더 Path, 찾은 낱말)

    def __init__(self, parent=None, exclude: Path | None = None):
        super().__init__(parent)
        self.setObjectName("NotePanel")
        self.setStyleSheet(STYLE + "QTableWidget { background: #171b22; border: 1px solid #232a36; "
                           "gridline-color: #232a36; } QHeaderView::section { background: #1b2029; color: #aeb7c6; "
                           "border: none; padding: 4px; } QComboBox { background: #1f2430; border: 1px solid #2c3342; "
                           "border-radius: 4px; padding: 3px 6px; } QLineEdit { background: #1f2430; "
                           "border: 1px solid #2c3342; border-radius: 4px; padding: 4px 6px; }")
        self.setWindowTitle("기록 검색 — NPU 실시간 자막")
        self.settings = QSettings("NpuCaption", "History")
        self.exclude = exclude
        self._cache: dict[Path, tuple[float, Session]] = {}
        self._rows: list[dict] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        top = QHBoxLayout()
        self.query = QLineEdit()
        self.query.setPlaceholderText("찾을 낱말 (원문·번역, 비우면 최근 기록 전체)")
        self.query.returnPressed.connect(self.search)
        self.period = QComboBox()
        self.period.addItems(list(PERIODS))
        btn = QPushButton("찾기")
        btn.setObjectName("Primary")
        btn.clicked.connect(self.search)
        top.addWidget(self.query, 1)
        top.addWidget(self.period)
        top.addWidget(btn)
        root.addLayout(top)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["기록", "시각", "화자", "원문", "번역"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setWordWrap(True)
        self.table.verticalHeader().setVisible(False)
        h = self.table.horizontalHeader()
        fm = self.table.fontMetrics()
        for col, sample in ((0, "2026-12-05 14:20 회의"), (1, "00:00:00"), (2, "상대")):
            h.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(col, fm.horizontalAdvance(sample) + 28)
        h.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        h.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.cellDoubleClicked.connect(self._open_row)
        root.addWidget(self.table, 1)

        bottom = QHBoxLayout()
        self.info = QLabel("")
        self.info.setObjectName("Muted")
        self.btn_open = QPushButton("기록 열기")
        self.btn_open.clicked.connect(lambda: self._open_row(self.table.currentRow(), 0))
        self.btn_csv = QPushButton("CSV로 내보내기")
        self.btn_csv.clicked.connect(self.export_csv)
        bottom.addWidget(self.info, 1)
        bottom.addWidget(self.btn_open)
        bottom.addWidget(self.btn_csv)
        root.addLayout(bottom)

        geo = self.settings.value("geometry")
        if geo is None or not self.restoreGeometry(geo):
            self.resize(980, 620)

    def closeEvent(self, e) -> None:  # noqa: N802
        self.settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(e)

    # ------------------------------------------------------------------ 찾기
    def _load(self, folder: Path) -> Session | None:
        try:
            mtime = max((f.stat().st_mtime for f in folder.iterdir() if f.is_file()), default=0.0)
        except OSError:
            return None
        hit = self._cache.get(folder)
        if hit is not None and hit[0] == mtime:
            return hit[1]
        try:
            s = Session.load(folder)
        except Exception:  # noqa: BLE001
            return None
        self._cache[folder] = (mtime, s)
        return s

    def search(self) -> None:
        query = self.query.text().strip()
        pat = re.compile(re.escape(query), re.I) if query else None
        days = PERIODS[self.period.currentText()]
        now = datetime.now()
        rows: list[dict] = []
        folders = sorted([p for p in SESSIONS_DIR.iterdir() if p.is_dir()], reverse=True) if SESSIONS_DIR.exists() \
            else []
        n_sessions = 0
        for f in folders:
            if self.exclude is not None and f == self.exclude:
                continue
            s = self._load(f)
            if s is None:
                continue
            if days is not None and (now - s.started).days > days:
                continue
            found = False
            for r in s.lines_for_export():
                if pat is not None and not (pat.search(r["text"]) or pat.search(r["ko"] or "")):
                    continue
                rows.append({**r, "folder": f, "title": s.title, "date": f"{s.started:%Y-%m-%d %H:%M}"})
                found = True
                if len(rows) >= MAX_RESULTS:
                    break
            n_sessions += found
            if len(rows) >= MAX_RESULTS:
                break
        self._rows = rows
        self._fill(query)
        more = f" (처음 {MAX_RESULTS}개만)" if len(rows) >= MAX_RESULTS else ""
        self.info.setText(f"{n_sessions}개 기록에서 {len(rows)}개 문장{more}. 줄을 더블클릭하면 그 기록을 엽니다.")

    def _fill(self, query: str) -> None:
        t = self.table
        t.setRowCount(0)
        t.setRowCount(len(self._rows))
        for i, r in enumerate(self._rows):
            for col, val in enumerate((r["title"], fmt_ts(r["t0"]), r["speaker"], r["text"], r["ko"])):
                item = QTableWidgetItem(val)
                item.setToolTip(r["date"] if col == 0 else (val if col >= 3 else ""))
                if col in (1, 2):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                t.setItem(i, col, item)
        t.resizeRowsToContents()

    def _open_row(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._rows):
            self.open_requested.emit(self._rows[row]["folder"], self.query.text().strip())

    # ------------------------------------------------------------------ 내보내기
    def export_csv(self) -> None:
        if not self._rows:
            self.info.setText("내보낼 결과가 없습니다. 먼저 찾기를 누르세요.")
            return
        default = Path.home() / "Documents" / f"자막기록_{datetime.now():%Y%m%d_%H%M}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "CSV로 내보내기", str(default), "CSV (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["날짜", "기록", "시작", "끝", "화자", "원문", "번역"])
                for r in self._rows:
                    w.writerow([r["date"], r["title"], fmt_ts(r["t0"]), fmt_ts(r["t1"]), r["speaker"], r["text"],
                                r["ko"]])
        except OSError as e:
            self.info.setText(f"저장하지 못했습니다: {e}")
            return
        self.info.setText(f"저장했습니다: {path}")
