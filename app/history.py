"""지난 기록 창: 저장된 기록(세션) 목록 보기, 열기, 이름 바꾸기, 삭제, 그리고 모든 기록의 내용 검색.

- '기록 목록' 탭: 날짜, 제목, 길이, 문장 수, 녹음 크기. 더블클릭하면 그 기록을 연다. 여러 개를 골라 휴지통으로
  보낼 수 있다 (Windows 휴지통에서 되살릴 수 있음). 지금 기록 중인 것은 지울 수 없다.
- '내용 검색' 탭: 원문, 번역에서 낱말을 찾아 표로 보여 준다. 줄을 더블클릭하면 그 기록을 열고 '전체 기록' 탭에서
  찾은 낱말을 표시한다. 찾은 결과를 CSV(엑셀에서 바로 열림)로 내보낼 수 있다.
"""
from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .config import APP_NAME, SESSIONS_DIR
from .panel import ACCENT, BG, CARD, LINE, MUTED, RAISED, STYLE, TEXT, TEXT2
from .session import Session, fmt_ts, move_to_recycle_bin

MAX_RESULTS = 3000
PERIODS = {"전체 기간": None, "최근 7일": 7, "최근 30일": 30}
_STYLE = STYLE + (
    f"QTableWidget {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 12px; gridline-color: {LINE}; }} "
    f"QTableWidget::item {{ padding: 6px 8px; border-bottom: 1px solid {LINE}; }} "
    f"QHeaderView::section {{ background: {CARD}; color: {MUTED}; border: none; border-bottom: 1px solid {LINE}; "
    f"padding: 8px; font-weight: 400; }} "
    f"QTableWidget::item:selected {{ background: {RAISED}; color: {TEXT}; }} "
    f"QPushButton#Danger:disabled {{ background: {BG}; border-color: {LINE}; color: #5c5c61; }}")
_ = (ACCENT, TEXT2)


def _size(n: int) -> str:
    if n <= 0:
        return "—"
    return f"{n / 1048576:.0f}MB" if n >= 1048576 else f"{max(1, n // 1024)}KB"


@dataclass
class SessionInfo:
    """목록에 보일 것만 가볍게 읽은 기록 (전체 대화를 다 읽지 않는다: 기록이 많아도 창이 바로 뜨게)."""
    folder: Path
    title: str
    started: datetime
    duration: float
    sentences: int
    audio_bytes: int
    has_summary: bool
    source: str = ""
    preview: str = ""  # 첫 번역 문장 (제목이 기본값일 때 무슨 기록인지 알아보게)

    @property
    def default_title(self) -> bool:
        return self.title == f"{self.started:%Y-%m-%d %H:%M} 회의"


def quick_info(folder: Path) -> SessionInfo | None:
    try:
        mp = folder / "meta.json"
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        if "started" in meta:
            started = datetime.fromisoformat(meta["started"])
        else:
            started = datetime.fromtimestamp(folder.stat().st_ctime)
        audio = folder / "audio.wav"
        audio_bytes = audio.stat().st_size if audio.exists() else 0
        duration = float(meta.get("duration", 0.0) or 0.0) or max(0.0, (audio_bytes - 44) / 2 / 16000)
        n = merged = 0
        preview = ""
        tp = folder / "transcript.jsonl"
        if tp.exists():
            data = tp.read_bytes()
            n = data.count(b'"type": "segment"')
            for line in data.splitlines():
                if b'"type": "merge"' in line:
                    try:
                        merged += len(json.loads(line).get("ids", []))
                    except ValueError:
                        pass
                elif not preview and b'"type": "translation"' in line:
                    try:
                        preview = (json.loads(line).get("ko") or "").strip()
                    except ValueError:
                        pass
        sp = folder / "summary.md"
        return SessionInfo(folder, meta.get("title", folder.name), started, duration, max(0, n - merged),
                           audio_bytes, sp.exists() and sp.stat().st_size > 20, meta.get("source", ""),
                           preview[:60])
    except (OSError, ValueError, KeyError):
        return None


def _when(t: datetime) -> str:
    """기록 날짜를 읽기 쉽게: 오늘 14:20 / 어제 09:05 / 12-03 (수) 16:00 / 2025-11-20 10:00."""
    today = datetime.now().date()
    days = (today - t.date()).days
    if days == 0:
        return f"오늘 {t:%H:%M}"
    if days == 1:
        return f"어제 {t:%H:%M}"
    if t.year == today.year:
        return f"{t:%m-%d} ({'월화수목금토일'[t.weekday()]}) {t:%H:%M}"
    return f"{t:%Y-%m-%d %H:%M}"


def session_folders() -> list[Path]:
    if not SESSIONS_DIR.exists():
        return []
    return sorted([p for p in SESSIONS_DIR.iterdir() if p.is_dir()], reverse=True)


class HistoryWindow(QWidget):
    open_requested = Signal(object, str)  # (세션 폴더 Path, 찾은 낱말 — 목록에서 열면 "")
    deleted = Signal(list)  # 휴지통으로 옮긴 폴더들
    renamed = Signal(object, str)  # (폴더, 새 제목)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("NotePanel")
        self.setStyleSheet(_STYLE)
        self.setWindowTitle(f"지난 기록 — {APP_NAME}")
        self.settings = QSettings("NpuCaption", "History")
        # 바깥(컨트롤러)이 정해 주는 것: 지울 수 없는 이유("" 이면 지워도 됨), 지우기 전에 열린 창, 재생 정리
        self.why_keep: Callable[[Path], str] = lambda f: ""
        self.release: Callable[[list[Path]], None] = lambda folders: None
        self._cache: dict[Path, tuple[float, Session]] = {}
        self._rows: list[dict] = []  # 검색 결과
        self._sessions: list[SessionInfo] = []  # 목록에 보이는 기록

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        self._build_list_tab()
        self._build_search_tab()
        self.tabs.currentChanged.connect(lambda i: self.query.setFocus() if i == 1 else None)

        geo = self.settings.value("geometry")
        if geo is None or not self.restoreGeometry(geo):
            self.resize(980, 620)

    # ================================================================== 기록 목록
    def _build_list_tab(self) -> None:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 8, 0, 0)
        top = QHBoxLayout()
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("제목, 날짜로 거르기 (예: 12-08, 연구실)")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(lambda _: self._fill_sessions())
        top.addWidget(self.filter, 1)
        v.addLayout(top)

        t = self.list_table = QTableWidget(0, 6)
        t.setHorizontalHeaderLabels(["날짜", "제목", "길이", "문장", "녹음", "요약"])
        t.horizontalHeaderItem(1).setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for col in (2, 3, 4):
            t.horizontalHeaderItem(col).setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        t.verticalHeader().setVisible(False)
        t.setShowGrid(False)  # 고른 줄 가운데로 세로줄이 지나가지 않게
        h = t.horizontalHeader()
        fm = t.fontMetrics()
        for col, sample in ((0, "2026-12-08 (화) 23:26"), (2, "00:00:00"), (3, "0000"), (4, "0000MB"), (5, "있음")):
            h.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            t.setColumnWidth(col, fm.horizontalAdvance(sample) + 24)
        h.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        t.cellDoubleClicked.connect(lambda r, c: self._open_selected())
        t.itemSelectionChanged.connect(self._update_buttons)
        v.addWidget(t, 1)

        bottom = QHBoxLayout()
        self.list_info = QLabel("")
        self.list_info.setObjectName("Muted")
        self.btn_open_s = QPushButton("열기")
        self.btn_open_s.setObjectName("Primary")
        self.btn_open_s.clicked.connect(self._open_selected)
        self.btn_rename = QPushButton("이름 바꾸기")
        self.btn_rename.clicked.connect(self._rename_selected)
        self.btn_folder = QPushButton("폴더 열기")
        self.btn_folder.clicked.connect(self._folder_selected)
        self.btn_delete = QPushButton("휴지통으로 삭제")
        self.btn_delete.setObjectName("Danger")
        self.btn_delete.clicked.connect(self._delete_selected)
        bottom.addWidget(self.list_info, 1)
        for b in (self.btn_open_s, self.btn_rename, self.btn_folder, self.btn_delete):
            bottom.addWidget(b)
        v.addLayout(bottom)
        self.tabs.addTab(w, "기록 목록")

    def refresh(self) -> None:
        """기록 폴더를 다시 읽어 목록을 채운다."""
        self._sessions = [i for i in (quick_info(f) for f in session_folders()) if i is not None]
        self._fill_sessions()

    def _fill_sessions(self) -> None:
        q = self.filter.text().strip().lower()
        t = self.list_table
        t.setRowCount(0)
        shown = [s for s in self._sessions
                 if not q or q in s.title.lower() or q in f"{s.started:%Y-%m-%d %H:%M}"]
        t.setRowCount(len(shown))
        total = 0
        for i, s in enumerate(shown):
            audio = s.audio_bytes
            total += audio
            keep = self.why_keep(s.folder)
            title = s.title
            if s.default_title and s.preview:  # 날짜만 되풀이하는 제목 대신 첫 번역 문장을 흐리게
                title = f"“{s.preview}…”"
            tag = (", 정리 중" if "정리" in keep else ", 기록 중") if keep else ""
            cells = (_when(s.started), title + tag,
                     fmt_ts(s.duration), str(s.sentences), _size(audio), "✓" if s.has_summary else "")
            for col, val in enumerate(cells):
                item = QTableWidgetItem(val)
                item.setData(Qt.ItemDataRole.UserRole, str(s.folder))
                if col in (2, 3, 4):  # 숫자는 오른쪽 끝을 맞춰야 크기를 견주기 쉽다
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                elif col != 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 1:
                    item.setToolTip(s.title + (f"\n입력: {s.source}" if s.source else ""))
                    if s.default_title and s.preview:
                        item.setForeground(QColor(MUTED))
                t.setItem(i, col, item)
        more = f", '{self.filter.text().strip()}'로 거름" if q else ""
        self.list_info.setText(f"기록 {len(shown)}개, 녹음 {_size(total)}{more}. 여러 개를 고르려면 Ctrl, Shift+클릭.")
        if shown and not t.selectedItems():
            t.selectRow(0)  # 맨 위(가장 최근) 기록을 골라 둔다
        self._update_buttons()

    def _selected(self) -> list[Path]:
        rows = sorted({i.row() for i in self.list_table.selectedItems()})
        out = []
        for r in rows:
            item = self.list_table.item(r, 0)
            if item is not None:
                out.append(Path(item.data(Qt.ItemDataRole.UserRole)))
        return out

    def _update_buttons(self) -> None:
        n = len(self._selected())
        self.btn_open_s.setEnabled(n == 1)
        self.btn_rename.setEnabled(n == 1)
        self.btn_folder.setEnabled(n == 1)
        self.btn_delete.setEnabled(n >= 1)
        self.btn_delete.setText(f"휴지통으로 삭제 ({n}개)" if n > 1 else "휴지통으로 삭제")

    def _open_selected(self) -> None:
        sel = self._selected()
        if sel:
            self.open_requested.emit(sel[0], "")

    def _folder_selected(self) -> None:
        sel = self._selected()
        if sel:
            from .osutil import open_path

            open_path(sel[0])

    def _rename_selected(self) -> None:
        sel = self._selected()
        if not sel:
            return
        s = self._load(sel[0])
        if s is None:
            return
        name, ok = QInputDialog.getText(self, "기록 이름 바꾸기", "새 제목:", text=s.title)
        name = name.strip()
        if not ok or not name or name == s.title:
            return
        s.title = name
        s.save_meta()
        try:
            s.export_markdown()
        except OSError:
            pass
        self._cache.pop(s.folder, None)
        self.renamed.emit(s.folder, name)
        self.refresh()

    def _delete_selected(self) -> None:
        sel = self._selected()
        if not sel:
            return
        keep = [(f, self.why_keep(f)) for f in sel]
        blocked = [(f, why) for f, why in keep if why]
        targets = [f for f, why in keep if not why]
        if blocked and not targets:
            QMessageBox.information(self, "삭제", blocked[0][1])
            return
        titles = []
        names = {i.folder: i.title for i in self._sessions}
        for f in targets[:8]:
            titles.append(f", {names.get(f, f.name)}")
        if len(targets) > 8:
            titles.append(f", … 외 {len(targets) - 8}개")
        extra = f"\n\n(기록 중인 {len(blocked)}개는 빼고 지웁니다)" if blocked else ""
        r = QMessageBox.question(
            self, "기록 삭제",
            f"기록 {len(targets)}개를 휴지통으로 옮길까요? (녹음, 메모, 요약 포함)\n\n" + "\n".join(titles)
            + "\n\nWindows 휴지통에서 되살릴 수 있습니다." + extra)
        if r != QMessageBox.StandardButton.Yes:
            return
        self.release(targets)
        failed = move_to_recycle_bin(targets)
        done = [f for f in targets if f not in {x for x, _ in failed}]
        for f in done:
            self._cache.pop(f, None)
        self.refresh()
        self._rows = [r for r in self._rows if r["folder"] not in done]
        self._fill(self.query.text().strip())
        if done:
            self.deleted.emit(done)
        if failed:
            QMessageBox.warning(self, "삭제", "지우지 못한 기록이 있습니다:\n" +
                                "\n".join(f", {f.name}: {why}" for f, why in failed))
        else:
            self.list_info.setText(f"기록 {len(done)}개를 휴지통으로 옮겼습니다.")

    # ================================================================== 내용 검색
    def _build_search_tab(self) -> None:
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(0, 8, 0, 0)
        top = QHBoxLayout()
        self.query = QLineEdit()
        self.query.setPlaceholderText("찾을 낱말 (원문, 번역, 비우면 최근 기록 전체)")
        self.query.returnPressed.connect(self.search)
        self._search_timer = QTimer(self)  # 입력이 0.3초 멈추면 바로 찾는다
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(300)
        self._search_timer.timeout.connect(self.search)
        self.query.textChanged.connect(lambda _: self._search_timer.start())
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
        self.tabs.addTab(w, "내용 검색")

    def closeEvent(self, e) -> None:  # noqa: N802
        self.settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(e)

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
        n_sessions = 0
        for f in session_folders():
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
        self.btn_open.setEnabled(bool(rows))
        self.btn_csv.setEnabled(bool(rows))
        if not rows and query:
            self.info.setText(f"‘{query}’가 들어간 문장이 없습니다.")
        else:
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


HistorySearch = HistoryWindow  # 예전 이름
