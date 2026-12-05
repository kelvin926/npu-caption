"""설정 창: 일반 · 소리 입력 · 자막 · 장치 · 용어집."""
from __future__ import annotations

import copy

from PySide6.QtWidgets import (
    QAbstractSpinBox, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QPlainTextEdit, QPushButton, QRadioButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .config import LANGUAGES, Config
from .glossary import Glossary
from .panel import STYLE

DEVICES = ["NPU", "GPU.0", "CPU"]


class SettingsDialog(QDialog):
    def __init__(self, cfg: Config, glossary: Glossary, parent=None):
        super().__init__(parent)
        self.setWindowTitle("설정 — NPU 실시간 자막")
        self.setStyleSheet(STYLE + "QDialog { background: #12151b; } QComboBox, QSpinBox, QDoubleSpinBox "
                           "{ background: #1f2430; border: 1px solid #2c3342; border-radius: 4px; padding: 3px 6px; }")
        self.resize(560, 520)
        self.cfg = copy.deepcopy(cfg)
        self.glossary = glossary
        tabs = QTabWidget()

        # ---- 일반
        w = QWidget()
        f = QFormLayout(w)
        self.lang = QComboBox()
        for code, name in LANGUAGES.items():
            self.lang.addItem(name, code)
        self.lang.setCurrentIndex(max(0, self.lang.findData(cfg.source_language)))
        f.addRow("원문 언어", self.lang)
        self.mt = QCheckBox("한국어로 번역")
        self.mt.setChecked(cfg.mt_enabled)
        f.addRow("", self.mt)
        self.sum_on = QCheckBox("실시간 요약")
        self.sum_on.setChecked(cfg.summary_enabled)
        f.addRow("", self.sum_on)
        self.sum_interval = QSpinBox()
        self.sum_interval.setRange(20, 900)
        self.sum_interval.setSuffix(" 초")
        self.sum_interval.setValue(cfg.summary_interval_s)
        f.addRow("요약 갱신 간격", self.sum_interval)
        self.record = QCheckBox("녹음 저장 (타임스탬프 눌러 다시 듣기)")
        self.record.setChecked(cfg.record_audio)
        f.addRow("", self.record)
        self.auto_start = QCheckBox("실행하면 바로 기록 시작")
        self.auto_start.setChecked(cfg.auto_start)
        f.addRow("", self.auto_start)
        self.panel_on = QCheckBox("노트 창 (요약·메모) 함께 열기")
        self.panel_on.setChecked(cfg.panel_enabled)
        f.addRow("", self.panel_on)
        self.top = QCheckBox("노트 창 항상 위")
        self.top.setChecked(cfg.panel_always_on_top)
        f.addRow("", self.top)
        tabs.addTab(w, "일반")

        # ---- 소리 입력
        w = QWidget()
        v = QVBoxLayout(w)
        self.r_system = QRadioButton("PC 전체 소리 (이 프로그램 소리 제외)")
        self.r_app = QRadioButton("특정 앱 소리만")
        (self.r_app if cfg.capture_mode == "app" else self.r_system).setChecked(True)
        v.addWidget(self.r_system)
        v.addWidget(self.r_app)
        h = QHBoxLayout()
        self.app = QComboBox()
        self.app.setEditable(True)
        self.app.setMinimumWidth(260)
        btn = QPushButton("새로고침")
        btn.clicked.connect(self._refresh_apps)
        h.addSpacing(22)
        h.addWidget(self.app, 1)
        h.addWidget(btn)
        v.addLayout(h)
        hint = QLabel("목록에 없으면 실행 파일 이름을 직접 적으세요 (예: zoom.exe, ms-teams.exe, chrome.exe).\n"
                      "앱이 꺼져 있으면 켜질 때 자동으로 연결합니다.")
        hint.setObjectName("Muted")
        hint.setWordWrap(True)
        v.addWidget(hint)
        v.addSpacing(10)
        self.mic = QCheckBox("내 마이크도 기록 ('나' 로 표시)")
        self.mic.setChecked(cfg.mic_enabled)
        self.mic_tr = QCheckBox("내 말도 번역")
        self.mic_tr.setChecked(cfg.mic_translate)
        self.mic_ov = QCheckBox("자막 창에 내 말도 표시")
        self.mic_ov.setChecked(cfg.show_mic_in_overlay)
        for c in (self.mic, self.mic_tr, self.mic_ov):
            v.addWidget(c)
        hint2 = QLabel("스피커로 들으면 상대 소리가 마이크로 다시 들어갈 수 있어 헤드셋을 권장합니다 "
                       "(비슷한 문장은 자동으로 걸러 냅니다).")
        hint2.setObjectName("Muted")
        hint2.setWordWrap(True)
        v.addWidget(hint2)
        v.addStretch(1)
        tabs.addTab(w, "소리 입력")
        self._refresh_apps()

        # ---- 자막
        w = QWidget()
        f = QFormLayout(w)
        self.lines = QSpinBox()
        self.lines.setRange(1, 8)
        self.lines.setValue(cfg.overlay_lines)
        f.addRow("표시할 문장 수", self.lines)
        self.fs_src = QSpinBox()
        self.fs_src.setRange(9, 40)
        self.fs_src.setValue(cfg.font_size_source)
        f.addRow("원문 글자 크기", self.fs_src)
        self.fs_tgt = QSpinBox()
        self.fs_tgt.setRange(10, 60)
        self.fs_tgt.setValue(cfg.font_size_target)
        f.addRow("번역 글자 크기", self.fs_tgt)
        self.opacity = QDoubleSpinBox()
        self.opacity.setRange(0.05, 1.0)
        self.opacity.setSingleStep(0.05)
        self.opacity.setValue(cfg.overlay_opacity)
        f.addRow("배경 불투명도", self.opacity)
        self.silence = QSpinBox()
        self.silence.setRange(200, 2000)
        self.silence.setSingleStep(50)
        self.silence.setSuffix(" ms")
        self.silence.setValue(cfg.min_silence_ms)
        f.addRow("문장 끝 판단 (무음 길이)", self.silence)
        tabs.addTab(w, "자막")

        # ---- 장치
        w = QWidget()
        f = QFormLayout(w)
        self.dev_stt = self._dev_combo(cfg.stt_device)
        self.dev_mt = self._dev_combo(cfg.mt_device)
        self.dev_sum = self._dev_combo(cfg.summary_device)
        f.addRow("음성 인식", self.dev_stt)
        f.addRow("번역", self.dev_mt)
        f.addRow("요약", self.dev_sum)
        note = QLabel("장치를 바꾸면 프로그램을 다시 시작해야 적용됩니다. NPU 는 처음 쓸 때 컴파일에 몇 분 걸립니다.\n"
                      "기본값: 인식 = 내장 GPU (NPU 보다 6배 빠름), 번역 = NPU, 요약 = 내장 GPU.\n"
                      "인식과 번역을 둘 다 NPU 에 두면 서로 NPU 를 다퉈 말이 빠를 때 번역이 크게 밀립니다.")
        note.setObjectName("Muted")
        note.setWordWrap(True)
        f.addRow(note)
        tabs.addTab(w, "장치")

        # ---- 용어집
        w = QWidget()
        v = QVBoxLayout(w)
        g_hint = QLabel("한 줄에 하나씩 \"원어 = 번역어\" 또는 원어만 적습니다. 번역·요약에 반영되고,\n"
                        "비슷한 발음으로 잘못 인식된 단어(예: LiDAR → rider)를 바로잡는 데 쓰입니다.")
        g_hint.setObjectName("Muted")
        g_hint.setWordWrap(True)
        v.addWidget(g_hint)
        self.gloss = QPlainTextEdit(glossary.text())
        v.addWidget(self.gloss, 1)
        tabs.addTab(w, "용어집")

        # 스타일시트를 입히면 위/아래 화살표가 빈 칸으로 보여서 숫자만 직접 적게 한다 (휠·방향키로도 바뀜)
        for sb in self.findChildren(QAbstractSpinBox):
            sb.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)

        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Save).setText("저장")
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _dev_combo(self, value: str) -> QComboBox:
        c = QComboBox()
        c.setEditable(True)
        for d in DEVICES:
            c.addItem(d)
        c.setCurrentText(value)
        return c

    def _refresh_apps(self) -> None:
        current = self.app.currentData() or self.cfg.capture_app
        self.app.clear()
        try:
            from .winaudio import list_audio_apps

            apps = list_audio_apps()
        except Exception:
            apps = []
        self.app.addItem("앱을 고르세요", "")
        for a in apps:
            label = f"{a['name']} ({a['exe']})" + (" · 소리 나는 중" if a["active"] else "")
            self.app.addItem(label, a["exe"])
        if current and self.app.findData(current) < 0:
            self.app.addItem(current, current)
        if current:
            self.app.setCurrentIndex(self.app.findData(current))

    def result_config(self) -> Config:
        c = self.cfg
        c.source_language = self.lang.currentData()
        c.mt_enabled = self.mt.isChecked()
        c.summary_enabled = self.sum_on.isChecked()
        c.summary_interval_s = self.sum_interval.value()
        c.record_audio = self.record.isChecked()
        c.auto_start = self.auto_start.isChecked()
        c.panel_enabled = self.panel_on.isChecked()
        c.panel_always_on_top = self.top.isChecked()
        exe = self.app.currentData()
        if exe is None or self.app.currentText() != self.app.itemText(self.app.currentIndex()):
            exe = self.app.currentText().strip().split(" ")[-1].strip("()")  # 직접 적은 이름
        c.capture_app = (exe or "").lower()
        # 앱을 고르지 않았으면 PC 전체 소리로
        c.capture_mode = "app" if self.r_app.isChecked() and c.capture_app else "system"
        c.mic_enabled = self.mic.isChecked()
        c.mic_translate = self.mic_tr.isChecked()
        c.show_mic_in_overlay = self.mic_ov.isChecked()
        c.overlay_lines = self.lines.value()
        c.font_size_source = self.fs_src.value()
        c.font_size_target = self.fs_tgt.value()
        c.overlay_opacity = self.opacity.value()
        c.min_silence_ms = self.silence.value()
        c.stt_device = self.dev_stt.currentText().strip()
        c.mt_device = self.dev_mt.currentText().strip()
        c.summary_device = self.dev_sum.currentText().strip()
        return c

    def glossary_text(self) -> str:
        return self.gloss.toPlainText()
