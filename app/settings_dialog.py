"""설정 창: 일반, 소리 입력, 자막, 장치, 클라우드 API, 용어집."""
from __future__ import annotations

import copy
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QRadioButton, QSizePolicy, QSpinBox,
    QTabWidget, QVBoxLayout, QWidget,
)

from .config import APP_NAME, APP_VERSION, LANGUAGES, Config
from .overlay import BG_COLORS, BOLD, MODES, OUTLINES, TEXT_COLORS
from .glossary import Glossary
from .panel import ACCENT, BG, STYLE

# 받아 적기: OpenVINO (NPU, GPU.0, CPU), macOS 는 Metal, 그리고 클라우드 API
DEVICES = ["NPU", "GPU.0", "CPU"] + (["METAL"] if sys.platform == "darwin" else []) + ["CLOUD"]
# 요약: OpenVINO 로 Qwen3-8B (NPU, GPU.0, CPU), MT = 번역과 같은 Gemma 4 엔진 (NVIDIA, AMD, Apple GPU 에서), 클라우드 API
SUMMARY_DEVICES = ["NPU", "GPU.0", "MT", "CPU", "CLOUD"]
DIARIZE_DEVICES = ["GPU.0", "CPU", "NPU"]  # 사람 구분은 OpenVINO 로만 (Metal, 클라우드는 없음)
# 번역: IGPU, NVIDIA(외장), CPU_LLAMA = llama.cpp 로 Gemma 4 E4B (app/gpu_llm.py), NPU, GPU.0, CPU = OpenVINO 로 A.X 4.0 Light,
# CLOUD = 클라우드 API (app/cloud.py)
MT_DEVICES = ["IGPU", "NPU", "NVIDIA", "CPU_LLAMA", "GPU.0", "CPU", "CLOUD"]
DEVICE_NAMES = {"NPU": "NPU (전력 적게)", "GPU.0": "내장 GPU (GPU.0)", "NVIDIA": "외장 GPU (빠름, 번역만)",
                "CPU": "CPU (느림)", "IGPU": "내장 GPU, Gemma 4 (기본, 번역만)", "CPU_LLAMA": "CPU, Gemma 4 (GPU 가 없을 때)",
                "METAL": "Apple GPU (Metal, 받아 적기만)", "CLOUD": "클라우드 API (설정의 클라우드 API 탭)",
                "MT": "번역과 같은 GPU, Gemma 4 (NVIDIA, AMD, Apple)"}
MT_DEVICE_NAMES = {**DEVICE_NAMES, "NPU": "NPU, A.X (절전)", "GPU.0": "내장 GPU, A.X (OpenVINO)",
                   "NVIDIA": "외장 GPU, Gemma 4 (빠름)", "CPU": "CPU, A.X (OpenVINO)"}


class SettingsDialog(QDialog):
    def __init__(self, cfg: Config, glossary: Glossary, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"설정 — {APP_NAME} {APP_VERSION}")
        self.setStyleSheet(STYLE + f"QDialog {{ background: {BG}; }} "
                           f"QCheckBox::indicator:checked, QRadioButton::indicator:checked {{ background: {ACCENT}; "
                           f"border: 1px solid {ACCENT}; border-radius: 3px; }}")
        self.resize(580, 640)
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
        self.mt_extra = QPlainTextEdit(cfg.mt_extra_prompt)
        self.mt_extra.setPlaceholderText("번역할 때 함께 지킬 지시 (비워 두어도 됩니다)\n"
                                         "예: 반말 대신 존댓말로. / 'agent'는 '에이전트'로 적기.")
        self.mt_extra.setFixedHeight(64)
        f.addRow("번역 지시 추가", self.mt_extra)
        self.mt_live = QCheckBox("즉시 번역 (받아 적는 대로 바로 띄우고, 문장이 끝나면 고침)")
        self.mt_live.setToolTip("끄면 짧은 문장, 끊긴 말을 다음 말과 묶어 번역합니다 (조금 더 매끄럽지만 한두 문장 늦게 뜸)")
        self.mt_live.setChecked(cfg.mt_live)
        f.addRow("", self.mt_live)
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
        self.panel_on = QCheckBox("노트 창 (요약, 메모) 함께 열기")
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
        self.r_room = QRadioButton("마이크만 (대면 회의, 강의실 — 노트북 마이크로 방 안의 여러 사람을 듣고 구분)")
        {"app": self.r_app, "mic": self.r_room}.get(cfg.capture_mode, self.r_system).setChecked(True)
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
        import sys

        if sys.platform != "win32":  # 앱 하나의 소리만 받기는 Windows 에서만 (macOS, Linux 는 PC 전체 소리)
            for wdg in (self.r_app, self.app, btn, hint):
                wdg.setVisible(False)
            if self.r_app.isChecked():
                self.r_system.setChecked(True)
            if sys.platform.startswith("linux"):
                self.r_system.setText("PC 전체 소리 (기본 출력 장치)")
        v.addWidget(self.r_room)
        v.addSpacing(10)
        # 내 마이크('나') 옵션: PC 소리, 특정 앱 모드에서만 (마이크만 모드는 마이크가 이미 주 입력)
        me_box = QWidget()
        mv = QVBoxLayout(me_box)
        mv.setContentsMargins(0, 0, 0, 0)
        self.mic = QCheckBox("내 마이크도 기록 ('나'로 표시)")
        self.mic.setChecked(cfg.mic_enabled)
        self.mic_tr = QCheckBox("내 말도 번역")
        self.mic_tr.setChecked(cfg.mic_translate)
        self.mic_ov = QCheckBox("자막 창에 내 말도 표시")
        self.mic_ov.setChecked(cfg.show_mic_in_overlay)
        mv.addWidget(self.mic)
        for c in (self.mic_tr, self.mic_ov):  # '내 마이크도 기록' 을 켰을 때만 의미가 있다
            row = QHBoxLayout()
            row.addSpacing(22)
            row.addWidget(c)
            mv.addLayout(row)
            self.mic.toggled.connect(c.setEnabled)
            c.setEnabled(cfg.mic_enabled)
        hint2 = QLabel("스피커로 들으면 상대 소리가 마이크로 다시 들어갈 수 있어 헤드셋을 권장합니다 "
                       "(비슷한 문장은 자동으로 걸러 냅니다).")
        hint2.setObjectName("Muted")
        hint2.setWordWrap(True)
        mv.addWidget(hint2)
        v.addWidget(me_box)
        # 마이크만(대면) 모드에서만 쓰는 옵션
        room_box = QWidget()
        rv = QVBoxLayout(room_box)
        rv.setContentsMargins(0, 0, 0, 0)
        self.mic_raw = QCheckBox("원음으로 받기 (Windows 잡음 제거, 목소리 보정 끔)")
        self.mic_raw.setChecked(cfg.mic_raw)
        rv.addWidget(self.mic_raw)
        hint_r = QLabel("노트북 마이크의 보정은 잡음과 함께 목소리 특징도 깎아 사람 구분이 잘 안 됩니다. "
                        "원음은 잡음이 더 들어오지만 목소리가 덜 뭉개집니다. 마이크가 지원하지 않으면 보정된 소리로 받습니다.")
        hint_r.setObjectName("Muted")
        hint_r.setWordWrap(True)
        rv.addWidget(hint_r)
        h = QHBoxLayout()
        h.addWidget(QLabel("주변 소리 거르기"))
        self.gate = QSpinBox()
        self.gate.setRange(0, 30)
        self.gate.setSuffix(" dB")
        self.gate.setValue(round(cfg.room_gate_db))
        h.addWidget(self.gate)
        h.addStretch(1)
        rv.addLayout(h)
        hint_g = QLabel("대화 소리보다 이만큼 넘게 작은 말(옆자리 말소리, 음악)은 받아 적지 않습니다. 기본 12, 0 은 끔. "
                        "마이크에서 먼 사람 말이 빠지면 키우고, 옆 테이블 말이 적히면 줄이세요.")
        hint_g.setObjectName("Muted")
        hint_g.setWordWrap(True)
        rv.addWidget(hint_g)
        v.addWidget(room_box)
        room_box.setVisible(self.r_room.isChecked())
        me_box.setVisible(not self.r_room.isChecked())
        self.r_room.toggled.connect(room_box.setVisible)
        self.r_room.toggled.connect(lambda on: me_box.setVisible(not on))
        v.addSpacing(10)
        self.dia = QCheckBox("목소리로 사람 구분 (자막, 기록에 '화자 1, 2 …', 노트 창에서 이름 붙이기)")
        self.dia.setChecked(cfg.diarize)
        v.addWidget(self.dia)
        h = QHBoxLayout()
        h.addSpacing(22)
        h.addWidget(QLabel("같은 사람으로 볼 기준"))
        self.dia_th = QSpinBox()
        self.dia_th.setRange(25, 75)
        self.dia_th.setSingleStep(5)
        self.dia_th.setValue(round(cfg.diarize_threshold * 100))
        h.addWidget(self.dia_th)
        h.addStretch(1)
        v.addLayout(h)
        hint3 = QLabel("PC 소리(유튜브 강연, 세미나, 줌, 팀즈)와 '마이크만' 입력에 적용됩니다. 기본 45. "
                       "한 사람을 여러 명으로 나누면 낮추고, 다른 사람을 한 사람으로 묶으면 높이세요.")
        hint3.setObjectName("Muted")
        hint3.setWordWrap(True)
        v.addWidget(hint3)
        self.dia.toggled.connect(self.dia_th.setEnabled)
        self.dia_th.setEnabled(cfg.diarize)
        v.addStretch(1)
        tabs.addTab(w, "소리 입력")
        self._refresh_apps()

        # ---- 자막
        w = QWidget()
        f = QFormLayout(w)
        self.mode = self._combo(MODES, cfg.overlay_mode)
        f.addRow("보여 줄 내용", self.mode)
        self.target_first = QCheckBox("번역을 원문 위에")
        self.target_first.setChecked(cfg.overlay_target_first)
        f.addRow("", self.target_first)
        self.lines = QSpinBox()
        self.lines.setRange(0, 30)
        self.lines.setSpecialValueText("창 높이만큼")
        self.lines.setSuffix(" 문장")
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
        self.text_color = self._combo(TEXT_COLORS, cfg.overlay_text_color)
        f.addRow("글자 색", self.text_color)
        self.bg_color = self._combo(BG_COLORS, cfg.overlay_bg_color)
        f.addRow("배경색", self.bg_color)
        self.opacity = QSpinBox()
        self.opacity.setRange(0, 100)
        self.opacity.setSingleStep(5)
        self.opacity.setSuffix(" %")
        self.opacity.setValue(round(cfg.overlay_opacity * 100))
        f.addRow("배경 불투명도", self.opacity)
        self.outline = self._combo(OUTLINES, cfg.overlay_outline)
        f.addRow("글자 테두리", self.outline)
        self.bold = self._combo(BOLD, cfg.overlay_bold)
        f.addRow("굵게", self.bold)
        self.fade = QCheckBox("지난 문장은 흐리게")
        self.fade.setChecked(cfg.overlay_fade)
        self.stats = QCheckBox("머리줄에 인식, 번역 시간 표시")
        self.stats.setChecked(cfg.overlay_show_stats)
        self.on_top = QCheckBox("자막 창 항상 위")
        self.on_top.setChecked(cfg.overlay_on_top)
        for c in (self.fade, self.stats, self.on_top):
            f.addRow("", c)
        self.silence = QSpinBox()
        self.silence.setRange(200, 2000)
        self.silence.setSingleStep(50)
        self.silence.setSuffix(" ms")
        self.silence.setValue(cfg.min_silence_ms)
        f.addRow("문장 끝 판단 (무음 길이)", self.silence)
        tip = QLabel("자막 창 위에서: 휠 = 지난 문장 보기, Ctrl+휠 = 글자 크기, Shift+휠 = 배경, "
                     "더블클릭 = 문장 복사, 가장자리 끌기 = 크기 조절, 오른쪽 클릭 = 메뉴.")
        tip.setObjectName("Muted")
        tip.setWordWrap(True)
        f.addRow(tip)
        tabs.addTab(w, "자막")

        # ---- 장치
        w = QWidget()
        f = QFormLayout(w)
        self.dev_stt = self._dev_combo(cfg.stt_device)
        self.dev_mt = self._dev_combo(cfg.mt_device, MT_DEVICES, MT_DEVICE_NAMES)
        self.dev_sum = self._dev_combo(cfg.summary_device, SUMMARY_DEVICES)
        self.dev_dia = self._dev_combo(cfg.diarize_device, DIARIZE_DEVICES)
        f.addRow("음성 인식", self.dev_stt)
        f.addRow("번역", self.dev_mt)
        f.addRow("요약", self.dev_sum)
        f.addRow("사람 구분", self.dev_dia)
        hw = getattr(cfg, "hw", None)
        found = f"\n이 PC: {hw.describe()}" if hw is not None else ""
        note = QLabel("번역 장치는 저장하면 바로 바뀝니다 (메뉴 '모드'와 같음). 나머지는 다시 시작하면 적용됩니다.\n"
                      "이 PC 에 없는 장치를 고르면 다음 실행 때 쓸 수 있는 장치로 바꿔 씁니다. 권장: 인식 = Intel GPU "
                      "(없으면 NPU, CPU), 번역 = 내장 GPU 또는 외장 GPU 의 Gemma 4." + found)
        note.setObjectName("Muted")
        note.setWordWrap(True)
        f.addRow(note)
        tabs.addTab(w, "장치")

        # ---- 클라우드 API
        tabs.addTab(self._cloud_tab(cfg), "클라우드 API")

        # ---- 용어집
        w = QWidget()
        v = QVBoxLayout(w)
        self.gloss_on = QCheckBox("용어집 쓰기 (받아 적기, 번역, 요약에 반영)")
        self.gloss_on.setChecked(cfg.glossary_enabled)
        v.addWidget(self.gloss_on)
        g_hint = QLabel("한 줄에 하나씩 \"원어 = 번역어\" 또는 원어만 적습니다. 켜면 번역어를 맞추고 비슷한 발음으로 "
                        "잘못 인식된 단어(예: LiDAR → rider)를 바로잡지만, 용어에 끌려 엉뚱하게 받아 적거나 번역이 나빠지기도 해서 "
                        "기본으로 끕니다. 꼭 맞춰야 하는 이름, 용어가 있는 회의에서만 켜세요. 꺼도 적어 둔 내용은 남습니다.")
        g_hint.setObjectName("Muted")
        g_hint.setWordWrap(True)
        v.addWidget(g_hint)
        self.gloss = QPlainTextEdit(glossary.text())
        v.addWidget(self.gloss, 1)
        tabs.addTab(w, "용어집")

        # 일반, 자막, 장치 탭: 줄 간격이 벌어지지 않게 아래를 비워 둔다 (QFormLayout 은 늘어날 줄이 없으면 칸을 벌린다)
        for i in range(tabs.count()):
            lay_i = tabs.widget(i).layout()
            if isinstance(lay_i, QFormLayout):
                lay_i.setVerticalSpacing(8)
                filler = QWidget()  # 남는 높이는 이 빈 칸이 가져간다
                filler.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
                lay_i.addRow(filler)
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        # 숫자 칸의 위/아래 단추는 스타일시트(app/panel.py)의 밝은 화살표 그림으로 보인다 (직접 적기, 휠, 방향키도 됨)
        for sb in self.findChildren(QAbstractSpinBox):
            sb.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        bb =QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Save).setText("저장")
        bb.button(QDialogButtonBox.StandardButton.Save).setObjectName("Primary")
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


    # ------------------------------------------------------------------ 클라우드 API 탭
    _TASKS = (("stt", "받아 적기"), ("mt", "번역"), ("summary", "요약"))

    def _cloud_tab(self, cfg: Config) -> QWidget:
        from .cloud import KEY_PAGES, PROVIDER_NAMES, PROVIDERS, STT_PROVIDERS, key_source, get_key, mask

        self._consented = False
        w = QWidget()
        v = QVBoxLayout(w)
        intro = QLabel("하드웨어가 모자라면 일부 작업만 Google Gemini API 로 맡길 수 있습니다. 빠르고 정확하지만 유료 등급은 "
                       "요금이 들고, 맡긴 작업의 글(번역, 요약)이나 소리(받아 적기)가 Google 로 나갑니다. "
                       "맡기지 않은 작업은 지금처럼 이 컴퓨터 안에서만 합니다.")
        intro.setObjectName("Muted")
        intro.setWordWrap(True)
        v.addWidget(intro)

        keys = QGridLayout()
        keys.setColumnStretch(1, 1)
        keys.addWidget(QLabel("<b>API 키</b> (OS 의 비밀 보관함에 저장)"), 0, 0, 1, 4)
        self.key_edits: dict[str, QLineEdit] = {}
        for row, p in enumerate(PROVIDERS, start=1):
            edit = QLineEdit()
            edit.setEchoMode(QLineEdit.EchoMode.Password)
            src = key_source(p)
            edit.setPlaceholderText({"saved": f"저장됨 {mask(get_key(p))} (바꾸려면 새 키를 넣으세요)",
                                     "env": "환경 변수의 키를 씁니다"}.get(src, "키를 붙여 넣으세요"))
            test = QPushButton("확인")
            test.clicked.connect(lambda _=False, prov=p: self._test_key(prov))
            link = QLabel(f"<a href='{KEY_PAGES[p]}' style='color:{ACCENT}'>키 받기</a>")
            link.setOpenExternalLinks(True)
            keys.addWidget(QLabel(PROVIDER_NAMES[p]), row, 0)
            keys.addWidget(edit, row, 1)
            keys.addWidget(test, row, 2)
            keys.addWidget(link, row, 3)
            self.key_edits[p] = edit
        v.addLayout(keys)

        grid = QGridLayout()
        grid.setColumnStretch(2, 1)
        grid.addWidget(QLabel("<b>API 로 맡길 작업</b>"), 0, 0, 1, 4)
        self.cloud_use: dict[str, QCheckBox] = {}
        self.cloud_provider: dict[str, QComboBox] = {}
        self.cloud_model: dict[str, QComboBox] = {}
        combos = {"stt": self.dev_stt, "mt": self.dev_mt, "summary": self.dev_sum}
        self._before_cloud = {t: (c.currentData() if c.currentData() != "CLOUD" else None) for t, c in combos.items()}
        for row, (task, name) in enumerate(self._TASKS, start=1):
            use = QCheckBox(name)
            use.setChecked(combos[task].currentData() == "CLOUD")
            prov = QComboBox()
            for p in (STT_PROVIDERS if task == "stt" else PROVIDERS):
                prov.addItem(PROVIDERS[p], p)
            cur = getattr(cfg, f"cloud_{task}_provider", "")
            prov.setCurrentIndex(max(0, prov.findData(cur)))
            model = QComboBox()  # 그 회사의 가장 싸고 빠른 모델만 (직접 적지 않는다)
            model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            model.setMinimumContentsLength(18)
            self.cloud_use[task], self.cloud_provider[task], self.cloud_model[task] = use, prov, model
            self._fill_models(task, getattr(cfg, f"cloud_{task}_model", ""))
            prov.currentIndexChanged.connect(lambda _=0, t=task: self._fill_models(t, ""))
            use.toggled.connect(lambda on, t=task: self._use_cloud(t, on))
            combos[task].currentIndexChanged.connect(lambda _=0, t=task: self._sync_use(t))
            prov.hide()  # 제공 회사는 Gemini 하나 (값만 저장에 쓴다)
            grid.addWidget(use, row, 0)
            grid.addWidget(model, row, 1, 1, 2)
        v.addLayout(grid)
        note = QLabel("모델은 가장 싸고 빠른 Gemini Flash Lite 만 고를 수 있습니다. "
                      "요금은 유료 등급 기준이고, 글은 백만 토큰당 값입니다. "
                      "Gemini 무료 등급은 Flash Lite 를 1분에 15번, 하루 500번까지만 부를 수 있어 긴 회의 번역에는 "
                      "모자랄 수 있고, 무료 등급으로 보낸 내용은 Google 이 제품 개선에 쓸 수 있습니다.")
        note.setObjectName("Muted")
        note.setWordWrap(True)
        v.addWidget(note)
        self.cloud_previews = QCheckBox("말하는 도중에도 미리 번역 (자막이 더 빨리 뜨지만 요청이 몇 배로 늘어 요금이 커집니다)")
        self.cloud_previews.setChecked(cfg.cloud_previews)
        v.addWidget(self.cloud_previews)

        # Gemini Live: 받아 적기와 번역을 함께 (메뉴 '모드' 의 세 번째와 같은 설정)
        from .cloud_live import LIVE_MODELS, LIVE_NOTES, live_model

        v.addSpacing(8)
        v.addWidget(QLabel("<b>Gemini Live (실시간 통역)</b>"))
        live_row = QHBoxLayout()
        self.cloud_live = QCheckBox("받아 적기와 번역을 함께 Gemini Live 로")
        self.cloud_live.setChecked(bool(cfg.cloud_live))
        self.cloud_live_model = QComboBox()
        for m in LIVE_MODELS:
            self.cloud_live_model.addItem(f"{m}  ({LIVE_NOTES.get(m, '')})", m)
        self.cloud_live_model.setCurrentIndex(max(0, self.cloud_live_model.findData(live_model(cfg))))
        live_row.addWidget(self.cloud_live)
        live_row.addWidget(self.cloud_live_model, 1)
        v.addLayout(live_row)
        live_note = QLabel("소리를 그대로 Google 로 보내 원문과 번역을 1초 안팎으로 함께 받습니다 (이 PC 의 모델은 쓰지 않음, "
                           "메뉴 '모드' 에서도 고를 수 있음). 무료 등급도 요청 수 제한이 없어 긴 회의에 맞습니다. "
                           "사람(화자) 구분은 하지 않고, 한국어로 말한 문장은 원문만 적습니다. 켜면 위의 받아 적기, "
                           "번역 설정보다 먼저 쓰고, 연결이 안 되면 이 PC 의 엔진으로 대신합니다.")
        live_note.setObjectName("Muted")
        live_note.setWordWrap(True)
        v.addWidget(live_note)
        self.cloud_status = QLabel("")
        self.cloud_status.setObjectName("Muted")
        self.cloud_status.setWordWrap(True)
        v.addWidget(self.cloud_status)
        v.addSpacing(8)
        self.update_check = QCheckBox("켤 때 GitHub 에서 새 판이 나왔는지 확인")
        self.update_check.setChecked(cfg.update_check)
        v.addWidget(self.update_check)
        v.addStretch(1)
        return w

    def _fill_models(self, task: str, current: str) -> None:
        """모델 목록: 이름과 요금 (값은 모델 이름). 고를 수 없는 예전 모델이 적혀 있으면 기본 모델로."""
        from .cloud import model_choices, model_note

        prov = self.cloud_provider[task].currentData()
        box = self.cloud_model[task]
        box.clear()
        for m in model_choices(prov, task):
            note = model_note(m, task)
            box.addItem(f"{m}  ({note})" if note else m, m)
        box.setCurrentIndex(max(0, box.findData(current)))

    def _typed_key(self, provider: str) -> str:
        from .cloud import get_key

        return self.key_edits[provider].text().strip() or get_key(provider)

    def _test_key(self, provider: str) -> None:
        from .cloud import PROVIDERS, list_models

        key = self._typed_key(provider)
        if not key:
            self.cloud_status.setText(f"{PROVIDERS[provider]}: 키가 없습니다")
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            n = len(list_models(provider, key))
            self.cloud_status.setText(f"{PROVIDERS[provider]}: 연결됨 (쓸 수 있는 모델 {n}개)")
        except Exception as e:  # noqa: BLE001
            self.cloud_status.setText(f"{PROVIDERS[provider]}: 연결하지 못했습니다 ({str(e)[:160]})")
        finally:
            QApplication.restoreOverrideCursor()

    def _device_combo(self, task: str) -> QComboBox:
        return {"stt": self.dev_stt, "mt": self.dev_mt, "summary": self.dev_sum}[task]

    def _use_cloud(self, task: str, on: bool) -> None:
        """'API 로 맡길 작업' 을 켜고 끄면 장치 탭의 값도 같이 (클라우드 API <-> 예전 장치)."""
        combo = self._device_combo(task)
        if on:
            if combo.currentData() != "CLOUD":
                self._before_cloud[task] = combo.currentData()
            combo.setCurrentIndex(combo.findData("CLOUD"))
        elif combo.currentData() == "CLOUD":
            back = self._before_cloud.get(task) or ("CPU_LLAMA" if task == "mt" else "CPU")
            if combo.findData(back) < 0:
                combo.addItem(back, back)
            combo.setCurrentIndex(combo.findData(back))

    def _sync_use(self, task: str) -> None:
        box = self.cloud_use[task]
        want = self._device_combo(task).currentData() == "CLOUD"
        if box.isChecked() != want:
            box.blockSignals(True)
            box.setChecked(want)
            box.blockSignals(False)

    def accept(self) -> None:  # noqa: D102
        from .cloud import PROVIDERS, get_key, set_key

        # 넣은 키는 OS 비밀 보관함에 (설정 파일에는 적지 않는다)
        for p, edit in self.key_edits.items():
            key = edit.text().strip()
            if key:
                try:
                    set_key(p, key)
                except RuntimeError as e:
                    QMessageBox.warning(self, "API 키", str(e))
                    return
        used = [t for t, _ in self._TASKS if self._device_combo(t).currentData() == "CLOUD"]
        live = self.cloud_live.isChecked()
        if used or live:
            providers = {self.cloud_provider[t].currentData() for t in used} | ({"gemini"} if live else set())
            missing = sorted({PROVIDERS[p] for p in providers if not get_key(p)})
            if missing:
                QMessageBox.warning(self, "클라우드 API", f"{', '.join(missing)} API 키가 없습니다. 키를 넣거나 그 작업을 끄세요.")
                return
            if not self.cfg.cloud_consent and not self._consented:
                names = dict(self._TASKS)
                rows = [f"- {names[t]}: {'말소리' if t == 'stt' else '받아 적은 글'} 을(를) "
                        f"{PROVIDERS[self.cloud_provider[t].currentData()]} 로 보냅니다" for t in used]
                if live:
                    rows.insert(0, "- 받아 적기와 번역 (Gemini Live): 말소리를 Gemini 로 보냅니다 "
                                   "(무료 등급은 Google 이 제품 개선에 쓸 수 있음)")
                lines = "\n".join(rows)
                ok = QMessageBox.question(
                    self, "클라우드 API",
                    f"다음 작업은 이 컴퓨터 밖, 그 회사의 서버에서 처리합니다.\n\n{lines}\n\n"
                    "회의 내용이 그 회사로 나가고, 쓴 만큼 그 회사의 요금이 듭니다. 회사의 데이터 정책을 확인하세요. "
                    "계속할까요?")
                if ok != QMessageBox.StandardButton.Yes:
                    return
                self._consented = True
        super().accept()

    @staticmethod
    def _combo(options: dict, value) -> QComboBox:
        c = QComboBox()
        for key, name in options.items():
            c.addItem(name, key)
        if c.findData(value) < 0:
            c.addItem(str(value), value)
        c.setCurrentIndex(c.findData(value))
        return c

    def _dev_combo(self, value: str, devices: list[str] = DEVICES, names: dict | None = None) -> QComboBox:
        """장치 고르기: 알아보기 쉬운 이름으로 보이고 값은 장치 이름 (NPU, GPU.0, IGPU, NVIDIA, CPU)."""
        c = QComboBox()
        for d in devices:
            c.addItem((names or DEVICE_NAMES).get(d, d), d)
        if c.findData(value) < 0:
            c.addItem(value, value)
        c.setCurrentIndex(c.findData(value))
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
            label = f"{a['name']} ({a['exe']})" + (", 소리 나는 중" if a["active"] else "")
            self.app.addItem(label, a["exe"])
        if current and self.app.findData(current) < 0:
            self.app.addItem(current, current)
        if current:
            self.app.setCurrentIndex(self.app.findData(current))

    def result_config(self) -> Config:
        c = self.cfg
        c.source_language = self.lang.currentData()
        c.mt_enabled = self.mt.isChecked()
        c.mt_live = self.mt_live.isChecked()
        c.mt_extra_prompt = self.mt_extra.toPlainText().strip()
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
        if self.r_room.isChecked():
            c.capture_mode = "mic"
        else:
            c.capture_mode = "app" if self.r_app.isChecked() and c.capture_app else "system"
        c.mic_enabled = self.mic.isChecked()
        c.mic_translate = self.mic_tr.isChecked()
        c.show_mic_in_overlay = self.mic_ov.isChecked()
        c.diarize = self.dia.isChecked()
        c.diarize_threshold = self.dia_th.value() / 100
        c.room_gate_db = float(self.gate.value())
        c.mic_raw = self.mic_raw.isChecked()
        c.overlay_mode = self.mode.currentData()
        c.overlay_target_first = self.target_first.isChecked()
        c.overlay_lines = self.lines.value()
        c.font_size_source = self.fs_src.value()
        c.font_size_target = self.fs_tgt.value()
        c.overlay_text_color = self.text_color.currentData()
        c.overlay_bg_color = self.bg_color.currentData()
        c.overlay_opacity = self.opacity.value() / 100
        c.overlay_outline = self.outline.currentData()
        c.overlay_bold = self.bold.currentData()
        c.overlay_fade = self.fade.isChecked()
        c.overlay_show_stats = self.stats.isChecked()
        c.overlay_on_top = self.on_top.isChecked()
        c.min_silence_ms = self.silence.value()
        c.stt_device = self.dev_stt.currentData()
        c.mt_device = self.dev_mt.currentData()
        c.summary_device = self.dev_sum.currentData()
        c.diarize_device = self.dev_dia.currentData()
        for task in ("stt", "mt", "summary"):
            setattr(c, f"cloud_{task}_provider", self.cloud_provider[task].currentData())
            model = self.cloud_model[task].currentData() or ""
            from .cloud import DEFAULT_MODELS

            # 기본 모델을 그대로 두면 비워 둔다 (다음 판에서 기본 모델이 바뀌면 따라가게)
            default = DEFAULT_MODELS.get((self.cloud_provider[task].currentData(), task), "")
            setattr(c, f"cloud_{task}_model", "" if model == default else model)
        c.cloud_previews = self.cloud_previews.isChecked()
        c.cloud_live = self.cloud_live.isChecked()
        from .cloud_live import LIVE_MODELS

        live_m = self.cloud_live_model.currentData() or ""
        c.cloud_live_model = "" if live_m == LIVE_MODELS[0] else live_m
        c.cloud_consent = self.cfg.cloud_consent or self._consented
        c.update_check = self.update_check.isChecked()
        c.glossary_enabled = self.gloss_on.isChecked()
        return c

    def glossary_text(self) -> str:
        return self.gloss.toPlainText()
