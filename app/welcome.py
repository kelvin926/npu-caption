"""처음 화면: 받아 적기와 번역을 이 PC 에서 할지, Gemini Live(클라우드)로 할지 고르고, 그에 필요한 일을 한 화면에서 마친다.

- 위에 이 PC 의 사양(CPU, 메모리 또는 Apple 의 통합 메모리, GPU, NPU)과 판정을 보여 주고 권장하는 쪽에 표시한다.
- 이 PC 에서: 이 PC 에 맞는 모델을 받는다 (scripts/setup_dgpu.py, scripts/download_models.py 를 차례로 돌리고 진행을 보여 줌).
  설치 파일은 모델을 받지 않는다: 클라우드를 고를 저사양 PC 가 수 GB 를 받지 않게.
- Gemini Live: Google AI Studio 에서 키를 만드는 방법을 보여 주고, 붙여 넣은 키로 한 번 연결해 확인한 뒤 비밀 보관함에 둔다.

뜨는 때: 처음 켤 때(설정의 setup_done 이 거짓), 이 PC 엔진을 골랐는데 모델이 없을 때, Gemini Live 를 골랐는데 키가 없을 때.
메뉴 '처음 화면…' 으로 언제든 다시 연다.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from .assess import SPEC, assess
from .config import DATA_DIR, MODELS_DIR, PROJECT_DIR, STT_GGML, VAD_PATH, model_dir
from .panel import ACCENT, AMBER, BG, CARD, LINE, MONO, MUTED, OK_GREEN, RAISED, REC_RED, STYLE, TEXT, TEXT2

KEY_PAGE = "https://aistudio.google.com/apikey"  # Google AI Studio 의 API 키 화면 (처음이면 키가 이미 하나 있다)
PENDING = MODELS_DIR / ".setup-pending"  # 이 화면에서 모델을 받기 시작했고 아직 다 받지 못함 (멈춤, 꺼짐)
STEPS = (("번역 엔진과 번역 모델", "setup_dgpu.py"), ("받아 적기 모델과 작은 모델들", "download_models.py"))
_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


# ====================================================================== 이 PC 살피기
def _has_files(d: Path) -> bool:
    try:
        return d.is_dir() and any(p.suffix in (".xml", ".bin", ".onnx", ".gguf", ".safetensors") for p in d.iterdir())
    except OSError:
        return False


def local_missing(cfg) -> list[str]:
    """이 PC 엔진에 필요한데 없는 것 (사람이 읽을 이름). 빈 목록이면 바로 쓸 수 있다."""
    from .gpu_llm import SERVER_EXE, gguf_path

    if PENDING.exists():
        return ["지난번에 다 받지 못한 모델"]
    miss = []
    if not VAD_PATH.exists():
        miss.append("말소리 구간 찾기")
    if (cfg.stt_device or "").upper() != "CLOUD" and not (
            _has_files(model_dir(cfg.stt_model)) or (sys.platform == "darwin" and (MODELS_DIR / STT_GGML).exists())):
        miss.append("받아 적기 (Whisper)")
    if (cfg.mt_device or "").upper() != "CLOUD" and not (
            (SERVER_EXE.exists() and gguf_path(cfg).exists()) or _has_files(model_dir(cfg.mt_model))):
        miss.append("번역 (Gemma 4)")
    return miss


def download_estimate(hw) -> tuple[float, float]:
    """(받을 양, 다 받은 뒤 남는 양) GB, 대략. scripts/download_models.py 가 장치에 맞춰 고르는 것과 같은 기준.
    NVIDIA, AMD, Apple GPU 만 있는 PC 는 요약도 번역 모델(Gemma 4)로 해서 요약 모델을 따로 받지 않는다."""
    get = keep = 6.0  # 번역 Gemma 4 E4B (5.2GB), 받아 적기 Whisper (0.8GB, Mac 은 whisper.cpp 용), 작은 모델들
    if hw is not None and (hw.npu or hw.ov_gpu):
        get, keep = get + 4.5, keep + 4.5  # 요약 Qwen3-8B
    if hw is not None and hw.npu:
        get, keep = get + 15.0, keep + 3.8  # NPU 번역 A.X: 원본 15GB 를 받아 4비트로 바꾼다
    return get, keep


def recommend(hw) -> tuple[str, str]:
    """('local' 또는 'cloud', 까닭). 사양 판정은 app/assess.py."""
    a = assess(hw)
    return a.recommend, a.verdict


DEVICE_KEYS = ("stt_device", "mt_device", "mt_device_saver", "summary_device", "summary_device_fast")


def apply_choice(cfg, which: str, assessment=None) -> None:
    """고른 쪽에 맞춰 설정을 바꾼다 (저장은 부르는 쪽).

    local: 어떤 작업도 클라우드로 보내지 않는다 (카드의 '이 PC 밖으로 나가지 않습니다' 를 지킨다).
      쓸 만한 내장 GPU 가 없고 외장 GPU 가 있는 PC 는 화면이 보여 준 대로 번역을 외장 GPU(고성능 모드)로 시작한다.
    cloud: Gemini Live 를 켠다. 이 PC 에 요약 모델이 없으면 (설치 직후) 요약도 같은 키로 Gemini 가 만든다.
    """
    from .cloud import is_cloud
    from .config import Config

    if which == "local":
        base = Config()
        if is_cloud(cfg.summary_device):  # 클라우드를 고를 때 비운 고성능 모드 요약 장치도 함께 되돌린다
            cfg.summary_device_fast = base.summary_device_fast
        for k in DEVICE_KEYS:
            if is_cloud(getattr(cfg, k, "")):
                setattr(cfg, k, getattr(base, k))
        if assessment is not None and assessment.mt_device == "NVIDIA":
            cfg.mt_device = "NVIDIA"
        cfg.cloud_live = False
    else:
        cfg.cloud_live = True
        cfg.cloud_consent = True  # 처음 화면의 안내(소리가 Google 로, 무료 등급의 데이터 사용)를 보고 골랐다
        if local_missing(cfg) and not is_cloud(cfg.summary_device):
            cfg.summary_device = "CLOUD"
            cfg.summary_device_fast = ""
            cfg.cloud_summary_provider = "gemini"
            cfg.cloud_summary_model = ""
    cfg.setup_done = True


def clean_key(text: str) -> str:
    """붙여 넣은 키 다듬기: 앞뒤 빈칸, 따옴표, 'GEMINI_API_KEY=' 같은 앞머리를 뗀다."""
    s = (text or "").strip().strip("\"'")
    m = re.match(r"^[A-Z_]+\s*=\s*(.+)$", s)
    if m:
        s = m.group(1).strip().strip("\"'")
    return s


def keyring_name() -> str:
    return {"win32": "Windows 자격 증명 관리자", "darwin": "macOS 키체인"}.get(sys.platform, "비밀 보관함(Secret Service)")


def dir_bytes(*dirs: Path) -> int:
    total = 0
    stack = [d for d in dirs if d.exists()]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(Path(e.path))
                        else:
                            total += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total


def free_gb(path: Path) -> float:
    p = path
    while not p.exists() and p.parent != p:
        p = p.parent
    try:
        return shutil.disk_usage(p).free / 2 ** 30
    except OSError:
        return 0.0


# ====================================================================== 모델 받기 (자체 스레드)
class _Bus(QObject):
    line = Signal(str)
    finished = Signal(bool, str)
    verified = Signal(int, bool, str)  # (몇 번째 확인, 됐나, 알림)


def python_exe() -> str:
    """스크립트를 돌릴 파이썬: 창 없는 pythonw 로 켰으면 옆의 python (출력을 받아야 한다)."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return str(exe)


class Downloader:
    """모델 받기 스크립트를 차례로 돌린다. 진행 줄은 bus.line, 끝나면 bus.finished(됐나, 까닭)."""

    def __init__(self, bus: _Bus, steps=None, python: str | None = None):
        self.bus = bus
        self.steps = steps or [(name, [str(PROJECT_DIR / "scripts" / f)]) for name, f in STEPS]
        self.python = python or python_exe()
        self.proc: subprocess.Popen | None = None
        self.stopped = False
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        PENDING.write_text(time.strftime("%Y-%m-%d %H:%M"), encoding="utf-8")
        self.thread = threading.Thread(target=self._run, name="model-download", daemon=True)
        self.thread.start()

    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def stop(self) -> None:
        self.stopped = True
        p = self.proc
        if p is None or p.poll() is not None:
            return
        try:
            if sys.platform == "win32":  # 스크립트가 띄운 프로그램(변환 등)까지 함께
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True,
                               creationflags=_NO_WINDOW, timeout=15)
            else:
                import signal

                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except (OSError, subprocess.SubprocessError):
            p.kill()

    def _run(self) -> None:
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        kw = {"creationflags": _NO_WINDOW} if sys.platform == "win32" else {"start_new_session": True}
        for name, args in self.steps:
            if self.stopped:
                break
            self.bus.line.emit(f"[{name}]")
            try:
                self.proc = subprocess.Popen([self.python, "-u", *args], stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, env=env, cwd=str(PROJECT_DIR), **kw)
            except OSError as e:
                self.bus.finished.emit(False, f"{name}: 시작하지 못했습니다 ({e})")
                return
            buf, last, shown = b"", "", 0.0
            while True:
                data = self.proc.stdout.read1(4096)
                if not data:
                    break
                parts = re.split(rb"[\r\n]", buf + data)
                buf = parts.pop()
                for part in parts:
                    text = part.decode("utf-8", "replace").strip()
                    if not text:
                        continue
                    last = text
                    now = time.monotonic()
                    if text.startswith("[") or now - shown > 0.25:  # 진행 막대 줄은 너무 잦다
                        shown = now
                        self.bus.line.emit(text)
            rc = self.proc.wait()
            self.proc.stdout.close()
            if self.stopped:
                self.bus.finished.emit(False, "멈췄습니다. 다음에 받은 데서 이어 받습니다.")
                return
            if rc != 0:
                self.bus.finished.emit(False, f"{name}을 받지 못했습니다: {last[:200] or f'코드 {rc}'}")
                return
        if self.stopped:
            self.bus.finished.emit(False, "멈췄습니다. 다음에 받은 데서 이어 받습니다.")
            return
        PENDING.unlink(missing_ok=True)
        self.bus.finished.emit(True, "")


# ====================================================================== 화면
EXTRA = f"""
QDialog {{ background: {BG}; }}
QLabel#H1 {{ font-size: 20px; font-weight: 600; color: {TEXT}; }}
QLabel#Sub {{ color: {TEXT2}; }}
QLabel#Small {{ color: {MUTED}; font-size: 12px; }}
QLabel#Line {{ color: {MUTED}; font-family: '{MONO}'; font-size: 11px; }}
QLabel#CardTitle {{ font-size: 15px; font-weight: 600; color: {TEXT}; }}
QLabel#CardLine {{ color: {TEXT2}; }}
QLabel#Tag {{ color: {ACCENT}; font-size: 12px; font-weight: 600; }}
QLabel#Step {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 10px; color: {TEXT};
    font-family: '{MONO}'; font-size: 12px; min-width: 20px; max-width: 20px; min-height: 20px; max-height: 20px; }}
QFrame#Choice {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; }}
QFrame#Choice:hover {{ border-color: rgba(237,237,237,0.22); }}
QFrame#Choice[selected="true"] {{ border: 1px solid {ACCENT}; background: #161b24; }}
QFrame#Choice:disabled {{ background: {BG}; }}
QFrame#Detail {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; }}
QFrame#Spec {{ background: transparent; border: 1px solid {LINE}; border-radius: 12px; }}
QLabel#SpecName {{ color: {MUTED}; font-size: 12px; }}
QLabel#SpecValue {{ color: {TEXT2}; font-size: 12px; }}
QLabel#Verdict {{ color: {TEXT}; font-size: 13px; }}
QLabel#Plan {{ color: {TEXT2}; font-size: 12px; }}
QProgressBar {{ background: {RAISED}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
"""


def _label(text: str = "", name: str = "", wrap: bool = True) -> QLabel:
    lab = QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    return lab


class _Dot(QLabel):
    """상태 표시등 (콘솔의 표시등과 같은 작은 점)."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(8, 8)
        self.set(MUTED)

    def set(self, color: str) -> None:
        self.setStyleSheet(f"background: {color}; border-radius: 4px;")


class ChoiceCard(QFrame):
    clicked = Signal()

    def __init__(self, title: str, lines: list[str]):
        super().__init__()
        self.setObjectName("Choice")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 16, 20, 18)
        v.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(_label(title, "CardTitle", wrap=False))
        head.addStretch(1)
        self.tag = _label("", "Tag", wrap=False)
        head.addWidget(self.tag)
        v.addLayout(head)
        v.addSpacing(4)
        for line in lines:
            v.addWidget(_label(line, "CardLine"))
        v.addStretch(1)

    def set_selected(self, on: bool) -> None:
        self.setProperty("selected", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if self.isEnabled() and e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(e)


class WelcomeDialog(QDialog):
    """처음 화면. 고르고 '시작하기' 를 누르면 cfg 를 바꿔 저장하고 accept (choice = 'local' 또는 'cloud')."""

    def __init__(self, cfg, parent=None, hw=None, reason: str = "first"):
        super().__init__(parent)
        from .cloud import get_key, mask

        self.cfg = cfg
        self.choice: str | None = None
        self.downloaded = False  # 이 화면에서 모델을 받았다 (장치를 다시 살펴야 한다)
        self.bus = _Bus()
        self.bus.line.connect(self._on_line)
        self.bus.finished.connect(self._on_download_done)
        self.bus.verified.connect(self._on_verified)
        self.downloader: Downloader | None = None
        self._dl_start = 0.0
        self._dl_base = 0
        self._verify_n = 0
        self._verifying = False
        self._key_state = ""  # "" 아직, "ok" 확인됨, "bad" 틀린 키, "warn" 확인 못함 (인터넷 등)
        self._key_msg = ""
        self.choice_view = "local"  # 지금 보고 있는 쪽
        if hw is None:
            try:
                from .hardware import detect

                hw = detect()
            except Exception:  # noqa: BLE001
                hw = None
        self.hw = hw
        self.assessment = assess(hw)
        self.recommended = self.assessment.recommend
        self.est_get, self.est_keep = download_estimate(hw)
        self.saved_key = get_key("gemini")

        self.setWindowTitle("Live Translator 시작하기")
        self.setStyleSheet(STYLE + EXTRA)
        self.setFixedWidth(800)  # 너비를 정해 두어야 줄바꿈한 글의 높이가 맞는다 (높이는 내용대로)
        v = QVBoxLayout(self)
        v.setContentsMargins(28, 24, 28, 20)
        v.setSpacing(0)
        title = {"first": "어디서 받아 적고 번역할까요?",
                 "models": "이 PC 엔진에 필요한 모델이 없습니다",
                 "key": "Gemini Live 에 쓸 키가 없습니다"}.get(reason, "받아 적고 번역할 곳 고르기")
        v.addWidget(_label(title, "H1"))
        v.addSpacing(6)
        v.addWidget(_label("영어 회의를 한국어 자막으로 띄웁니다. 고른 방법은 나중에 메뉴 '모드' 에서 언제든 바꿀 수 있습니다.",
                           "Sub"))
        v.addSpacing(14)
        v.addWidget(self._spec_panel())
        v.addSpacing(12)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.card_local = ChoiceCard("이 PC 에서", [
            "소리와 글이 이 PC 밖으로 나가지 않습니다",
            "요금이 없고, 모델을 받은 뒤에는 인터넷 없이도 됩니다",
            f"처음 한 번 모델 약 {self.est_get:.0f}GB 를 받습니다",
            "NVIDIA, AMD, Intel, Apple GPU 에서 돕니다",
        ])
        self.card_cloud = ChoiceCard("Gemini Live (클라우드)", [
            "이 PC 는 거의 일하지 않아 저사양 PC 에 맞습니다",
            "모델을 받지 않고 바로 시작합니다",
            "Google 계정으로 무료 키를 만들어 씁니다",
            "회의 소리가 Google 의 서버로 나갑니다",
        ])
        (self.card_local if self.recommended == "local" else self.card_cloud).tag.setText("이 PC 에 권장")
        if not self.assessment.supported:  # Intel Mac, ARM Windows 등: 이 PC 엔진을 돌릴 수 없다
            self.card_local.tag.setText("이 PC 는 지원 안 함")
            for lab in self.card_local.findChildren(QLabel):  # 고를 수 없는 카드는 흐리게
                lab.setStyleSheet(f"color: {MUTED};")
            self.card_local.setEnabled(False)
        self.card_local.clicked.connect(lambda: self._pick("local"))
        self.card_cloud.clicked.connect(lambda: self._pick("cloud"))
        cards.addWidget(self.card_local, 1)
        cards.addWidget(self.card_cloud, 1)
        v.addLayout(cards)
        v.addSpacing(12)

        # 고른 쪽 하나만 보인다 (QStackedWidget 은 두 쪽 중 큰 높이를 잡고, 줄바꿈한 글의 높이를 못 맞췄다)
        self.local_box = self._local_page()
        self.cloud_box = self._cloud_page(mask(self.saved_key) if self.saved_key else "")
        v.addWidget(self.local_box)
        v.addWidget(self.cloud_box)
        v.addSpacing(16)

        bottom = QHBoxLayout()
        bottom.addWidget(_label("나중에 메뉴의 '처음 화면…' 에서 다시 열 수 있습니다.", "Small", wrap=False))
        bottom.addStretch(1)
        self.btn_later = QPushButton("나중에")
        self.btn_later.setObjectName("Quiet")
        self.btn_later.clicked.connect(self.reject)
        self.btn_go = QPushButton("시작하기")
        self.btn_go.setObjectName("Primary")
        self.btn_go.setMinimumWidth(150)
        self.btn_go.clicked.connect(self._go)
        bottom.addWidget(self.btn_later)
        bottom.addWidget(self.btn_go)
        v.addLayout(bottom)

        self._size_timer = QTimer(self)
        self._size_timer.setInterval(1500)
        self._size_timer.timeout.connect(self._on_size_tick)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(600)
        self._debounce.timeout.connect(self._verify_typed)

        if not self.assessment.supported:
            start = "cloud"
        elif reason == "models":
            start = "local"
        elif reason == "key" or (reason != "first" and cfg.cloud_live):
            start = "cloud"
        else:
            start = self.recommended
        self._pick(start)

    # ------------------------------------------------------------------ 이 PC 사양
    _LEVEL_COLOR = {"ok": OK_GREEN, "warn": AMBER, "bad": REC_RED, "info": MUTED}
    _VERDICT = {"good": ("충분히 빠름", OK_GREEN), "ok": ("쓸 수 있음", OK_GREEN), "slow": ("느릴 수 있음", AMBER),
                "no": ("이 PC 엔진 지원 안 함", REC_RED)}

    def _spec_panel(self) -> QWidget:
        a = self.assessment
        box = QFrame()
        box.setObjectName("Spec")
        v = QVBoxLayout(box)
        v.setContentsMargins(16, 12, 16, 12)
        v.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(_label("이 PC", "CardLine", wrap=False))
        head.addStretch(1)
        text, color = self._VERDICT.get(a.level, ("", MUTED))
        dot = _Dot()
        dot.set(color)
        head.addWidget(dot, 0, Qt.AlignmentFlag.AlignVCenter)
        tag = _label(text, "", wrap=False)
        tag.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")
        head.addWidget(tag)
        v.addLayout(head)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        grid.setColumnMinimumWidth(1, 52)
        grid.setColumnStretch(2, 1)
        for i, r in enumerate(a.rows):
            d = _Dot()
            d.set(self._LEVEL_COLOR.get(r.level, MUTED))
            grid.addWidget(d, i, 0, Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(_label(r.name, "SpecName", wrap=False), i, 1)
            grid.addWidget(_label(r.value, "SpecValue"), i, 2)
        v.addLayout(grid)
        v.addSpacing(2)
        v.addWidget(_label(a.verdict, "Verdict"))
        v.addWidget(_label(SPEC, "Small"))
        return box

    # ------------------------------------------------------------------ 이 PC 에서
    def _local_page(self) -> QWidget:
        box = QFrame()
        box.setObjectName("Detail")
        v = QVBoxLayout(box)
        v.setContentsMargins(20, 16, 20, 16)
        v.setSpacing(8)
        if self.assessment.plan:  # 작업마다 맡을 장치 (둘째 줄은 다른 모드일 때)
            grid = QGridLayout()
            grid.setHorizontalSpacing(24)
            grid.setVerticalSpacing(2)
            for col, (task, dev) in enumerate(self.assessment.plan):
                grid.addWidget(_label(task, "SpecName", wrap=False), 0, col)
                grid.addWidget(_label(dev, "Plan"), 1, col, Qt.AlignmentFlag.AlignTop)
                grid.setColumnStretch(col, 1)
            v.addLayout(grid)
            line = QFrame()
            line.setFixedHeight(1)
            line.setStyleSheet(f"background: {LINE};")
            v.addSpacing(4)
            v.addWidget(line)
            v.addSpacing(4)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.local_dot = _Dot()
        row.addWidget(self.local_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self.local_state = _label("", "")
        row.addWidget(self.local_state, 1)
        v.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1000)
        self.progress.hide()
        v.addWidget(self.progress)
        prog_row = QHBoxLayout()
        self.dl_line = _label("", "Line", wrap=False)
        self.dl_line.setMinimumWidth(10)
        self.dl_line.hide()  # 받기 시작하면 보인다
        prog_row.addWidget(self.dl_line, 1)
        self.btn_stop = QPushButton("멈추기")
        self.btn_stop.setObjectName("Quiet")
        self.btn_stop.clicked.connect(self._stop_download)
        self.btn_stop.hide()
        prog_row.addWidget(self.btn_stop)
        v.addLayout(prog_row)
        self.local_note = _label("인터넷 속도에 따라 10분에서 1시간 걸립니다. 받는 동안 이 창을 열어 두세요. "
                                 "멈추거나 끊기면 다음에 받은 데서 이어 받습니다.", "Small")
        v.addWidget(self.local_note)
        return box

    def _refresh_local(self) -> None:
        if self.downloader is not None and self.downloader.running():
            return
        missing = local_missing(self.cfg)
        free = free_gb(DATA_DIR)
        if not missing:
            self.local_dot.set(OK_GREEN)
            self.local_state.setText("모델이 준비되어 있습니다. 바로 시작할 수 있습니다.")
            self.local_note.hide()
            return
        self.local_dot.set(MUTED)
        low = free and free < self.est_get + 2
        after = f"다 받은 뒤 약 {self.est_keep:.0f}GB 남음, " if round(self.est_keep) != round(self.est_get) else ""
        text = f"받을 것: {', '.join(missing)} 등, 약 {self.est_get:.0f}GB ({after}남은 공간 {free:.0f}GB)"
        if low:
            self.local_dot.set(REC_RED)
            text += ". 공간이 모자랄 수 있습니다"
        self.local_state.setText(text)
        self.local_note.show()

    def _start_download(self) -> None:
        self.downloader = Downloader(self.bus)
        self._dl_start = time.monotonic()
        self._dl_base = dir_bytes(MODELS_DIR, self._llama_dir())
        self.progress.setValue(0)
        self.progress.show()
        self.btn_stop.show()
        self.local_dot.set(ACCENT)
        self.local_state.setText(f"모델을 받는 중입니다 (약 {self.est_get:.0f}GB)")
        self.dl_line.setText("시작하는 중…")
        self.dl_line.show()
        self.card_cloud.setEnabled(False)
        self.downloader.start()
        self._size_timer.start()
        self._refresh_button()

    @staticmethod
    def _llama_dir() -> Path:
        from .gpu_llm import LLAMA_DIR

        return LLAMA_DIR

    def _on_size_tick(self) -> None:
        got = max(0, dir_bytes(MODELS_DIR, self._llama_dir()) - self._dl_base) / 2 ** 30
        mins = int((time.monotonic() - self._dl_start) // 60)
        self.progress.setValue(min(990, int(got / max(self.est_get, 0.1) * 1000)))
        self.local_state.setText(f"모델을 받는 중입니다: {got:.1f}GB / 약 {self.est_get:.0f}GB, {mins}분 지남")

    def _on_line(self, text: str) -> None:
        metrics = self.dl_line.fontMetrics()
        self.dl_line.setText(metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, max(200, self.dl_line.width())))

    def _stop_download(self) -> None:
        if self.downloader is not None:
            self.btn_stop.setEnabled(False)
            self.dl_line.setText("멈추는 중…")
            self.downloader.stop()

    def _on_download_done(self, ok: bool, why: str) -> None:
        self._size_timer.stop()
        self.btn_stop.hide()
        self.btn_stop.setEnabled(True)
        self.card_cloud.setEnabled(True)
        self.downloader = None
        if ok:
            self.downloaded = True
            self.progress.setValue(1000)
            self.dl_line.setText("다 받았습니다")
        else:
            self.progress.hide()
            self.dl_line.setText(why)
        self._refresh_local()
        if not ok:
            self.local_dot.set(REC_RED)
        self._refresh_button()

    # ------------------------------------------------------------------ Gemini Live
    def _cloud_page(self, saved_mask: str) -> QWidget:
        box = QFrame()
        box.setObjectName("Detail")
        v = QVBoxLayout(box)
        v.setContentsMargins(20, 16, 20, 16)
        v.setSpacing(10)

        def step(n: int, text: str, extra: QWidget | None = None) -> None:
            row = QHBoxLayout()
            row.setSpacing(12)
            num = QLabel(str(n))
            num.setObjectName("Step")
            num.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row.addWidget(num, 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(_label(text), 1)
            if extra is not None:
                row.addWidget(extra, 0, Qt.AlignmentFlag.AlignTop)
            v.addLayout(row)

        open_btn = QPushButton("AI Studio 열기  ↗")
        open_btn.setToolTip(KEY_PAGE)
        open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(KEY_PAGE)))
        step(1, "Google AI Studio 를 열고 Google 계정으로 로그인합니다. 처음이면 약관에 동의합니다.", open_btn)
        step(2, "처음이면 키가 이미 하나 만들어져 있습니다. 목록의 키를 눌러 복사하세요. "
                "없으면 'Create API key' 를 눌러 만든 뒤 복사합니다.")
        key_row = QHBoxLayout()
        key_row.setSpacing(8)
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText(f"저장된 키 {saved_mask} 를 씁니다 (바꾸려면 새 키를 붙여 넣으세요)"
                                         if saved_mask else "여기에 키를 붙여 넣으세요")
        self.key_edit.textChanged.connect(self._on_key_text)
        paste = QPushButton("붙여넣기")
        paste.clicked.connect(self._paste)
        key_row.addWidget(self.key_edit, 1)
        key_row.addWidget(paste)
        holder = QWidget()
        holder.setLayout(key_row)
        key_row.setContentsMargins(32, 0, 0, 0)  # 번호 칸(20) + 사이(12) 만큼 들여서 글과 줄을 맞춘다
        step(3, "복사한 키를 붙여 넣으면 바로 연결해 확인합니다.")
        v.addWidget(holder)
        status = QHBoxLayout()
        status.setSpacing(10)
        status.setContentsMargins(32, 0, 0, 0)
        self.key_dot = _Dot()
        status.addWidget(self.key_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self.key_state = _label("", "")
        status.addWidget(self.key_state, 1)
        v.addLayout(status)
        v.addSpacing(2)
        v.addWidget(_label(f"키는 이 PC 의 {keyring_name()}에만 저장합니다. 무료 등급은 요청 수 제한 없이 쓸 수 있지만, "
                           "보낸 내용을 Google 이 제품 개선에 쓸 수 있습니다. 기밀 회의에는 결제를 연결한 키를 쓰세요 "
                           "(1분에 약 $0.037). 이 PC 에 모델이 없으면 회의 요약도 같은 키로 Gemini 가 만듭니다. "
                           "사람(화자) 구분은 하지 않습니다.", "Small"))
        return box

    def _paste(self) -> None:
        self.key_edit.setText(clean_key(QGuiApplication.clipboard().text()))
        self._debounce.stop()
        self._verify_typed()

    def _on_key_text(self, text: str) -> None:
        self._key_state = ""
        self._verify_n += 1  # 앞서 하던 확인의 결과는 버린다
        self._verifying = False
        key = clean_key(text)
        if not key:
            self._show_key_state()
        elif re.search(r"\s", key):
            self.key_dot.set(REC_RED)
            self.key_state.setText("키에 빈칸이 들어 있습니다. AI Studio 에서 키만 다시 복사해 주세요.")
        elif len(key) < 20:
            self.key_dot.set(MUTED)
            self.key_state.setText("키가 너무 짧습니다. 끝까지 복사했는지 확인해 주세요.")
        else:
            self._debounce.start()
        self._refresh_button()

    def _verify_typed(self) -> None:
        key = clean_key(self.key_edit.text())
        if len(key) >= 20 and not re.search(r"\s", key):
            self._verify(key)

    def _verify(self, key: str) -> None:
        self._verify_n += 1
        n = self._verify_n
        self._verifying = True
        self.key_dot.set(ACCENT)
        self.key_state.setText("Gemini Live 에 연결해 보는 중…")
        self._refresh_button()

        def run() -> None:
            from .cloud_live import explain_error, probe_key

            try:
                probe_key(key, timeout=20)
            except Exception as e:  # noqa: BLE001
                self.bus.verified.emit(n, False, explain_error(e))
                return
            self.bus.verified.emit(n, True, "")

        threading.Thread(target=run, name="key-check", daemon=True).start()

    def _on_verified(self, n: int, ok: bool, msg: str) -> None:
        if n != self._verify_n:
            return
        self._verifying = False
        if ok:
            self._key_state = "ok"
        else:
            self._key_state = "bad" if msg.startswith("키가 맞지 않습니다") else "warn"
            self._key_msg = msg
        self._show_key_state()
        self._refresh_button()

    def _show_key_state(self) -> None:
        typed = bool(clean_key(self.key_edit.text()))
        if self._key_state == "ok":
            self.key_dot.set(OK_GREEN)
            self.key_state.setText("확인됨. Gemini Live 에 연결했습니다." + ("" if typed else " (저장된 키)"))
        elif self._key_state == "bad":
            self.key_dot.set(REC_RED)
            self.key_state.setText(self._key_msg)
        elif self._key_state == "warn":
            self.key_dot.set("#f5a524")
            self.key_state.setText(self._key_msg + " 키는 저장해 두고 시작할 수 있습니다.")
        elif self.saved_key and not typed:
            self.key_dot.set(MUTED)
            self.key_state.setText("저장된 키가 있습니다.")
        else:
            self.key_dot.set(MUTED)
            self.key_state.setText("키를 붙여 넣으면 여기에 결과가 나옵니다.")

    # ------------------------------------------------------------------ 고르기, 시작
    def _pick(self, which: str) -> None:
        if which == "cloud" and self.downloader is not None and self.downloader.running():
            return
        if which == "local" and not self.assessment.supported:
            return
        self.choice_view = which
        self.card_local.set_selected(which == "local")
        self.card_cloud.set_selected(which == "cloud")
        self.local_box.setVisible(which == "local")
        self.cloud_box.setVisible(which == "cloud")
        if which == "local":
            self._refresh_local()
        else:
            self._show_key_state()
            if self.saved_key and not self._key_state and not self._verifying and not self.key_edit.text().strip():
                self._verify(self.saved_key)  # 저장된 키가 아직 되는지 (처음 한 번)
        self._refresh_button()
        self._fit()

    def _fit(self) -> None:
        self.layout().activate()
        self.resize(self.width(), self.layout().heightForWidth(self.width()) if self.layout().hasHeightForWidth()
                    else self.sizeHint().height())

    def _refresh_button(self) -> None:
        b = self.btn_go
        if self.choice_view == "local":
            if self.downloader is not None and self.downloader.running():
                b.setText("받는 중…")
                b.setEnabled(False)
            elif local_missing(self.cfg):
                b.setText(f"모델 받기 (약 {self.est_get:.0f}GB)")
                b.setEnabled(True)
            else:
                b.setText("시작하기")
                b.setEnabled(True)
            return
        typed = clean_key(self.key_edit.text())
        has_key = bool(typed) or bool(self.saved_key)
        b.setText("확인 중…" if self._verifying else "시작하기")
        b.setEnabled(has_key and not self._verifying and self._key_state != "bad"
                     and not (typed and re.search(r"\s", typed)) and (not typed or len(typed) >= 20))

    def _go(self) -> None:
        if self.choice_view == "local":
            if local_missing(self.cfg):
                self._start_download()
                return
        else:
            key = clean_key(self.key_edit.text())
            if key:
                from .cloud import set_key

                try:
                    set_key("gemini", key)
                except Exception as e:  # noqa: BLE001
                    QMessageBox.warning(self, "키 저장", f"키를 저장하지 못했습니다: {e}")
                    return
        apply_choice(self.cfg, self.choice_view, self.assessment)
        self.cfg.save()
        self.choice = self.choice_view
        self.accept()

    def _confirm_stop(self) -> bool:
        if self.downloader is None or not self.downloader.running():
            return True
        ok = QMessageBox.question(self, "모델 받기", "모델 받기를 멈출까요? 다음에 받은 데서 이어 받습니다.")
        if ok != QMessageBox.StandardButton.Yes:
            return False
        self.downloader.stop()
        return True

    def reject(self) -> None:
        if self._confirm_stop():
            super().reject()

    def closeEvent(self, e) -> None:  # noqa: N802
        if not self._confirm_stop():
            e.ignore()
            return
        super().closeEvent(e)
