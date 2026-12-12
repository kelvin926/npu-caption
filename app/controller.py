"""화면 모드의 전체 흐름: 모델 로딩 → 세션(기록) 시작/종료 → 자막, 노트, 요약, 녹음, 재생.

작업 스레드에서 오는 일은 모두 Bridge 의 Signal 을 거쳐 UI 스레드에서 처리한다.
"""
from __future__ import annotations

import os
import shutil
import sys
import threading
from dataclasses import fields
from typing import Callable

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QCursor, QIcon
from PySide6.QtNetwork import QLocalServer
from PySide6.QtWidgets import (QApplication, QDialog, QInputDialog, QMenu, QMessageBox, QSystemTrayIcon, QTabWidget,
                               QWidgetAction)

from .config import APP_NAME, APP_TAGLINE, APP_VERSION, IPC_NAME, LANGUAGES, LIVE_DIR, SESSIONS_DIR, Config, fmt_hotkey
from .glossary import Glossary
from .hotkeys import AppHotkeys, GlobalHotkeys
from .osutil import IS_WIN, SETUP_NAME, open_path, reveal_path
from .icon import make_qicon
from .overlay import BG_COLORS, BOLD, MODES, OPACITY_STEPS, OUTLINES, TEXT_COLORS, CaptionOverlay
from .panel import NotePanel
from .pipeline import Events, Pipeline
from .player import Player
from .session import Recorder, Session, fmt_ts, move_to_recycle_bin, person_label


class Bridge(QObject):
    status = Signal(str)
    error = Signal(str)
    partial = Signal(int, str, float, str)
    final = Signal(int, str, str, float, float, str, bool, int)
    translation = Signal(int, str, bool)
    merged = Signal(list, int)
    stats = Signal(int, int, float, float)
    hotkey = Signal(str)
    loaded = Signal()
    load_failed = Signal(str)
    summary_partial = Signal(str)
    summary_done = Signal(str, float)
    summary_state = Signal(bool)
    play_pos = Signal(float)
    play_state = Signal(bool)
    capture_status = Signal(str)
    file_done = Signal()
    session_closed = Signal(str)  # notes.md 경로
    summary_loaded = Signal(object)  # Summarizer, 또는 올리다 난 예외
    mt_switched = Signal(object, str)  # 새 Translator (실패하면 None), 오류 내용
    live_switched = Signal(bool, str)  # Gemini Live 켬/끔, 오류 내용
    mt_failed = Signal(str)  # 외장 GPU 번역이 계속 실패함 → NPU 로
    sync = Signal(object)  # threading.Event — 앞서 보낸 신호가 모두 처리됐는지 확인용
    update_found = Signal(object, bool)  # (Release 또는 None, 손으로 확인했는가)
    update_error = Signal(str, bool)
    update_progress = Signal(float)
    update_ready = Signal(object, str)  # (받은 파일 경로 또는 None, 오류)
    speech_model = Signal(str)  # 통역 목소리 모델 받기를 마침 ("" 이면 받음, 아니면 오류)


def make_icon(font_family: str) -> QIcon:
    return make_qicon(font_family)  # 바로가기 아이콘(.ico)과 같은 그림 (app/icon.py)


class App:
    def __init__(self, args, cfg: Config):
        self.args = args
        self.cfg = cfg
        self.qapp = QApplication.instance() or QApplication(sys.argv)
        self.qapp.setQuitOnLastWindowClosed(False)
        self.qapp.setApplicationName(APP_NAME)
        from .panel import MENU_STYLE

        self.qapp.setStyleSheet(MENU_STYLE)  # 메뉴, 말풍선은 노트 창과 같은 모양
        self.icon = make_icon(cfg.font_family)
        from .icon import PAUSED, REC

        # 트레이, 노트 창 아이콘에 점을 찍어 기록 중(빨강), 일시정지(노랑)를 한눈에 보이게
        self.icon_rec = make_qicon(cfg.font_family, REC)
        self.icon_paused = make_qicon(cfg.font_family, PAUSED)
        self._tray_state = ""
        self.qapp.setWindowIcon(self.icon)

        self.glossary = Glossary(enabled=cfg.glossary_enabled)
        self.b = Bridge()
        self.loaded = False
        self.session: Session | None = None
        self.live_only = False  # 지금 기록이 '자막만' (녹음, 저장 안 함) 인지
        shutil.rmtree(LIVE_DIR, ignore_errors=True)  # 지난번에 갑자기 꺼져 남은 '자막만' 임시 폴더
        self.closing: Session | None = None  # 기록 종료 후 남은 인식, 번역을 받는 중인 세션
        self._finish_thread: threading.Thread | None = None
        self.recorder: Recorder | None = None
        self.summary = None  # SummaryWorker
        self.summarizer = None
        self.first_id = 0  # 현재 세션의 첫 문장 번호 (이보다 작은 번호의 늦은 결과는 무시)
        self.paused = False
        self.finishing = False  # 기록 종료 후 마지막 정리 중
        self.system_source = None
        self.review_windows: list = []
        self.history_win = None  # 기록 검색 창
        self.mt_paused = False
        self._summary_loading = False  # 요약 모델을 올리는 중 (요약 켜기)
        self._summary_load_failed = False  # 시작할 때 요약 모델을 올리지 못함
        self._summary_deferred: bool | None = None  # 기록 정리 중에 바꾼 요약 켜기/끄기 (정리가 끝나면 적용)
        self._unload_thread: threading.Thread | None = None
        self._mt_switching = False  # 번역 장치를 바꾸는 중
        self._quitting = False
        self._closing_duration = 0.0
        self._bridges: list = []  # 요약 다시 만들기용 통로 (끝날 때까지 붙잡아 둔다)
        self._resum_workers: set = set()  # 지금 도는 '요약 다시 만들기' (요약을 끌 때 멈추고 끝나기를 기다린다)
        self._summary_resume = None  # (기록, 요약한 데까지, 반영한 메모) — 요약을 껐다 켜면 이어서

        self.pipe = Pipeline(cfg, Events(
            status=self.b.status.emit, error=self.b.error.emit, partial=self.b.partial.emit,
            final=self.b.final.emit, translation=self.b.translation.emit, merged=self.b.merged.emit,
            stats=self.b.stats.emit, mt_failed=self.b.mt_failed.emit,
        ), self.glossary)
        self.player = Player(on_position=self.b.play_pos.emit, on_state=self.b.play_state.emit)

        self.overlay = CaptionOverlay(cfg)
        # 자막 창에서 글자 크기, 배경, 표시 내용을 바꾸면 잠시 뒤 설정에 저장 (연달아 바꿀 때 한 번만)
        self._style_save = QTimer()
        self._style_save.setSingleShot(True)
        self._style_save.setInterval(800)
        self._style_save.timeout.connect(self._save_style)
        self.overlay.style_changed.connect(self._style_save.start)
        self._build_menu()
        self.panel = NotePanel(None, "idle", clock=self._memo_clock, menu=self.menu)
        self.panel.btn_new.setEnabled(False)  # 모델 준비가 끝나면
        self.panel.set_summary_enabled(cfg.summary_enabled, loading=cfg.summary_enabled)
        self.panel.next_summary_in = self._next_summary_in
        self.panel.summary_interval_s = cfg.summary_interval_s
        if cfg.panel_always_on_top:
            self.panel.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        from .speaker_relay import SpeakerRelay

        # 회의 소리 듣기: 가상 케이블로 받은 소리를 이어폰, 스피커로 (끄면 소리 없이 자막만)
        self.relay = SpeakerRelay(on_status=self.b.capture_status.emit)
        self._connect()
        # 들어오는 소리 크기 (자막 창 막대) + 오래 조용하면 알림 (입력을 잘못 골랐는지 확인하게)
        self._last_sound = 0.0
        self._silence_warned = False
        self._level_timer = QTimer()
        self._level_timer.timeout.connect(self._on_level_tick)
        self._level_timer.start(150)
        self._build_tray()
        self._start_ipc()
        self._start_hotkeys()

        self.overlay.show()
        if cfg.panel_enabled:
            self.panel.show()
        self._loader_started = False
        self._welcome = None  # 열려 있는 처음 화면 (app/welcome.py)
        reason = self._welcome_reason()
        if reason:  # 처음 켬, 모델 없음, 키 없음: 처음 화면에서 고른 뒤에 모델을 올린다
            self._waiting_choice()
            QTimer.singleShot(300, lambda: self.open_welcome(reason))
        else:
            self._start_loader()
        self.qapp.aboutToQuit.connect(self._on_quit)
        self._debug_hooks()

    # ================================================================== 처음 화면 (이 PC 또는 Gemini Live)
    def _welcome_reason(self) -> str:
        """처음 화면을 띄울 까닭: first (처음 켬), models (이 PC 엔진인데 모델 없음), key (Gemini Live 인데 키 없음), ""."""
        if os.environ.get("NPU_CAPTION_NO_WELCOME") == "1":
            return ""
        if not self.cfg.setup_done:
            return "first"
        if self.cfg.cloud_live:
            from .cloud import get_key

            return "" if get_key("gemini") else "key"
        from .welcome import local_missing

        return "models" if local_missing(self.cfg) else ""

    def _waiting_choice(self) -> None:
        msg = "처음 화면에서 이 PC 또는 클라우드(Gemini Live)를 고르면 시작합니다."
        self.panel.set_status(msg + "\n창을 닫았다면 메뉴의 '처음 화면…' 으로 다시 엽니다.")
        self.overlay.set_status("처음 화면에서 시작 방법을 고르세요", "idle")

    def _start_loader(self) -> None:
        if self._loader_started:
            return
        self._loader_started = True
        self.panel.set_status("모델을 준비하는 중입니다…")
        self.overlay.set_status("준비 중…", "loading")
        threading.Thread(target=self._load, name="loader", daemon=True).start()

    def open_welcome(self, reason: str = "") -> None:
        """처음 화면 열기 (처음 켤 때, 메뉴 '처음 화면…')."""
        from .welcome import WelcomeDialog

        if self._welcome is not None:
            self._welcome.raise_()
            self._welcome.activateWindow()
            return
        dlg = WelcomeDialog(self.cfg, None, hw=getattr(self.cfg, "hw", None), reason=reason or "menu")
        dlg.setWindowIcon(self.icon)
        dlg.finished.connect(lambda result, d=dlg: self._on_welcome_done(d, result))
        self._welcome = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _on_welcome_done(self, dlg, result: int) -> None:
        self._welcome = None
        if dlg.downloaded:
            self._refit_devices()  # 번역 엔진을 새로 받았다: 쓸 GPU 를 다시 살핀다
        if result != QDialog.DialogCode.Accepted:
            if not self._loader_started:
                if self._welcome_reason():
                    self._waiting_choice()  # 아직 고르지 않았거나 쓸 수 있는 것이 없다
                else:
                    self._start_loader()
            return
        if not self._loader_started:
            self._sync_mt_menu()
            self._start_loader()  # 고른 대로 (cfg.cloud_live) 올린다
            return
        self._set_live_mode(dlg.choice == "cloud", ask=False)  # 이미 돌고 있으면 바로 바꾼다 (준비 중이면 준비 끝에)

    def _refit_devices(self) -> None:
        """설치 직후 처음 화면에서 모델과 번역 엔진을 받은 뒤: 장치를 다시 찾아 설정을 이 PC 에 맞춘다 (main.build_config 와 같게)."""
        from dataclasses import fields as dc_fields

        from .hardware import detect, fit_devices

        keep = dict(getattr(self.cfg, "keep_on_save", None) or {})
        for k in [k for k in keep if "device" in k]:  # 켤 때 이 PC 에 맞춰 바꾼 장치는 설정 파일 값으로 되돌린 뒤 다시
            setattr(self.cfg, k, keep.pop(k)[0])
        names = [f.name for f in dc_fields(self.cfg) if "device" in f.name]
        before = {k: getattr(self.cfg, k) for k in names}
        try:
            self.cfg.hw = detect(refresh=True)
            self.cfg.hw_notes = fit_devices(self.cfg, self.cfg.hw)
        except Exception as e:  # noqa: BLE001
            print(f"[장치] 다시 찾지 못했습니다: {e}", flush=True)
        for k, v in before.items():
            if getattr(self.cfg, k) != v:
                keep[k] = (v, getattr(self.cfg, k))
        self.cfg.keep_on_save = keep

    # ================================================================== 로딩
    def _load(self) -> None:
        try:
            self.pipe.load_models()
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            self.b.load_failed.emit(f"시작 실패: {e}")
            return
        try:
            if self.cfg.summary_enabled:
                from .summarizer import Summarizer

                dev = self._summary_device()
                self.b.status.emit(f"요약 모델 준비 중… ({self._device_name(dev)})")
                self.summarizer = Summarizer(self.cfg, self.glossary, device=dev)
                self.pipe.summary_device = dev
                self.summary = self._new_summary_worker(self.summarizer)
        except Exception as e:  # noqa: BLE001  요약이 안 돼도 자막, 번역은 쓸 수 있게
            self.summarizer = self.summary = None
            self._summary_load_failed = True
            self.b.error.emit(f"요약 모델을 올리지 못해 요약 없이 시작합니다: {e}")
        self.b.loaded.emit()

    def _new_summary_worker(self, summarizer):
        from .summarizer import SummaryWorker

        return SummaryWorker(
            self.cfg, summarizer, self.pipe.clock,
            on_partial=self.b.summary_partial.emit, on_done=self.b.summary_done.emit,
            on_state=self.b.summary_state.emit, on_error=self.b.error.emit,
            yield_to=self.pipe.summary_should_wait,  # 번역, 인식이 도는 동안 요약은 잠시 멈춘다
        )

    # ================================================================== 새 판 (GitHub 릴리즈, app/updater.py)
    def _check_update(self, manual: bool = False) -> None:
        """새 판이 있는지 뒤에서 본다. 손으로 고른 것이 아니면 하루 한 번, 설정에서 껐으면 하지 않는다."""
        from . import updater

        if not manual and (not self.cfg.update_check or not updater.due() or self.args.file):
            return
        if manual:
            self.panel.set_status("새 판을 확인하는 중…")

        def work():
            try:
                self.b.update_found.emit(updater.check(), manual)
            except Exception as e:  # noqa: BLE001  인터넷이 없거나 GitHub 이 답하지 않음
                self.b.update_error.emit(str(e), manual)

        threading.Thread(target=work, name="update-check", daemon=True).start()

    def _on_update_error(self, err: str, manual: bool) -> None:
        if manual:
            self.panel.set_status("")
            QMessageBox.information(self.panel if self.panel.isVisible() else None, "새 판 확인",
                                    f"새 판을 확인하지 못했습니다 (인터넷 연결을 확인하세요).\n{err[:200]}")

    def _on_update_found(self, rel, manual: bool) -> None:
        from . import updater

        if manual:
            self.panel.set_status("")
        if rel is None:
            if manual:
                QMessageBox.information(self.panel if self.panel.isVisible() else None, "새 판 확인",
                                        f"지금 쓰는 {APP_NAME} {APP_VERSION} 이 최신 판입니다.")
            return
        self._update_rel = rel
        self.a_update.setText(f"새 판 설치 ({rel.version})")
        if not manual and rel.version == self.cfg.update_skip:
            return  # 건너뛰기로 한 판: 메뉴에만 남긴다
        if not manual:
            self.tray.showMessage(APP_NAME, f"새 판 {rel.version} 이 나왔습니다. 메뉴의 '새 판 설치' 로 설치할 수 있습니다.",
                                  QSystemTrayIcon.MessageIcon.Information, 6000)
            self.panel.set_status(f"새 판 {rel.version} 이 나왔습니다 (메뉴 > 새 판 설치)")
            return
        self._ask_update(rel)

    def _ask_update(self, rel) -> None:
        from . import updater

        box = QMessageBox(self.panel if self.panel.isVisible() else None)
        box.setWindowTitle("새 판")
        box.setText(f"{APP_NAME} {rel.version} 이 나왔습니다 (지금 {APP_VERSION}).")
        box.setInformativeText(updater.notes_excerpt(rel.notes))
        now = box.addButton("지금 설치", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("나중에", QMessageBox.ButtonRole.RejectRole)
        skip = box.addButton("이 판 건너뛰기", QMessageBox.ButtonRole.DestructiveRole)
        box.exec()
        if box.clickedButton() is skip:
            self.cfg.update_skip = rel.version
            self.cfg.save()
        elif box.clickedButton() is now:
            self._start_update(rel)

    def _start_update(self, rel) -> None:
        from . import updater

        if self.session is not None:
            QMessageBox.information(self.panel, "새 판", "기록을 끝낸 뒤 설치하세요 (설치하려면 프로그램을 끝내야 합니다).")
            return
        self.a_update.setEnabled(False)
        self.panel.set_status(f"새 판 {rel.version} 받는 중…")

        def work():
            try:
                path = updater.download(rel, progress=self.b.update_progress.emit)
                self.b.update_ready.emit(path, "")
            except Exception as e:  # noqa: BLE001
                self.b.update_ready.emit(None, str(e))

        threading.Thread(target=work, name="update-download", daemon=True).start()

    def _on_update_ready(self, path, err: str) -> None:
        from . import updater

        self.a_update.setEnabled(True)
        if path is None:
            self.panel.set_status("")
            QMessageBox.warning(self.panel, "새 판", f"새 판을 받지 못했습니다: {err[:300]}\n\n"
                                                    f"릴리즈 페이지에서 직접 받을 수 있습니다: {updater.RELEASES_PAGE}")
            return
        if self.session is not None:
            QMessageBox.information(self.panel, "새 판", "새 판을 받아 두었습니다. 기록을 끝낸 뒤 메뉴의 '새 판 설치' 를 누르세요.")
            return
        try:
            msg = updater.install(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self.panel, "새 판", f"설치를 시작하지 못했습니다: {e}")
            return
        self.panel.set_status(f"{msg}. 프로그램을 끝냅니다…")
        QTimer.singleShot(800, self._quit_app)  # 설치 파일이 이 프로그램이 끝나기를 기다린다

    def _on_loaded(self) -> None:
        self.loaded = True
        if bool(self.cfg.cloud_live) != (self.pipe.live is not None) and not self.pipe.live_fell_back:
            # 준비하는 사이 처음 화면, 메뉴에서 바꿨다: 준비가 끝난 지금 그대로 바꾼다
            QTimer.singleShot(0, lambda: self._set_live_mode(bool(self.cfg.cloud_live), ask=False))
        QTimer.singleShot(15000, self._check_update)  # 켤 때 하루 한 번 (준비가 끝나고 잠시 뒤)
        self.pipe.start_workers()
        self.a_session.setEnabled(True)
        self.panel.btn_new.setEnabled(True)
        self.panel.set_summary_enabled(self.summary is not None)
        self._sync_mt_menu()
        self._refresh_session_action()
        if self.cfg.speaker_monitor:  # 지난번에 소리를 켜 두었으면 켠다 (회의 소리를 놓치지 않게)
            self._set_speaker(True, announce=False)
        else:
            self._sync_sound(False)
        if self.cfg.speak_enabled:  # 통역 소리도 지난번 그대로 (모델이 없으면 묻지 않고 안내만)
            self._set_speak(True, announce=False, ask=False)
        # 준비하는 동안 바꾼 것 맞추기: 요약 켜기/끄기, 번역 장치
        # (요약 모델이 실패했거나, 외장 GPU 를 못 써서 NPU 로 대신한 때는 다시 시도하지 않는다)
        want_summary = self.cfg.summary_enabled and not self._summary_load_failed
        if want_summary != (self.summary is not None):
            self._set_summary_enabled(want_summary, announce=False, save=False)
        t = self.pipe.translator
        dev_now = (getattr(t, "device", "") or "").upper() if t is not None else ""
        if t is not None and not self.pipe.mt_fell_back and dev_now != (self.cfg.mt_device or "").upper():
            self._set_mt_device(self.cfg.mt_device, couple_summary=False)
        if self.cfg.auto_start or self.args.file:
            self.start_session()
        else:
            self._show_idle()
        notes = getattr(self.cfg, "hw_notes", None) or []
        if notes:  # 이 PC 에 없는 장치를 고른 설정을 바꿔 쓴 것 (다른 PC, 외장 GPU 를 뺀 노트북 등)
            self.overlay.toast("이 PC 에 맞춰 장치를 바꿔 씁니다: " + "; ".join(notes), 8)

    def _show_idle(self) -> None:
        """기록 전: 녹음, 받아 적기를 하지 않고 '● 기록 시작' 을 기다린다."""
        dev = self._mt_label()
        self.overlay.set_idle(True)
        self.overlay.clock = None
        self.overlay.set_status(f"대기 중, 녹음하지 않음, 번역 {dev}", "idle")
        if self.panel.session is None:
            self.panel.set_mode("idle")
        self.panel.set_status(f"준비 완료. 오른쪽 위 '● 기록 시작'({fmt_hotkey(self.cfg.hotkey_pause)})을 누르면 "
                              "녹음과 받아 적기를 시작합니다.")
        self._refresh_tray()

    # ================================================================== 세션
    def _room_mode(self) -> bool:
        """마이크만 듣는 대면 모드 (회의실, 강의실: 노트북 마이크로 여러 사람)."""
        return self.cfg.capture_mode == "mic" and not self.args.file

    def _source_desc(self) -> str:
        if self.args.file:
            return f"파일: {os.path.basename(self.args.file)}"
        name = self.system_source.device_name if self.system_source else ""
        if self._room_mode():
            raw = ", 원음" if getattr(self.system_source, "raw", False) else ""
            return "마이크 (대면)" + (f", {name}" if name else "") + raw
        return name

    def start_session(self, live_only: bool = False) -> None:
        """기록을 시작한다. live_only 면 '자막만': 녹음, 요약 없이 실시간으로 받아 적고 번역만 하고,
        받아 적은 글은 임시 폴더에 두었다가 끝낼 때 지운다 (지난 기록에도 남지 않는다)."""
        if not self.loaded or self.session is not None or self.finishing:
            return
        self.player.stop()
        self.live_only = live_only
        self.overlay.set_idle(False)
        self.overlay.clock = self.pipe.clock
        self.overlay.paused = False
        self.overlay.live_only = live_only
        self.first_id = self.pipe.reset_session()
        self.pipe.reset_clock()
        self.session = Session.new(root=LIVE_DIR if live_only else SESSIONS_DIR)
        if live_only:
            self.session.title = "자막만 (저장하지 않음)"
        if self.cfg.record_audio and not live_only:
            self.recorder = Recorder(self.session.audio_path, self.pipe.clock)
            self.pipe.recorder = self.recorder
        if self.summary is not None and not live_only:
            self.summary.attach(self.session)
            self.summary.start()
        self.overlay.clear()
        self.overlay.set_names(self.session.speaker_names)
        self.panel.set_session(self.session)
        self.panel.live_only = live_only
        self.panel.set_mode("live")
        self.panel.set_summary("", busy=False)
        self.panel._summary_at = ""
        self._apply_inputs()
        self.session.source = self._source_desc()
        self.session.save_meta()
        self.paused = False
        self.pipe.set_paused(False)
        self.a_pause.setChecked(False)
        self.panel.set_paused(False)
        self._refresh_session_action()
        self._set_live_status()
        self._refresh_engines()

    def _apply_inputs(self) -> None:
        """설정대로 입력을 붙인다: PC 소리(또는 대면 모드의 마이크) + 필요하면 내 마이크('나')."""
        self._attach_system()
        want_me = self.cfg.mic_enabled and not self._room_mode() and not self.args.file
        if want_me != ("me" in self.pipe.sources):
            self._attach_mic(want_me)

    def _attach_system(self) -> None:
        """주 입력: PC 소리("other") 또는 대면 모드의 마이크("room", 여러 사람을 목소리로 나눈다)."""
        from .audio_io import FileSource, RoomMic, SystemCapture

        room = self._room_mode()
        key, unused = ("room", "other") if room else ("other", "room")
        if unused in self.pipe.sources:
            self.pipe.detach_source(unused)
        feed = self.pipe.feeder(key)
        if self.args.file:
            src = FileSource(self.args.file, feed, speed=self.args.speed, on_done=self.b.file_done.emit)
        elif room:
            src = RoomMic(feed, self.pipe.clock, on_status=self.b.capture_status.emit, raw=self.cfg.mic_raw)
        else:
            src = SystemCapture(self.cfg.capture_mode, self.cfg.capture_app, feed, self.pipe.clock,
                                on_status=self.b.capture_status.emit)
        try:
            self.pipe.attach_source(key, src)
            self.system_source = src
        except Exception as e:  # noqa: BLE001
            self.b.error.emit(f"{'마이크를' if room else '소리 입력을'} 열 수 없습니다: {e}")

    def _attach_mic(self, on: bool) -> None:
        from .audio_io import MicCapture

        if not on:
            self.pipe.detach_source("me")
            return
        try:
            self.pipe.attach_source("me", MicCapture(self.pipe.feeder("me"), self.pipe.clock,
                                                     on_status=self.b.capture_status.emit))
        except Exception as e:  # noqa: BLE001
            self.b.error.emit(f"마이크를 열 수 없습니다: {e}")

    def end_session(self, final_summary: bool = True) -> None:
        if self.session is None:
            return
        s = self.session
        self.session = None
        self.closing = s
        self.panel.set_mode("ended")
        self.panel.set_status("기록을 정리하는 중입니다 (남은 인식, 번역과 마지막 요약)…")
        self.overlay.clock = None
        self.overlay.set_status("기록 종료, 정리 중… (남은 번역과 마지막 요약)", "idle")
        for sp in list(self.pipe.sources):
            self.pipe.detach_source(sp)
        self.system_source = None
        self._refresh_session_action()
        self._refresh_tray()
        duration = self.pipe.clock()
        self._closing_duration = duration
        self.finishing = True
        self.panel.btn_new.setEnabled(False)
        self._sync_actions()
        self._refresh_tray()
        # 정리하는 동안 쓸 요약기는 지금 것으로 고정 (그사이 요약을 꺼도 정리가 끝난 뒤에 내린다)
        worker, summarizer = self.summary, self.summarizer
        self._finishing_worker = worker

        def finish():
            path = None
            try:
                if self.recorder is not None:  # 입력은 이미 멈췄다: 녹음이 기록 길이보다 길어지지 않게 먼저 닫는다
                    self.recorder.close()
                    self.pipe.recorder = None
                    self.recorder = None
                self.pipe.wait_idle(30 if final_summary else 3)
                self.pipe.finalize_failed()
                # 파이프라인이 마지막으로 보낸 결과(번역 등)가 화면 스레드에서 세션에 반영될 때까지 기다린다
                if threading.current_thread() is threading.main_thread():
                    self.qapp.processEvents()
                elif not self._quitting:
                    ev = threading.Event()
                    self.b.sync.emit(ev)
                    ev.wait(5.0)
                if worker is not None:
                    # 돌고 있던 주기 요약은 끊는다 (마지막 요약이 처음부터 다시 정리하므로 기다리면 1분 가까이 늦어진다).
                    # 끊긴 요약이 정말 끝난 뒤에 마지막 요약을 시작한다 (두 요약이 같은 진도를 함께 고치지 않게)
                    worker.stop(abort=True)
                    t_sum = worker._t
                    if t_sum is not None:
                        t_sum.join(3 if self._quitting else 60)  # 끌 때는 오래 기다리지 않는다 (저장이 먼저)
                    if not self._quitting:
                        worker._abort = False
                    spoken = any(e.text for e in s.entries.values())  # 받아 적은 말이 없으면 요약, 제목을 만들지 않는다
                    if final_summary and not self._quitting and not worker._abort and spoken:
                        worker.session = s
                        worker.run_once(final=True, at=duration)
                        if not self._quitting:
                            self._auto_title(s, summarizer)
            except Exception as e:  # noqa: BLE001  무엇이 실패해도 기록은 저장하고 '정리 중' 을 끝낸다
                import traceback

                traceback.print_exc()
                self.b.error.emit(f"기록을 정리하다 오류가 났습니다 (기록은 저장합니다): {e}")
            finally:
                try:
                    s.finish(duration)
                    path = s.export_markdown()
                except Exception as e:  # noqa: BLE001
                    self.b.error.emit(f"기록을 저장하지 못했습니다: {e}")
                self.b.session_closed.emit(str(path or s.folder))

        if final_summary:
            self._finish_thread = threading.Thread(target=finish, name="finish-session", daemon=True)
            self._finish_thread.start()
        else:
            finish()

    def _auto_title(self, s: Session, summ=None) -> None:
        """기록 제목이 기본값(날짜 회의)이면 마지막 요약으로 주제 제목을 붙인다 (지난 기록 목록에서 찾기 쉽게)."""
        if summ is None or not s.summary.strip() or s.title != f"{s.started:%Y-%m-%d %H:%M} 회의":
            return
        try:
            title = summ.make_title(s.summary)
        except Exception as e:  # noqa: BLE001
            print(f"[알림] 제목을 만들지 못했습니다: {e}", file=sys.stderr, flush=True)
            return
        if title and s.title == f"{s.started:%Y-%m-%d %H:%M} 회의":  # 그사이 직접 바꾼 제목은 그대로
            s.title = title
            s.save_meta()

    def _on_session_closed(self, path: str) -> None:
        self.finishing = False
        self.closing = None
        self._sync_actions()
        if self._summary_deferred is not None:  # 정리 중에 누른 요약 켜기/끄기
            want, self._summary_deferred = self._summary_deferred, None
            self._set_summary_enabled(want, announce=False)
        self.panel.btn_new.setEnabled(True)
        if self.panel.session is not None:
            self.panel.title.setText(self.panel.session.title)  # 요약으로 붙인 제목
        if self.history_win is not None and self.history_win.isVisible():
            self.history_win.refresh()  # 열려 있는 지난 기록 목록에도 새 제목, 길이를
        self.panel.set_saved(path)
        self.overlay.set_status(f"저장했습니다, 노트 창 {fmt_hotkey(self.cfg.hotkey_panel)}", "idle")
        self.overlay.set_idle(True)
        self._refresh_tray()
        self.tray.showMessage(APP_NAME, "회의 기록을 저장했습니다. 노트 창에서 요약, 메모, 녹음을 볼 수 있습니다.",
                              QSystemTrayIcon.MessageIcon.Information, 4000)

    def _set_live_status(self) -> None:
        if self.session is None:  # 늦게 도착한 타이머: 기록이 끝났으면 '듣는 중' 으로 되돌리지 않는다
            return
        name = self._source_desc()
        mic = " + 마이크" if "me" in self.pipe.sources else ""
        lang = LANGUAGES.get(self.cfg.source_language, self.cfg.source_language).split(" ")[0]
        mt = ", 번역 멈춤" if self.mt_paused else ""  # 어느 장치로 번역하는지는 노트 창 아래 줄에
        text = f"{'자막만 (저장하지 않음)' if self.live_only else '듣는 중'}, {name}{mic}, {lang}{mt}"
        # 자막 창 머리줄은 짧게 (앞에 'REC 12:34' 가 붙는다), 노트 창은 자세히
        short = f"{name}{mic}" + (", 번역 멈춤" if self.mt_paused else "")
        self.overlay.paused = self.paused
        self.overlay.set_status("일시정지됨, 다시 시작하려면 ▶ 계속" if self.paused else short,
                                "paused" if self.paused else "live")
        self.panel.set_status(text)
        self._refresh_tray()

    _SILENCE_WARN_S = 45.0

    def _on_level_tick(self) -> None:
        import time

        live = self.pipe.live is not None
        if self.loaded and live != getattr(self, "_live_shown", None):  # Gemini Live 연결이 끊겨 이 PC 의 엔진으로 등
            self._live_shown = live
            self._sync_mt_menu()
        if self.session is None or self.paused:
            self._last_sound = time.monotonic()
            self._silence_warned = False
            return
        db = self.pipe.level_db()
        self.overlay.set_level(db)
        now = time.monotonic()
        if db > -55:
            self._last_sound = now
            if self._silence_warned:
                self._silence_warned = False
                self._set_live_status()
        elif not self._silence_warned and now - self._last_sound > self._SILENCE_WARN_S and not self.args.file:
            self._silence_warned = True
            msg = f"{int(self._SILENCE_WARN_S)}초째 소리가 들어오지 않습니다, 메뉴 '소리 입력'을 확인하세요"
            self.overlay.set_status(msg, "warn")
            self.panel.set_status(msg + f" (지금: {self._source_desc() or '기본 입력'})")

    def _copy_recent(self, minutes: int) -> None:
        """최근 N분(0 = 전체)의 원문, 번역을 클립보드로 (메신저, 문서에 바로 붙여 넣기)."""
        s = self.target or self.panel.session
        if s is None:
            self.overlay.toast("복사할 기록이 없습니다", 2)
            return
        end = self.pipe.clock() if s is self.target else (s.duration or 0.0)
        since = end - minutes * 60 if minutes else -1.0
        multi = s.multi_people()
        lines = []
        for t0, text, e in s.display_rows():  # 뒤 문장과 합쳐 번역한 조각은 그 문장과 한 줄로
            if e.t1 < since or not text:
                continue
            who = s.who(e, multi)
            lines.append(f"[{fmt_ts(t0)}] {who + ': ' if who else ''}{text}" + (f"\n  → {e.ko}" if e.ko else ""))
        if not lines:
            self.overlay.toast("그 시간 안에 받아 적은 내용이 없습니다", 2)
            return
        QApplication.clipboard().setText("\n".join(lines))
        what = f"최근 {minutes}분" if minutes else "기록 전체"
        self.overlay.toast(f"{what} {len(lines)}문장을 복사했습니다", 2.5)

    def _refresh_tray(self) -> None:
        """트레이 아이콘, 툴팁: 기록 중 / 일시정지 / 대기 (켜 두기만 하고 녹음하지 않는 때와 구분되게)."""
        if not hasattr(self, "tray"):
            return
        if self.session is not None:
            state = "paused" if self.paused else ("live" if self.live_only else "rec")
        else:
            state = "finishing" if self.finishing else "idle"
        mt = self._mt_label() if self.loaded else "준비 중"
        tip = {"rec": "기록 중", "paused": "일시정지", "finishing": "기록 정리 중 (녹음은 멈춤)",
               "live": "자막만 (녹음, 저장 안 함)", "idle": "대기 (녹음하지 않음)"}[state]
        self.tray.setToolTip(f"{APP_NAME}, {tip}, 번역 {mt}")
        if state != self._tray_state:
            self._tray_state = state
            icon = {"rec": self.icon_rec, "paused": self.icon_paused, "finishing": self.icon_paused}.get(state,
                                                                                                        self.icon)
            self.tray.setIcon(icon)
            self.panel.setWindowIcon(icon)

    # ================================================================== 파이프라인 이벤트
    def _connect(self) -> None:
        b = self.b
        b.status.connect(self._on_status)
        b.error.connect(self._on_error)
        b.capture_status.connect(self._on_capture_status)
        b.partial.connect(self._on_partial)
        b.final.connect(self._on_final)
        b.translation.connect(self._on_translation)
        b.merged.connect(self._on_merged)
        b.stats.connect(self.overlay.set_stats)
        b.loaded.connect(self._on_loaded)
        b.load_failed.connect(self._on_load_failed)
        b.summary_partial.connect(lambda t: self.panel.set_summary(t))
        b.summary_done.connect(self._on_summary_done)
        b.summary_state.connect(self.panel.set_summary_busy)
        b.play_pos.connect(self.panel.set_play_position)
        b.play_state.connect(self._on_play_state)
        b.hotkey.connect(self._on_hotkey)
        b.file_done.connect(self._on_file_done)
        b.session_closed.connect(self._on_session_closed)
        b.sync.connect(lambda ev: ev.set())
        b.summary_loaded.connect(self._on_summary_loaded)
        b.mt_switched.connect(self._on_mt_switched)
        b.live_switched.connect(self._on_live_switched)
        b.mt_failed.connect(self._on_mt_failed)
        b.update_found.connect(self._on_update_found)
        b.update_error.connect(self._on_update_error)
        b.update_progress.connect(lambda f: self.panel.set_status(f"새 판 받는 중… {f * 100:.0f}%"))
        b.update_ready.connect(self._on_update_ready)
        b.speech_model.connect(self._on_speech_model)
        self.overlay.start_requested.connect(self.start_session)
        self.overlay.live_requested.connect(lambda: self.start_session(live_only=True))
        self.overlay.device_requested.connect(lambda: self.m_mt.exec(QCursor.pos()))
        self.overlay.pause_requested.connect(lambda: self.a_pause.toggle() if self.session is not None else None)
        self.overlay.end_requested.connect(self._confirm_end)
        self.overlay.sound_requested.connect(lambda: self.a_sound.toggle())
        self.overlay.language_requested.connect(lambda: self.m_lang.exec(QCursor.pos()))

        p = self.panel
        p.play_requested.connect(self.play_at)
        p.stop_requested.connect(self.player.stop)
        p.summarize_requested.connect(self._summarize_now)
        p.pause_toggled.connect(lambda v: self.a_pause.setChecked(v))
        p.end_requested.connect(self._confirm_end)
        p.new_requested.connect(self.start_session)
        p.live_only_requested.connect(lambda: self.start_session(live_only=True))
        p.restart_requested.connect(self._confirm_restart)
        p.summary_toggled.connect(self._set_summary_enabled)
        p.sound_toggled.connect(lambda on: self.a_sound.setChecked(on))
        p.set_console_menus(self.m_input, self.m_mt, self.m_lang)
        p.history_requested.connect(lambda: self.open_history(0))
        p.names_changed.connect(lambda: self.overlay.set_names(p.session.speaker_names) if p.session else None)
        p.names_changed.connect(lambda: p.session.export_markdown() if p.session and p.mode != "live" else None)

    @property
    def target(self) -> Session | None:
        """파이프라인 결과를 받을 세션: 기록 중인 세션, 없으면 마무리 중인 세션."""
        return self.session or self.closing

    def _current(self, seg_id: int) -> bool:
        return self.target is not None and seg_id >= self.first_id

    def _on_summary_done(self, text: str, dt: float) -> None:
        s = self.target or self.panel.session
        self.panel.set_summary(text, at=s.summary_at if s is not None else self.pipe.clock())

    def _on_status(self, msg: str) -> None:
        if not self.loaded:
            self.overlay.set_status(msg, "loading")
        self.panel.set_status(msg)

    def _on_error(self, msg: str) -> None:
        print(f"[오류] {msg}", file=sys.stderr, flush=True)
        self.overlay.set_status(msg, "error")
        self.panel.set_status(msg)
        QTimer.singleShot(6000, self._restore_status_after_error)

    def _restore_status_after_error(self) -> None:
        """오류 문구를 6초 뒤 원래 상태 문구로 (기록 중 / 대기 / 정리 중)."""
        if self.overlay.state != "error":
            return
        if self.session is not None:
            self._set_live_status()
        elif self.finishing:
            self.overlay.set_status("기록 종료, 정리 중…", "idle")
        elif self.loaded:
            self._show_idle()

    def _on_capture_status(self, msg: str) -> None:
        self.panel.set_status(msg)
        if self.session is not None:
            QTimer.singleShot(100, self._set_live_status)

    def _on_load_failed(self, msg: str) -> None:
        self.overlay.set_status(msg, "error")
        self.panel.set_status(msg + f"\n설치({SETUP_NAME})가 끝났는지, 모델 폴더가 있는지 확인하세요.")

    def _on_partial(self, i: int, text: str, t0: float, sp: str) -> None:
        if not self._current(i):
            return
        self.overlay.on_partial(i, text, t0, sp)
        self.panel.set_partial(i, sp, text)

    def _on_final(self, i, text, lang, t0, t1, sp, will, person=0) -> None:
        if not self._current(i):
            return
        self.overlay.on_final(i, text, lang, t0, t1, sp, will, person)
        self.target.add_final(i, text, lang, t0, t1, sp, person)
        self.panel.clear_partial(i)
        self.panel.mark_transcript_dirty()

    def _on_translation(self, i: int, text: str, done: bool) -> None:
        if not self._current(i):
            return
        self.overlay.on_translation(i, text, done)
        if done:
            self.target.add_translation(i, text)
            self.panel.mark_transcript_dirty()

    def _on_merged(self, ids: list, into: int) -> None:
        if not self._current(into):
            return
        self.overlay.on_merged(ids, into)
        self.target.merge(ids, into)

    def _on_file_done(self) -> None:
        self.panel.set_status("파일 재생이 끝났습니다. 남은 처리 후 기록을 마무리합니다…")
        s = self.session
        # 그사이 직접 끝냈거나 새 기록을 시작했으면 그 기록은 건드리지 않는다
        QTimer.singleShot(int(self.cfg.min_silence_ms + 1500),
                          lambda: (self.discard_session() if self.live_only else self.end_session(final_summary=True))
                          if s is not None and self.session is s else None)

    # ================================================================== 요약 켜기/끄기, 번역 장치
    def _set_summary_enabled(self, on: bool, announce: bool = True, save: bool = True) -> None:
        """실시간 요약을 켜거나 끈다. 끄면 요약 모델을 내려 내장 GPU, 메모리를 비운다 (기록 중에도)."""
        if save:
            self.cfg.summary_enabled = on
            self.cfg.save()
        self.a_summary.blockSignals(True)
        self.a_summary.setChecked(on)
        self.a_summary.blockSignals(False)
        if not self.loaded:
            self.panel.set_summary_enabled(on, loading=on)  # 준비가 끝나면 맞춘다 (_on_loaded)
            return
        if self.finishing:  # 마지막 요약을 정리하는 중: 끝난 뒤에 적용 (정리 중인 요약을 끊지 않게)
            self._summary_deferred = on
            self.panel.set_status("기록을 정리한 뒤 요약을 " + ("켭니다." if on else "끕니다."))
            return
        if on:
            if self.summary is None and not self._summary_loading:
                self._summary_loading = True
                self.panel.set_summary_enabled(True, loading=True)
                threading.Thread(target=self._load_summary, name="summary-load", daemon=True).start()
            elif self._summary_loading:  # 끄고 바로 다시 켰다: 올리던 것이 끝나면 그대로 쓴다
                self.panel.set_summary_enabled(True, loading=True)
        else:
            w, summ = self.summary, self.summarizer
            self.summary = self.summarizer = None
            self._summary_resume = None
            for rw in list(self._resum_workers):
                rw._abort = True  # 돌고 있던 '요약 다시 만들기' 는 멈춘다 (예전 요약은 되살림)
            if summ is not None:
                from .llm import forget_llm

                forget_llm(summ.llm)  # 바로 다시 켜면 내리는 중인 모델이 아니라 새로 올리게
            self.panel.set_summary_enabled(False)
            self.panel.set_summary_busy(False)
            if self.panel.tabs.currentIndex() == NotePanel.TAB_SUMMARY:
                self.panel.tabs.setCurrentIndex(NotePanel.TAB_LOG)  # 요약 대신 기록을 보여 준다
            if w is not None or summ is not None:
                # 다시 켜면 처음부터가 아니라 끈 자리부터 이어서 (진도는 요약을 멈춘 뒤에 기억한다)
                self._unload_thread = threading.Thread(target=self._unload_summary, args=(w, summ, self.session),
                                                       name="summary-unload", daemon=True)
                self._unload_thread.start()
        self._refresh_engines()
        if announce:
            self.overlay.toast("실시간 요약 켜는 중…" if on else "실시간 요약 끔 (요약 모델을 내렸습니다)", 2.5)

    def _load_summary(self) -> None:
        try:
            from .summarizer import Summarizer

            t = self._unload_thread
            if t is not None and t.is_alive():
                t.join(60)  # 내리던 모델이 메모리에서 빠진 뒤에 올린다 (8B 모델 두 개가 함께 올라가지 않게)

            dev = self._summary_device()
            self.b.status.emit(f"요약 모델 준비 중… ({self._device_name(dev)}, 처음에는 1분 안팎)")
            self.b.summary_loaded.emit(Summarizer(self.cfg, self.glossary, device=dev))
        except Exception as e:  # noqa: BLE001
            self.b.summary_loaded.emit(e)

    def _unload_summary(self, worker, summarizer, session=None) -> None:
        import time

        from .llm import release_llm

        if worker is not None:
            worker.stop(abort=True)
            if session is not None:
                self._summary_resume = (session, worker.cursor, list(worker.memo_seen))
        end = time.monotonic() + 30
        while self._resum_workers and time.monotonic() < end:  # '요약 다시 만들기' 가 멈출 때까지
            time.sleep(0.1)
        if summarizer is not None:
            t = self.pipe.translator
            if getattr(t, "llm", None) is not summarizer.llm:  # 요약 모델로 대신 번역 중이면 내리지 않는다
                release_llm(summarizer.llm)

    def _on_summary_loaded(self, obj) -> None:
        self._summary_loading = False
        if isinstance(obj, Exception):
            self._on_error(f"요약 모델을 올리지 못했습니다: {obj}")
            self._set_summary_enabled(False, announce=False)
            return
        if not self.cfg.summary_enabled:  # 올리는 사이에 다시 껐다
            from .llm import forget_llm

            forget_llm(obj.llm)
            self._unload_thread = threading.Thread(target=self._unload_summary, args=(None, obj), daemon=True)
            self._unload_thread.start()
            return
        self.summarizer = obj
        self.pipe.summary_device = getattr(obj, "device", None)
        self.summary = self._new_summary_worker(obj)
        if self.session is not None:  # 기록 중이면 요약을 이어 간다 (껐던 자리부터)
            self.summary.attach(self.session)
            resume, self._summary_resume = self._summary_resume, None
            if resume is not None and resume[0] is self.session:
                self.summary.cursor, self.summary.memo_seen = resume[1], resume[2]
            # 켜면 1분을 다 기다리지 않고 곧(15초 뒤) 첫 요약 (껐다 켰다 하다 기록 내내 요약이 한 번도 안 도는 일이 없게)
            self.summary.last_run = self.pipe.clock() - max(0, self.cfg.summary_interval_s - 15)
            self.summary.start()
        self.panel.set_summary_enabled(True)
        self.panel.set_status(f"실시간 요약을 켰습니다 ({self._device_name(getattr(obj, 'device', ''))}).")
        QTimer.singleShot(3000, self._set_live_status)  # 기록 중이면 다시 '듣는 중' 줄로
        self._refresh_engines()

    def _summary_device(self) -> str:
        """요약을 돌릴 장치: llama.cpp 로 번역하면 (내장 GPU, 외장 GPU) 놀고 있는 NPU, 아니면 설정의 요약 장치.
        MT (번역과 같은 엔진: NPU, Intel GPU 가 없는 PC) 는 지금 번역 장치로 바꿔 돌려준다."""
        from .gpu_llm import resolve_summary_device

        if self._mt_is_llama() and (self.cfg.summary_device_fast or "").strip():
            dev = self.cfg.summary_device_fast.strip()
        else:
            dev = self.cfg.summary_device
        return resolve_summary_device(dev, self._mt_dev())

    def _mt_dev(self) -> str:
        t = self.pipe.translator
        return getattr(t, "device", None) or self.cfg.mt_device or ""

    def _mt_is_nvidia(self) -> bool:
        from .gpu_llm import is_nvidia

        return is_nvidia(self._mt_dev())

    def _mt_is_llama(self) -> bool:
        """llama.cpp 엔진(Gemma 4)으로 번역하는가: 내장 GPU(기본) 또는 외장 GPU."""
        from .gpu_llm import is_llama

        return is_llama(self._mt_dev())

    def _live_on(self) -> bool:
        """지금 Gemini Live 로 받아 적고 번역하는가 (준비 전이면 설정 값)."""
        return self.pipe.live is not None if self.loaded else bool(self.cfg.cloud_live)

    def _mt_label(self) -> str:
        if self._live_on():
            return "Gemini Live"
        if not self.cfg.mt_enabled:
            return "꺼짐"
        t = self.pipe.translator
        return self._device_name(getattr(t, "device", None) or self.cfg.mt_device)

    def _sync_mt_menu(self) -> None:
        live = self._live_on()
        nv = self._mt_is_nvidia() and not live
        # 외장 GPU 면 고성능, Gemini Live 면 Live, 아니면 (내장 GPU, NPU, CPU 어느 것이든) 절전
        for a, want in ((self.a_mode_saver, not nv and not live), (self.a_mode_perf, nv), (self.a_mode_live, live)):
            a.blockSignals(True)
            a.setChecked(want)
            a.blockSignals(False)
        for a in (self.a_mode_saver, self.a_mode_perf):
            a.setEnabled(self.cfg.mt_enabled and not self._mt_switching)
        self.a_mode_live.setEnabled(not self._mt_switching)
        if not getattr(self, "_perf_available", True):  # 외장 GPU 가 없는 PC: 고성능은 고를 수 없다
            self.a_mode_perf.setEnabled(False)
        self.overlay.device_label = ("바꾸는 중…" if self._mt_switching else "Live" if live
                                     else "" if not self.cfg.mt_enabled else "고성능" if nv else "절전")
        self._refresh_console()
        self.overlay.update()
        self._refresh_engines()

    def _refresh_console(self) -> None:
        """노트 창 콘솔: 지금 입력과 모드 (절전 = 외장 GPU 없이, 고성능 = 외장 GPU 로 번역)."""
        if not hasattr(self, "a_mode_saver"):
            return
        live = self._live_on()
        nv = self._mt_is_nvidia() and not live
        mode = "Gemini Live" if live else "고성능" if nv else "절전"
        if self._mt_switching:
            device = "바꾸는 중…"
        elif not self.cfg.mt_enabled:
            device = f"{mode} (번역 꺼짐)"
        elif self.cfg.source_language == "ko":
            device = f"{mode} (번역 쉼)"  # 한국어는 번역하지 않는다 (모델은 그대로 두어 영어로 바꾸면 바로 번역)
        elif live:
            device = "Gemini Live (클라우드)"
        else:
            device = f"{mode} ({self._mt_label()})"
        korean = self.cfg.source_language == "ko"
        self.panel.set_console(self._input_label(), device, fast=nv and not self._mt_switching and not korean,
                               language=self._language_label())
        self.overlay.lang_label = self._language_label(short=True)

    def _language_label(self, short: bool = False) -> str:
        code = self.cfg.source_language or "auto"
        if code == "ko":
            return "한국어 회의" if short else "한국어 (받아 적기만)"
        if code == "auto":
            return "언어 자동" if short else "자동 감지"
        name = LANGUAGES.get(code, code).split(" ")[0]
        target = (self.cfg.target_language or "한국어")
        return f"{name}→{target}" if short else f"{name} → {target}"

    def _input_label(self) -> str:
        if self.args.file:
            return "파일"
        mode = self.cfg.capture_mode
        if mode == "mic":
            return "마이크 (대면)"
        if mode == "app" and self.cfg.capture_app and IS_WIN:
            from .winaudio import KNOWN_APPS

            exe = self.cfg.capture_app
            return KNOWN_APPS.get(exe, exe.removesuffix(".exe")) + (" + 내 마이크" if self.cfg.mic_enabled else "")
        return "PC 소리" + (" + 내 마이크" if self.cfg.mic_enabled else "")

    def _refresh_engines(self) -> None:
        """노트 창 한 줄: 어떤 모델이 어느 장치에서 도는지."""
        def where(dev: str) -> str:
            from .gpu_llm import device_name, is_llama

            d = (dev or "").upper()
            if is_llama(d):
                return device_name(d)
            if d == "CLOUD":
                return "API"
            return {"NPU": "NPU", "CPU": "CPU", "METAL": "Apple GPU"}.get(d, "내장 GPU" if d.startswith("GPU") else dev)

        if not self.loaded:
            self.panel.set_engines("")
            return
        # 설정 값이 아니라 지금 실제로 올라가 있는 장치 (설정을 바꾸고 다시 시작하기 전에도 맞게)
        t = self.pipe.translator
        mt = ("꺼짐" if t is None else
              f"{getattr(t, 'label', 'A.X')}({where(getattr(t, 'device', self.cfg.mt_device))})")
        if self._mt_switching:
            mt += " 바꾸는 중"
        summ = self.summarizer
        sm = ("올리는 중" if self._summary_loading else
              f"{getattr(summ.llm, 'label', None) or 'Qwen3-8B'}({where(getattr(summ.llm, 'device', self.cfg.summary_device))})"
              if summ is not None else "꺼짐")
        if self.live_only:  # 자막만: 요약 모델이 올라가 있어도 쓰지 않는다
            sm = "안 함 (자막만)"
        if self.pipe.live is not None:
            from .cloud_live import live_model

            self.panel.set_engines(f"인식, 번역 Gemini Live({live_model(self.cfg)}, 클라우드)   요약 {sm}")
            return
        stt_dev = getattr(self.pipe.stt, "device", None) or self.cfg.stt_device
        stt_engine = getattr(self.pipe.stt, "engine", None)
        stt = getattr(stt_engine, "label", None) or "Whisper"
        self.panel.set_engines(f"인식 {stt}({where(stt_dev)})   번역 {mt}   요약 {sm}")

    def _set_mt_device(self, dev: str, couple_summary: bool = True, fallback: bool = False, force: bool = False) -> None:
        """번역 장치를 바꾼다 (기록 중에도). couple_summary 면 외장 GPU 로 번역할 때만 내장 GPU 로 요약을 켠다
        (메뉴에서 고를 때. 설정 창에서 요약 켜기/끄기를 함께 정했으면 그것을 따른다)."""
        from .gpu_llm import is_llama, is_nvidia, missing

        if self._mt_switching:
            self._sync_mt_menu()
            return
        if is_llama(dev) and missing(self.cfg):
            only = "NVIDIA 그래픽카드가 있는 PC 에서만 쓸 수 있습니다. " if is_nvidia(dev) else ""
            QMessageBox.information(
                self.panel if self.panel.isVisible() else None, "번역 장치",
                f"{missing(self.cfg)}.\n\n{only}설치 파일(또는 프로그램 폴더의 {SETUP_NAME})을 다시 실행하면 "
                "준비됩니다 (엔진 약 36MB + 번역 모델 Gemma 4 약 5.2GB).")
            self._sync_mt_menu()
            return
        if not fallback:  # 고장으로 잠시 NPU 로 대신할 때는 사용자가 고른 장치(설정)를 그대로 둔다
            self.cfg.mt_device = dev
            self.cfg.save()
        cur = self.pipe.translator
        cur_dev = (getattr(cur, "device", "") or "").upper() if cur is not None else ""
        if not self.loaded or not self.cfg.mt_enabled or cur is None or (cur_dev == dev.upper() and not force):
            self._sync_mt_menu()  # 모델을 올리기 전이면 준비할 때 이 장치로 올린다
            return
        self._mt_switching = True
        self._couple_summary = couple_summary and not fallback
        self._switch_fallback = fallback
        self._sync_mt_menu()
        what = self._device_name(dev)
        if fallback:
            self.overlay.toast(f"번역 엔진이 멈춰 {what} 로 바꾸는 중… (못 한 문장은 다시 번역)", 6)
        else:
            self.overlay.toast(f"번역 장치를 {what} 로 바꾸는 중… (그동안 번역은 예전 장치로)", 5)
        self.panel.set_status(f"번역 장치를 {what} 로 바꾸는 중…")
        threading.Thread(target=self._switch_mt, args=(dev,), name="mt-switch", daemon=True).start()

    def _switch_mt(self, dev: str) -> None:
        from .translator import Translator

        try:
            t = Translator(self.cfg, self.glossary, device=dev, on_status=self.b.status.emit)
        except Exception as e:  # noqa: BLE001
            self.b.mt_switched.emit(None, str(e))
            return
        self.pipe.set_translator(t)  # 하던 번역이 끝나면 예전 엔진을 내린다
        self.b.mt_switched.emit(t, "")

    def _on_mt_switched(self, t, err: str) -> None:
        self._mt_switching = False
        if t is None:
            self.cfg.mt_device = getattr(self.pipe.translator, "device", None) or "NPU"
            self.cfg.save()
            self._sync_mt_menu()
            self._on_error(f"번역 장치를 바꾸지 못했습니다: {err}")
            return
        self.pipe.mt_fell_back = bool(getattr(self, "_switch_fallback", False))
        self._sync_mt_menu()
        nv = self._mt_is_nvidia()
        sm = ""
        if getattr(self, "_couple_summary", True):
            want = self._summary_device()
            if self.summarizer is not None and getattr(self.summarizer, "device", want) != want:
                self._set_summary_enabled(False, announce=False, save=False)  # 요약 장치가 바뀌면 내렸다 다시 올린다
            # 고성능 모드는 요약을 NPU 에서 켜고, 절전 모드는 끈다 (노트 창에서 언제든 다시 켤 수 있음)
            # 요약을 CPU 에서만 돌릴 수 있는 PC 면 받아 적기가 느려지지 않게 저절로 켜지는 않는다
            # (CPU 의 Gemma 4 엔진을 함께 쓰는 요약도: 요약을 만드는 30초 동안 번역이 10초 안팎 늦어진다)
            auto_on = nv and want.upper() not in ("CPU", "CPU_LLAMA")
            self._set_summary_enabled(auto_on, announce=False)
            sm = f", 요약: {self._device_name(want)}" if auto_on else ", 요약 끔"
        if self._mt_is_cloud():
            self.overlay.toast(f"번역: {getattr(t, 'label', '클라우드 API')}{sm}", 3.5)
        else:
            self.overlay.toast(f"{'고성능' if nv else '절전'} 모드, 번역: {self._device_name(t.device)}{sm}", 3.5)
        if self.session is not None:
            self._set_live_status()
        elif self.loaded and not self.finishing:
            self._show_idle()

    @staticmethod
    def _device_name(dev: str) -> str:
        from .gpu_llm import device_name, is_cpu_llama, is_llama, is_nvidia

        d = (dev or "").upper()
        if is_nvidia(d):
            name = device_name(d)
            return name if name == "외장 GPU" else f"{name} (외장 GPU)"
        if is_cpu_llama(d):
            return "CPU"
        if is_llama(d):
            return device_name(d)
        if d == "CLOUD":
            return "클라우드 API"
        return {"NPU": "NPU", "CPU": "CPU", "METAL": "Apple GPU"}.get(d, "내장 GPU" if d.startswith("GPU") else dev)

    def _pick_mode(self, dev: str) -> None:
        """메뉴 '모드' 의 절전, 고성능: Gemini Live 를 쓰는 중이면 먼저 끄고 그 장치로."""
        if self._live_on() or self.cfg.cloud_live:
            self._after_live = dev
            self._set_live_mode(False)
            return
        self._set_mt_device(dev)

    def _set_live_mode(self, on: bool, ask: bool = True) -> None:
        """Gemini Live 켜기/끄기 (기록 중에도 바로). 켤 때 키가 없거나 안내에 동의하지 않으면 그대로 둔다."""
        parent = self.panel if self.panel.isVisible() else None
        if self._mt_switching:
            self._sync_mt_menu()
            return
        if on and ask:
            from .cloud import get_key

            if not get_key("gemini"):
                QMessageBox.information(parent, "Gemini Live", "Gemini API 키가 없습니다. 메뉴 '용어집, 설정…' 의 "
                                                               "클라우드 API 탭에서 Google AI Studio 키를 넣어 주세요.")
                self._sync_mt_menu()
                return
            if not self.cfg.cloud_consent:
                ok = QMessageBox.question(
                    parent, "Gemini Live",
                    "회의 소리를 Google 의 서버로 보내 받아 적고 번역합니다 (이 PC 의 모델은 쓰지 않습니다).\n\n"
                    "유료 등급은 보낸 소리 1분에 약 $0.037 의 요금이 들고, 무료 등급은 보낸 내용을 Google 이 제품 개선에 "
                    "쓸 수 있습니다. 보안이 필요한 회의에는 쓰지 마세요. 계속할까요?")
                if ok != QMessageBox.StandardButton.Yes:
                    self._sync_mt_menu()
                    return
                self.cfg.cloud_consent = True
        self.cfg.cloud_live = on
        self.cfg.save()
        if not self.loaded or (self.pipe.live is not None) == on:
            self._sync_mt_menu()  # 준비 전이면 준비할 때 이대로
            after, self._after_live = getattr(self, "_after_live", None), None
            if after and not on:
                self._set_mt_device(after)
            return
        self._mt_switching = True
        self._sync_mt_menu()
        what = "Gemini Live (클라우드)" if on else "이 PC 의 엔진"
        extra = "" if on or self.pipe.stt is not None else ", 처음이면 모델을 올리느라 조금 걸립니다"
        self.overlay.toast(f"{what} 로 바꾸는 중…{extra}", 5)
        self.panel.set_status(f"{what} 로 바꾸는 중…")
        threading.Thread(target=self._switch_live, args=(on,), name="live-switch", daemon=True).start()

    def _switch_live(self, on: bool) -> None:
        try:
            self.pipe.set_live(on)
        except Exception as e:  # noqa: BLE001
            self.b.live_switched.emit(on, str(e).splitlines()[0][:200] if str(e) else type(e).__name__)
            return
        self.b.live_switched.emit(on, "")

    def _on_live_switched(self, on: bool, err: str) -> None:
        self._mt_switching = False
        after, self._after_live = getattr(self, "_after_live", None), None
        if err:
            self.cfg.cloud_live = self.pipe.live is not None
            self.cfg.save()
            self._sync_mt_menu()
            self._on_error(f"{'Gemini Live 를 켜지' if on else 'Gemini Live 를 끄지'} 못했습니다: {err}")
            return
        self._live_shown = self.pipe.live is not None
        self._sync_mt_menu()
        self.overlay.toast("Gemini Live 로 받아 적고 번역합니다 (클라우드)" if on else
                           f"이 PC 의 엔진으로 받아 적고 번역합니다 ({self._mt_label()})", 3.5)
        if self.cfg.speak_enabled and self.pipe.speech is not None and self.pipe._local_voice():
            from .speech import tts_ready

            if tts_ready():
                self.pipe.speech.preload()
            else:
                self._on_status("이 PC 모드의 통역 목소리 모델이 없어 통역 소리를 내지 않습니다 "
                                "(메뉴 '통역 소리 듣기' 를 껐다 켜면 받습니다)")
        if after and not on:
            self._set_mt_device(after)
        if self.session is not None:
            self._set_live_status()
        elif self.loaded and not self.finishing:
            self._show_idle()

    def _mt_is_cloud(self) -> bool:
        from .cloud import is_cloud

        return is_cloud(self._mt_dev())

    def _on_mt_failed(self, err: str) -> None:
        """llama.cpp 번역 엔진(내장, 외장 GPU)이 되살려도 계속 실패하면 (그래픽 드라이버 문제 등) NPU 로 바꿔 이어 간다."""
        if (self._mt_is_llama() or self._mt_is_cloud()) and not self._mt_switching:
            from .gpu_llm import is_cpu_llama
            from .hardware import fallback_mt_device

            alt = fallback_mt_device(self.cfg.mt_device, self.cfg)
            if alt.upper() == (self.cfg.mt_device or "").upper():
                return
            self.tray.showMessage(APP_NAME, f"번역 엔진이 멈춰 {'CPU' if is_cpu_llama(alt) else alt} 로 바꿉니다.\n{err}",
                                  QSystemTrayIcon.MessageIcon.Warning, 5000)
            self._set_mt_device(alt, couple_summary=False, fallback=True)

    def _set_speaker(self, on: bool, announce: bool = True) -> None:
        """회의 소리 듣기 켜기/끄기. 끄면 회의 소리는 스피커로 나가지 않고 자막만 (Teams, Zoom 스피커가 CABLE 일 때)."""
        from .speaker_relay import cable_installed

        if not IS_WIN:  # 회의 소리 켬/끔(VB-CABLE 중계)은 Windows 에서만
            self._sync_sound(False)
            return
        if on and not cable_installed():
            self._sync_sound(False)
            QMessageBox.information(
                self.panel if self.panel.isVisible() else None, "회의 소리",
                "가상 오디오 장치(VB-CABLE)가 없어 소리를 켜고 끌 수 없습니다.\n\n"
                "소리 없이 자막만 보려면 vb-audio.com/Cable 에서 VB-CABLE 을 설치한 뒤, Teams, Zoom 의 스피커를 "
                "'CABLE Input' 으로 한 번 정해 두세요. 그 뒤로는 여기서 소리를 켜고 끕니다.")
            return
        self.cfg.speaker_monitor = on
        self.cfg.save()
        if on:
            self.relay.start()
        else:
            self.relay.stop()
        self._sync_sound(on)
        if announce:
            self.overlay.toast("회의 소리 켬 (이어폰이나 스피커로 듣습니다)" if on else "회의 소리 끔 (소리를 내지 않음)", 2.5)

    def _set_speak(self, on: bool, announce: bool = True, ask: bool = True) -> None:
        """통역 소리 (번역을 소리로 이어폰에) 켜기/끄기. 이 PC 목소리 모델이 없으면 받을지 묻는다
        (이 PC 모드는 받아야 켜지고, Gemini Live 는 받는 동안 통역 모델 목소리로)."""
        from .speech import tts_ready

        if on and not tts_ready() and (not self.cfg.cloud_live or self.cfg.speak_live_voice == "local"):
            if ask:
                self._ask_speech_model()
            elif not self.cfg.cloud_live:
                self._on_status("이 PC 의 통역 목소리 모델이 없어 통역 소리를 내지 않습니다 "
                                "(메뉴 '통역 소리 듣기' 를 다시 켜면 받습니다)")
            if not self.cfg.cloud_live:
                self._sync_speak(False)
                return
        self.cfg.speak_enabled = on
        self.cfg.save()
        self.pipe.set_speech(on)
        self._sync_speak(on)
        if announce:
            self.overlay.toast("통역 소리 켬 (이어폰으로 들으세요. 스피커로 틀면 마이크로 다시 들어갑니다)" if on
                               else "통역 소리 끔", 3)

    def _ask_speech_model(self) -> bool:
        """이 PC 목소리 모델(Supertonic 3)을 받을지 묻고, 받기로 하면 뒤에서 받는다 (다 받으면 _on_speech_model).
        받는 중이거나 받기로 했으면 True."""
        from .speech import TTS_SIZE_MB

        if getattr(self, "_speech_downloading", False):
            return True
        ok = QMessageBox.question(
            self.panel if self.panel.isVisible() else None, "통역 소리",
            f"이 PC 에서 번역을 읽어 줄 목소리 모델(Supertonic 3, 약 {TTS_SIZE_MB}MB)을 받을까요?\n\n"
            "Hugging Face 의 Supertone 공식 저장소에서 받고, 받은 뒤에는 인터넷 없이 이 PC 에서만 읽습니다. "
            "말한 사람의 목소리 높이로 남녀를 골라 사람마다 다른 목소리로 읽습니다.")
        if ok != QMessageBox.StandardButton.Yes:
            return False
        self._speech_downloading = True
        self.overlay.toast(f"통역 목소리 모델을 받는 중… (약 {TTS_SIZE_MB}MB)", 4)
        self.panel.set_status("통역 목소리 모델을 받는 중…")
        threading.Thread(target=self._download_speech, name="speech-download", daemon=True).start()
        return True

    def _set_speak_live_voice(self, voice: str) -> None:
        """Gemini Live 에서 통역 모델 목소리 / 이 PC 목소리."""
        from .speech import tts_ready

        if voice == "local" and not tts_ready() and not self._ask_speech_model():
            return  # 받지 않으면 통역 모델 목소리 그대로
        self.cfg.speak_live_voice = voice  # 받는 동안은 통역 모델 목소리로 (다 받으면 이 PC 목소리로)
        self.cfg.save()
        if self.pipe.speech is not None and self.pipe._local_voice():
            self.pipe.speech.preload()

    def _download_speech(self) -> None:
        from .speech import download_tts

        try:
            download_tts()
        except Exception as e:  # noqa: BLE001
            self.b.speech_model.emit(str(e).splitlines()[0][:200] if str(e) else type(e).__name__)
            return
        self.b.speech_model.emit("")

    def _on_speech_model(self, err: str) -> None:
        self._speech_downloading = False
        if err:
            self._on_error(f"통역 목소리 모델을 받지 못했습니다: {err}")
            return
        self.overlay.toast("통역 목소리 모델을 받았습니다", 3)
        self._set_speak(True, announce=not self.cfg.speak_enabled)  # 켜 두었으면 새 모델로 다시

    def _sync_speak(self, on: bool) -> None:
        self.a_speak.blockSignals(True)
        self.a_speak.setChecked(on)
        self.a_speak.blockSignals(False)

    def _fill_speak_menu(self) -> None:
        """통역 소리를 낼 장치 (기본 출력, 이어폰 이름들)와 크기."""
        from .speech import list_outputs

        m = self.m_speak
        m.clear()
        g = QActionGroup(m)
        try:
            names = list_outputs()
        except Exception:  # noqa: BLE001
            names = []
        cur = self.cfg.speak_device or ""
        items = [("기본 출력 장치 (바뀌면 따라감)", "")] + [(n, n) for n in names]
        if cur and cur not in names:  # 고른 장치가 빠져 있으면 기본 출력으로 낸다
            items.append((f"{cur} (연결 안 됨, 기본 출력으로)", cur))
        for label, value in items:
            a = QAction(label, m, checkable=True)
            a.setChecked(value == cur)
            a.triggered.connect(lambda _=False, v=value: self._set_speak_device(v))
            g.addAction(a)
            m.addAction(a)
        m.addSeparator()
        gl = QActionGroup(m)
        for label, value in (("Gemini Live: 통역 모델 목소리 (말투를 따름)", "gemini"),
                             ("Gemini Live: 이 PC 목소리 (남녀를 확실히)", "local")):
            a = QAction(label, m, checkable=True)
            a.setChecked((self.cfg.speak_live_voice or "gemini") == value)
            a.triggered.connect(lambda _=False, v=value: self._set_speak_live_voice(v))
            gl.addAction(a)
            m.addAction(a)
        m.addSeparator()
        from .speech import DEFAULT_PACE, PACE_RANGE, VOLUME_RANGE

        self._speak_slider = self._menu_slider(
            m, "소리 크기", (int(VOLUME_RANGE[0] * 100), int(VOLUME_RANGE[1] * 100)), (10, 20),
            int(round(self.cfg.speak_volume * 100)), lambda v: f"{v}%",
            "100% = 회의 소리만큼. 그래도 작으면 200% 까지 (꼭대기는 부드럽게 눌러 찢어지지 않음)",
            lambda v, save: self._set_speak_volume(v / 100, save))
        self._speak_rate_slider = self._menu_slider(
            m, "빠르기", (int(PACE_RANGE[0] * 10), int(PACE_RANGE[1] * 10)), (1, 5),
            int(round((self.cfg.speak_pace or DEFAULT_PACE) * 10)), lambda v: f"상대 {v / 10:.1f}배",
            "상대가 말하는 빠르기에 맞춰 읽습니다. 상대가 빨리 말하면 빨라지고, 천천히 말하면 느려집니다.\n"
            "이 막대는 상대보다 몇 배 빨리 끝낼지: 1배면 상대가 말한 시간만큼, 1.5배면 3분의 2, 2배면 절반에 읽습니다.\n"
            "목소리 본래 빠르기보다 느리게는 읽지 않고 4배를 넘지 않습니다 (음높이는 그대로. 3배를 넘으면 알아듣기 어려움)",
            lambda v, save: self._set_speak_rate(v / 10, save))

    def _menu_slider(self, menu: QMenu, label: str, rng: tuple[int, int], steps: tuple[int, int], cur: int,
                     fmt: Callable[[int], str], tip: str, apply: Callable[[int, bool], None]):
        """메뉴 안의 막대 (끌면 바로 바뀌고 놓으면 저장). 막대를 돌려준다."""
        from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QWidget

        box = QWidget(menu)
        lay = QHBoxLayout(box)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(8)
        name = QLabel(label, box)
        name.setMinimumWidth(56)
        lay.addWidget(name)
        slider = QSlider(Qt.Orientation.Horizontal, box)
        slider.setRange(*rng)
        slider.setSingleStep(steps[0])
        slider.setPageStep(steps[1])
        slider.setFixedWidth(160)
        slider.setValue(cur)
        slider.setToolTip(tip)
        value = QLabel(fmt(slider.value()), box)
        value.setMinimumWidth(40)
        lay.addWidget(slider)
        lay.addWidget(value)

        def changed(v: int) -> None:
            value.setText(fmt(v))
            apply(v, not slider.isSliderDown())

        slider.valueChanged.connect(changed)
        slider.sliderReleased.connect(lambda: apply(slider.value(), True))
        act = QWidgetAction(menu)
        act.setDefaultWidget(box)
        menu.addAction(act)
        return slider

    def _set_speak_device(self, name: str) -> None:
        self.cfg.speak_device = name
        self.cfg.save()
        if self.pipe.speech is not None:
            self.pipe.speech.set_device(name)

    def _set_speak_rate(self, v: float, save: bool = True) -> None:
        """통역 소리 빠르기 (상대보다 몇 배). 통역은 읽을 때마다 설정을 보므로 다음 문장부터 바뀐다."""
        from .speech import PACE_RANGE

        self.cfg.speak_pace = min(PACE_RANGE[1], max(PACE_RANGE[0], round(float(v), 2)))
        if save:
            self.cfg.save()

    def _set_speak_volume(self, v: float, save: bool = True) -> None:
        from .speech import VOLUME_RANGE

        v = min(VOLUME_RANGE[1], max(VOLUME_RANGE[0], float(v)))
        self.cfg.speak_volume = v
        if save:
            self.cfg.save()
        if self.pipe.speech is not None:
            self.pipe.speech.set_volume(v)

    def _sync_sound(self, on: bool) -> None:
        self.a_sound.blockSignals(True)
        self.a_sound.setChecked(on)
        self.a_sound.blockSignals(False)
        self.overlay.sound_on = on
        self.overlay.update()
        if hasattr(self.panel, "set_sound"):
            self.panel.set_sound(on)

    def _set_mt_live(self, on: bool) -> None:
        self.cfg.mt_live = on
        self.cfg.save()
        self.overlay.toast("즉시 번역: 받아 적는 대로 바로" if on else "문장이 끝나면 번역 (조금 늦지만 더 매끄럽게)", 3)

    # ================================================================== 요약, 재생, 메모
    def _next_summary_in(self):
        if self.summary is None or self.session is None:
            return None
        return self.summary.seconds_until_next()

    def _summarize_now(self) -> None:
        if self.summary is None:
            QMessageBox.information(self.panel, "요약", "실시간 요약이 꺼져 있습니다. '요약 켜기'를 눌러 주세요.")
            return
        if self.session is not None:
            self.summary.request_now()
        elif self.finishing:
            self.panel.set_status("마지막 요약을 정리하는 중입니다. 끝난 뒤에 다시 만들 수 있습니다.")
        elif self.panel.session is not None and not self.summary.busy:
            s = self.panel.session
            # 이 기록 전용 통로: 그사이 새 기록을 시작하거나 이 기록을 지우면 노트 창에 섞이지 않게
            rb = Bridge()
            mine = (lambda: self.panel.session is s)
            rb.summary_partial.connect(lambda t: self.panel.set_summary(t) if mine() else None)
            rb.summary_done.connect(lambda t, dt: (self.panel.set_summary(t, at=s.summary_at) if mine() else None,
                                                   s.export_markdown()))
            rb.summary_state.connect(lambda b: self.panel.set_summary_busy(b) if mine() else None)
            rb.summary_state.connect(lambda b: self._bridges.remove(rb) if not b and rb in self._bridges else None)
            rb.error.connect(self._on_error)
            self._bridges.append(rb)
            self._start_resummarize(s, rb)

    def _start_resummarize(self, s: Session, bridge: Bridge) -> None:
        """끝난 세션이나 지난 기록의 요약을 처음부터 다시 만든다. 일꾼은 화면 스레드에서 만들어 등록한 뒤 돌린다
        (그 틈에 '요약 끄기' 를 눌러도 이 일을 멈추고 끝나기를 기다린 다음 모델을 내리게)."""
        from .summarizer import SummaryWorker

        if self.summarizer is None:
            bridge.error.emit("요약 모델이 꺼져 있습니다. 노트 창의 '요약 켜기'를 누른 뒤 다시 시도하세요.")
            bridge.summary_state.emit(False)  # 통로를 놓아 준다
            return
        w = SummaryWorker(self.cfg, self.summarizer, lambda: s.duration or s.audio_seconds(),
                          on_partial=bridge.summary_partial.emit, on_done=bridge.summary_done.emit,
                          on_state=bridge.summary_state.emit, on_error=bridge.error.emit)
        w.session = s
        self._resum_workers.add(w)
        threading.Thread(target=self._run_resummarize, args=(w, s, bridge), name="resummarize", daemon=True).start()

    def _run_resummarize(self, w, s: Session, bridge: Bridge) -> None:
        old, old_at = s.summary, s.summary_at
        try:
            s.summary = ""
            w.run_once(final=True)
        finally:
            self._resum_workers.discard(w)
            if (w._abort or not s.summary.strip()) and old.strip():
                s.set_summary(old, old_at)  # 중간에 멈췄거나 실패하면 예전 요약을 되살린다
                bridge.summary_done.emit(old, 0.0)

    def _memo_clock(self):
        if self.session is not None and self.panel.mode == "live":
            return self.pipe.clock()
        if self.player.playing:
            return self.player.position
        return None

    def play_at(self, t: float) -> None:
        s = self.session or self.panel.session
        if s is None or not s.audio_path.exists():
            self.panel.set_status("녹음 파일이 없습니다 (설정에서 '녹음 저장'이 꺼져 있었을 수 있습니다).")
            return
        src = self.system_source
        if self.session is not None and src is not None and not getattr(src, "excludes_self", False):
            # 기본 루프백이면 재생 소리가 다시 받아 적히지 않게 (대면 모드는 마이크가 스피커 소리를 듣는다)
            self.pipe.suppress.update(("other", "room"))
        self.player.play(s.audio_path, t)

    def _on_play_state(self, playing: bool) -> None:
        self.panel.set_playing(playing)
        if not playing:
            self.pipe.suppress.difference_update(("other", "room"))

    # ================================================================== 메뉴, 트레이, 단축키
    def _act(self, text, slot=None, checkable=False, checked=False, hint=""):
        a = QAction(text + (f"\t{fmt_hotkey(hint)}" if hint else ""), self.qapp)
        a.setCheckable(checkable)
        if checkable:
            a.setChecked(checked)
            a.toggled.connect(slot)
        elif slot:
            a.triggered.connect(slot)
        return a

    def _build_menu(self) -> None:
        cfg = self.cfg
        m = QMenu()
        self.a_pause = self._act("일시정지", self._set_paused, True, False, cfg.hotkey_pause)
        self.a_session = self._act("● 기록 시작", self._toggle_session)
        self.a_session.setEnabled(False)
        self.a_live_only = self._act("자막만 보기 (녹음, 저장 안 함)", lambda: self.start_session(live_only=True))
        self.a_live_only.setEnabled(False)
        self.a_restart = self._act("새 녹음 (지금 기록은 버리고 새로)", self._confirm_restart)
        self.a_restart.setEnabled(False)
        m.addAction(self.a_session)  # 맨 위: 기록 시작 / 종료
        m.addAction(self.a_live_only)
        m.addAction(self.a_restart)
        m.addAction(self.a_pause)
        m.addSeparator()
        self.a_panel = self._act("노트 창 보이기", self._toggle_panel, hint=cfg.hotkey_panel)
        self.a_hide = self._act("자막 숨기기", lambda v: self.overlay.setVisible(not v), True, False, cfg.hotkey_show)
        self.a_click = self._act("자막 클릭 통과", self.overlay.set_click_through, True, False, cfg.hotkey_click_through)
        self.overlay.toggled_click_through.connect(
            lambda v: (self.a_click.blockSignals(True), self.a_click.setChecked(v), self.a_click.blockSignals(False)))
        self.a_star = self._act("★ 중요 표시", lambda: self.panel.add_bookmark(), hint=cfg.hotkey_bookmark)
        self.a_mt = self._act("번역 잠시 멈춤 (받아 적기는 계속)", self._set_mt_paused, True, False, cfg.hotkey_mt_pause)
        self.a_mt.setEnabled(cfg.mt_enabled)
        self.a_names = self._act("화자 이름 정하기…", self._rename_speakers)
        for a in (self.a_panel, self.a_hide, self.a_click, self.a_star, self.a_mt, self.a_names):
            m.addAction(a)
        m.addSeparator()

        # 모드 (절전 / 고성능), 즉시 번역, 실시간 요약 (기록 중에도 바로 바뀐다)
        from .gpu_llm import NVIDIA, is_nvidia

        self.m_mt = m.addMenu("모드")
        g = QActionGroup(self.m_mt)
        from .gpu_llm import device_name

        hw = getattr(cfg, "hw", None)
        dgpu = hw.dgpu if hw is not None else None
        saver_dev = self._device_name(cfg.mt_device_saver or "IGPU")
        self.a_mode_saver = QAction(f"절전 — 외장 GPU 없이, 번역은 {saver_dev} (요약 끔)", self.m_mt, checkable=True)
        self.a_mode_saver.setToolTip("외장 GPU 를 쓰지 않습니다. 이 PC 의 내장 GPU, NPU 중 가장 빠르고 정확한 것으로 번역하고, "
                                     "실시간 요약은 끕니다 (노트 창에서 다시 켤 수 있음)")
        self.a_mode_saver.triggered.connect(lambda: self._pick_mode(self.cfg.mt_device_saver or "IGPU"))
        perf_name = device_name(NVIDIA)
        self.a_mode_perf = QAction(f"고성능 — {perf_name} 로 번역 (요약 켬)" if hw is None or dgpu is not None
                                   else "고성능 — 이 PC 에는 쓸 외장 GPU 가 없습니다", self.m_mt, checkable=True)
        self.a_mode_perf.setToolTip(f"번역은 {perf_name}, 받아 적기는 다른 장치가 맡고, 요약은 NPU 가 있으면 NPU, "
                                    "없으면 같은 GPU 가 번역과 함께 맡습니다. "
                                    "말하는 도중에도 매번 미리 번역해 보여 줍니다. 전력을 더 씁니다"
                                    if hw is None or dgpu is not None else
                                    "메모리 6GB 이상의 외장 GPU (NVIDIA, AMD, Intel Arc) 가 있어야 합니다")
        self.a_mode_perf.setEnabled(hw is None or dgpu is not None)
        self._perf_available = hw is None or dgpu is not None
        self.a_mode_perf.triggered.connect(lambda: self._pick_mode(NVIDIA))
        self.a_mode_live = QAction("Gemini Live — 클라우드로 받아 적기와 번역 (이 PC 의 모델을 쓰지 않음)", self.m_mt,
                                   checkable=True)
        self.a_mode_live.setToolTip("소리를 Google 의 실시간 통역 모델(gemini-4-live-translate)로 보내 원문과 번역을 함께 "
                                    "받습니다. 이 PC 는 거의 일하지 않습니다. 회의 소리가 Google 로 나가고, 유료 등급은 "
                                    "1분에 약 $0.037 입니다. 사람(화자) 구분은 하지 않습니다")
        self.a_mode_live.triggered.connect(lambda: self._set_live_mode(True))
        for a in (self.a_mode_saver, self.a_mode_perf, self.a_mode_live):
            g.addAction(a)
            self.m_mt.addAction(a)
        self.a_mode_saver.setChecked(not is_nvidia(cfg.mt_device) and not cfg.cloud_live)
        self.a_mode_perf.setChecked(is_nvidia(cfg.mt_device) and not cfg.cloud_live)
        self.a_mode_live.setChecked(bool(cfg.cloud_live))
        self.m_mt.setToolTipsVisible(True)
        self.m_mt.addSeparator()
        self.a_live = self._act("즉시 번역 (받아 적는 대로 바로 띄우고, 문장이 끝나면 고침)", self._set_mt_live, True,
                                cfg.mt_live)
        self.m_mt.addAction(self.a_live)
        self.a_summary = self._act("실시간 요약 (노트 창)", self._set_summary_enabled, True, cfg.summary_enabled)
        m.addAction(self.a_summary)
        self.a_sound = self._act("회의 소리 듣기 (끄면 소리를 내지 않음)", self._set_speaker, True, cfg.speaker_monitor)
        self.a_sound.setVisible(IS_WIN)  # VB-CABLE 중계는 Windows 에서만
        self.a_sound.setToolTip("Teams, Zoom 스피커를 'CABLE Input' 으로 정해 두면, 여기서 소리를 켜고 끕니다")
        m.addAction(self.a_sound)
        self.a_speak = self._act("통역 소리 듣기 (이어폰으로, 동시통역처럼)", self._set_speak, True, cfg.speak_enabled)
        self.a_speak.setToolTip("번역을 소리로 들려줍니다. Gemini Live 는 말한 사람의 목소리를 따르고, 이 PC 는 목소리 높이로 "
                                "남녀를 골라 사람마다 다른 목소리로 읽습니다. 이어폰으로 들으세요")
        m.addAction(self.a_speak)
        self.m_speak = m.addMenu("통역 소리 장치, 크기")
        self.m_speak.aboutToShow.connect(self._fill_speak_menu)
        m.addSeparator()

        self.m_input = m.addMenu("소리 입력")
        self.m_input.aboutToShow.connect(self._fill_input_menu)
        self.m_lang = m.addMenu("원문 언어")
        g = QActionGroup(self.m_lang)
        self._lang_actions = {}
        for code, name in LANGUAGES.items():
            label = name if code in ("ko", "auto") else f"{name} → {cfg.target_language}"
            a = QAction(label, self.m_lang, checkable=True)
            a.setChecked(code == cfg.source_language)
            a.triggered.connect(lambda _=False, c=code: self._set_language(c))
            g.addAction(a)
            self.m_lang.addAction(a)
            self._lang_actions[code] = a
            if code == "ko":  # 자주 쓰는 두 가지(영어, 한국어)와 나머지를 나눈다
                self.m_lang.addSeparator()

        self.m_cap = m.addMenu("자막 모양")
        self.m_cap.aboutToShow.connect(self._fill_caption_menu)
        self._fill_caption_menu()  # 처음 한 번 채워 둔다 (비어 있으면 하위 메뉴 화살표가 안 보임)
        m.addSeparator()
        a_hist = self._act("지난 기록…", self.open_history)
        a_hist.setToolTip("기록 목록, 열기, 이름 바꾸기, 삭제, 내용 검색")
        m.addAction(a_hist)
        m_copy = m.addMenu("최근 내용 복사")
        for label, minutes in (("최근 5분", 5), ("최근 10분", 10), ("최근 30분", 30), ("지금 기록 전체", 0)):
            m_copy.addAction(self._act(label, lambda _=False, n=minutes: self._copy_recent(n)))
        m_exp = m.addMenu("내보내기")
        m_exp.addAction(self._act("회의록 (Markdown)", lambda: self._export("md")))
        m_exp.addAction(self._act("표 (CSV, 엑셀)", lambda: self._export("csv")))
        m_exp.addAction(self._act("자막 파일 (SRT, 번역+원문)", lambda: self._export("srt")))
        m_exp.addAction(self._act("자막 파일 (SRT, 번역만)", lambda: self._export("srt_ko")))
        m.addAction(self._act("기록 폴더 열기", self._open_folder))
        m.addAction(self._act("처음 화면 (이 PC 또는 클라우드 고르기)…", lambda: self.open_welcome("menu")))
        m.addAction(self._act("용어집, 설정…", self.open_settings))
        self.a_update = self._act("새 판 확인", lambda: self._check_update(manual=True))
        m.addAction(self.a_update)
        m.addSeparator()
        m.addAction(self._act("프로그램 종료", self._quit_app))
        self.menu = m
        self.overlay.menu = m

    def _fill_caption_menu(self) -> None:
        """자막 모양 메뉴: 열 때마다 지금 값으로 다시 만든다 (자막 창 단추, 휠로 바뀐 값과 맞추기)."""
        m, ov, cfg = self.m_cap, self.overlay, self.cfg
        m.clear()

        def choice(title: str, options: dict, current, apply) -> None:
            sub = m.addMenu(title)
            g = QActionGroup(sub)
            for key, name in options.items():
                a = QAction(name, sub, checkable=True)
                a.setChecked(key == current)
                a.triggered.connect(lambda _=False, k=key: apply(k))
                g.addAction(a)
                sub.addAction(a)

        def toggle(title: str, value: bool, apply) -> None:
            a = QAction(title, m, checkable=True)
            a.setChecked(value)
            a.toggled.connect(apply)
            m.addAction(a)

        choice("보여 줄 내용", MODES, cfg.overlay_mode, ov.set_mode)
        toggle("번역을 원문 위에", cfg.overlay_target_first, lambda v: ov.set_style(overlay_target_first=v))
        m.addSeparator()
        choice("글자 색", TEXT_COLORS, cfg.overlay_text_color, lambda v: ov.set_style(overlay_text_color=v))
        choice("배경색", BG_COLORS, cfg.overlay_bg_color, lambda v: ov.set_style(overlay_bg_color=v))
        cur = min(OPACITY_STEPS, key=lambda v: abs(v - cfg.overlay_opacity))
        choice("배경 불투명도", {v: f"{round(v * 100)}%" + (" (투명)" if v == 0 else "") for v in OPACITY_STEPS},
               cur, ov.set_opacity)
        choice("글자 테두리", OUTLINES, cfg.overlay_outline, lambda v: ov.set_style(overlay_outline=v))
        choice("굵게", BOLD, cfg.overlay_bold, lambda v: ov.set_style(overlay_bold=v))
        m.addSeparator()
        toggle("지난 문장 흐리게", cfg.overlay_fade, lambda v: ov.set_style(overlay_fade=v))
        toggle("인식, 번역 시간 늘 보이기 (끄면 밀릴 때만)", cfg.overlay_show_stats,
               lambda v: ov.set_style(overlay_show_stats=v))
        toggle("말하는 중인 문장도 보이기 (끄면 문장이 끝나야 나타남)", cfg.overlay_show_partial,
               lambda v: ov.set_style(overlay_show_partial=v))
        toggle("자막 창 항상 위", cfg.overlay_on_top, ov.set_on_top)
        m.addSeparator()
        m.addAction(self._act("글자 크게 (Ctrl+휠)", lambda: ov.scale_font(1.1)))
        m.addAction(self._act("글자 작게", lambda: ov.scale_font(1 / 1.1)))
        a = self._act("최신 문장으로 (휠로 지난 문장 보기)", ov.follow_latest)
        a.setEnabled(not ov.following)
        m.addAction(a)
        m.addAction(self._act("마지막 문장 복사", ov.copy_latest))
        m.addAction(self._act("자막 지우기", ov.clear))

    def _save_style(self) -> None:
        self.cfg.save()
        self.overlay.save_settings()

    def _fill_input_menu(self) -> None:
        m = self.m_input
        m.clear()
        g = QActionGroup(m)
        a = QAction("PC 전체 소리 (이 프로그램 제외)" if IS_WIN or sys.platform == "darwin" else "PC 전체 소리",
                    m, checkable=True)
        a.setChecked(self.cfg.capture_mode not in ("app", "mic"))
        a.triggered.connect(lambda: self._set_capture("system", ""))
        g.addAction(a)
        m.addAction(a)
        a = QAction("마이크만 (대면 회의, 강의실, 여러 사람 구분)", m, checkable=True)
        a.setChecked(self.cfg.capture_mode == "mic")
        a.triggered.connect(lambda: self._set_capture("mic", self.cfg.capture_app))
        g.addAction(a)
        m.addAction(a)
        try:
            from .winaudio import list_audio_apps

            apps = list_audio_apps() if IS_WIN else []  # 앱 하나의 소리만 받기는 Windows 에서만
        except Exception:
            apps = []
        if IS_WIN and self.cfg.capture_mode == "app" and self.cfg.capture_app and \
                all(a["exe"] != self.cfg.capture_app for a in apps):
            from .winaudio import KNOWN_APPS

            exe = self.cfg.capture_app  # 골라 둔 앱이 지금 꺼져 있어도 목록에 남겨 둔다 (켜지면 자동 연결)
            apps.insert(0, {"name": KNOWN_APPS.get(exe, exe.removesuffix(".exe")), "exe": exe,
                            "active": False, "off": True})
        if apps:
            m.addSeparator()
        for app in apps:
            label = (f"{app['name']} 소리만" + ("  (꺼져 있음, 켜지면 연결)" if app.get("off") else "")
                     + ("  ♪" if app["active"] else ""))
            a = QAction(label, m, checkable=True)
            a.setChecked(self.cfg.capture_mode == "app" and self.cfg.capture_app == app["exe"])
            a.triggered.connect(lambda _=False, exe=app["exe"]: self._set_capture("app", exe))
            g.addAction(a)
            m.addAction(a)
        m.addSeparator()
        mic = QAction("내 마이크도 기록 ('나')", m, checkable=True)
        mic.setChecked(self.cfg.mic_enabled)
        mic.setEnabled(self.cfg.capture_mode != "mic")  # 대면 모드는 마이크가 이미 주 입력
        mic.toggled.connect(self._set_mic)
        m.addAction(mic)
        dia = QAction("목소리로 사람 구분 (화자 1, 2 …)", m, checkable=True)
        dia.setChecked(self.cfg.diarize)
        dia.toggled.connect(self._set_diarize)
        m.addAction(dia)

    def _set_capture(self, mode: str, exe: str) -> None:
        self.cfg.capture_mode, self.cfg.capture_app = mode, exe
        self.cfg.save()
        self._refresh_console()
        if self.session is not None and not self.args.file:
            self._apply_inputs()
            self.session.source = self._source_desc()
            self.session.save_meta()
            self._set_live_status()

    def _set_mic(self, on: bool) -> None:
        self.cfg.mic_enabled = on
        self.cfg.save()
        self._refresh_console()
        if self.session is not None and not self.args.file:
            self._apply_inputs()
            self._set_live_status()

    def _set_diarize(self, on: bool) -> None:
        self.cfg.diarize = on
        self.cfg.save()
        self.overlay.toast("목소리로 사람 구분 켬" if on else "사람 구분 끔", 2.5)

    def _rename_speakers(self) -> None:
        """메뉴 '화자 이름 정하기…': 지금까지 나온 사람 중 하나를 골라 이름을 붙인다."""
        s = self.panel.session
        if s is None:
            QMessageBox.information(None, "화자 이름", "열린 기록이 없습니다.")
            return
        people = s.people()
        if not people:
            QMessageBox.information(self.panel if self.panel.isVisible() else None, "화자 이름",
                                    "아직 목소리로 나눈 사람이 없습니다.\n두 사람 이상이 말하면 자막과 기록에 "
                                    "'화자 1', '화자 2'가 붙고, 여기서 이름을 바꿀 수 있습니다.")
            return
        items = [f"{person_label(n, s.speaker_names)} ({c}문장)" for n, c in people]
        item, ok = QInputDialog.getItem(self.panel if self.panel.isVisible() else None, "화자 이름 정하기",
                                        "이름을 붙일 사람:", items, 0, False)
        if ok:
            self.panel.rename_person(people[items.index(item)][0])

    def _set_language(self, code: str) -> None:
        self.cfg.source_language = code
        self.cfg.save()
        self.pipe.set_language(code)
        self._sync_language_ui()
        if self.session is not None:
            self._set_live_status()

    def _sync_language_ui(self) -> None:
        """메뉴 체크, 노트 창 콘솔, 자막 창 단추를 지금 회의 언어에 맞춘다 (설정 창에서 바꿔도)."""
        a = getattr(self, "_lang_actions", {}).get(self.cfg.source_language)
        if a is not None and not a.isChecked():
            a.setChecked(True)
        self._refresh_console()
        self.overlay.update()

    def _set_paused(self, v: bool) -> None:
        self.paused = v
        self.pipe.set_paused(v)
        self.panel.set_paused(v)
        if self.session is not None:
            self._set_live_status()

    def _set_mt_paused(self, v: bool) -> None:
        """번역만 잠시 멈춘다: 받아 적기, 기록은 계속 (영어를 그대로 들어도 될 때 NPU 를 쉬게)."""
        self.mt_paused = v
        self.pipe.set_mt_paused(v)
        self.overlay.toast("번역 멈춤, 원문만 받아 적습니다" if v else "번역 다시 시작", 2.5)
        if self.session is not None:
            self._set_live_status()

    def _toggle_session(self) -> None:
        if self.session is not None:
            self._confirm_end()
        else:
            self.start_session()

    def _confirm_end(self) -> None:
        if self.session is None:
            return
        if self.live_only:  # 자막만: 저장할 것이 없으니 묻지 않고 끝낸다
            self.discard_session()
            return
        box = QMessageBox(self.panel if self.panel.isVisible() else None)
        box.setWindowTitle("기록 종료")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText("기록을 어떻게 끝낼까요?")
        box.setInformativeText("정리하고 저장: 남은 번역과 마지막 요약까지 만든 뒤 저장 (녹음, 메모 포함)\n"
                               "요약 없이 저장: 마지막 요약을 건너뛰고 바로 저장\n"
                               "저장하지 않고 끝내기: 이번 기록(녹음, 글, 메모)을 휴지통으로 옮깁니다")
        save = box.addButton("정리하고 저장", QMessageBox.ButtonRole.AcceptRole)
        quick = box.addButton("요약 없이 저장", QMessageBox.ButtonRole.AcceptRole)
        drop = box.addButton("저장하지 않고 끝내기", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("취소", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(save)
        box.exec()
        clicked = box.clickedButton()
        if self.session is None:  # 대화상자를 띄운 사이 (파일 끝 등으로) 이미 끝났으면
            return
        if clicked is save:
            self.end_session(final_summary=True)
        elif clicked is quick:
            self.end_session(final_summary=False)
        elif clicked is drop:
            self.discard_session()

    def _confirm_restart(self) -> None:
        """'새 녹음': 지금 기록을 저장하지 않고 버린 뒤 바로 새로 기록한다 (버린 기록은 휴지통으로)."""
        if self.session is None or self.finishing:
            return
        if not self.live_only:
            r = QMessageBox.question(self.panel if self.panel.isVisible() else None, "새 녹음",
                                     "지금 기록을 저장하지 않고 버린 뒤 바로 새로 기록할까요?\n"
                                     "(버린 기록은 휴지통으로 옮겨 되살릴 수 있습니다)")
            if r != QMessageBox.StandardButton.Yes or self.session is None:
                return
        self.discard_session(restart=True)

    def discard_session(self, restart: bool = False) -> None:
        """기록을 저장하지 않고 끝낸다: 남은 번역, 마지막 요약을 하지 않고, 기록 폴더는 휴지통으로
        (자막만이면 임시 폴더를 지운다). restart 면 같은 방식(기록/자막만)으로 바로 새로 시작한다."""
        if self.session is None or self.finishing:
            return
        s, live = self.session, self.live_only
        self.session = None
        self.live_only = False
        for sp in list(self.pipe.sources):
            self.pipe.detach_source(sp)
        self.system_source = None
        if self.recorder is not None:
            try:
                self.recorder.close()
            except Exception:  # noqa: BLE001
                pass
            self.pipe.recorder = None
            self.recorder = None
        if self.summary is not None and not live:
            self.summary.stop(abort=True)
            self.summary.session = None  # 멈추는 사이 끝난 요약이 지운 폴더에 다시 쓰지 않게
        self.pipe.reset_session()  # 남은 인식, 번역은 버린다
        self.player.stop()
        self.panel.clear_session()
        self.overlay.clear()
        self.overlay.clock = None
        self.overlay.live_only = False
        if live:
            shutil.rmtree(s.folder, ignore_errors=True)
            msg = "자막만 보기를 끝냈습니다 (저장하지 않음)"
        else:
            failed = move_to_recycle_bin([s.folder])
            if failed:
                self._on_error(f"기록 폴더를 휴지통으로 옮기지 못했습니다: {failed[0][1]} ({s.folder})")
            msg = "기록을 저장하지 않고 끝냈습니다 (휴지통에서 되살릴 수 있음)"
            if self.history_win is not None and self.history_win.isVisible():
                self.history_win.refresh()
        self._refresh_session_action()
        self._refresh_engines()
        if restart:
            self.start_session(live_only=live)
            self.overlay.toast("새로 기록합니다" if not live else "자막을 비웠습니다", 2.5)
        else:
            self._show_idle()
            self.overlay.toast(msg, 3.0)
            self.panel.set_status(msg)

    def _refresh_session_action(self) -> None:
        self.a_session.setText("기록 종료" if self.session is not None else "● 기록 시작")
        self._sync_actions()

    def _sync_actions(self) -> None:
        """지금 상태에서 할 수 없는 메뉴는 흐리게 (기록 전 ★, 일시정지, 정리 중 새 기록 등)."""
        if not hasattr(self, "a_star"):
            return
        live = self.session is not None
        self.a_session.setEnabled(self.loaded and not self.finishing)
        self.a_live_only.setEnabled(self.loaded and not self.finishing and not live)
        self.a_restart.setEnabled(live and not self.finishing)
        self.a_pause.setEnabled(live)
        self.a_star.setEnabled(live)
        self.panel.btn_sum_onoff.setEnabled(not self.finishing and not self._summary_loading)
        self.panel.btn_summary.setEnabled(not self.finishing and self.summary is not None
                                          and not self.panel._summary_busy)
    def _toggle_panel(self) -> None:
        if self.panel.isVisible() and self.panel.isActiveWindow():
            self.panel.hide()
        else:
            self._show_panel()

    def _show_panel(self) -> None:
        if self.panel.isMinimized():
            self.panel.showNormal()
        self.panel.show()
        self.panel.raise_()
        self.panel.activateWindow()

    # ---- 이미 실행 중일 때 다시 실행하면 (작업 표시줄 아이콘 등) 새로 띄우지 않고 이쪽에 알린다 (main.py)
    def _start_ipc(self) -> None:
        self.ipc = QLocalServer(self.qapp)
        QLocalServer.removeServer(IPC_NAME)
        if not self.ipc.listen(IPC_NAME):
            print(f"[알림] 실행 중 알림 통로를 열지 못했습니다: {self.ipc.errorString()}", file=sys.stderr, flush=True)
            return
        self.ipc.newConnection.connect(self._on_ipc)

    def _on_ipc(self) -> None:
        while self.ipc.hasPendingConnections():
            sock = self.ipc.nextPendingConnection()
            cmd = ""
            if sock.bytesAvailable() or sock.waitForReadyRead(1000):
                cmd = bytes(sock.readAll()).decode("utf-8", "ignore").strip()
            sock.disconnectFromServer()
            sock.deleteLater()
            if cmd == "quit":
                self._quit_app()
            else:
                self._show_panel()

    def _build_tray(self) -> None:
        self.tray = QSystemTrayIcon(self.icon)
        self.tray.setToolTip(f"{APP_NAME} {APP_VERSION}, {APP_TAGLINE}")
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(
            lambda r: self._toggle_panel() if r == QSystemTrayIcon.ActivationReason.Trigger else None)
        self.tray.show()

    def _start_hotkeys(self) -> None:
        c = self.cfg
        bindings = {
            c.hotkey_click_through: lambda: self.b.hotkey.emit("click"),
            c.hotkey_pause: lambda: self.b.hotkey.emit("pause"),
            c.hotkey_show: lambda: self.b.hotkey.emit("hide"),
            c.hotkey_bookmark: lambda: self.b.hotkey.emit("star"),
            c.hotkey_panel: lambda: self.b.hotkey.emit("panel"),
            c.hotkey_mt_pause: lambda: self.b.hotkey.emit("mtpause"),
        }
        if IS_WIN:
            self.hotkeys = GlobalHotkeys(bindings, on_error=self.b.error.emit)
        else:  # macOS, Linux: 이 프로그램 창이 앞에 있을 때만
            self.hotkeys = AppHotkeys(bindings, self.panel, on_error=self.b.error.emit)
        self.hotkeys.start()

    def _on_hotkey(self, k: str) -> None:
        if k == "click":
            self.a_click.toggle()
        elif k == "pause":
            if self.session is None and self.loaded and not self.finishing:
                self.start_session()  # 기록 전이면 같은 단축키로 기록 시작
            else:
                self.a_pause.toggle()
        elif k == "hide":
            self.a_hide.toggle()
        elif k == "star":
            if self.session is not None:
                self.panel.add_bookmark()
                self.overlay.set_status(f"★ 중요 표시 ({fmt_ts(self.pipe.clock())})", "live")
                QTimer.singleShot(2500, self._set_live_status)
        elif k == "panel":
            self._toggle_panel()
        elif k == "mtpause" and self.a_mt.isEnabled():
            self.a_mt.toggle()

    # ================================================================== 지난 기록, 내보내기, 설정
    def open_review(self) -> None:
        self.open_history(0)

    def open_history(self, tab: int = 0) -> None:
        """지난 기록 창: 기록 목록(열기, 이름 바꾸기, 삭제) + 내용 검색."""
        from .history import HistoryWindow

        if self.history_win is None:
            w = self.history_win = HistoryWindow()
            w.setWindowIcon(self.icon)
            w.open_requested.connect(self._open_found)
            w.why_keep = self._why_keep
            w.release = self._release_sessions
            w.deleted.connect(self._on_sessions_deleted)
            w.renamed.connect(self._on_session_renamed)
        w = self.history_win
        w.refresh()
        w.tabs.setCurrentIndex(tab)
        if w.isMinimized():
            w.showNormal()
        w.show()
        w.raise_()
        w.activateWindow()
        if tab == 1:
            w.query.setFocus()
            if not w._rows:
                w.search()

    def _why_keep(self, folder) -> str:
        """이 기록을 지우면 안 되는 이유 ("" 이면 지워도 된다)."""
        if self.session is not None and self.session.folder == folder:
            return "지금 기록 중인 기록은 지울 수 없습니다. 기록을 끝낸 뒤 지워 주세요."
        if self.closing is not None and self.closing.folder == folder:
            return "기록을 정리하는 중입니다 (마지막 요약). 끝난 뒤 지워 주세요."
        return ""

    def _release_sessions(self, folders: list) -> None:
        """지우기 전에: 그 기록을 연 창을 닫고 재생을 멈춘다 (파일을 붙잡고 있으면 휴지통으로 못 옮긴다)."""
        targets = set(folders)
        for w in list(self.review_windows):
            if w.session is not None and w.session.folder in targets:
                w.stop_requested.emit()
                w.close()
        if self.panel.session is not None and self.panel.session.folder in targets and self.session is None:
            self.player.stop()
        self.qapp.processEvents()

    def _on_sessions_deleted(self, folders: list) -> None:
        if self.panel.session is not None and self.panel.session.folder in set(folders) and self.session is None:
            self.panel.clear_session()
            self._show_idle()

    def _on_session_renamed(self, folder, title: str) -> None:
        for w in [self.panel, *self.review_windows]:
            if w.session is not None and w.session.folder == folder:
                w.session.title = title
                w.title.setText(title)

    def _open_found(self, folder, query: str) -> None:
        """기록을 연다. 찾은 낱말이 있으면 '전체 기록' 탭에서 그 낱말을 표시한다."""
        live = self.session or self.panel.session
        if live is not None and live.folder == folder:  # 지금 노트 창에 열린 기록이면 그 창에서
            win = self.panel
            self._show_panel()
        else:
            win = next((w for w in self.review_windows if w.session is not None and w.session.folder == folder), None)
            if win is None:
                try:
                    win = self._open_review_window(Session.load(folder))
                except Exception as e:  # noqa: BLE001
                    self.history_win.info.setText(f"기록을 열 수 없습니다: {e}")
                    return
            win.show()
            win.raise_()
            win.activateWindow()
        if query:
            win.tabs.setCurrentIndex(NotePanel.TAB_LOG)
            win.find.setText(query)

    def _open_review_window(self, s: Session) -> NotePanel:
        rb = Bridge()
        player = Player(on_position=rb.play_pos.emit, on_state=rb.play_state.emit)
        win = NotePanel(s, "review", clock=lambda: player.position if player.playing else None)
        win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        win.play_requested.connect(lambda t: player.play(s.audio_path, t) if s.audio_path.exists()
                                   else win.set_status("녹음 파일이 없습니다."))
        win.stop_requested.connect(player.stop)
        rb.play_pos.connect(win.set_play_position)
        rb.play_state.connect(win.set_playing)
        import shiboken6

        alive = (lambda: shiboken6.isValid(win))  # 요약 다시 만들기 중에 창을 닫아도 오류 없이 (저장은 마친다)
        rb.summary_partial.connect(lambda t: win.set_summary(t) if alive() else None)
        rb.summary_done.connect(lambda t, dt: (win.set_summary(t) if alive() else None, s.export_markdown()))
        rb.summary_state.connect(lambda b: win.set_summary_busy(b) if alive() else None)
        rb.error.connect(lambda m: win.set_status(m) if alive() else self._on_error(m))

        def resummarize():
            if self.summarizer is None:
                win.set_status("요약 모델이 꺼져 있습니다. 노트 창의 '요약 켜기'를 누른 뒤 다시 시도하세요.")
                return
            if rb not in self._bridges:  # 창을 닫아도 요약이 끝날 때까지 통로를 붙잡아 둔다
                self._bridges.append(rb)
            self._start_resummarize(s, rb)

        win.summarize_requested.connect(resummarize)
        menu = QMenu(win)  # 지난 기록 창의 ⋯ 단추: 이 기록 내보내기
        for label, kind in (("회의록 내보내기 (Markdown)", "md"), ("표로 내보내기 (CSV, 엑셀)", "csv"),
                            ("자막 파일 (SRT, 번역+원문)", "srt"), ("자막 파일 (SRT, 번역만)", "srt_ko")):
            menu.addAction(label, lambda k=kind: self._export(k, s, win))
        menu.addSeparator()
        menu.addAction("이 기록 폴더 열기", lambda: open_path(s.folder))
        win.btn_menu.setMenu(menu)
        win.memo_saved.connect(s.export_markdown)
        win.names_changed.connect(s.export_markdown)
        win._keep = (rb, player)  # 창이 살아 있는 동안 참조 유지
        rb.summary_state.connect(lambda b: self._bridges.remove(rb) if not b and rb in self._bridges else None)
        win.destroyed.connect(lambda: self.review_windows.remove(win) if win in self.review_windows else None)
        self.review_windows.append(win)
        win.show()
        return win

    def _export(self, kind: str = "md", s: Session | None = None, win: NotePanel | None = None) -> None:
        win = win or self.panel
        s = s or self.session or self.panel.session
        if s is None:
            QMessageBox.information(None, "내보내기", "내보낼 기록이 없습니다. 지난 기록은 그 창의 ⋯ 메뉴에서 내보내세요.")
            return
        if win.session is s:
            s.set_memo(win.memo.lines())
        try:
            if kind == "csv":
                path = s.export_csv()
            elif kind == "srt":
                path = s.export_srt(with_source=True)
            elif kind == "srt_ko":
                path = s.export_srt(s.folder / "subtitles_ko.srt", with_source=False)
            else:
                path = s.export_markdown()
        except OSError as e:
            self._on_error(f"내보내지 못했습니다: {e}")
            return
        if kind == "md":
            open_path(path)
        else:  # 표, 자막 파일은 탐색기(Finder)에서 골라 쓰도록 폴더를 열고 파일을 선택해 둔다
            reveal_path(path)
        win.set_status(f"내보냈습니다: {path}")

    def _open_folder(self) -> None:
        target = (self.session or self.panel.session).folder if (self.session or self.panel.session) else SESSIONS_DIR
        target.mkdir(parents=True, exist_ok=True)
        open_path(target)

    def open_settings(self) -> None:
        from .settings_dialog import SettingsDialog

        dlg = SettingsDialog(self.cfg, self.glossary, self.panel if self.panel.isVisible() else None)
        if not dlg.exec():
            return
        new = dlg.result_config()
        old = Config(**{f.name: getattr(self.cfg, f.name) for f in fields(Config)})
        self.glossary.save_text(dlg.glossary_text())
        self.glossary.enabled = new.glossary_enabled
        for f in fields(Config):  # 모든 부품이 같은 cfg 객체를 보므로 값만 바꿔 넣는다
            setattr(self.cfg, f.name, getattr(new, f.name))
        self.cfg.save()
        self.overlay.apply_config()
        self.panel.summary_interval_s = self.cfg.summary_interval_s
        self.a_mt.setEnabled(self.cfg.mt_enabled)
        if old.source_language != self.cfg.source_language:
            self.pipe.set_language(self.cfg.source_language)
            self._sync_language_ui()
        if old.panel_always_on_top != self.cfg.panel_always_on_top:
            self.panel.set_always_on_top(self.cfg.panel_always_on_top)
        if self.session is not None and not self.args.file:
            if (old.capture_mode, old.capture_app, old.mic_enabled, old.mic_raw) != \
                    (self.cfg.capture_mode, self.cfg.capture_app, self.cfg.mic_enabled, self.cfg.mic_raw):
                self._apply_inputs()
                self.session.source = self._source_desc()
                self.session.save_meta()
            self._set_live_status()
        if self.pipe.diarizer is not None:  # 사람 구분 기준은 지금 기록에도 바로
            self.pipe.diarizer.configure(self.cfg.diarize_threshold, self.cfg.diarize_max_people)
        self.a_live.blockSignals(True)
        self.a_live.setChecked(self.cfg.mt_live)
        self.a_live.blockSignals(False)
        if bool(old.cloud_live) != bool(self.cfg.cloud_live):  # Gemini Live 켜기/끄기도 바로 (안내, 동의는 설정 창이)
            self.cfg.cloud_live = old.cloud_live
            self._set_live_mode(not old.cloud_live, ask=False)
        summary_changed = old.summary_enabled != self.cfg.summary_enabled
        if summary_changed:  # 요약 켜기/끄기는 바로
            self._set_summary_enabled(self.cfg.summary_enabled)
        if (old.mt_device or "").upper() != (self.cfg.mt_device or "").upper() and old.mt_enabled and \
                self.cfg.mt_enabled:
            # 번역 장치도 바로 바꾼다. 실패하거나 거절되면 설정 파일도 예전 장치로 남도록 먼저 되돌려 저장
            new_dev, self.cfg.mt_device = self.cfg.mt_device, old.mt_device
            self.cfg.save()
            # 이 창에서 요약 켜기/끄기도 정했으면 그것을 따른다 (장치에 맞춰 요약을 바꾸지 않음)
            self._set_mt_device(new_dev, couple_summary=False)  # 요약은 이 창의 '실시간 요약' 선택대로
        elif (self.cfg.mt_device or "").upper() == "CLOUD" and self.cfg.mt_enabled and \
                (old.cloud_mt_provider, old.cloud_mt_model) != (self.cfg.cloud_mt_provider, self.cfg.cloud_mt_model):
            self._set_mt_device("CLOUD", couple_summary=False, force=True)  # 같은 클라우드여도 회사, 모델이 바뀌었다
        if (self.cfg.summary_device or "").upper() == "CLOUD" and self.summarizer is not None and \
                (old.cloud_summary_provider, old.cloud_summary_model) != \
                (self.cfg.cloud_summary_provider, self.cfg.cloud_summary_model):
            self._set_summary_enabled(False, announce=False, save=False)  # 요약 모델을 새 회사, 모델로 다시 올린다
            self._set_summary_enabled(True, announce=False)
        changed_dev = (old.stt_device, old.summary_device, old.mt_enabled, old.diarize_device,
                       old.cloud_stt_provider, old.cloud_stt_model) != \
            (self.cfg.stt_device, self.cfg.summary_device, self.cfg.mt_enabled, self.cfg.diarize_device,
             self.cfg.cloud_stt_provider, self.cfg.cloud_stt_model)
        if changed_dev:
            QMessageBox.information(self.panel, "설정", "인식, 요약, 사람 구분 장치와 번역 켜기/끄기 변경은 "
                                                         "프로그램을 다시 시작하면 적용됩니다.")

    # ================================================================== 종료
    def _quit_app(self) -> None:
        """프로그램을 끝낸다.

        qapp.quit() 는 쓰지 않는다: Qt 6 의 quit() 는 먼저 모든 창을 닫아 보고, 닫기를 거부하는 창이 있으면
        (노트 창은 닫으면 트레이로 숨는다) 종료를 취소해 버린다. exit() 는 창과 상관없이 이벤트 루프를 끝내고,
        _on_quit(aboutToQuit) 에서 저장을 마친다.
        """
        self.panel.quitting = True
        self.qapp.exit(0)

    def _on_quit(self) -> None:
        import faulthandler

        from .proc import exit_log, exit_step, hard_exit, start_exit_watchdog

        # 안전장치 (app/proc.py 참고): 정리하다 어딘가 걸려도 반드시 끝낸다.
        # 1) 바깥 감시 프로세스: 30초 안에 안 끝나면 끝낸다 (네이티브 코드가 GIL 을 쥐고 멈춰도 동작)
        # 2) 20초 뒤 스스로 끝내는 타이머, 18초 뒤 멈춘 위치(스택)를 logs/last_exit.txt 에 남김
        exit_step("quit: start")
        self._quitting = True  # 정리 중인 기록은 마지막 요약 없이 바로 저장하게
        for rw in list(self._resum_workers):  # 돌고 있던 '요약 다시 만들기' 도 멈춘다
            rw._abort = True
        start_exit_watchdog(30.0)
        try:
            log = exit_log()
            if log:
                faulthandler.dump_traceback_later(18, exit=False, file=log)
        except Exception:
            pass
        watchdog = threading.Timer(20.0, hard_exit, args=(3,))
        watchdog.daemon = True
        watchdog.start()
        if os.environ.get("NPU_CAPTION_TEST_HANG_ON_QUIT"):  # 자동 테스트: GIL 을 쥔 채 멈추는 상황 흉내
            import ctypes

            exit_step("quit: test hang (GIL held)")
            ctypes.PyDLL("kernel32").Sleep(120000)
        self.overlay.save_settings()
        self.panel._save_memo()
        self.panel.save_geometry()
        exit_step("quit: settings and memo saved")
        self.hotkeys.stop()
        self.player.stop()
        exit_step("quit: hotkeys, player stopped")
        if self.session is not None and self.live_only:
            self.discard_session()  # 자막만: 저장하지 않으므로 임시 폴더만 지운다
        elif self.session is not None:
            self.end_session(final_summary=False)  # 빨리 끝내기: 마지막 요약 없이 저장
        elif self.summary is not None:
            self.summary.stop()
        t = self._finish_thread
        if t is not None and t.is_alive():  # 마지막 요약 중에 끄면 요약은 멈추고 저장은 마친다
            for w in (getattr(self, "_finishing_worker", None), self.summary):
                if w is not None:
                    w._abort = True
            t.join(10.0)
            c = self.closing
            if t.is_alive() and c is not None:  # 그래도 안 끝났으면 여기서 저장 (요약은 그때까지의 것)
                try:
                    c.finish(self._closing_duration)
                    c.export_markdown()
                except Exception:
                    pass
        exit_step("quit: session saved")
        self.pipe.stop()
        self.relay.stop()
        try:  # 외장 GPU 번역 엔진을 바로 끝낸다 (작업 개체 덕에 어차피 같이 끝나지만 빨리 GPU 를 놓아 주게)
            proc = getattr(getattr(self.pipe.translator, "llm", None), "proc", None)
            if proc is not None and proc.poll() is None:
                proc.terminate()
        except Exception:
            pass
        self.tray.hide()
        exit_step("quit: done")

    def _debug_hooks(self) -> None:
        """자동 테스트용: 자막, 노트 창을 주기적으로 이미지로 저장 / 일정 시간 뒤 종료."""
        snap_dir = os.environ.get("NPU_CAPTION_SNAPSHOT_DIR")
        if snap_dir:
            os.makedirs(snap_dir, exist_ok=True)
            n = {"i": 0}

            def snap():
                n["i"] += 1
                self.overlay.grab().save(os.path.join(snap_dir, f"overlay_{n['i']:03d}.png"))
                if self.panel.isVisible():
                    self.panel.grab().save(os.path.join(snap_dir, f"panel_{n['i']:03d}.png"))

            self._snap_timer = QTimer()
            self._snap_timer.timeout.connect(snap)
            self._snap_timer.start(int(float(os.environ.get("NPU_CAPTION_SNAPSHOT_EVERY", "5")) * 1000))
        ui_after = os.environ.get("NPU_CAPTION_TEST_UI")
        if ui_after and snap_dir:  # 지정한 시각에 설정 창, 지난 기록 창을 열어 이미지로 저장
            QTimer.singleShot(int(float(ui_after) * 1000), lambda: self._test_ui(snap_dir))
        end_after = os.environ.get("NPU_CAPTION_TEST_END")
        if end_after:  # 지정한 시각에 '기록 종료' (마지막 요약 포함) 흉내
            QTimer.singleShot(int(float(end_after) * 1000), lambda: self.end_session(final_summary=True))
        quit_after = os.environ.get("NPU_CAPTION_QUIT_AFTER")
        if quit_after:
            QTimer.singleShot(int(float(quit_after) * 1000), self._quit_app)
        mt_test = os.environ.get("NPU_CAPTION_TEST_MTPAUSE")
        if mt_test:  # "켤 초:끌 초" — 번역 잠시 멈춤 흉내
            on, _, off = mt_test.partition(":")
            QTimer.singleShot(int(float(on) * 1000), lambda: self.a_mt.setChecked(True))
            if off:
                QTimer.singleShot(int(float(off) * 1000), lambda: self.a_mt.setChecked(False))
        actions = {  # "초:동작|초:동작" — 단추 누르기 흉내 (대화상자 없이)
            "start": self.start_session, "live": lambda: self.start_session(live_only=True),
            "discard": self.discard_session, "restart": lambda: self.discard_session(restart=True),
            "end": lambda: self.end_session(final_summary=True), "quick": lambda: self.end_session(final_summary=False),
        }
        for var, apply in (("NPU_CAPTION_TEST_MTDEV", self._set_mt_device),  # "초:장치|초:장치" — 번역 장치 바꾸기
                           ("NPU_CAPTION_TEST_SUMMARY", lambda v: self._set_summary_enabled(v == "1")),  # "초:0|초:1"
                           ("NPU_CAPTION_TEST_ACTIONS", lambda v: actions[v]())):
            for item in (os.environ.get(var) or "").split("|"):
                sec, _, val = item.partition(":")
                if sec and val:
                    QTimer.singleShot(int(float(sec) * 1000), lambda v=val, f=apply: f(v))
        start_test = os.environ.get("NPU_CAPTION_TEST_START")
        if start_test:  # 지정한 시각에 '● 기록 시작' 누르기 흉내
            QTimer.singleShot(int(float(start_test) * 1000), self.start_session)
        memo_test = os.environ.get("NPU_CAPTION_TEST_MEMO")
        if memo_test:  # "초:내용|초:내용" — 지정한 시각에 메모 줄 입력 흉내
            for item in memo_test.split("|"):
                sec, _, text = item.partition(":")
                QTimer.singleShot(int(float(sec) * 1000), lambda t=text: self._type_memo(t))

    def _test_ui(self, snap_dir: str) -> None:
        from .settings_dialog import SettingsDialog

        dlg = SettingsDialog(self.cfg, self.glossary)
        dlg.show()
        tabs = dlg.findChild(QTabWidget)
        for i in range(tabs.count()):
            tabs.setCurrentIndex(i)
            self.qapp.processEvents()
            dlg.grab().save(os.path.join(snap_dir, f"settings_{i}.png"))
        dlg.close()
        self._fill_caption_menu()  # 자막 모양 메뉴가 지금 값으로 만들어지는지
        self.overlay.grab().save(os.path.join(snap_dir, "overlay_at_ui.png"))
        self.overlay._hover = True  # 마우스를 올렸을 때의 단추들
        self.overlay.grab().save(os.path.join(snap_dir, "overlay_hover.png"))
        self.overlay._hover = False
        self.menu.adjustSize()
        self.menu.grab().save(os.path.join(snap_dir, "menu.png"))
        self.open_history()
        self.qapp.processEvents()
        self.history_win.grab().save(os.path.join(snap_dir, "history_list.png"))
        self.history_win.tabs.setCurrentIndex(1)
        self.history_win.query.setText("money")
        self.history_win.search()
        self.qapp.processEvents()
        self.history_win.grab().save(os.path.join(snap_dir, "history.png"))
        if self.history_win._rows:
            self.history_win._open_row(0, 0)
            self.qapp.processEvents()
            found = self.review_windows[-1] if self.review_windows else self.panel
            QTimer.singleShot(400, lambda: found.grab().save(os.path.join(snap_dir, "history_opened.png")))
        self.history_win.close()
        folders = sorted([p for p in SESSIONS_DIR.iterdir() if p.is_dir()], reverse=True) \
            if SESSIONS_DIR.exists() else []
        target = self.panel.session.folder if self.panel.session else (folders[0] if folders else None)
        if target is None:
            return
        self._open_review_window(Session.load(target))
        win = self.review_windows[-1]
        self.qapp.processEvents()
        win.grab().save(os.path.join(snap_dir, "review_summary.png"))
        win.tabs.setCurrentIndex(NotePanel.TAB_LOG)
        self.qapp.processEvents()
        QTimer.singleShot(500, lambda: win.grab().save(os.path.join(snap_dir, "review_transcript.png")))

    def _type_memo(self, text: str) -> None:
        from PySide6.QtGui import QTextCursor

        cur = self.panel.memo.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        if self.panel.memo.document().lastBlock().text().strip():
            cur.insertBlock()
        cur.insertText(text)
        self.panel.memo.setTextCursor(cur)

    def run(self) -> int:
        return self.qapp.exec()
