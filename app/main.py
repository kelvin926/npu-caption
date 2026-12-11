"""NPU 실시간 번역 자막 + 회의 노트 — 진입점.

  python -m app.main                         # PC 소리를 실시간 자막으로 + 노트 창(요약, 메모)
  python -m app.main --file lecture.wav      # WAV 파일을 실시간처럼 재생하며 자막, 요약
  python -m app.main --headless --file x.wav # 화면 없이 콘솔에 결과만 (테스트용)
"""
from __future__ import annotations

import argparse
import sys
import threading
import time

from .config import APP_NAME, Config
from .proc import hard_exit


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="NPU 실시간 번역 자막 + 회의 노트")
    ap.add_argument("--file", help="PC 소리 대신 이 WAV 파일을 입력으로 사용")
    ap.add_argument("--speed", type=float, default=1.0, help="--file 재생 속도 (기본 1.0 = 실시간)")
    ap.add_argument("--headless", action="store_true", help="화면 없이 콘솔에만 출력")
    ap.add_argument("--no-mt", action="store_true", help="번역 끄기 (원문만)")
    ap.add_argument("--no-summary", action="store_true", help="요약 끄기")
    ap.add_argument("--summary", action="store_true", help="요약 켜기 (설정과 상관없이)")
    ap.add_argument("--speak", action="store_true",
                    help="통역 소리: 번역을 소리로 기본 출력에 (NPU_CAPTION_SPEECH_WAV=파일 이면 소리 대신 파일로)")
    ap.add_argument("--stt-device", help="음성 인식 장치 (NPU, GPU.0, CPU)")
    ap.add_argument("--mt-device", help="번역 장치 (NPU, NVIDIA, GPU.0, CPU)")
    ap.add_argument("--summary-device", help="요약 장치 (GPU.0, NPU, CPU)")
    ap.add_argument("--lang", help="원문 언어 (en, ja, zh, ko, auto …)")
    ap.add_argument("--live", action="store_true", help="Gemini Live 로 받아 적고 번역 (클라우드, 이번 실행만)")
    ap.add_argument("--quit", action="store_true", help="실행 중인 프로그램을 종료 (기록은 저장)")
    return ap.parse_args(argv)


def build_config(args) -> Config:
    cfg = Config.load()
    if getattr(cfg, "migrated", False):
        cfg.save()  # 새 판의 설정 바꾸기(이전)를 파일에도 (명령줄 값을 넣기 전에)
    before = cfg.to_dict()
    if args.no_mt:
        cfg.mt_enabled = False
    if args.no_summary:
        cfg.summary_enabled = False
    elif getattr(args, "summary", False):
        cfg.summary_enabled = True
    if args.stt_device:
        cfg.stt_device = args.stt_device
    if args.mt_device:
        cfg.mt_device = args.mt_device
    if args.summary_device:
        cfg.summary_device = args.summary_device
    if args.lang:
        cfg.source_language = args.lang
    if getattr(args, "live", False):
        cfg.cloud_live = True
    # 이 PC 에 없는 장치를 고른 설정은 쓸 수 있는 장치로 (다른 PC, NPU 없는 PC, 외장 GPU 를 뺀 노트북 등).
    # 설정 파일에는 원래 값을 남겨 두어, 장치가 돌아오면(외장 GPU 연결) 다시 그것을 쓴다
    try:
        from .hardware import detect, fit_devices

        cfg.hw = detect()
        cfg.hw_notes = fit_devices(cfg, cfg.hw)
        print(f"[장치] {cfg.hw.describe()}", flush=True)
        for note in cfg.hw_notes:
            print(f"[장치] 이 PC 에 맞춰 바꿈: {note}", flush=True)
    except Exception as e:  # noqa: BLE001  찾지 못해도 설정 그대로 실행 (장치를 열 때 실패하면 그때 알린다)
        print(f"[장치] 장치를 찾지 못했습니다: {e}", flush=True)
        cfg.hw_notes = []
    # 명령줄로 이번 실행에만 바꾼 값과 위에서 이 PC 에 맞춰 바꾼 값은 설정 파일에 저장하지 않는다
    cfg.keep_on_save = {k: (v, getattr(cfg, k)) for k, v in before.items() if getattr(cfg, k) != v}
    return cfg


# ====================================================================== 콘솔 모드
def run_headless(args, cfg: Config) -> int:
    from .audio_io import FileSource, RoomMic, SystemCapture
    from .glossary import Glossary
    from .pipeline import Events, Pipeline
    from .session import Recorder, Session, fmt_ts

    glossary = Glossary(enabled=cfg.glossary_enabled)
    session = Session.new(source=args.file or "PC 소리")
    finished = threading.Event()
    t_seen: dict[int, float] = {}
    lags: list[float] = []

    def on_final(i, text, lang, t0, t1, sp, will, person=0):
        if text:
            session.add_final(i, text, lang, t0, t1, sp, person)
            t_seen[i] = time.monotonic()
            who = "나" if sp == "me" else (f"화자{person}" if person else "상대")
            print(f"[{fmt_ts(t0)}] #{i} {who} ({lang}) {text}", flush=True)

    first_seen: dict[int, float] = {}  # 합쳐 번역한 줄: 가장 앞 조각이 확정된 시각
    shown: dict[int, float] = {}  # 번역(임시, 생성 중 포함)이 처음 화면에 보인 시각

    def on_translation(i, text, done):
        now = time.monotonic()
        if text and i not in shown:
            shown[i] = now
        if done:
            session.add_translation(i, text)
            lag = now - t_seen.get(i, now)
            lags.append(lag)
            start = first_seen.pop(i, t_seen.get(i, now))
            first = now - start
            seen = shown.pop(i, now) - start
            print(f"         → #{i} {text}   (원문 확정 후 {lag:.1f}s, 첫 조각부터 {first:.1f}s, 첫 표시 {seen:.1f}s)",
                  flush=True)

    def on_merged(ids, into):
        session.merge(ids, into)
        seen = [t_seen[x] for x in ids if x in t_seen]
        if seen:
            first_seen[into] = min(seen)
        early = [shown.pop(x) for x in ids if x in shown]
        if early:
            shown[into] = min(early + ([shown[into]] if into in shown else []))
        print(f"         (조각 {ids} 를 #{into} 와 합쳐 번역)", flush=True)

    ev = Events(
        status=lambda m: print(f"[상태] {m}", flush=True),
        error=lambda m: print(f"[오류] {m}", flush=True),
        final=on_final, translation=on_translation, merged=on_merged,
    )
    pipe = Pipeline(cfg, ev, glossary)
    pipe.load_models()
    if getattr(args, "speak", False):
        pipe.set_speech(True)
    worker = None
    if cfg.summary_enabled:
        from .summarizer import Summarizer, SummaryWorker

        from .gpu_llm import resolve_summary_device

        print(f"[상태] 요약 모델 준비 중… ({resolve_summary_device(cfg.summary_device, cfg.mt_device)})", flush=True)
        summarizer = Summarizer(cfg, glossary)
        shared = getattr(summarizer.llm, "shared_engine", False)
        print(f"[상태] 요약 준비 완료 ({summarizer.device}{', 번역과 같은 엔진' if shared else ''})", flush=True)
        worker = SummaryWorker(cfg, summarizer, pipe.clock,
                               on_done=lambda t, dt: print(f"\n===== 요약 갱신 ({dt:.1f}s) =====\n{t}\n", flush=True),
                               on_error=lambda m: print(f"[오류] {m}", flush=True),
                               yield_to=pipe.summary_should_wait)
    pipe.start_workers()
    pipe.reset_clock()
    if cfg.record_audio:
        pipe.recorder = Recorder(session.audio_path, pipe.clock)
    if worker:
        worker.attach(session)
        worker.start()
    key = "room" if cfg.capture_mode == "mic" and not args.file else "other"  # 대면 모드: 마이크만
    feed = pipe.feeder(key)
    if args.file:
        src = FileSource(args.file, feed, speed=args.speed, on_done=finished.set)
    elif key == "room":
        src = RoomMic(feed, pipe.clock, on_status=lambda m: print(f"[상태] {m}", flush=True), raw=cfg.mic_raw)
    else:
        src = SystemCapture(cfg.capture_mode, cfg.capture_app, feed, pipe.clock,
                            on_status=lambda m: print(f"[상태] {m}", flush=True))
    pipe.attach_source(key, src)
    print(f"[상태] 입력: {src.device_name}  (Ctrl+C 로 종료)", flush=True)
    try:
        while not finished.wait(0.2):
            pass
        time.sleep(cfg.min_silence_ms / 1000 + 0.5)
    except KeyboardInterrupt:
        pass
    pipe.detach_source(key)
    pipe.wait_idle(120)
    if pipe.speech is not None:
        pipe.speech.wait_idle(60)
        print(f"[상태] 통역 소리: {len(pipe.speech.spoken)}문장 읽음 "
              f"({', '.join(sorted({v for _, v, _, _ in pipe.speech.spoken})) or '없음'})", flush=True)
        for _, voice, text, sec in pipe.speech.spoken[:30]:
            print(f"         {voice} {sec:4.1f}s  {text}", flush=True)
    duration = pipe.clock()
    if pipe.recorder is not None:
        pipe.recorder.close()
    if worker:
        worker.stop(abort=False)
        print("[상태] 마지막 요약 정리 중…", flush=True)
        worker.run_once(final=True, at=duration)
        print(f"\n===== 최종 요약 =====\n{session.summary}\n", flush=True)
    pipe.stop()
    session.finish(duration)
    md = session.export_markdown()
    if lags:
        print(f"[상태] 번역 지연: 평균 {sum(lags) / len(lags):.1f}s, 최대 {max(lags):.1f}s (원문 확정 후)")
    print(f"[상태] 기록 저장: {md}")
    # 모델(pipe, worker)을 붙잡은 채 바로 끝낸다. 함수가 끝나며 모델이 정리되다 멈추는 일을 피한다 (app/proc.py).
    hard_exit(0)
    return 0


def _already_running() -> bool:
    """두 번 실행하면 NPU, 단축키를 서로 잡으려 하므로 하나만 띄운다 (Windows 이름 있는 뮤텍스, 다른 OS 는 잠금 파일)."""
    if sys.platform != "win32":
        import fcntl

        from .config import DATA_DIR

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        f = open(DATA_DIR / "app.lock", "w")  # noqa: SIM115  프로세스가 끝날 때까지 쥐고 있는다
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return True
        globals()["_lock_file"] = f
        return False
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    handle = kernel32.CreateMutexW(None, False, "Local\\NpuCaptionSingleInstance")
    already = kernel32.GetLastError() == 183  # ERROR_ALREADY_EXISTS
    globals()["_mutex_handle"] = handle  # 프로세스가 끝날 때까지 쥐고 있는다
    return already


def _tell_running(cmd: str) -> bool:
    """이미 실행 중인 프로그램에 명령("show" / "quit")을 전한다 (controller.App._on_ipc)."""
    from PySide6.QtNetwork import QLocalSocket

    from .config import IPC_NAME

    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.AllowSetForegroundWindow(-1)  # 저쪽 창이 앞으로 나올 수 있게 (ASFW_ANY)
    sock = QLocalSocket()
    sock.connectToServer(IPC_NAME)
    if not sock.waitForConnected(2000):
        return False
    sock.write(cmd.encode("utf-8"))
    sock.flush()
    sock.waitForBytesWritten(1000)
    sock.disconnectFromServer()
    return True


_no_console = False  # pythonw 로 실행돼 출력을 logs/app.log 로 돌렸는가


def _windowless() -> bool:
    """pythonw 로 실행됐는가 (바로가기, 작업 표시줄 아이콘). 이때는 콘솔이 없어 출력이 사라진다."""
    import os

    # macOS 의 .app, Linux 의 바로가기(.desktop)는 실행기 스크립트가 LIVE_TRANSLATOR_GUI=1 을 넣어 알려 준다
    return sys.stdout is None or sys.stderr is None or os.environ.get("LIVE_TRANSLATOR_GUI") == "1"


def _prepare_gui_process() -> None:
    """창을 만들기 전에: 작업 표시줄 묶음 이름 지정, 콘솔이 없으면 출력을 로그 파일로."""
    global _no_console
    from .config import APP_ID, LOG_DIR

    if _windowless():
        _no_console = True
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log = open(LOG_DIR / "app.log", "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log
    if sys.platform == "darwin":
        try:  # 메뉴 막대와 Dock 에 'Python' 대신 프로그램 이름이 보이게 (Qt 가 이 값을 읽는다)
            from Foundation import NSBundle

            bundle = NSBundle.mainBundle()
            info = bundle.localizedInfoDictionary() or bundle.infoDictionary()
            if info is not None:
                info["CFBundleName"] = APP_NAME
        except Exception:  # noqa: BLE001
            pass
    if sys.platform == "win32":
        import ctypes

        try:
            # 바로가기(install.ps1)와 같은 이름이어야 고정한 아이콘과 실행 중인 창이 한 단추로 묶인다
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except Exception:  # noqa: BLE001
            pass


def _startup_failed() -> None:
    """콘솔 없이 실행했는데 시작하다 실패하면, 아무 반응 없이 끝나지 않게 알림 창을 띄운다."""
    import traceback

    from .config import LOG_DIR

    traceback.print_exc()
    if not _no_console:
        return
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(
            None, f"시작하지 못했습니다.\n자세한 내용: {LOG_DIR / 'app.log'}\n\n"
            "run.bat 으로 실행하면 콘솔에서 오류를 볼 수 있습니다.", APP_NAME, 0x10)
        return
    try:  # macOS, Linux: Qt 알림 창 (Dock, 메뉴에서 실행해 콘솔이 없을 때)
        from PySide6.QtWidgets import QApplication, QMessageBox

        _app = QApplication.instance() or QApplication(sys.argv[:1])  # noqa: F841
        QMessageBox.critical(None, APP_NAME, f"시작하지 못했습니다.\n자세한 내용: {LOG_DIR / 'app.log'}\n\n"
                             "터미널에서 run.sh 로 실행하면 오류를 볼 수 있습니다.")
    except Exception:  # noqa: BLE001
        pass


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = build_config(args)
    if args.headless:
        rc = run_headless(args, cfg)
        hard_exit(rc)  # 네이티브 라이브러리 정리 단계에서 멈추지 않게 바로 끝낸다 (app/proc.py)
    if _already_running():
        from PySide6.QtWidgets import QApplication, QMessageBox

        _app = QApplication(sys.argv)  # noqa: F841
        # 작업 표시줄 아이콘을 다시 누른 경우 등: 새로 띄우지 않고 실행 중인 쪽의 노트 창을 보여 준다
        if _tell_running("quit" if args.quit else "show") or args.quit:
            return 0
        where = ("작업 표시줄 오른쪽" if sys.platform == "win32" else
                 "메뉴 막대 오른쪽" if sys.platform == "darwin" else "화면 위쪽 상태 표시줄")
        QMessageBox.information(None, APP_NAME, f"이미 실행 중입니다. {where}의 Live Translator 아이콘을 눌러 보세요.")
        return 0
    if args.quit:
        return 0  # 종료할 프로그램이 없다
    _prepare_gui_process()
    try:
        from .controller import App

        app = App(args, cfg)  # 끝까지 붙잡아 둔다: 여기서 버려지면 모델 정리 중에 종료가 멈출 수 있다 (app/proc.py)
    except Exception:
        _startup_failed()
        hard_exit(1)
    rc = app.run()
    # 기록, 설정은 종료 처리(_on_quit)에서 모두 저장했다. 파이썬, 네이티브 라이브러리 정리 단계를 건너뛰고 바로 끝낸다.
    hard_exit(rc)


if __name__ == "__main__":
    sys.exit(main())
