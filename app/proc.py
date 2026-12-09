"""프로세스 종료 도우미.

종료가 안 되던 주된 원인은 Qt 6 의 quit()가 노트 창의 닫기 거부(트레이로 숨기) 때문에 취소되던 것이다
(controller._quit_app 에서 exit()로 해결). 아래는 그 밖에 종료가 멈출 수 있는 경우에 대한 대비다.
- App 객체가 버려지면 OpenVINO 모델 같은 네이티브 객체가 메인 스레드에서 정리되며 작업 스레드와 엉킬 수 있다
  → main.py 는 App 을 끝까지 붙잡고, 저장을 마친 뒤 바로 끝낸다.
- os._exit 도 Windows 에서는 DLL 정리 코드를 돌린다 → TerminateProcess 로 끝낸다 (hard_exit).
- 그래도 어딘가 멈추면: 파이썬 안의 타이머는 GIL 이 막히면 못 돈다 → 바깥 감시 프로세스가 끝낸다.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

from .config import DATA_DIR

_log = None


def exit_log():
    """종료 과정 기록 파일 (DATA_DIR/logs/last_exit.txt). 멈추면 faulthandler 가 스택도 여기에 남긴다."""
    global _log
    if _log is None:
        try:
            path = DATA_DIR / "logs" / "last_exit.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            _log = open(path, "w", encoding="utf-8")
        except OSError:
            _log = False
    return _log or None


def exit_step(name: str) -> None:
    log = exit_log()
    if log:
        try:
            log.write(f"{time.strftime('%H:%M:%S')} {name}\n")
            log.flush()
        except Exception:
            pass


def start_exit_watchdog(seconds: float = 25.0) -> None:
    """이 프로세스가 seconds 안에 끝나지 않으면 바깥에서 끝내는 감시 프로세스를 띄운다.

    감시 프로세스는 이 프로세스의 핸들을 쥐고 기다리므로, 먼저 정상 종료하면 바로 같이 끝나고
    다른 프로세스를 잘못 끝낼 일이 없다.
    """
    if sys.platform != "win32":
        return
    script = (f"$p=[System.Diagnostics.Process]::GetProcessById({os.getpid()});"
              f"if(-not $p.WaitForExit({int(seconds * 1000)})){{$p.Kill()}}")
    try:
        subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
            creationflags=0x08000000,  # CREATE_NO_WINDOW
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


_exit_hooks: list = []


def on_hard_exit(fn) -> None:
    """hard_exit 직전에 부를 함수 (macOS, Linux 에서 번역 엔진 같은 자식 프로세스를 끝낸다)."""
    if fn not in _exit_hooks:
        _exit_hooks.append(fn)
        import atexit

        atexit.register(fn)


def hard_exit(rc: int = 0) -> None:
    """프로세스를 곧바로 끝낸다. 기록, 설정을 모두 저장한 뒤에만 부른다."""
    exit_step(f"hard_exit({rc})")
    for fn in list(_exit_hooks):
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass
    for f in (sys.stdout, sys.stderr):
        try:
            if f is not None:
                f.flush()
        except Exception:
            pass
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k32.TerminateProcess(k32.GetCurrentProcess(), rc & 0xFFFFFFFF)
    os._exit(rc)
