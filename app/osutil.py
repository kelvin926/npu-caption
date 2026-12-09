"""운영체제마다 다른 것들을 한곳에 (Windows, macOS, Linux).

- 글꼴: 화면 글꼴(한글), 고정폭 글꼴
- 폴더, 파일 열기 (탐색기, Finder, 파일 관리자)
- 휴지통으로 옮기기 (Windows 휴지통, macOS 휴지통, Linux freedesktop 휴지통)
- 소리 장치 라이브러리: Windows 는 PyAudioWPatch (WASAPI 루프백 포함), 다른 OS 는 sounddevice 로 같은 모양을 흉내 낸
  app/pa_compat.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")

if IS_WIN:
    UI_FONT = "Malgun Gothic"
    MONO_FONT = "Consolas"
elif IS_MAC:
    UI_FONT = "Apple SD Gothic Neo"
    MONO_FONT = "Menlo"
else:
    UI_FONT = "Noto Sans CJK KR"
    MONO_FONT = "DejaVu Sans Mono"

# 예전 설정 파일에 남은 Windows 글꼴 이름: 다른 OS 에서는 그 OS 의 한글 글꼴로 바꿔 쓴다
WINDOWS_FONTS = {"Malgun Gothic", "맑은 고딕", "Segoe UI"}
# 설치(모델 받기)를 다시 하라고 안내할 때 쓰는 이름
SETUP_NAME = "setup.ps1" if IS_WIN else "install.sh"


def ui_font(saved: str | None = None) -> str:
    """설정에 저장된 글꼴(없거나 이 OS 에 없는 Windows 글꼴이면 이 OS 의 기본 한글 글꼴)."""
    if not saved or (not IS_WIN and saved in WINDOWS_FONTS):
        return UI_FONT
    return saved


def user_name() -> str:
    return os.environ.get("USERNAME") or os.environ.get("USER") or "user"


def open_path(path: str | os.PathLike) -> None:
    """파일이나 폴더를 OS 기본 프로그램으로 연다."""
    p = str(path)
    if IS_WIN:
        os.startfile(p)  # noqa: S606
    elif IS_MAC:
        subprocess.Popen(["open", p])
    else:
        subprocess.Popen(["xdg-open", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def reveal_path(path: str | os.PathLike) -> None:
    """파일 관리자에서 이 파일을 골라 둔 채로 연다 (안 되면 그 폴더를 연다)."""
    p = Path(path)
    if IS_WIN:
        subprocess.Popen(["explorer", "/select,", str(p)])
    elif IS_MAC:
        subprocess.Popen(["open", "-R", str(p)])
    else:
        open_path(p.parent)


def move_to_trash(path: str | os.PathLike) -> str:
    """macOS, Linux: 파일, 폴더를 휴지통으로 옮긴다. 성공하면 "", 실패하면 까닭."""
    p = Path(path)
    if not p.exists():
        return ""
    try:  # Qt 가 OS 마다 맞는 휴지통을 안다 (macOS ~/.Trash, Linux ~/.local/share/Trash)
        from PySide6.QtCore import QFile

        if QFile.moveToTrash(str(p)) and not p.exists():
            return ""
    except Exception:  # noqa: BLE001
        pass
    if IS_LINUX and shutil.which("gio"):
        r = subprocess.run(["gio", "trash", str(p)], capture_output=True, text=True)
        if r.returncode == 0 and not p.exists():
            return ""
        return (r.stderr or "").strip() or f"gio trash 실패 ({r.returncode})"
    if IS_MAC:
        trash = Path.home() / ".Trash"
        try:
            dest = trash / p.name
            n = 1
            while dest.exists():
                dest = trash / f"{p.name} {n}"
                n += 1
            shutil.move(str(p), str(dest))
            return ""
        except OSError as e:
            return str(e)
    return "휴지통으로 옮기지 못했습니다"


def pyaudio():
    """PyAudio 모양의 소리 장치 모듈 (Windows: pyaudiowpatch, 다른 OS: sounddevice 위의 app.pa_compat)."""
    if IS_WIN:
        import pyaudiowpatch

        return pyaudiowpatch
    from . import pa_compat

    return pa_compat
