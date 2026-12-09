"""단축키.

- Windows: 전역 단축키 (RegisterHotKey). 다른 앱이 앞에 있어도 동작한다 (GlobalHotkeys).
- macOS, Linux: 이 프로그램 창(자막, 노트)이 앞에 있을 때 동작하는 단축키 (AppHotkeys, Qt).
  전역 단축키는 macOS 는 손쉬운 사용 권한, Linux Wayland 는 막혀 있어 쓰지 않는다.
"""
from __future__ import annotations

import ctypes
import sys
import threading
from typing import Callable

if sys.platform == "win32":
    import ctypes.wintypes as wt

    _user32 = ctypes.windll.user32
    _kernel32 = ctypes.windll.kernel32

_MODS = {"alt": 0x0001, "ctrl": 0x0002, "control": 0x0002, "shift": 0x0004, "win": 0x0008}
_MOD_NOREPEAT = 0x4000
_WM_HOTKEY = 0x0312
_WM_QUIT = 0x0012
_VK_NAMES = {f"f{i}": 0x6F + i for i in range(1, 13)} | {"space": 0x20, "esc": 0x1B}


def parse(combo: str) -> tuple[int, int]:
    mods, vk = 0, 0
    for part in combo.lower().replace(" ", "").split("+"):
        if part in _MODS:
            mods |= _MODS[part]
        elif part in _VK_NAMES:
            vk = _VK_NAMES[part]
        elif len(part) == 1:
            vk = ord(part.upper())
        else:
            raise ValueError(f"알 수 없는 키: {part}")
    if not vk:
        raise ValueError(f"단축키에 일반 키가 없습니다: {combo}")
    return mods, vk


class GlobalHotkeys(threading.Thread):
    def __init__(self, bindings: dict[str, Callable[[], None]], on_error: Callable[[str], None] | None = None):
        super().__init__(name="hotkeys", daemon=True)
        self.bindings = list(bindings.items())
        self.on_error = on_error or (lambda m: None)
        self._tid = 0

    def run(self) -> None:
        self._tid = _kernel32.GetCurrentThreadId()
        callbacks: dict[int, Callable[[], None]] = {}
        for i, (combo, cb) in enumerate(self.bindings, start=1):
            try:
                mods, vk = parse(combo)
            except ValueError as e:
                self.on_error(str(e))
                continue
            if _user32.RegisterHotKey(None, i, mods | _MOD_NOREPEAT, vk):
                callbacks[i] = cb
            else:
                self.on_error(f"단축키 {combo} 를 등록하지 못했습니다 (다른 프로그램이 사용 중일 수 있음)")
        msg = wt.MSG()
        while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == _WM_HOTKEY and msg.wParam in callbacks:
                try:
                    callbacks[msg.wParam]()
                except Exception as e:
                    self.on_error(f"단축키 처리 오류: {e}")
        for i in callbacks:
            _user32.UnregisterHotKey(None, i)

    def stop(self) -> None:
        if self._tid:
            _user32.PostThreadMessageW(self._tid, _WM_QUIT, 0, 0)


_QT_KEYS = {"ctrl": "Ctrl", "control": "Ctrl", "alt": "Alt", "shift": "Shift", "win": "Meta", "space": "Space",
            "esc": "Esc"}


def to_qt(combo: str) -> str:
    """'ctrl+alt+c' -> 'Ctrl+Alt+C' (Qt 의 QKeySequence 형식)."""
    out = []
    for part in combo.lower().replace(" ", "").split("+"):
        if part in _QT_KEYS:
            out.append(_QT_KEYS[part])
        elif part.startswith("f") and part[1:].isdigit():
            out.append(part.upper())
        else:
            out.append(part.upper())
    return "+".join(out)


class AppHotkeys:
    """Windows 가 아닌 OS: 이 프로그램 창이 앞에 있을 때만 듣는 단축키 (GlobalHotkeys 와 같은 start, stop)."""

    def __init__(self, bindings: dict[str, Callable[[], None]], parent, on_error: Callable[[str], None] | None = None):
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QKeySequence, QShortcut

        self._shortcuts = []
        for combo, cb in bindings.items():
            seq = QKeySequence(to_qt(combo))
            if seq.isEmpty():
                (on_error or (lambda m: None))(f"단축키 {combo} 를 쓸 수 없습니다")
                continue
            sc = QShortcut(seq, parent)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(cb)
            self._shortcuts.append(sc)

    def start(self) -> None:
        pass

    def stop(self) -> None:
        for sc in self._shortcuts:
            sc.setEnabled(False)
