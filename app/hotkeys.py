"""전역 단축키 (Windows RegisterHotKey). 다른 앱이 앞에 있어도 동작한다."""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import threading
from typing import Callable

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
