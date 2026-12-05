"""Windows 프로세스 루프백 캡처 (Windows 10 2004 이상).

특정 앱(과 그 하위 프로세스)의 소리만 받거나(INCLUDE), 특정 앱만 빼고 PC 전체 소리를 받는다(EXCLUDE).
- Zoom 만 / Teams 만 / Chrome 만 자막 → INCLUDE
- PC 전체 소리지만 이 프로그램이 내는 소리(녹음 재생)는 빼기 → EXCLUDE(자기 자신)

ActivateAudioInterfaceAsync("VAD\\Process_Loopback") 로 IAudioClient 를 얻어 이벤트 방식으로 읽는다.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import sys
import threading
from ctypes import POINTER, byref, c_int64, c_uint32, c_uint64, c_void_p
from typing import Callable

import comtypes
import numpy as np
import soxr
from comtypes import COMMETHOD, GUID, HRESULT, COMObject, IUnknown

SR = 16000

# ---------------------------------------------------------------------- 상수
VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK = "VAD\\Process_Loopback"
AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK = 1
PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE = 0
PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE = 1
VT_BLOB = 65
AUDCLNT_SHAREMODE_SHARED = 0
AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_STREAMFLAGS_EVENTCALLBACK = 0x00040000
AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
AUDCLNT_BUFFERFLAGS_SILENT = 0x2
WAVE_FORMAT_PCM = 1


# ---------------------------------------------------------------------- 구조체
class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wt.WORD),
        ("nChannels", wt.WORD),
        ("nSamplesPerSec", wt.DWORD),
        ("nAvgBytesPerSec", wt.DWORD),
        ("nBlockAlign", wt.WORD),
        ("wBitsPerSample", wt.WORD),
        ("cbSize", wt.WORD),
    ]


class AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS(ctypes.Structure):
    _fields_ = [("TargetProcessId", wt.DWORD), ("ProcessLoopbackMode", ctypes.c_int)]


class AUDIOCLIENT_ACTIVATION_PARAMS(ctypes.Structure):
    _fields_ = [("ActivationType", ctypes.c_int), ("ProcessLoopbackParams", AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS)]


class BLOB(ctypes.Structure):
    _fields_ = [("cbSize", wt.ULONG), ("pBlobData", c_void_p)]


class PROPVARIANT_BLOB(ctypes.Structure):
    _fields_ = [("vt", wt.USHORT), ("r1", wt.WORD), ("r2", wt.WORD), ("r3", wt.WORD), ("blob", BLOB)]


# ---------------------------------------------------------------------- 인터페이스
class IAudioCaptureClient(IUnknown):
    _iid_ = GUID("{C8ADBD64-E71E-48a0-A4DE-185C395CD317}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetBuffer",
                  (["out"], POINTER(c_void_p), "ppData"),
                  (["out"], POINTER(c_uint32), "pNumFramesToRead"),
                  (["out"], POINTER(wt.DWORD), "pdwFlags"),
                  (["out"], POINTER(c_uint64), "pu64DevicePosition"),
                  (["out"], POINTER(c_uint64), "pu64QPCPosition")),
        COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], c_uint32, "NumFramesRead")),
        COMMETHOD([], HRESULT, "GetNextPacketSize", (["out"], POINTER(c_uint32), "pNumFramesInNextPacket")),
    ]


class IAudioClient(IUnknown):
    _iid_ = GUID("{1CB9AD4C-DBFA-4c32-B178-C2F568A703B2}")
    _methods_ = [
        COMMETHOD([], HRESULT, "Initialize",
                  (["in"], ctypes.c_int, "ShareMode"),
                  (["in"], wt.DWORD, "StreamFlags"),
                  (["in"], c_int64, "hnsBufferDuration"),
                  (["in"], c_int64, "hnsPeriodicity"),
                  (["in"], POINTER(WAVEFORMATEX), "pFormat"),
                  (["in"], POINTER(GUID), "AudioSessionGuid")),
        COMMETHOD([], HRESULT, "GetBufferSize", (["out"], POINTER(c_uint32), "pNumBufferFrames")),
        COMMETHOD([], HRESULT, "GetStreamLatency", (["out"], POINTER(c_int64), "phnsLatency")),
        COMMETHOD([], HRESULT, "GetCurrentPadding", (["out"], POINTER(c_uint32), "pNumPaddingFrames")),
        COMMETHOD([], HRESULT, "IsFormatSupported",
                  (["in"], ctypes.c_int, "ShareMode"),
                  (["in"], POINTER(WAVEFORMATEX), "pFormat"),
                  (["out"], POINTER(POINTER(WAVEFORMATEX)), "ppClosestMatch")),
        COMMETHOD([], HRESULT, "GetMixFormat", (["out"], POINTER(POINTER(WAVEFORMATEX)), "ppDeviceFormat")),
        COMMETHOD([], HRESULT, "GetDevicePeriod",
                  (["out"], POINTER(c_int64), "phnsDefaultDevicePeriod"),
                  (["out"], POINTER(c_int64), "phnsMinimumDevicePeriod")),
        COMMETHOD([], HRESULT, "Start"),
        COMMETHOD([], HRESULT, "Stop"),
        COMMETHOD([], HRESULT, "Reset"),
        COMMETHOD([], HRESULT, "SetEventHandle", (["in"], wt.HANDLE, "eventHandle")),
        COMMETHOD([], HRESULT, "GetService", (["in"], POINTER(GUID), "riid"), (["out"], POINTER(POINTER(IUnknown)), "ppv")),
    ]


class IActivateAudioInterfaceAsyncOperation(IUnknown):
    _iid_ = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetActivateResult",
                  (["out"], POINTER(HRESULT), "activateResult"),
                  (["out"], POINTER(POINTER(IUnknown)), "activatedInterface")),
    ]


class IActivateAudioInterfaceCompletionHandler(IUnknown):
    _iid_ = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
    _methods_ = [
        COMMETHOD([], HRESULT, "ActivateCompleted",
                  (["in"], POINTER(IActivateAudioInterfaceAsyncOperation), "activateOperation")),
    ]


class IAgileObject(IUnknown):
    _iid_ = GUID("{94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90}")
    _methods_ = []


class _CompletionHandler(COMObject):
    _com_interfaces_ = [IActivateAudioInterfaceCompletionHandler, IAgileObject]

    def __init__(self):
        super().__init__()
        self.done = threading.Event()
        self.hr: int | None = None
        self.unknown = None

    def ActivateCompleted(self, this, activateOperation):  # noqa: N802
        try:
            hr, unk = activateOperation.GetActivateResult()
            self.hr = hr
            self.unknown = unk
        except Exception as e:  # noqa: BLE001
            self.hr = getattr(e, "hresult", -1)
        finally:
            self.done.set()
        return 0


_mmdevapi = ctypes.WinDLL("Mmdevapi.dll")
_ActivateAudioInterfaceAsync = _mmdevapi.ActivateAudioInterfaceAsync
_ActivateAudioInterfaceAsync.argtypes = [
    wt.LPCWSTR, POINTER(GUID), POINTER(PROPVARIANT_BLOB),
    POINTER(IActivateAudioInterfaceCompletionHandler), POINTER(POINTER(IActivateAudioInterfaceAsyncOperation)),
]
_ActivateAudioInterfaceAsync.restype = HRESULT

_kernel32 = ctypes.windll.kernel32
_kernel32.CreateEventW.restype = wt.HANDLE
_kernel32.CreateEventW.argtypes = [c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR]
_kernel32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
_kernel32.CloseHandle.argtypes = [wt.HANDLE]


def is_supported() -> bool:
    """프로세스 루프백은 Windows 10 build 20348 / Windows 11 이상에서 확실히 동작한다."""
    try:
        return int(sys.getwindowsversion().build) >= 20348
    except Exception:
        return False


def _activate(pid: int, mode: int) -> IAudioClient:
    params = AUDIOCLIENT_ACTIVATION_PARAMS()
    params.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK
    params.ProcessLoopbackParams.TargetProcessId = pid
    params.ProcessLoopbackParams.ProcessLoopbackMode = mode
    pv = PROPVARIANT_BLOB()
    pv.vt = VT_BLOB
    pv.blob.cbSize = ctypes.sizeof(params)
    pv.blob.pBlobData = ctypes.cast(ctypes.pointer(params), c_void_p)

    handler = _CompletionHandler()
    handler_itf = handler.QueryInterface(IActivateAudioInterfaceCompletionHandler)
    op = POINTER(IActivateAudioInterfaceAsyncOperation)()
    _ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, byref(IAudioClient._iid_), byref(pv),
                                 handler_itf, byref(op))
    if not handler.done.wait(5.0):
        raise TimeoutError("오디오 인터페이스 활성화 시간 초과")
    if handler.hr is None or handler.hr < 0 or handler.unknown is None:
        raise OSError(f"프로세스 루프백 활성화 실패 (HRESULT=0x{(handler.hr or 0) & 0xFFFFFFFF:08X})")
    client = handler.unknown.QueryInterface(IAudioClient)
    del op, handler_itf
    return client


class ProcessLoopbackCapture:
    """프로세스 루프백 캡처. on_audio(16 kHz mono float32, 세션 시각) 으로 넘긴다.

    pid: 대상 프로세스(트리의 루트). exclude=True 면 그 프로세스 트리를 '제외한' 전체 소리.
    """

    def __init__(self, pid: int, exclude: bool, on_audio: Callable[[np.ndarray, float], None],
                 clock: Callable[[], float], label: str = "", on_status: Callable[[str], None] | None = None):
        self.pid = pid
        self.exclude = exclude
        self.on_audio = on_audio
        self.clock = clock
        self.on_status = on_status or (lambda s: None)
        self.device_name = label or (f"PC 전체 소리 (PID {pid} 제외)" if exclude else f"PID {pid}")
        self.paused = False
        self._stop = threading.Event()
        self._started = threading.Event()
        self._error: Exception | None = None
        self._t: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._t = threading.Thread(target=self._run, name="process-loopback", daemon=True)
        self._t.start()
        if not self._started.wait(6.0):
            raise TimeoutError("프로세스 루프백 시작 시간 초과")
        if self._error is not None:
            raise self._error

    def _run(self) -> None:
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        event = None
        client = None
        try:
            mode = (PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE if self.exclude
                    else PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE)
            client = _activate(self.pid, mode)
            # 16 kHz mono 16-bit 로 바로 받는다 (Windows 가 변환). 실패하면 48 kHz stereo 로.
            fmt, rate, ch = None, 0, 0
            last_err = None
            for rate, ch in ((SR, 1), (48000, 2), (44100, 2)):
                fmt = WAVEFORMATEX(WAVE_FORMAT_PCM, ch, rate, rate * ch * 2, ch * 2, 16, 0)
                try:
                    client.Initialize(AUDCLNT_SHAREMODE_SHARED,
                                      AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK
                                      | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                                      2_000_000, 0, byref(fmt), None)
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    client = _activate(self.pid, mode)  # 실패한 클라이언트는 다시 초기화할 수 없다
            else:
                raise OSError(f"오디오 형식 설정 실패: {last_err}")
            unk = client.GetService(byref(IAudioCaptureClient._iid_))
            capture = unk.QueryInterface(IAudioCaptureClient)
            event = _kernel32.CreateEventW(None, False, False, None)
            client.SetEventHandle(event)
            client.Start()
            resampler = soxr.ResampleStream(rate, SR, 1, dtype="float32") if rate != SR else None
            block = ch * 2
            self._started.set()
            while not self._stop.is_set():
                _kernel32.WaitForSingleObject(event, 200)
                while True:
                    n = capture.GetNextPacketSize()
                    if not n:
                        break
                    ptr, frames, flags, _, _ = capture.GetBuffer()
                    if frames:
                        if flags & AUDCLNT_BUFFERFLAGS_SILENT or not ptr:
                            x = np.zeros(frames * ch, np.int16)
                        else:
                            x = np.frombuffer(ctypes.string_at(ptr, frames * block), np.int16).copy()
                    capture.ReleaseBuffer(frames)
                    if not frames or self.paused:
                        continue
                    y = x.astype(np.float32) / 32768.0
                    if ch > 1:
                        y = y.reshape(-1, ch).mean(axis=1)
                    if resampler is not None:
                        y = resampler.resample_chunk(y)
                    if y.size:
                        self.on_audio(y, self.clock())
            client.Stop()
        except Exception as e:  # noqa: BLE001
            self._error = e
            self._started.set()
            self.on_status(f"앱 소리 캡처 오류: {e}")
        finally:
            if event:
                _kernel32.CloseHandle(event)
            client = None
            comtypes.CoUninitialize()

    def stop(self) -> None:
        self._stop.set()
        if self._t is not None:
            self._t.join(timeout=2.0)


# ---------------------------------------------------------------------- 앱 목록
KNOWN_APPS = {
    "zoom.exe": "Zoom",
    "ms-teams.exe": "Microsoft Teams",
    "teams.exe": "Microsoft Teams (클래식)",
    "chrome.exe": "Chrome",
    "msedge.exe": "Edge",
    "firefox.exe": "Firefox",
    "whale.exe": "네이버 웨일",
    "slack.exe": "Slack",
    "discord.exe": "Discord",
    "webexmta.exe": "Webex",
    "ciscocollabhost.exe": "Webex",
    "vlc.exe": "VLC",
    "potplayermini64.exe": "팟플레이어",
    "spotify.exe": "Spotify",
}


# 다른 앱 안에 들어가 소리를 내는 도우미 프로세스 (새 Teams·Outlook 등의 WebView2)
_HOSTED = {"msedgewebview2.exe"}


def root_process(pid: int):
    """같은 실행 파일 이름을 가진 부모를 따라 올라가 트리의 루트를 찾는다 (Chrome 의 오디오 서비스 → 브라우저 본체).

    WebView2 처럼 다른 앱에 딸린 프로세스면 그 앱(예: ms-teams.exe)의 루트를 돌려준다.
    """
    import psutil

    p = psutil.Process(pid)
    name = p.name().lower()
    while True:
        try:
            parent = p.parent()
        except psutil.Error:
            break
        if parent is None:
            break
        pname = parent.name().lower()
        if pname == name:
            p = parent
            continue
        if name in _HOSTED and pname not in ("explorer.exe", "svchost.exe", "services.exe", "sihost.exe"):
            p, name = parent, pname  # 딸린 프로세스 → 주인 앱으로 올라가서 다시 같은 이름 루트를 찾는다
            continue
        break
    return p


def list_audio_apps() -> list[dict]:
    """소리를 내고 있거나(오디오 세션) 잘 알려진 회의·브라우저 앱 목록. [{name, exe, pid, active}]"""
    import psutil

    found: dict[str, dict] = {}
    try:
        from pycaw.pycaw import AudioUtilities

        for s in AudioUtilities.GetAllSessions():
            proc = s.Process
            if proc is None:
                continue
            try:
                root = root_process(proc.pid)
                exe = root.name().lower()
            except psutil.Error:
                continue
            if root.pid == os.getpid():
                continue
            active = getattr(s, "State", 0) == 1
            entry = found.get(exe)
            if entry is None or (active and not entry["active"]):
                found[exe] = {"name": KNOWN_APPS.get(exe, exe.removesuffix(".exe")), "exe": exe,
                              "pid": root.pid, "active": active}
    except Exception:
        pass
    for p in psutil.process_iter(["name", "pid"]):
        exe = (p.info.get("name") or "").lower()
        if exe in KNOWN_APPS and exe not in found:
            try:
                root = root_process(p.info["pid"])
            except psutil.Error:
                continue
            found[exe] = {"name": KNOWN_APPS[exe], "exe": exe, "pid": root.pid, "active": False}
    return sorted(found.values(), key=lambda d: (not d["active"], d["name"].lower()))


def find_app_pid(exe: str) -> int | None:
    """실행 파일 이름으로 현재 실행 중인 트리 루트 PID 를 찾는다 (가장 하위 프로세스가 많은 것)."""
    import psutil

    exe = exe.lower()
    roots: dict[int, int] = {}
    for p in psutil.process_iter(["name", "pid"]):
        if (p.info.get("name") or "").lower() == exe:
            try:
                r = root_process(p.info["pid"])
                roots[r.pid] = roots.get(r.pid, 0) + 1
            except psutil.Error:
                continue
    if not roots:
        return None
    return max(roots.items(), key=lambda kv: kv[1])[0]
