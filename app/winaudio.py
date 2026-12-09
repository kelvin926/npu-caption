"""Windows 소리 캡처 (WASAPI, 이벤트 방식).

1. 프로세스 루프백 (Windows 10 2004 이상): 특정 앱(과 그 하위 프로세스)의 소리만 받거나(INCLUDE),
   특정 앱만 빼고 PC 전체 소리를 받는다(EXCLUDE).
   - Zoom 만 / Teams 만 / Chrome 만 자막 → INCLUDE
   - PC 전체 소리지만 이 프로그램이 내는 소리(녹음 재생)는 빼기 → EXCLUDE(자기 자신)
   ActivateAudioInterfaceAsync("VAD\\Process_Loopback")로 IAudioClient 를 얻는다.
2. 마이크 원음 (RawMicCapture): 기본 마이크를 Windows 소리 보정(잡음 제거, 목소리 집중, 자동 음량 등) 없이
   받는다 (IAudioClient2::SetClientProperties 의 AUDCLNT_STREAMOPTIONS_RAW).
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
AUDCLNT_STREAMOPTIONS_RAW = 0x1
WAVE_FORMAT_PCM = 1
CLSCTX_ALL = 23
E_CAPTURE, E_CONSOLE = 1, 0  # EDataFlow.eCapture, ERole.eConsole (Windows '기본 장치')
CLSID_MMDeviceEnumerator = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
PKEY_DEVICE_FRIENDLY_NAME = ("{a45c254e-df1c-4efd-8020-67d146a850e0}", 14)
PKEY_RAW_PROCESSING_SUPPORTED = ("{8943b373-388c-4395-b557-bc6dbaffafdb}", 2)  # 장치가 원음을 지원한다고 알리는가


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


class AudioClientProperties(ctypes.Structure):
    _fields_ = [("cbSize", c_uint32), ("bIsOffload", wt.BOOL), ("eCategory", ctypes.c_int), ("Options", ctypes.c_int)]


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


class IAudioClient2(IAudioClient):
    _iid_ = GUID("{726778CD-F60A-4eda-82DE-E47610CD78AA}")
    _methods_ = [
        COMMETHOD([], HRESULT, "IsOffloadCapable", (["in"], ctypes.c_int, "Category"),
                  (["out"], POINTER(wt.BOOL), "pbOffloadCapable")),
        COMMETHOD([], HRESULT, "SetClientProperties", (["in"], POINTER(AudioClientProperties), "pProperties")),
        COMMETHOD([], HRESULT, "GetBufferSizeLimits",
                  (["in"], POINTER(WAVEFORMATEX), "pFormat"),
                  (["in"], wt.BOOL, "bEventDriven"),
                  (["out"], POINTER(c_int64), "phnsMinBufferDuration"),
                  (["out"], POINTER(c_int64), "phnsMaxBufferDuration")),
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


class _EventCapture:
    """IAudioClient 를 이벤트 방식으로 읽어 on_audio(16 kHz mono float32, 세션 시각) 으로 넘긴다.
    _open() 이 초기화된 (IAudioClient, 표본율, 채널 수) 를 돌려준다."""

    _what = "소리 캡처"

    def __init__(self, on_audio: Callable[[np.ndarray, float], None], clock: Callable[[], float],
                 on_status: Callable[[str], None] | None = None):
        self.on_audio = on_audio
        self.clock = clock
        self.on_status = on_status or (lambda s: None)
        self.device_name = ""
        self.paused = False
        self._stop = threading.Event()
        self._started = threading.Event()
        self._error: Exception | None = None
        self._t: threading.Thread | None = None

    @property
    def alive(self) -> bool:
        """받는 중인가. 장치가 사라지면(이어폰 연결, 해제로 장치가 바뀌는 등) 읽기가 오류로 끝나 False 가 된다."""
        return self._t is not None and self._t.is_alive() and self._error is None

    def _open(self) -> tuple[IAudioClient, int, int]:
        raise NotImplementedError

    def start(self) -> None:
        self._stop.clear()
        self._t = threading.Thread(target=self._run, name=type(self).__name__, daemon=True)
        self._t.start()
        if not self._started.wait(6.0):
            raise TimeoutError(f"{self._what} 시작 시간 초과")
        if self._error is not None:
            raise self._error

    def _run(self) -> None:
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        event = None
        client = None
        try:
            client, rate, ch = self._open()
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
            self.on_status(f"{self._what} 오류: {e}")
        finally:
            if event:
                _kernel32.CloseHandle(event)
            client = None
            comtypes.CoUninitialize()

    def stop(self) -> None:
        self._stop.set()
        if self._t is not None:
            self._t.join(timeout=2.0)


def _initialize(make: Callable[[], IAudioClient], flags: int) -> tuple[IAudioClient, int, int]:
    """16 kHz mono 16-bit 로 바로 받는다 (Windows 가 변환). 안 되면 48 kHz / 44.1 kHz 로.
    make() 는 새 클라이언트를 만든다: 초기화에 실패한 클라이언트는 다시 초기화할 수 없다."""
    last_err = None
    for rate, ch in ((SR, 1), (48000, 1), (48000, 2), (44100, 2)):
        client = make()
        fmt = WAVEFORMATEX(WAVE_FORMAT_PCM, ch, rate, rate * ch * 2, ch * 2, 16, 0)
        try:
            client.Initialize(AUDCLNT_SHAREMODE_SHARED, flags | AUDCLNT_STREAMFLAGS_EVENTCALLBACK
                              | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                              2_000_000, 0, byref(fmt), None)
            return client, rate, ch
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise OSError(f"오디오 형식 설정 실패: {last_err}")


class ProcessLoopbackCapture(_EventCapture):
    """프로세스 루프백 캡처.

    pid: 대상 프로세스(트리의 루트). exclude=True 면 그 프로세스 트리를 '제외한' 전체 소리.
    """

    _what = "앱 소리 캡처"

    def __init__(self, pid: int, exclude: bool, on_audio: Callable[[np.ndarray, float], None],
                 clock: Callable[[], float], label: str = "", on_status: Callable[[str], None] | None = None):
        super().__init__(on_audio, clock, on_status)
        self.pid = pid
        self.exclude = exclude
        self.device_name = label or (f"PC 전체 소리 (PID {pid} 제외)" if exclude else f"PID {pid}")

    def _open(self) -> tuple[IAudioClient, int, int]:
        mode = (PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE if self.exclude
                else PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE)
        return _initialize(lambda: _activate(self.pid, mode), AUDCLNT_STREAMFLAGS_LOOPBACK)


def _prop(store, key: tuple[str, int]):
    """장치 속성 하나 (없거나 못 읽으면 None)."""
    from pycaw.api.mmdeviceapi import PROPERTYKEY

    pk = PROPERTYKEY()
    pk.fmtid = GUID(key[0])
    pk.pid = key[1]
    try:
        v = store.GetValue(pk)
        out = v.GetValue()
        v.clear()
    except Exception:  # noqa: BLE001
        return None
    return None if isinstance(out, str) and out.endswith(":?") else out


class RawMicCapture(_EventCapture):
    """Windows 기본 마이크를 소리 보정 없이(원음) 받는다.

    노트북 마이크는 Windows, 제조사의 보정(잡음 제거, 목소리 집중, 빔포밍, 자동 음량)을 거친다. 카페 녹음은 바닥 소음이
    -60 dB 로 지나치게 조용했다: 잡음을 깎으며 목소리 특징도 깎여, 두 사람의 목소리 유사도가 0.28 / 0.34 로 거의 같게
    나왔다 (깨끗한 소리에서는 같은 사람 0.6~0.8). 원음은 잡음이 그대로 들어오지만 목소리는 덜 뭉개진다.

    raw=False 이거나 장치가 원음을 지원하지 않으면 보정된 소리로 받는다 (self.raw 로 확인)."""

    _what = "마이크 캡처"

    def __init__(self, on_audio: Callable[[np.ndarray, float], None], clock: Callable[[], float],
                 on_status: Callable[[str], None] | None = None, raw: bool = True):
        super().__init__(on_audio, clock, on_status)
        self.want_raw = raw
        self.raw = False

    def _open(self) -> tuple[IAudioClient, int, int]:
        from pycaw.api.mmdeviceapi import IMMDeviceEnumerator

        enum = comtypes.CoCreateInstance(CLSID_MMDeviceEnumerator, IMMDeviceEnumerator, comtypes.CLSCTX_INPROC_SERVER)
        dev = enum.GetDefaultAudioEndpoint(E_CAPTURE, E_CONSOLE)
        store = dev.OpenPropertyStore(0)  # STGM_READ
        name = _prop(store, PKEY_DEVICE_FRIENDLY_NAME) or "마이크"
        supported = _prop(store, PKEY_RAW_PROCESSING_SUPPORTED)  # True / False / None(알리지 않음: 시도해 본다)

        def make(raw: bool) -> IAudioClient2:
            client = dev.Activate(byref(IAudioClient2._iid_), CLSCTX_ALL, None).QueryInterface(IAudioClient2)
            if raw:
                props = AudioClientProperties(ctypes.sizeof(AudioClientProperties), 0, 0, AUDCLNT_STREAMOPTIONS_RAW)
                client.SetClientProperties(byref(props))
            return client

        last_err: Exception | None = None
        for raw in ([True, False] if self.want_raw and supported is not False else [False]):
            try:
                opened = _initialize(lambda: make(raw), 0)
            except Exception as e:  # noqa: BLE001
                last_err = e
                continue
            self.raw = raw
            self.device_name = name
            if self.want_raw and not raw:
                self.on_status(f"마이크: {name} — 원음을 지원하지 않아 Windows 보정을 거친 소리로 받습니다")
            else:
                self.on_status(f"마이크: {name}" + (" (원음, Windows 소리 보정 없이)" if raw else ""))
            return opened
        raise OSError(f"마이크를 열 수 없습니다: {last_err}")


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


# 다른 앱 안에 들어가 소리를 내는 도우미 프로세스 (새 Teams, Outlook 등의 WebView2)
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
    """소리를 내고 있거나(오디오 세션) 잘 알려진 회의, 브라우저 앱 목록. [{name, exe, pid, active}]"""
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


# ---------------------------------------------------------------------- 장치 루프백
# 앱 단위(프로세스 루프백)로는 소리가 잡히지 않는 앱. 새 Teams(26304 빌드, 2026-12 실측)는 회의 소리가
# INCLUDE(팀즈 트리), EXCLUDE(PC 전체) 어느 쪽에도 들어오지 않고 -90 dB(1비트) 빈 소리만 왔다.
# 같은 순간 그 출력 장치의 일반 루프백에는 말소리가 -4 dB 로 들어왔다. 그래서 이 앱들은 '앱이 소리를 내는 장치'를 통째로 받는다.
NO_PROCESS_LOOPBACK = {"ms-teams.exe"}


class EndpointLoopbackCapture(_EventCapture):
    """출력 장치 하나로 나가는 소리 전체 (일반 WASAPI 루프백). device_id 가 없으면 Windows 기본 출력 장치."""

    _what = "장치 소리 캡처"

    def __init__(self, device_id: str | None, on_audio: Callable[[np.ndarray, float], None],
                 clock: Callable[[], float], label: str = "", on_status: Callable[[str], None] | None = None):
        super().__init__(on_audio, clock, on_status)
        self.device_id = device_id
        self.device_name = label or "기본 출력 장치 소리"

    def _open(self) -> tuple[IAudioClient, int, int]:
        from pycaw.api.mmdeviceapi import IMMDeviceEnumerator

        enum = comtypes.CoCreateInstance(CLSID_MMDeviceEnumerator, IMMDeviceEnumerator, comtypes.CLSCTX_INPROC_SERVER)
        dev = enum.GetDevice(self.device_id) if self.device_id else enum.GetDefaultAudioEndpoint(0, E_CONSOLE)
        return _initialize(lambda: dev.Activate(byref(IAudioClient._iid_), CLSCTX_ALL, None).QueryInterface(IAudioClient),
                           AUDCLNT_STREAMFLAGS_LOOPBACK)


def _app_session_state(dev, root_pid: int) -> int | None:
    """출력 장치 dev 에 있는 root_pid 트리(예: ms-teams.exe 와 그 하위)의 오디오 세션 상태 (1 = 소리 내는 중). 없으면 None."""
    import psutil
    from pycaw.api.audiopolicy import IAudioSessionControl2, IAudioSessionManager2

    mgr = dev.Activate(IAudioSessionManager2._iid_, CLSCTX_ALL, None).QueryInterface(IAudioSessionManager2)
    sessions = mgr.GetSessionEnumerator()
    best = None
    for k in range(sessions.GetCount()):
        ctl = sessions.GetSession(k).QueryInterface(IAudioSessionControl2)
        pid = ctl.GetProcessId()
        if not pid:
            continue
        try:
            if pid != root_pid and root_process(pid).pid != root_pid:
                continue
        except psutil.Error:
            continue
        state = 1 if ctl.GetState() == 1 else 0  # 0 쉼, 1 소리 내는 중, 2 끝남
        best = state if best is None else max(best, state)
    return best


def app_output_device(root_pid: int, active_only: bool = False):
    """앱이 소리를 내고 있는 출력 장치 (id, 이름). 소리 내는 중인 세션이 있는 장치를 먼저, 없으면 기본 출력 장치.

    active_only 면 소리 내는 중인 세션이 있는 장치만 보고, 없으면 None."""
    from pycaw.pycaw import AudioUtilities

    en = AudioUtilities.GetDeviceEnumerator()
    coll = en.EnumAudioEndpoints(0, 1)  # eRender, DEVICE_STATE_ACTIVE
    found: tuple[str | None, str] | None = None
    for i in range(coll.GetCount()):
        dev = coll.Item(i)
        state = _app_session_state(dev, root_pid)
        if state is None:
            continue
        item = (dev.GetId(), _prop(dev.OpenPropertyStore(0), PKEY_DEVICE_FRIENDLY_NAME) or "출력 장치")
        if state == 1:
            return item
        found = found or item
    if active_only:
        return None
    if found:
        return found
    dev = en.GetDefaultAudioEndpoint(0, E_CONSOLE)
    return dev.GetId(), _prop(dev.OpenPropertyStore(0), PKEY_DEVICE_FRIENDLY_NAME) or "기본 출력 장치"


def default_output_device() -> tuple[str, str]:
    """Windows 기본 출력 장치 (id, 이름)."""
    from pycaw.pycaw import AudioUtilities

    dev = AudioUtilities.GetDeviceEnumerator().GetDefaultAudioEndpoint(0, E_CONSOLE)
    return dev.GetId(), _prop(dev.OpenPropertyStore(0), PKEY_DEVICE_FRIENDLY_NAME) or "기본 출력 장치"
