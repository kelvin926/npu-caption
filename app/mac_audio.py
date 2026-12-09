"""macOS 의 PC 소리 받기: ScreenCaptureKit (macOS 13 이상) 으로 화면 대신 시스템 소리만 받는다.

- Zoom, Teams, 브라우저 등 모든 앱의 소리가 섞여 들어오고, 이 프로그램이 내는 소리(녹음 재생)는 뺀다
  (excludesCurrentProcessAudio). 출력 장치(스피커, 에어팟)를 바꿔도 그대로 이어진다.
- 처음 한 번 macOS 가 '화면 및 시스템 오디오 녹음' 권한을 묻는다. 허용한 뒤 프로그램을 다시 켜야 한다
  (시스템 설정 > 개인정보 보호 및 보안 > 화면 및 시스템 오디오 녹음 에서 Live Translator 를 켠다).
- 화면은 2x2 픽셀, 초당 1장으로만 받고 버린다 (소리만 쓰지만 ScreenCaptureKit 은 화면 흐름도 만든다).

필요한 패키지: pyobjc-framework-ScreenCaptureKit, pyobjc-framework-CoreMedia, pyobjc-framework-libdispatch
(requirements.txt 가 macOS 에서만 설치한다).
"""
from __future__ import annotations

import threading
from typing import Callable

import numpy as np
import soxr

SR = 16000
_RATE = 48000  # ScreenCaptureKit 에 달라는 표본율 (받은 뒤 16 kHz 로 바꾼다)

PERMISSION_HINT = ("macOS 의 '화면 및 시스템 오디오 녹음' 권한이 필요합니다. 시스템 설정 > 개인정보 보호 및 보안 > "
                   "화면 및 시스템 오디오 녹음 에서 Live Translator 를 켠 뒤 프로그램을 다시 켜세요")


def _frameworks():
    import CoreMedia
    import objc
    import ScreenCaptureKit
    from Foundation import NSObject

    return objc, NSObject, ScreenCaptureKit, CoreMedia


def sample_buffer_pcm(sbuf) -> tuple[np.ndarray, float]:
    """CMSampleBuffer 의 소리를 (첫 채널 float32 배열, 표본율) 로. 형식을 모르면 설정한 값(48 kHz)으로 본다."""
    _, _, _, CM = _frameworks()
    n = int(CM.CMSampleBufferGetNumSamples(sbuf))
    bb = CM.CMSampleBufferGetDataBuffer(sbuf)
    if bb is None or n <= 0:
        return np.zeros(0, np.float32), _RATE
    data = block_buffer_bytes(bb)
    x = np.frombuffer(data, np.float32)
    rate = float(_RATE)
    try:
        fmt = CM.CMSampleBufferGetFormatDescription(sbuf)
        asbd = CM.CMAudioFormatDescriptionGetStreamBasicDescription(fmt)
        if asbd is not None and getattr(asbd, "mSampleRate", 0):
            rate = float(asbd.mSampleRate)
    except Exception:  # noqa: BLE001
        pass
    if x.size > n:  # 여러 채널이 채널별로 이어 붙은 형식(planar): 첫 채널만
        x = x[:n]
    return x.astype(np.float32, copy=True), rate


def block_buffer_bytes(bb) -> bytes:
    """CMBlockBuffer 의 내용을 bytes 로 (pyobjc 판에 따라 받는 방법이 달라 둘 다 시도)."""
    _, _, _, CM = _frameworks()
    length = int(CM.CMBlockBufferGetDataLength(bb))
    if length <= 0:
        return b""
    try:
        res = CM.CMBlockBufferCopyDataBytes(bb, 0, length, None)
        status, data = (res if isinstance(res, tuple) else (0, res))
        if status == 0 and data is not None:
            return bytes(data)
    except TypeError:
        pass
    buf = bytearray(length)
    res = CM.CMBlockBufferCopyDataBytes(bb, 0, length, buf)
    status = res[0] if isinstance(res, tuple) else res
    if status != 0:
        raise RuntimeError(f"CMBlockBufferCopyDataBytes 실패 ({status})")
    return bytes(buf)


_Sink = None


def _sink_class():
    """ScreenCaptureKit 이 소리를 넘겨줄 Objective-C 객체의 클래스 (한 번만 만든다)."""
    global _Sink
    if _Sink is not None:
        return _Sink
    objc, NSObject, SC, _ = _frameworks()

    class LiveTranslatorAudioSink(NSObject, protocols=[objc.protocolNamed("SCStreamOutput"),
                                                       objc.protocolNamed("SCStreamDelegate")]):
        def initWithOwner_(self, owner):
            self = objc.super(LiveTranslatorAudioSink, self).init()
            if self is None:
                return None
            self.owner = owner
            return self

        def stream_didOutputSampleBuffer_ofType_(self, stream, sbuf, kind):
            if kind == SC.SCStreamOutputTypeAudio:
                self.owner._on_buffer(sbuf)

        def stream_didStopWithError_(self, stream, error):
            self.owner._on_stopped(error)

    _Sink = LiveTranslatorAudioSink
    return _Sink


def _wait(fn, timeout: float = 10.0):
    """완료 처리기(completion handler)를 받는 함수를 불러 결과를 기다린다."""
    done = threading.Event()
    box: list = []

    def handler(*args):
        box.extend(args)
        done.set()

    fn(handler)
    if not done.wait(timeout):
        raise TimeoutError("macOS 가 응답하지 않습니다")
    return box


class ScreenAudioCapture:
    """ScreenCaptureKit 으로 PC 전체 소리(이 프로그램 제외)를 받는다."""

    excludes_self = True

    def __init__(self, on_audio: Callable[[np.ndarray, float], None], clock: Callable[[], float],
                 on_status: Callable[[str], None] | None = None):
        self.on_audio = on_audio
        self.clock = clock
        self.on_status = on_status or (lambda s: None)
        self.paused = False
        self.device_name = "PC 전체 소리"
        self._stream = None
        self._sink = None
        self._queue = None
        self._running = False
        self._rs: soxr.ResampleStream | None = None
        self._rate = 0.0

    @property
    def alive(self) -> bool:
        return self._running

    def start(self) -> None:
        objc, NSObject, SC, CM = _frameworks()
        content, error = (_wait(SC.SCShareableContent.getShareableContentWithCompletionHandler_) + [None, None])[:2]
        if error is not None or content is None or not content.displays():
            raise PermissionError(PERMISSION_HINT + (f" ({error.localizedDescription()})" if error is not None else ""))
        display = content.displays()[0]
        filt = SC.SCContentFilter.alloc().initWithDisplay_excludingWindows_(display, [])
        conf = SC.SCStreamConfiguration.alloc().init()
        conf.setCapturesAudio_(True)
        conf.setExcludesCurrentProcessAudio_(True)
        conf.setSampleRate_(_RATE)
        conf.setChannelCount_(1)
        conf.setWidth_(2)
        conf.setHeight_(2)
        conf.setShowsCursor_(False)
        conf.setMinimumFrameInterval_(CM.CMTimeMake(1, 1))
        self._sink = _sink_class().alloc().initWithOwner_(self)
        self._stream = SC.SCStream.alloc().initWithFilter_configuration_delegate_(filt, conf, self._sink)
        try:
            from libdispatch import dispatch_queue_create

            self._queue = dispatch_queue_create(b"live-translator.audio", None)
        except Exception:  # noqa: BLE001
            self._queue = None
        for kind in (SC.SCStreamOutputTypeAudio, SC.SCStreamOutputTypeScreen):
            res = self._stream.addStreamOutput_type_sampleHandlerQueue_error_(self._sink, kind, self._queue, None)
            ok, err = res if isinstance(res, tuple) else (res, None)
            if not ok:
                raise RuntimeError(f"ScreenCaptureKit 출력을 붙이지 못했습니다: {err}")
        (err,) = (_wait(self._stream.startCaptureWithCompletionHandler_) + [None])[:1]
        if err is not None:
            raise PermissionError(f"{PERMISSION_HINT} ({err.localizedDescription()})")
        self._running = True
        self.on_status("소리 입력: PC 전체 소리 (macOS)")

    def _on_buffer(self, sbuf) -> None:
        try:
            x, rate = sample_buffer_pcm(sbuf)
            if self.paused or x.size == 0:
                return
            if rate != self._rate or self._rs is None:
                self._rate = rate
                self._rs = None if int(rate) == SR else soxr.ResampleStream(rate, SR, 1, dtype="float32")
            y = x if self._rs is None else self._rs.resample_chunk(x)
            if y.size:
                self.on_audio(y, self.clock())
        except Exception as e:  # noqa: BLE001  한 조각이 잘못돼도 받기는 이어 간다
            self.on_status(f"소리 조각을 읽지 못했습니다: {e}")

    def _on_stopped(self, error) -> None:
        self._running = False
        self.on_status(f"macOS 가 소리 받기를 멈췄습니다: {error.localizedDescription() if error is not None else ''}")

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        self._running = False
        if stream is not None:
            try:
                _wait(stream.stopCaptureWithCompletionHandler_, 3.0)
            except Exception:  # noqa: BLE001
                pass


def selftest() -> str:
    """CI 용: 프레임워크를 불러오고, CMBlockBuffer 에서 소리 바이트를 읽는 길을 확인한다 (권한 없이 되는 부분만)."""
    objc, NSObject, SC, CM = _frameworks()
    _sink_class()
    want = np.arange(480, dtype=np.float32).tobytes()
    n = len(want)
    res = CM.CMBlockBufferCreateWithMemoryBlock(None, None, n, None, None, 0, n, 1, None)  # 1: 지금 메모리를 잡는다
    status, bb = res if isinstance(res, tuple) else (0, res)
    if status != 0 or bb is None:
        raise RuntimeError(f"CMBlockBufferCreateWithMemoryBlock {status}")
    rc = CM.CMBlockBufferReplaceDataBytes(want, bb, 0, n)
    if (rc[0] if isinstance(rc, tuple) else rc) != 0:
        raise RuntimeError(f"CMBlockBufferReplaceDataBytes {rc}")
    got = block_buffer_bytes(bb)
    if got != want:
        raise RuntimeError("CMBlockBuffer 에서 읽은 바이트가 다릅니다")
    conf = SC.SCStreamConfiguration.alloc().init()
    conf.setCapturesAudio_(True)
    conf.setExcludesCurrentProcessAudio_(True)
    conf.setSampleRate_(_RATE)
    conf.setChannelCount_(1)
    return f"ok: ScreenCaptureKit, CoreMedia ({n} bytes)"
