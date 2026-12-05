"""소리 → 문장 분할 → 음성 인식 → 번역 을 스레드로 묶는 파이프라인.

입력은 여러 개일 수 있다: "other"(PC 소리 = 상대) 와 "me"(내 마이크).
UI 와는 콜백(Events)으로만 연결되므로, 화면 없이(콘솔) 실행하거나 테스트하기 쉽다.
"""
from __future__ import annotations

import difflib
import queue
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import VAD_PATH, Config
from .vad import IdAllocator, Segment, Segmenter, SileroVAD

_HANGUL = re.compile(r"[가-힣]")
_TERMINAL = tuple(".?!。？！…\"'”’)")
_FRAGMENT_MAX_CHARS = 48  # 이보다 짧고 문장부호로 끝나지 않으면 '조각'으로 보고 다음 문장과 합친다
_FRAGMENT_WAIT_S = 1.2  # 조각 뒤에 이 시간 안에 말이 이어지지 않으면 조각만 번역
_FRAGMENT_MAX_HOLD_S = 8.0
_ECHO_WINDOW_S = 4.0  # 마이크 문장이 이 시간 안의 PC 소리 문장과 거의 같으면 스피커 소리가 마이크로 들어간 것
_ECHO_SIMILARITY = 0.6
_MT_MERGE_MAX_CHARS = 420  # 번역이 밀렸을 때 대기 중인 문장들을 이 길이까지 합쳐 한 번에 번역
_PARTIAL_GAP_WHILE_MT_S = 3.0  # 번역 중에는 중간 결과(NPU 를 같이 씀)를 이보다 자주 하지 않는다


def looks_korean(text: str, lang: str) -> bool:
    if lang == "ko":
        return True
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and len(_HANGUL.findall(text)) / len(letters) > 0.5


def is_fragment(text: str) -> bool:
    t = text.strip()
    return len(t) < _FRAGMENT_MAX_CHARS and not t.endswith(_TERMINAL)


def _similar(a: str, b: str) -> float:
    a = re.sub(r"\W+", " ", a.lower()).strip()
    b = re.sub(r"\W+", " ", b.lower()).strip()
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


@dataclass
class Events:
    """파이프라인이 UI 에 알려 주는 일들. 모두 작업 스레드에서 호출된다."""

    status: Callable[[str], None] = lambda msg: None
    ready: Callable[[], None] = lambda: None
    error: Callable[[str], None] = lambda msg: None
    # seg_id, 원문, 세션 시각, 화자("other"/"me")
    partial: Callable[[int, str, float, str], None] = lambda i, t, ts, sp: None
    # seg_id, 원문, 언어, 시작, 끝, 화자, 번역 예정 여부 (원문이 "" 이면 그 문장은 버려짐)
    final: Callable[[int, str, str, float, float, str, bool], None] = lambda i, t, lang, a, b, sp, tr: None
    # seg_id, 번역문, 완료 여부 (스트리밍 중에는 False 로 여러 번 호출됨)
    translation: Callable[[int, str, bool], None] = lambda i, t, done: None
    # 짧은 조각 문장들(앞 id 들)이 뒤 문장(id)과 합쳐져 한 번에 번역됨
    merged: Callable[[list, int], None] = lambda ids, into: None
    # 지연 상황: (인식 대기, 번역 대기, 최근 인식 초, 최근 번역 초)
    stats: Callable[[int, int, float, float], None] = lambda a, b, c, d: None


@dataclass
class _MTJob:
    seg_ids: list[int]
    text: str
    speaker: str = "other"


class Pipeline:
    def __init__(self, cfg: Config, events: Events, glossary=None):
        self.cfg = cfg
        self.ev = events
        self.glossary = glossary
        self._audio_q: queue.Queue[tuple[str, np.ndarray, float]] = queue.Queue()
        self._stt_q: queue.Queue[Segment] = queue.Queue()
        self._mt_q: queue.Queue[_MTJob] = queue.Queue()
        self._partial_lock = threading.Lock()
        self._partials: dict[str, Segment] = {}  # 입력별 최신 중간 결과 하나씩
        self._stt_wake = threading.Event()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._context: list[tuple[str, str]] = []  # 번역이 끝난 (원문, 번역) — 번역 맥락
        self._pending: list[tuple[int, str]] = []  # 번역을 미뤄 둔 짧은 조각들
        self._pending_since = 0.0
        self._pending_speaker = "other"
        self._recent_other: list[tuple[float, float, str]] = []  # 에코 판정용 PC 소리 문장
        self._last_stt = 0.0
        self._last_mt = 0.0
        self._busy_stt = False
        self._busy_mt = False
        self._last_partial_at: dict[str, float] = {}
        self.stt = None
        self.translator = None
        self.segmenters: dict[str, Segmenter] = {}
        self._ids = IdAllocator()
        self._t0 = time.monotonic()
        self.sources: dict[str, object] = {}
        self.recorder = None  # session.Recorder (있으면 들어오는 소리를 모두 녹음)
        self.suppress: set[str] = set()  # 잠시 무시할 입력 (예: 재생 중 기본 루프백)
        self.paused = False

    # ------------------------------------------------------------------ 시계
    def clock(self) -> float:
        """세션 시작 기준 경과 초 (메모 타임스탬프·녹음 위치와 공통)."""
        return time.monotonic() - self._t0

    def reset_clock(self) -> None:
        self._t0 = time.monotonic()

    # ------------------------------------------------------------------ 로딩
    def load_models(self) -> None:
        """시간이 오래 걸린다 (첫 실행 시 NPU 컴파일). 백그라운드 스레드에서 호출할 것."""
        from .stt import SpeechRecognizer

        first = ", 첫 실행은 10분 가까이 걸릴 수 있음" if self.cfg.stt_device.upper().startswith("NPU") else ""
        self.ev.status(f"음성 인식 모델 준비 중… ({self.cfg.stt_device}{first})")
        t0 = time.perf_counter()
        self.stt = SpeechRecognizer(self.cfg, self.glossary)
        self.ev.status(f"음성 인식 준비 완료 ({time.perf_counter() - t0:.0f}초)")
        if self.cfg.mt_enabled:
            from .translator import Translator

            self.ev.status(f"번역 모델 준비 중… ({self.cfg.mt_device}, 첫 실행은 몇 분 걸릴 수 있음)")
            t0 = time.perf_counter()
            self.translator = Translator(self.cfg, self.glossary)
            self.ev.status(f"번역 준비 완료 ({time.perf_counter() - t0:.0f}초)")

    def _make_segmenter(self, speaker: str) -> Segmenter:
        return Segmenter(
            SileroVAD(VAD_PATH),
            self._on_segment,
            threshold=self.cfg.vad_threshold,
            min_silence_ms=self.cfg.min_silence_ms,
            min_speech_ms=self.cfg.min_speech_ms,
            max_segment_s=self.cfg.max_segment_s,
            pre_roll_ms=self.cfg.pre_roll_ms,
            partial_interval_s=self.cfg.partial_interval_s,
            speaker=speaker,
            next_id=self._ids,
        )

    # ------------------------------------------------------------------ 시작/정지
    def start_workers(self) -> None:
        self._stop.clear()
        for target, name in ((self._vad_loop, "vad"), (self._stt_loop, "stt"), (self._mt_loop, "mt")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        self.ev.ready()

    def attach_source(self, speaker: str, source) -> None:
        """입력을 붙이고 시작한다. 같은 화자의 이전 입력은 멈춘다."""
        old = self.sources.get(speaker)
        if old is not None:
            try:
                old.stop()
            except Exception:
                pass
        if speaker not in self.segmenters:
            self.segmenters[speaker] = self._make_segmenter(speaker)
        source.paused = self.paused
        source.start()
        self.sources[speaker] = source

    def detach_source(self, speaker: str) -> None:
        src = self.sources.pop(speaker, None)
        if src is not None:
            try:
                src.stop()
            except Exception:
                pass
        self._audio_q.put((speaker, np.zeros(0, np.float32), -1.0))  # 진행 중 문장 마무리

    def reset_session(self) -> int:
        """새 세션 시작 전에 이전 세션의 남은 일을 버린다. 새 세션의 첫 문장 번호를 돌려준다."""
        for q in (self._audio_q, self._stt_q, self._mt_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        with self._partial_lock:
            self._partials.clear()
        self._pending = []
        self._context = []
        self._recent_other = []
        self.segmenters = {}
        return self._ids.peek()

    def stop(self) -> None:
        for sp in list(self.sources):
            self.detach_source(sp)
        self._stop.set()
        self._stt_wake.set()

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        for sp, src in self.sources.items():
            src.paused = paused
            if paused:
                self._audio_q.put((sp, np.zeros(0, np.float32), -1.0))

    def set_language(self, code: str) -> None:
        if self.stt is not None:
            self.stt.set_language(code)

    def feeder(self, speaker: str) -> Callable[[np.ndarray, float], None]:
        """입력 장치가 부를 콜백 (화자별)."""
        def feed(audio: np.ndarray, t_end: float) -> None:
            if speaker in self.suppress:
                return
            if self.recorder is not None:
                self.recorder.add(speaker, audio, t_end)
            self._audio_q.put((speaker, audio, t_end))
        return feed

    def wait_idle(self, timeout: float = 60.0) -> None:
        """테스트용: 쌓인 일이 다 처리될 때까지 기다린다."""
        end = time.time() + timeout
        while time.time() < end:
            if self._audio_q.empty() and self._stt_q.empty() and self._mt_q.empty() and not self._partials \
                    and not self._pending and not self._busy_stt and not self._busy_mt:
                return
            time.sleep(0.1)

    # ------------------------------------------------------------------ VAD 스레드
    def _vad_loop(self) -> None:
        last_audio: dict[str, float] = {}
        while not self._stop.is_set():
            try:
                speaker, audio, t_end = self._audio_q.get(timeout=0.1)
            except queue.Empty:
                # 기본 루프백은 재생이 멈추면 데이터가 아예 안 온다 → 일정 시간 조용하면 문장 마무리
                now = time.monotonic()
                for sp, seg in self.segmenters.items():
                    if seg.triggered and now - last_audio.get(sp, now) > self.cfg.min_silence_ms / 1000:
                        seg.flush()
                continue
            seg = self.segmenters.get(speaker)
            if seg is None:
                seg = self.segmenters[speaker] = self._make_segmenter(speaker)
            if t_end < 0:
                seg.flush()
                continue
            last_audio[speaker] = time.monotonic()
            try:
                seg.feed(audio, t_end)
            except Exception as e:  # noqa: BLE001
                self.ev.error(f"VAD 오류: {e}")

    def _on_segment(self, seg: Segment) -> None:
        if seg.final:
            with self._partial_lock:
                p = self._partials.get(seg.speaker)
                if p is not None and p.seg_id == seg.seg_id:
                    del self._partials[seg.speaker]
            if seg.dropped:
                self.ev.final(seg.seg_id, "", "", seg.t_start, seg.t_end, seg.speaker, False)
            else:
                self._stt_q.put(seg)
        else:
            with self._partial_lock:
                self._partials[seg.speaker] = seg  # 중간 결과는 입력별 최신 것 하나만 유지
        self._stt_wake.set()

    # ------------------------------------------------------------------ 인식 스레드
    def _stt_loop(self) -> None:
        while not self._stop.is_set():
            self._stt_wake.wait(timeout=0.2)
            self._stt_wake.clear()
            self._check_pending()
            while not self._stop.is_set():
                # 완료된 문장이 항상 우선, 남는 시간에만 중간 결과 처리
                try:
                    seg = self._stt_q.get_nowait()
                except queue.Empty:
                    seg = self._take_partial()
                    if seg is None:
                        break
                self._busy_stt = True
                try:
                    self._transcribe(seg)
                except Exception as e:  # noqa: BLE001
                    self.ev.error(f"음성 인식 오류: {e}")
                finally:
                    self._busy_stt = False
                self._check_pending()

    def _take_partial(self) -> Segment | None:
        """중간 결과는 인식기가 쉬고 있을 때만, 그리고 너무 자주 하지 않도록 (NPU 를 번역과 나눠 쓰므로)."""
        now = time.monotonic()
        min_gap = max(self.cfg.partial_interval_s, self._last_stt * 1.5)
        if self.translation_busy():
            min_gap = max(min_gap, _PARTIAL_GAP_WHILE_MT_S)  # 번역이 NPU 를 쓰는 중: 번역이 밀리지 않게 양보
        with self._partial_lock:
            for sp in sorted(self._partials, key=lambda s: s != "other"):
                if now - self._last_partial_at.get(sp, 0) >= min_gap:
                    self._last_partial_at[sp] = now
                    return self._partials.pop(sp)
        return None

    def _transcribe(self, seg: Segment) -> None:
        r = self.stt.transcribe(seg.audio)
        if seg.final:
            self._last_stt = r.seconds
        self.ev.stats(self._stt_q.qsize(), self._mt_q.qsize(), self._last_stt, self._last_mt)
        if not seg.final:
            if r.text:
                self.ev.partial(seg.seg_id, r.text, seg.t_start, seg.speaker)
            return
        text = r.text
        if text and seg.speaker == "me" and self._is_echo(text, seg.t_start, seg.t_end):
            text = ""  # 스피커 소리가 마이크로 다시 들어온 것
        if text and seg.speaker == "other":
            self._recent_other.append((seg.t_start, seg.t_end, text))
            self._recent_other = [x for x in self._recent_other if x[1] > seg.t_end - 30]
        will_translate = bool(
            text and self.translator is not None and not looks_korean(text, r.language)
            and (seg.speaker != "me" or self.cfg.mic_translate)
        )
        self.ev.final(seg.seg_id, text, r.language, seg.t_start, seg.t_end, seg.speaker, will_translate)
        if not text:
            return
        if will_translate:
            if self._pending and self._pending_speaker != seg.speaker:
                self._submit_pending()  # 다른 사람 말과는 합치지 않는다
            self._pending.append((seg.seg_id, text))
            self._pending_speaker = seg.speaker
            if len(self._pending) == 1:
                self._pending_since = time.monotonic()
            combined = " ".join(t for _, t in self._pending)
            if not is_fragment(combined):
                self._submit_pending()
        else:
            self._submit_pending()  # 한국어 문장이 끼면 미뤄 둔 조각은 바로 번역

    def _is_echo(self, text: str, t0: float, t1: float) -> bool:
        for a, b, other in self._recent_other:
            if b >= t0 - _ECHO_WINDOW_S and a <= t1 + _ECHO_WINDOW_S and _similar(text, other) >= _ECHO_SIMILARITY:
                return True
        return False

    def _submit_pending(self) -> None:
        if not self._pending:
            return
        ids = [i for i, _ in self._pending]
        text = " ".join(t for _, t in self._pending)
        self._pending = []
        self._mt_q.put(_MTJob(ids, text, self._pending_speaker))

    def translation_busy(self) -> bool:
        """번역 중이거나 번역할 문장이 기다리는 중 (요약·중간 결과가 양보할 때 본다)."""
        return self._busy_mt or not self._mt_q.empty()

    def summary_should_wait(self) -> bool:
        """요약(SummaryWorker)이 잠시 멈춰야 하는가: 번역 중이거나, 같은 장치에서 음성 인식 중일 때."""
        if self.translation_busy():
            return True
        same_device = self.cfg.stt_device.upper() == self.cfg.summary_device.upper()
        return same_device and (self._busy_stt or not self._stt_q.empty())

    def _take_backlog(self, job: _MTJob) -> _MTJob:
        """번역이 밀려 대기 중인 문장이 있으면 (같은 화자끼리, 적당한 길이까지) 합쳐 한 번에 번역한다.

        번역 한 번마다 지시문·용어집·앞 문장 맥락을 다시 읽는 시간이 들어서, 하나씩 하면
        말이 빠른 영상·강의에서 번역이 점점 더 뒤처진다.
        """
        while len(job.text) < _MT_MERGE_MAX_CHARS:
            with self._mt_q.mutex:
                if not self._mt_q.queue:
                    break
                nxt = self._mt_q.queue[0]
                if nxt.speaker != job.speaker or len(job.text) + len(nxt.text) + 1 > _MT_MERGE_MAX_CHARS:
                    break
                self._mt_q.queue.popleft()
            job = _MTJob(job.seg_ids + nxt.seg_ids, job.text + " " + nxt.text, job.speaker)
        return job

    def _check_pending(self) -> None:
        """조각을 너무 오래 붙잡고 있지 않도록: 말이 이어지지 않거나 오래되면 그대로 번역."""
        if not self._pending:
            return
        waited = time.monotonic() - self._pending_since
        speaking = any(s.triggered for s in self.segmenters.values()) or not self._stt_q.empty()
        if (waited > _FRAGMENT_WAIT_S and not speaking) or waited > _FRAGMENT_MAX_HOLD_S:
            self._submit_pending()

    # ------------------------------------------------------------------ 번역 스레드
    def _mt_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._mt_q.get(timeout=0.2)
            except queue.Empty:
                continue
            self._busy_mt = True
            try:
                job = self._take_backlog(job)
                target_id = job.seg_ids[-1]
                if len(job.seg_ids) > 1:
                    self.ev.merged(job.seg_ids[:-1], target_id)
                # 번역은 한 줄로 차례대로 하므로, 지금까지 끝난 앞 문장 번역들이 곧 맥락이다
                n = self.cfg.mt_context_segments
                ctx = list(self._context[-n:]) if n > 0 else []
                text, dt = self.translator.translate(
                    job.text, ctx, on_partial=lambda t, i=target_id: self.ev.translation(i, t, False)
                )
                self._last_mt = dt
                if text:
                    self._context.append((job.text, text))
                    self._context = self._context[-20:]
                self.ev.translation(target_id, text, True)
                self.ev.stats(self._stt_q.qsize(), self._mt_q.qsize(), self._last_stt, self._last_mt)
            except Exception as e:  # noqa: BLE001
                self.ev.error(f"번역 오류: {e}")
            finally:
                self._busy_mt = False
