"""소리 → 문장 분할 → 음성 인식 → 번역 을 스레드로 묶는 파이프라인.

입력은 여러 개일 수 있다: "other"(PC 소리 = 상대), "me"(내 마이크), "room"(마이크만: 대면 회의).
"other", "room" 은 문장마다 목소리로 사람을 나눠 화자 번호(1, 2, …; 0 = 모름)를 붙인다 (app/speakers.py).
UI 와는 콜백(Events)으로만 연결되므로, 화면 없이(콘솔) 실행하거나 테스트하기 쉽다.
"""
from __future__ import annotations

import collections
import difflib
import queue
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import VAD_PATH, Config
from .vad import IdAllocator, LevelGate, Segment, Segmenter, SileroVAD, loudness

_HANGUL = re.compile(r"[가-힣]")
# 말하다 0.5초만 쉬어도 음성 인식 단위가 끊겨서 "An overwhelming amount of artificial intelligence" 처럼
# 문장 반쪽이 나온다. 이걸 따로 번역하면 모델이 없는 뒷말을 지어낸다. 그래서 문장이 끝난 데(. ? !)까지만
# 번역하고, 끝나지 않은 꼬리는 다음 말과 합친다.
_SENT_END = re.compile(r"[.?!…。？！]+[\"'”’)\]]*(?=\s|$)")
_CJK = re.compile("[぀-ヿ一-鿿가-힣]")  # 가나, 한자, 한글
_ABBREV = {"mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc", "e.g", "i.e", "u.s", "u.k", "no", "approx"}
_FILLERS = {"um", "umm", "uh", "uhh", "er", "erm", "ah", "hmm", "mm", "mhm", "oh", "so", "well", "like", "and",
            "but", "or", "i", "mean", "you", "know", "okay", "ok", "right"}
# 끝나지 않은 말 뒤로 이 시간 동안 말이 이어지지 않으면 (말을 멈췄으면) 끊긴 그대로 번역한다
_HOLD_WAIT_S = 1.8
# 끝난 문장이라도 짧으면 홀로 번역할 때 주어, 시제를 잘못 짚기 쉽다 ("That would drive me crazy." →
# "그렇게 하면 짜증나실 것 같아요", "Read continuously from morning till night." → "계속 읽으세요").
# 말이 바로 이어지면 다음 문장과 묶어 번역하고, 이만큼 조용하면 그대로 번역한다.
_SHORT_WAIT_S = 0.6
_MIN_UNIT_WORDS = 10
# 아무리 길어도 이 시간(첫 조각부터) 넘게 붙잡지 않는다. 쉼 없이 25초 넘게 이어지는 문장은 드물다.
# 예전에는 8초였는데, 말을 이어 가는 동안 앞의 반쪽 문장("Just the sort of the basic")만 따로 번역해
# 뜻이 끊겼다. 기다리는 동안에는 임시 번역을 띄운다.
_HOLD_MAX_S = 20.0
# 끝나지 않은 말을 이만큼 붙잡고 있으면, 번역이 놀 때 임시 번역을 먼저 띄운다 (다음 조각이 붙으면 다시).
# 문장이 완성되면 전체를 다시 번역해 바꾼다 (자막이 오래 비어 있지 않게).
_DRAFT_AFTER_S = 2.5
_HOLD_MAX_CHARS = 360
# 앞 구간이 끝나고 이 시간 안에 같은 사람이 말을 이으면, 앞 구간 글을 Whisper 프롬프트로 넘겨 이어 받아 적게 한다
_CONTEXT_GAP_S = 1.5
_ECHO_WINDOW_S = 4.0  # 마이크 문장이 이 시간 안의 PC 소리 문장과 거의 같으면 스피커 소리가 마이크로 들어간 것
_ECHO_SIMILARITY = 0.6
_MT_MERGE_MAX_CHARS = 420  # 번역이 밀렸을 때 대기 중인 문장들을 이 길이까지 합쳐 한 번에 번역
# 번역이 인식과 같은 칩(내장 GPU)을 쓰는 중에는 중간 결과를 이보다 자주 하지 않는다 (번역이 밀리지 않게)
_PARTIAL_GAP_WHILE_MT_S = 3.0
# 즉시 번역(cfg.mt_live): 받아 적는 대로 바로 번역을 띄운다. 끝난 문장은 이 단어 수만 넘으면 곧바로 번역하고
# (더 짧으면 0.6초 기다려 다음 말과 묶는다), 끝나지 않은 말은 임시 번역을 먼저 띄운 뒤 문장이 끝나면 고친다.
_LIVE_MIN_WORDS = 4
_LIVE_HOLD_WAIT_S = 1.2
# NPU(느린 번역)에서 즉시 번역: 끊긴 말의 임시 번역은 이만큼 이어지지 않을 때만 (NPU 를 임시 번역이 붙잡아
# 확정 번역이 늦어지지 않게). 빠른 외장 GPU 는 바로.
_LIVE_DRAFT_AFTER_SLOW_S = 1.2
_MT_FAILS_BEFORE_FALLBACK = 2  # 외장 GPU 번역이 연달아 이만큼 실패하면 NPU 로 바꾸자고 알린다
_FALLBACK_RETRY_S = 20.0  # 그 요청이 받아들여지지 않았으면 이만큼 뒤 다시 알린다
# NPU 에서도 말하는 도중 미리 번역 (번역이 놀 때만, 6단어 이상, 2.5초에 한 번까지)
_SLOW_PREVIEW_MIN_WORDS = 6
_SLOW_PREVIEW_GAP_S = 2.5
DIARIZE_SOURCES = ("other", "room")  # 여러 사람이 섞여 들리는 입력 (내 마이크 'me' 는 한 사람)
_SR = 16000


def _first_line(e: Exception) -> str:
    return (str(e) or type(e).__name__).splitlines()[0][:200]


def looks_korean(text: str, lang: str) -> bool:
    if lang == "ko":
        return True
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and len(_HANGUL.findall(text)) / len(letters) > 0.5


def _real_end(text: str, m: re.Match) -> bool:
    """문장부호가 진짜 문장 끝인가 ("Mr." "U.S." 같은 줄임말의 점, "and..." 처럼 말끝을 흐린 것은 아니다)."""
    mark = m.group(0)
    if "…" in mark or ".." in mark:
        return False  # Whisper 는 말을 잇다 쉰 곳에 "..." 을 찍는다
    if not mark.startswith("."):
        return True
    words = text[:m.start()].split()
    prev = words[-1].lower() if words else ""
    return prev not in _ABBREV and not re.fullmatch(r"[a-z]", prev)


def split_complete(text: str) -> tuple[str, str]:
    """(끝난 문장들, 아직 끝나지 않은 꼬리) 로 나눈다."""
    cut = 0
    for m in _SENT_END.finditer(text):
        if _real_end(text, m):
            cut = m.end()
    return text[:cut].strip(), text[cut:].strip()


def sentence_complete(text: str) -> bool:
    return bool(text.strip()) and not split_complete(text)[1]


def unit_size(text: str) -> int:
    """번역 단위 크기: 띄어 쓰는 언어는 단어 수, 한중일 글자는 두 글자를 한 단어로."""
    return max(len(text.split()), len(_CJK.findall(text)) // 2)


def mark_cut(text: str) -> str:
    """말하다 끊긴 조각임을 번역기에 알린다: 끝의 쉼표 등을 떼고 '…' 를 붙인다."""
    t = text.rstrip()
    if not t or sentence_complete(t) or t.endswith(("…", "...")):
        return t
    return t.rstrip(" ,;:-–—") + "…"


def filler_only(text: str) -> bool:
    """"Um," "So," "I mean," 처럼 군말뿐이라 따로 번역할 게 없는 조각."""
    words = re.findall(r"[a-z']+", text.lower())
    return all(w in _FILLERS for w in words)


_SPEAK_END = re.compile(r"[.?!…。？！][\"'”’)\]]*\s+(?=\S)")  # 끝난 문장 (뒤에 글이 이어짐)
_SPEAK_CLAUSE = re.compile(r"[,，]\s+(?=\S)")
_SPEAK_MARK = re.compile(r"[.?!…。？！,，][\"'”’)\]]*")  # 문장, 마디 끝
_SPEAK_MIN_WORDS = 6  # 통역 소리를 켜면 마침표가 없어도 말을 멈춘 곳에서 번역할 길이
_SPEAK_CLAUSE_CHARS = 20  # 쉼표에서 먼저 읽을 만한 마디 길이 (짧으면 억양이 끊겨 어색하다)
_CJK_ONLY = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def ready_cut(text: str) -> int:
    """흐르는 번역에서 지금 읽어도 될 앞부분의 길이: 끝난 문장들, 없으면 긴 마디 하나. 없으면 0."""
    end = 0
    for m in _SPEAK_END.finditer(text):
        end = m.end()
    if end:
        return end
    for m in _SPEAK_CLAUSE.finditer(text):
        if m.start() >= _SPEAK_CLAUSE_CHARS:
            return m.end()
    return 0


def speakable(text: str, target_language: str) -> bool:
    """흐르는 중에 먼저 읽어도 될 번역인가 (깨진 글자, 다시 번역할 만한 출력은 확정을 기다린다)."""
    if "\ufffd" in text:
        return False
    if target_language == "한국어":
        return bool(_HANGUL.search(text)) and not _CJK_ONLY.search(text)
    return True


def unspoken(prev: str, text: str) -> str:
    """확정 번역에서 아직 읽지 않은 부분 (흐르는 중에 prev 까지 읽었다)."""
    if not prev:
        return text
    if text.startswith(prev):
        return text[len(prev):]
    a, b = " ".join(prev.split()), " ".join(text.split())
    if b.startswith(a):
        return b[len(a):]
    # 확정 번역이 흐르던 것과 조금 달라졌다 (낱말 정리 등): 비슷하면 읽은 문장, 마디 수만큼 건너뛰고 나머지를 읽는다
    if difflib.SequenceMatcher(None, a, b[:len(a) + 8]).ratio() >= 0.6:
        k = len(_SPEAK_MARK.findall(a))
        marks = list(_SPEAK_MARK.finditer(b))
        return b[marks[k - 1].end():] if 0 < k <= len(marks) else ""
    return ""  # 많이 다르면 (다시 번역) 같은 말을 두 번 읽지 않게 건너뛴다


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
    # seg_id, 원문, 언어, 시작, 끝, 입력("other"/"me"/"room"), 번역 예정 여부, 사람 번호(0 = 모름)
    # (원문이 "" 이면 그 문장은 버려짐)
    final: Callable[[int, str, str, float, float, str, bool, int], None] = \
        lambda i, t, lang, a, b, sp, tr, person: None
    # seg_id, 번역문, 완료 여부 (스트리밍 중에는 False 로 여러 번 호출됨)
    translation: Callable[[int, str, bool], None] = lambda i, t, done: None
    # 짧은 조각 문장들(앞 id 들)이 뒤 문장(id)과 합쳐져 한 번에 번역됨
    merged: Callable[[list, int], None] = lambda ids, into: None
    # 지연 상황: (인식 대기, 번역 대기, 최근 인식 초, 최근 번역 초)
    stats: Callable[[int, int, float, float], None] = lambda a, b, c, d: None
    # 번역 엔진이 계속 실패함 (외장 GPU 엔진이 죽는 등): 오류 내용. 화면은 NPU 로 바꿔 이어 간다
    mt_failed: Callable[[str], None] = lambda msg: None


@dataclass
class _MTJob:
    seg_ids: list[int]
    text: str
    speaker: str = "other"
    # 앞 문장에서 넘어온 꼬리만 남아 혼자 번역할 때: 그 번역을 이 문장(id) 번역 뒤에 이어 붙인다
    append_to: int | None = None
    # 끝나지 않은 말을 기다리는 동안 먼저 보여 줄 임시 번역 (확정하지 않고, 맥락, 기록에도 넣지 않는다)
    draft: bool = False
    retried: bool = False  # 엔진이 죽어 실패한 뒤 새 엔진으로 다시 하는 번역
    # 말하는 도중의 중간 결과를 미리 번역 (외장 GPU 는 매번, NPU 는 번역이 놀 때만). draft 와 함께 참
    partial: bool = False
    person: int = 0  # 말한 사람 (다른 사람 말과는 합쳐 번역하지 않는다)

    def target(self) -> int | None:
        return self.seg_ids[-1] if self.seg_ids else self.append_to


class Pipeline:
    def __init__(self, cfg: Config, events: Events, glossary=None):
        self.cfg = cfg
        self.ev = events
        self.glossary = glossary
        # 통역 소리 (app/speech.Interpreter, 고를 때만): 확정 번역을 소리로 이어폰에 (set_speech)
        self.speech = None
        self._voice_meta: dict[int, tuple[str, int, float | None]] = {}  # 문장 id -> (입력, 사람, 목소리 높이)
        self._spoken_tr: dict[int, str] = {}  # 문장 id -> 읽은 번역 (꼬리가 붙으면 붙은 만큼만 더 읽는다)
        # 문장 id -> 상대가 그 말을 한 초 (통역 소리를 상대 말 빠르기에 맞춘다). 합쳐 번역하면 번역 id 로 모은다
        self._src_secs: dict[int, float] = {}
        self._speech_warned = ""
        self._ring: dict[str, collections.deque] = {}  # Gemini Live + 이 PC 목소리: 입력별 최근 소리 (목소리 높이용)
        shown = events.translation
        finals = events.final

        def final(i, text, lang, a, b, sp, tr, person) -> None:
            finals(i, text, lang, a, b, sp, tr, person)
            if text and self.live is not None and self._local_voice() and sp != "me":
                clip = self._ring_audio(sp, a, b)
                self._remember_voice(i, sp, person, clip)
                if clip is not None:
                    self._note_src(i, clip)

        events.final = final

        def translation(i: int, t: str, done: bool) -> None:
            shown(i, t, done)
            if done and t and self.speech is not None:
                self._on_translation_done(i, t)

        events.translation = translation
        self._audio_q: queue.Queue[tuple[str, np.ndarray, float]] = queue.Queue()
        self._stt_q: queue.Queue[Segment] = queue.Queue()
        self._mt_q: queue.Queue[_MTJob] = queue.Queue()
        self._partial_lock = threading.Lock()
        self._partials: dict[str, Segment] = {}  # 입력별 최신 중간 결과 하나씩
        self._stt_wake = threading.Event()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._context: list[tuple[str, str]] = []  # 번역이 끝난 (원문, 번역) — 번역 맥락
        # 번역을 미뤄 둔, 아직 끝나지 않은 말 (id 가 None 이면 앞 문장에서 넘어온 꼬리)
        self._pending: list[tuple[int | None, str]] = []
        self._pending_since = 0.0
        self._pending_last = 0.0
        self._pending_speaker = "other"
        self._pending_person = 0
        self._carry_from: int | None = None  # 꼬리가 원래 들어 있던 문장 id
        self._done_tr: dict[int, str] = {}  # 최근 완료된 번역 (꼬리 번역을 이어 붙일 때)
        self._drafted: tuple[int, ...] = ()  # 임시 번역을 이미 띄운 대기 문장들
        # 입력별 마지막 인식 문장, 끝 시각, 사람 (Whisper 프롬프트용)
        self._stt_ctx: dict[str, tuple[str, float, int]] = {}
        self.mt_paused = False  # 번역만 잠시 멈춤 (받아 적기는 계속)
        self._recent_other: list[tuple[float, float, str]] = []  # 에코 판정용 PC 소리 문장
        self._last_stt = 0.0
        self._last_mt = 0.0
        self._busy_stt = False
        self._busy_mt = False
        self._busy_draft = False
        self._last_partial_at: dict[str, float] = {}
        self._live_partial: dict[str, tuple[int, str]] = {}  # 입력별 지금 말하는 중인 문장 (미리 번역용)
        self._levels: dict[str, tuple[float, float]] = {}  # 입력별 (시각, 마지막 조각 소리 크기 dB)
        self._closed: dict[str, int] = {}  # 입력별 마지막으로 끝난(확정, 버림) 문장 id — 늦게 온 중간 결과 무시
        self._mt_using = None  # 번역 스레드가 지금 쓰는 번역기 (엔진을 바꿀 때 다 쓸 때까지 기다린다)
        self.mt_fell_back = False  # 외장 GPU 를 못 써서 NPU 로 대신 번역하는 중 (설정은 그대로 둠)
        self.summary_device: str | None = None  # 지금 요약이 도는 장치 (화면이 정한다. 없으면 설정 값)
        self._mt_fails = 0
        self._retry_jobs: list[_MTJob] = []  # 외장 GPU 엔진이 죽어 못 한 확정 번역 (새 엔진으로 다시)
        self._last_slow_preview = 0.0
        self._fallback_asked = -1e9
        self.stt = None
        self.translator = None
        # Gemini Live (cloud_live.LiveEngine): 고르면 받아 적기와 번역을 함께 클라우드로 (이 PC 의 모델은 올리지 않는다)
        self.live = None
        self.live_fell_back = False  # Gemini Live 를 못 써서 이 PC 의 엔진으로 대신하는 중 (설정은 그대로 둠)
        self._live_lock = threading.Lock()
        self.diarizer = None  # speakers.Diarizer (사람 구분)
        self._diarizer_tried = False
        self._room_gate = LevelGate()  # 마이크만(대면) 모드: 대화보다 한참 작은 주변 소리 거르기
        self.segmenters: dict[str, Segmenter] = {}
        self._ids = IdAllocator(step=2)  # 둘째 번호는 문장 안에서 사람이 바뀌어 나눌 때 뒤쪽에
        self._t0 = time.monotonic()
        self.sources: dict[str, object] = {}
        self.recorder = None  # session.Recorder (있으면 들어오는 소리를 모두 녹음)
        self.suppress: set[str] = set()  # 잠시 무시할 입력 (예: 재생 중 기본 루프백)
        self.paused = False

    # ------------------------------------------------------------------ 시계
    def clock(self) -> float:
        """세션 시작 기준 경과 초 (메모 타임스탬프, 녹음 위치와 공통)."""
        return time.monotonic() - self._t0

    def reset_clock(self) -> None:
        self._t0 = time.monotonic()

    # ------------------------------------------------------------------ 로딩
    def load_models(self) -> None:
        """시간이 오래 걸린다 (첫 실행 시 NPU 컴파일). 백그라운드 스레드에서 호출할 것."""
        if getattr(self.cfg, "cloud_live", False):
            try:
                self._start_live()
                return
            except Exception as e:  # noqa: BLE001  키, 인터넷, 모델 문제: 이 PC 의 엔진으로
                self.live_fell_back = True
                self.ev.error(f"Gemini Live 에 연결하지 못해 이 PC 에서 받아 적고 번역합니다: {_first_line(e)}")
        self._load_local()

    # ------------------------------------------------------------------ Gemini Live
    def _start_live(self) -> None:
        """Gemini Live 를 연결해 보고 (키, 모델, 인터넷 확인) 소리를 그쪽으로 보내기 시작한다."""
        from .cloud_live import LiveEngine

        self.ev.status("Gemini Live 연결 확인 중…")
        eng = LiveEngine(self.cfg, self.ev, self._ids, self.glossary, mt_paused=lambda: self.mt_paused,
                         on_fail=self._live_failed, audio_out=self._live_audio)
        try:
            eng.check()
        except Exception:
            eng.close()
            raise
        for sp in list(self.sources):  # 이 PC 의 엔진으로 받던 문장은 마무리 (뒤로는 Live 로)
            self._audio_q.put((sp, np.zeros(0, np.float32), -1.0))
        with self._live_lock:
            self.live = eng
        self.live_fell_back = False
        self.ev.status("Gemini Live 준비 완료 (받아 적기와 번역을 함께, 클라우드)")

    def _live_failed(self, msg: str) -> None:
        """Gemini Live 연결이 계속 실패한다 (기록 중): 이 PC 의 엔진으로 바꿔 이어 간다."""
        with self._live_lock:
            eng, self.live = self.live, None
        if eng is None:
            return
        self.live_fell_back = True
        self.ev.error(f"Gemini Live 연결이 계속 끊겨 이 PC 에서 받아 적고 번역합니다: {msg}")
        try:
            eng.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.stt is None:
                self._load_local()
            self.ev.status("이 PC 의 엔진으로 이어 받아 적습니다")
        except Exception as e:  # noqa: BLE001
            self.ev.error(f"이 PC 의 엔진도 올리지 못했습니다: {e}")

    def set_live(self, on: bool) -> None:
        """Gemini Live 켜기/끄기 (기록 중에도). 오래 걸릴 수 있어 백그라운드 스레드에서 부를 것. 실패하면 예외."""
        if on:
            if self.live is None:
                self._start_live()
            return
        if self.live is None:
            return
        if self.stt is None:  # 처음부터 Live 로 시작했으면 이 PC 의 모델이 아직 없다: 먼저 올린다
            self._load_local()
        with self._live_lock:
            eng, self.live = self.live, None
        self.live_fell_back = False
        for sp in list(eng.streams):
            eng.flush(sp)
        end = time.monotonic() + 8.0  # 보낸 말의 원문, 번역이 마저 오기를 잠깐 기다린다
        while not eng.idle() and time.monotonic() < end:
            time.sleep(0.1)
        eng.finish()
        eng.close()

    def engines_label(self) -> str:
        return "Gemini Live" if self.live is not None else ""

    def _load_local(self) -> None:
        """이 PC 의 받아 적기(Whisper), 번역 모델을 올린다."""
        from .stt import SpeechRecognizer

        first = ", 첫 실행은 10분 가까이 걸릴 수 있음" if self.cfg.stt_device.upper().startswith("NPU") else ""
        self.ev.status(f"음성 인식 모델 준비 중… ({self.cfg.stt_device}{first})")
        t0 = time.perf_counter()
        try:
            self.stt = SpeechRecognizer(self.cfg, self.glossary)
        except Exception as e:  # noqa: BLE001
            dev = (self.cfg.stt_device or "").upper()
            if dev not in ("METAL", "CLOUD"):
                raise
            # macOS 의 Metal(whisper.cpp), 클라우드 API 를 못 쓰면 이 PC 에서 (OpenVINO)
            from .hardware import detect

            hw = detect()
            alt = hw.ov_gpu or ("NPU" if hw.npu else "CPU")
            what = "Apple GPU" if dev == "METAL" else "클라우드 API"
            self.ev.error(f"{what} 로 받아 적을 수 없어 이 PC({alt}) 로 받아 적습니다: {e}")
            self.cfg.stt_device = alt
            self.stt = SpeechRecognizer(self.cfg, self.glossary)
        self.ev.status(f"음성 인식 준비 완료 ({time.perf_counter() - t0:.0f}초)")
        if self.cfg.diarize:
            self.get_diarizer()
        if self.cfg.mt_enabled:
            from .translator import Translator

            self.ev.status(f"번역 모델 준비 중… ({self.cfg.mt_device}, 첫 실행은 몇 분 걸릴 수 있음)")
            t0 = time.perf_counter()
            try:
                self.translator = Translator(self.cfg, self.glossary, on_status=self.ev.status)
            except Exception as e:  # noqa: BLE001
                from .gpu_llm import is_cpu_llama, is_igpu, is_llama
                from .hardware import fallback_mt_device

                if not is_llama(self.cfg.mt_device):
                    raise
                # llama.cpp 엔진을 못 쓰면 (엔진, 모델이 없거나 그래픽카드가 꺼져 있으면) NPU, 없으면 CPU 로 번역한다
                alt = fallback_mt_device(self.cfg.mt_device, self.cfg)
                if alt.upper() == self.cfg.mt_device.upper():
                    raise
                from .gpu_llm import device_name

                where = device_name(self.cfg.mt_device) if is_igpu(self.cfg.mt_device) else "외장 GPU"
                self.ev.error(f"{where} 로 번역할 수 없어 {'CPU' if is_cpu_llama(alt) else alt} 로 번역합니다: {e}")
                self.translator = Translator(self.cfg, self.glossary, device=alt, on_status=self.ev.status)
                self.mt_fell_back = True
            if self.translator.fallback:
                from .osutil import SETUP_NAME

                self.ev.status(f"번역 모델이 아직 없어 요약 모델로 대신 번역합니다 ({SETUP_NAME} 을 다시 실행하세요)")
            else:
                self.ev.status(f"번역 준비 완료 ({time.perf_counter() - t0:.0f}초)")

    def set_translator(self, translator) -> None:
        """번역 엔진을 바꾼다 (기록 중에도). 진행 중이던 번역은 예전 엔진으로 끝난다."""
        old, self.translator = self.translator, translator
        self._mt_fails = 0
        self._requeue_failed()  # 예전 엔진이 죽어 못 한 확정 번역을 새 엔진으로 먼저
        if old is not None and old is not translator:
            end = time.monotonic() + 30.0  # 번역 스레드가 예전 엔진으로 하던 번역(다시 번역 포함)을 마칠 때까지
            while self._mt_using is old and time.monotonic() < end:
                time.sleep(0.05)
            try:
                old.close()
            except Exception as e:  # noqa: BLE001
                self.ev.error(f"예전 번역 엔진을 내리지 못했습니다: {e}")

    def _requeue_failed(self) -> None:
        """엔진이 죽어 못 한 확정 번역을 줄 맨 앞에 다시 넣는다 (한 번만 다시 한다)."""
        with self._mt_q.mutex:
            for job in reversed(self._retry_jobs):
                job.retried = True
                self._mt_q.queue.appendleft(job)
            if self._retry_jobs:
                self._mt_q.not_empty.notify()
            self._retry_jobs = []

    def finalize_failed(self) -> None:
        """기록을 끝낼 때: 엔진이 죽어 끝내 못 한 번역은 원문만으로 마무리한다 (회색 '번역 중' 으로 남지 않게)."""
        with self._mt_q.mutex:
            jobs, self._retry_jobs = self._retry_jobs, []
        for job in jobs:
            target = job.target()
            if target is not None:
                self.ev.translation(target, self._done_tr.get(target, "") if not job.seg_ids else "", True)

    def _mt_fast(self) -> bool:
        t = self.translator
        return t is not None and getattr(t, "fast", False)

    @staticmethod
    def _chip(dev: str) -> str:
        """장치가 실제로 도는 칩: 내장 GPU(OpenVINO GPU.0, llama.cpp IGPU) / NPU / 외장 GPU / CPU."""
        d = (dev or "").strip().upper()
        if d in ("IGPU", "GPU", "METAL") or d.startswith("GPU"):
            return "GPU"
        if d == "CPU_LLAMA":
            return "CPU"
        from .gpu_llm import is_nvidia

        return "NVIDIA" if is_nvidia(d) else d

    def _mt_shares_stt_chip(self) -> bool:
        """번역과 음성 인식이 같은 칩에서 도는가 (내장 GPU 에서 둘 다: 서로 늦춘다).
        NPU 번역 + 내장 GPU 인식은 칩이 달라 거의 늦추지 않는다 (인식 0.26 → 0.30초, 2026-12-09 측정)."""
        t = self.translator
        return self._chip(getattr(t, "device", None) or self.cfg.mt_device) == self._chip(self.cfg.stt_device)

    def _mt_shares_memory(self) -> bool:
        """번역 장치가 인식, 요약과 메모리를 나눠 쓰는가 (NPU, 내장 GPU 는 같은 메모리, 외장 GPU 는 따로)."""
        t = self.translator
        dev = getattr(t, "device", None) or self.cfg.mt_device
        from .gpu_llm import is_nvidia

        return not is_nvidia(dev)

    def _summary_on_mt_engine(self) -> bool:
        """요약이 번역과 같은 llama.cpp 엔진(슬롯만 다름)에서 도는가."""
        t = self.translator
        dev = (self.summary_device or "").upper()
        return bool(dev) and dev == (getattr(t, "device", None) or self.cfg.mt_device or "").upper()

    def get_diarizer(self):
        """사람 구분기 (처음 부를 때 한 번만 준비한다. 모델이 없거나 실패하면 None — 구분 없이 받아 적는다)."""
        if self.diarizer is None and not self._diarizer_tried:
            self._diarizer_tried = True
            from .config import CACHE_DIR, SPEAKER_PATH

            if not SPEAKER_PATH.exists():
                from .osutil import SETUP_NAME

                self.ev.status(f"사람 구분 모델이 없어 화자 구분 없이 받아 적습니다 ({SETUP_NAME} 을 다시 실행하면 받습니다)")
                return None
            dev = self.cfg.diarize_device or "GPU.0"
            try:
                from .speakers import Diarizer, VoiceEmbedder

                self.ev.status(f"사람 구분 모델 준비 중… ({dev})")
                emb = VoiceEmbedder(SPEAKER_PATH, dev, CACHE_DIR / f"wespeaker-{dev.replace('.', '_')}")
                self.diarizer = Diarizer(emb, self.cfg.diarize_max_people, self.cfg.diarize_threshold)
            except Exception as e:  # noqa: BLE001
                self.ev.status(f"사람 구분을 켜지 못했습니다 (구분 없이 받아 적습니다): {e}")
        return self.diarizer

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
        # Gemini Live 는 문장을 서버가 나눈다: 이 PC 의 문장 나누기(VAD)는 쓸 때(이 PC 의 엔진으로 바꿀 때) 만든다
        if speaker not in self.segmenters and self.live is None:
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
        if self.live is not None:
            self.live.flush(speaker)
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
        self._carry_from = None
        self._done_tr = {}
        self._drafted = ()
        self._stt_ctx = {}
        self._context = []
        self._recent_other = []
        self._pending_person = 0
        self._live_partial = {}
        self._retry_jobs = []  # 지난 기록의 못 한 번역이 새 기록에 섞이지 않게
        self.segmenters = {}
        if self.live is not None:
            self.live.reset()  # 새 기록은 맥락 없이 새 연결로
        self._room_gate.reset()
        if self.diarizer is not None:
            self.diarizer.reset()  # 새 기록은 '화자 1' 부터
        return self._ids.peek()

    def stop(self) -> None:
        for sp in list(self.sources):
            self.detach_source(sp)
        self._stop.set()
        self._stt_wake.set()
        if self.live is not None:
            self.live.close()
        self.set_speech(False)

    # ------------------------------------------------------------------ 통역 소리 (이어폰으로 듣기)
    def set_speech(self, on: bool) -> None:
        """통역 소리 켜기/끄기. 켜면 확정 번역을 소리로 (Gemini Live 는 통역 모델의 소리를 그대로)."""
        old, self.speech = self.speech, None
        if old is not None:
            old.close()
        self._speech_warned = ""
        if on:
            from .speech import Interpreter

            self.speech = Interpreter(self.cfg, on_status=self.ev.status)
            if self._local_voice():
                self.speech.preload()  # 첫 문장이 늦지 않게 목소리 모델을 미리 올린다

    def speech_blocked(self) -> str:
        """통역 소리를 내면 PC 소리 받기에 다시 들어가는가: 그 까닭 ("" 이면 내도 된다, SPEECH_WAIT 이면 장치를 여는 중).

        'PC 전체 소리(이 프로그램 제외)', 앱 하나만 받기, macOS 화면 녹화는 이 프로그램 소리가 빠진다.
        회의 앱 장치를 통째로 받을 때(새 Teams 등), Linux 의 기본 출력 모니터는 그 장치가 가상 케이블이거나
        통역 소리가 다른 장치로 나갈 때만."""
        from .osutil import IS_WIN
        from .speech import SPEECH_WAIT, is_virtual, same_device

        src = self.sources.get("other")
        if src is None or not hasattr(src, "excludes_self") or getattr(src, "excludes_self", False):
            return ""
        cap = getattr(src, "device_name", "") or ""
        if is_virtual(cap):
            return ""
        if IS_WIN:
            out = self.speech.out.device_name if self.speech is not None else ""
            if not out:
                return SPEECH_WAIT
            if not same_device(cap, out):
                return ""
            return (f"통역 소리가 회의 소리와 같은 장치({out})로 나가 다시 받아 적히므로 내지 않습니다. 회의 앱의 스피커를 "
                    "'CABLE Input' 으로 정하고 '회의 소리 듣기' 를 켜거나, 통역 소리 장치를 이어폰 같은 다른 장치로 고르세요")
        want = self.cfg.speak_device
        if want and not same_device(cap, want):
            return ""  # Linux: 기본 출력의 모니터를 받으므로 다른 장치를 골랐을 때만
        return ("통역 소리가 회의 소리를 받는 기본 출력으로 나가 다시 받아 적히므로 내지 않습니다. "
                "메뉴 '통역 소리 장치' 에서 이어폰 같은 다른 장치를 고르세요")

    def _speech_ok(self) -> bool:
        from .speech import SPEECH_WAIT

        why = self.speech_blocked()
        if why and why != SPEECH_WAIT and why != self._speech_warned:
            self.ev.status(why)
        self._speech_warned = why
        return not why

    def _local_voice(self) -> bool:
        """통역 소리를 이 PC 목소리(Supertonic)로 읽는가 (이 PC 모드, 또는 Gemini Live 에서 고르고 모델이 있을 때.
        모델이 없으면 Gemini Live 는 통역 모델 목소리로)."""
        sp = self.speech
        return sp is not None and (self.live is None or (self.cfg.speak_live_voice == "local" and sp.can_local))

    def _remember_voice(self, seg_id: int, source: str, person: int, audio: np.ndarray | None) -> None:
        from .speech import estimate_f0

        f0 = estimate_f0(audio, _SR) if audio is not None and len(audio) else None
        self._voice_meta[seg_id] = (source, person, f0)
        if len(self._voice_meta) > 300:
            for k in list(self._voice_meta)[:100]:
                del self._voice_meta[k]

    def _ring_audio(self, source: str, t0: float, t1: float) -> np.ndarray | None:
        """Gemini Live 의 한 문장 소리 (문장 시각은 받아 적힌 때로 어림잡은 것이라 앞을 조금 넉넉히)."""
        ring = self._ring.get(source)
        if not ring:
            return None
        lo, hi = t0 - 0.5, t1 + 0.3
        parts = [a for t_end, a in list(ring) if t_end - len(a) / _SR < hi and t_end > lo]
        return np.concatenate(parts) if parts else None

    def _note_src(self, seg_id: int, audio: np.ndarray) -> None:
        from .speech import speech_seconds

        self._src_secs[seg_id] = speech_seconds(audio, _SR)
        if len(self._src_secs) > 300:
            for k in list(self._src_secs)[:100]:
                self._src_secs.pop(k, None)

    def _on_translation_done(self, seg_id: int, text: str) -> None:
        """확정 번역: 아직 읽지 않은 부분을 읽는다 (번역이 흐르는 동안 끝난 문장은 이미 읽었다, _speak_partial)."""
        prev = self._spoken_tr.get(seg_id, "")
        if text == prev:
            return  # 같은 번역을 다시 알렸다
        new = unspoken(prev, text).strip()
        self._spoken_tr[seg_id] = text
        if len(self._spoken_tr) > 300:
            for k in list(self._spoken_tr)[:100]:
                del self._spoken_tr[k]
        if new:
            self._say(seg_id, new)

    def _speak_partial(self, seg_id: int, text: str) -> None:
        """번역이 흐르는 동안 (확정 번역): 끝난 문장, 긴 문장의 끝난 마디는 번역이 다 끝나기 전에 읽기 시작한다."""
        prev = self._spoken_tr.get(seg_id, "")
        if not text.startswith(prev):
            return  # 다시 번역하는 중 등: 확정 번역 때 마저 읽는다
        new = text[len(prev):]
        cut = ready_cut(new)
        if cut <= 0:
            return
        chunk = new[:cut]
        if not speakable(chunk, self.cfg.target_language):
            return
        self._spoken_tr[seg_id] = prev + chunk
        self._say(seg_id, chunk.strip())

    def _say(self, seg_id: int, text: str) -> None:
        sp = self.speech
        if sp is None or not text:
            return
        if not self._local_voice():
            sp.note_spoken(text)  # Gemini Live 는 통역 모델이 소리로 들려준다 (에코 판정에만 적어 둔다)
            return
        meta = self._voice_meta.get(seg_id)
        if meta is None:  # 앞 조각들과 합쳐 번역한 문장 등: 가장 가까운 앞 문장의 사람으로
            near = [k for k in self._voice_meta if k <= seg_id]
            meta = self._voice_meta[max(near)] if near else ("other", 0, None)
        source, person, f0 = meta
        if source == "me" or not self._speech_ok():
            return
        sp.say(text, source, person, f0, key=seg_id, src_s=self._src_secs.get(seg_id, 0.0))

    def _live_audio(self, speaker: str, pcm: bytes, rate: int) -> None:
        """Gemini Live 통역 소리 (PC 소리, 대면 마이크 쪽만. 내 마이크 말의 통역은 틀지 않는다)."""
        sp = self.speech
        if (sp is None or speaker == "me" or self.mt_paused or self.paused or self._local_voice()
                or not self._speech_ok()):
            return
        sp.live_audio(pcm, rate)

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        for sp, src in self.sources.items():
            src.paused = paused
            if paused:
                self._audio_q.put((sp, np.zeros(0, np.float32), -1.0))
                if self.live is not None:
                    self.live.flush(sp)

    def set_mt_paused(self, paused: bool) -> None:
        """번역만 멈춘다 (NPU 를 쉬게). 받아 적기, 기록은 계속한다. 기다리던 말은 마저 번역한다."""
        self.mt_paused = paused
        self._stt_wake.set()  # 기다리던 말은 인식 스레드가 _check_pending 에서 넘긴다

    def set_language(self, code: str) -> None:
        if self.stt is not None:
            self.stt.set_language(code)
        if self.live is not None:
            self.live.set_language(code)

    def feeder(self, speaker: str) -> Callable[[np.ndarray, float], None]:
        """입력 장치가 부를 콜백 (화자별)."""
        def feed(audio: np.ndarray, t_end: float) -> None:
            if speaker in self.suppress:
                return
            if audio.size:  # 들어오는 소리 크기 (자막 창 막대, 무음 경고용)
                rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
                self._levels[speaker] = (time.monotonic(), 20 * np.log10(rms + 1e-9))
            if self.recorder is not None:
                self.recorder.add(speaker, audio, t_end)
            live = self.live
            if live is not None:  # Gemini Live: 소리를 그대로 클라우드로 (이 PC 에서 문장을 나누지 않는다)
                live.feed(speaker, audio, t_end)
                sp = self.speech
                if audio.size and speaker != "me" and sp is not None and not self._local_voice():
                    sp.heard_live(audio, _SR)  # 통역 소리를 상대 말 빠르기에 맞춘다
                if audio.size and speaker != "me" and self._local_voice():  # 목소리 높이를 잴 최근 30초
                    ring = self._ring.setdefault(speaker, collections.deque())
                    ring.append((t_end, audio))
                    while ring and ring[0][0] < t_end - 30.0:
                        ring.popleft()
                return
            self._audio_q.put((speaker, audio, t_end))
        return feed

    def level_db(self) -> float:
        """지금 들어오는 소리 크기 (입력들 중 큰 쪽, dB). 0.5초 넘게 소리 조각이 안 오면 -90."""
        now = time.monotonic()
        vals = [db for t, db in list(self._levels.values()) if now - t < 0.5]
        return max(vals, default=-90.0)

    def _idle(self) -> bool:
        live = self.live
        return (self._audio_q.empty() and self._stt_q.empty() and self._mt_q.empty() and not self._partials
                and not self._pending and not self._busy_stt and not self._busy_mt
                and (live is None or live.idle()))

    def wait_idle(self, timeout: float = 60.0) -> None:
        """쌓인 일이 다 처리될 때까지 기다린다 (기록을 끝낼 때, 테스트). 일을 꺼내 '바쁨' 표시를 하기 전의 아주 짧은 틈을
        '다 끝남' 으로 보지 않게 두 번 연달아 확인한다."""
        end = time.time() + timeout
        while time.time() < end:
            if self._idle():
                time.sleep(0.15)
                if self._idle():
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
                try:
                    for sp, seg in list(self.segmenters.items()):  # 다른 스레드가 입력을 붙여도 괜찮게
                        if seg.triggered and now - last_audio.get(sp, now) > self.cfg.min_silence_ms / 1000:
                            seg.flush()
                except Exception as e:  # noqa: BLE001
                    self.ev.error(f"VAD 오류: {e}")
                continue
            seg = self.segmenters.get(speaker)
            if seg is None:
                if t_end < 0:  # 문장을 나눈 적 없는 입력의 '마무리' (Gemini Live 로 받던 입력 등): 할 일 없음
                    continue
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
                # 이 문장의 중간 결과가 늦게 와도 (인식 스레드가 처리 중이었으면) 다시 띄우지 않는다
                self._closed[seg.speaker] = max(self._closed.get(seg.speaker, -1), seg.seg_id)
            lp = self._live_partial.get(seg.speaker)
            if lp is not None and lp[0] <= seg.seg_id:
                self._live_partial.pop(seg.speaker, None)  # 그 미리 번역도 그만
            if seg.dropped:
                self.ev.final(seg.seg_id, "", "", seg.t_start, seg.t_end, seg.speaker, False, 0)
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
            if self.stt is None:  # Gemini Live 로 시작했다가 이 PC 의 엔진으로 바꾸는 중: 모델이 올라올 때까지
                continue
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
        if self.translation_busy() and self._mt_shares_stt_chip():
            min_gap = max(min_gap, _PARTIAL_GAP_WHILE_MT_S)  # 번역이 같은 칩을 쓰는 중: 번역이 밀리지 않게 양보
        if self._pending and not self.mt_paused:  # 기다리던 말을 곧 넘길 때는 중간 결과로 인식을 붙잡지 않는다
            text = self._pending_text()
            wait = _SHORT_WAIT_S if sentence_complete(text) else \
                (_LIVE_HOLD_WAIT_S if self.cfg.mt_live else _HOLD_WAIT_S)
            if 0 <= wait - (now - self._pending_last) <= max(self._last_stt, 0.3):
                return None
        with self._partial_lock:
            for sp in sorted(self._partials, key=lambda s: s != "other"):
                if now - self._last_partial_at.get(sp, 0) >= min_gap:
                    self._last_partial_at[sp] = now
                    return self._partials.pop(sp)
        return None

    def _stt_context(self, seg: Segment, person: int | None = None) -> str:
        """같은 사람이 바로 앞(1.5초 안)에서 한 말: Whisper 가 끊긴 말을 이어 받아 적게 프롬프트로 넘긴다.
        person 이 None 이면 (중간 결과) 사람은 따지지 않는다."""
        prev = self._stt_ctx.get(seg.speaker)
        if prev and -0.5 <= seg.t_start - prev[1] <= _CONTEXT_GAP_S and (person is None or prev[2] == person):
            return prev[0]
        return ""

    def _diarize(self, seg: Segment) -> list[tuple[Segment, int]]:
        """문장 → [(문장, 사람 번호)]. 문장 안에서 사람이 바뀌었으면 둘로 나눈다 (뒤쪽은 seg_id + 1)."""
        if seg.speaker not in DIARIZE_SOURCES or not self.cfg.diarize:
            return [(seg, 0)]
        d = self.get_diarizer()
        if d is None:
            return [(seg, 0)]
        try:
            parts = d.process(seg.speaker, seg.audio)
        except Exception as e:  # noqa: BLE001
            self.ev.error(f"사람 구분 오류: {e}")
            return [(seg, 0)]
        if len(parts) < 2:
            return [(seg, parts[0][1] if parts else 0)]
        (cut, first), (_, second) = parts[0], parts[1]
        t_cut = seg.t_start + cut / _SR
        return [(Segment(seg.seg_id, seg.audio[:cut], seg.t_start, t_cut, True, seg.speaker), first),
                (Segment(seg.seg_id + 1, seg.audio[cut:], t_cut, seg.t_end, True, seg.speaker), second)]

    def _background(self, seg: Segment) -> float | None:
        """마이크만(대면) 모드에서 이 문장이 주변 소리면 None, 아니면 소리 크기(dB). 다른 입력은 거르지 않는다 (0.0)."""
        if seg.speaker != "room" or self.cfg.room_gate_db <= 0:
            return 0.0
        level = loudness(seg.audio)
        self._room_gate.margin = self.cfg.room_gate_db
        return level if self._room_gate.accept(level) else None

    def _transcribe(self, seg: Segment) -> None:
        level = self._background(seg)
        if seg.final:
            if level is None:  # 옆자리 말소리, 음악: 받아 적지도, 사람으로 세지도 않는다 (떠 있던 중간 결과는 지운다)
                self.ev.final(seg.seg_id, "", "", seg.t_start, seg.t_end, seg.speaker, False, 0)
                return
            parts = self._diarize(seg)
            got = False
            for part, person in parts:
                text = self._transcribe_final(part, person)
                got = got or bool(text)
                if not text and person and len(parts) == 1 and self.diarizer is not None:
                    self.diarizer.discard(seg.speaker, person)  # 잡음으로 새 '화자' 를 만들지 않게
            if got and seg.speaker == "room":
                self._room_gate.add(level)
            return
        if level is None:
            return
        r = self.stt.transcribe(seg.audio, self._stt_context(seg))
        self.ev.stats(self._stt_q.qsize(), self._mt_q.qsize(), self._last_stt, self._last_mt)
        with self._partial_lock:
            closed = seg.seg_id <= self._closed.get(seg.speaker, -1)
        if r.text and not closed:  # 그사이 문장이 끝났거나 잡음으로 버려졌으면 띄우지 않는다
            self.ev.partial(seg.seg_id, r.text, seg.t_start, seg.speaker)
            self._translate_partial(seg, r)

    def _translate_partial(self, seg: Segment, r) -> None:
        """말하는 도중의 중간 결과도 미리 번역해 띄운다 (즉시 번역이 켜졌을 때. 외장 GPU 는 매번, NPU 는 번역이 놀 때만).
        문장이 끝나면 확정 번역으로 바뀐다."""
        if self.translator is None or not self.cfg.mt_live or self.mt_paused or looks_korean(r.text, r.language):
            return
        if seg.speaker == "me" and not (self.cfg.mic_translate and self.cfg.show_mic_in_overlay):
            return
        if len(r.text.split()) < 3 or filler_only(r.text):
            return
        if not getattr(self.translator, "previews", True):
            return  # 클라우드 API 에서 미리 번역을 끈 때 (요청마다 요금): 문장이 끝나면 바로 번역한다
        if not self._mt_fast():
            # NPU(느린 번역): 번역이 완전히 놀고 있고, 말이 어느 정도 쌓였고, 너무 자주가 아닐 때만 미리 번역
            # (확정 번역을 늦추지 않게. 생성은 확정 번역이 오면 바로 멈춘다)
            now = time.monotonic()
            if (self.translation_busy() or self._pending or len(r.text.split()) < _SLOW_PREVIEW_MIN_WORDS
                    or now - self._last_slow_preview < _SLOW_PREVIEW_GAP_S):
                return
            self._last_slow_preview = now
        self._live_partial[seg.speaker] = (seg.seg_id, r.text)
        self._mt_q.put(_MTJob([seg.seg_id], mark_cut(r.text), seg.speaker, draft=True, partial=True))

    def _transcribe_final(self, seg: Segment, person: int) -> str:
        """받아 적고 자막, 번역으로 넘긴다. 받아 적은 글을 돌려준다 (잡음이면 "")."""
        self._live_partial.pop(seg.speaker, None)  # 이 말의 미리 번역은 이제 그만
        r = self.stt.transcribe(seg.audio, self._stt_context(seg, person))
        self._last_stt = r.seconds
        self.ev.stats(self._stt_q.qsize(), self._mt_q.qsize(), self._last_stt, self._last_mt)
        text = r.text
        if text and seg.speaker == "me" and self._is_echo(text, seg.t_start, seg.t_end):
            text = ""  # 스피커 소리가 마이크로 다시 들어온 것
        speech = self.speech
        if text and speech is not None and speech.is_echo(text):
            text = ""  # 통역 소리가 마이크나 PC 소리로 다시 들어온 것
        if text and speech is not None:  # 내 마이크 말도 적어 둔다 (그 번역은 읽지 않게)
            self._remember_voice(seg.seg_id, seg.speaker, person, seg.audio if seg.speaker != "me" else None)
            if seg.speaker != "me":
                self._note_src(seg.seg_id, seg.audio)
        if text and seg.speaker == "other":
            self._recent_other.append((seg.t_start, seg.t_end, text))
            self._recent_other = [x for x in self._recent_other if x[1] > seg.t_end - 30]
        if text:
            self._stt_ctx[seg.speaker] = (text, seg.t_end, person)
        will_translate = bool(
            text and self.translator is not None and not self.mt_paused and not looks_korean(text, r.language)
            and (seg.speaker != "me" or self.cfg.mic_translate)
        )
        self.ev.final(seg.seg_id, text, r.language, seg.t_start, seg.t_end, seg.speaker, will_translate,
                      person if text else 0)
        if not text:
            return ""
        if will_translate:
            if self._pending and (self._pending_speaker, self._pending_person) != (seg.speaker, person):
                self._submit_pending()  # 다른 사람 말과는 합치지 않는다
            now = time.monotonic()
            if not self._pending:
                self._pending_since = now
            self._pending.append((seg.seg_id, text))
            self._pending_speaker = seg.speaker
            self._pending_person = person
            self._pending_last = now
            self._advance_pending()
            if (self._pending and not seg.split and seg.speaker != "me" and self._local_voice()
                    and unit_size(self._pending_text()) >= _SPEAK_MIN_WORDS):
                # 통역 소리: 말을 멈춘 곳(0.5초)이면 마침표가 없어도 번역한다. 받아 적기가 마침표를 빠뜨리면
                # 말이 끝나지 않은 줄 알고 다음 말까지 기다려, 빠르게 이어 말할 때 통역이 5초씩 밀렸다
                self._submit_pending()
        else:
            self._submit_pending()  # 한국어 문장이 끼면 미뤄 둔 말은 바로 번역
        return text

    def _pending_text(self) -> str:
        return " ".join(t for _, t in self._pending)

    def _advance_pending(self) -> None:
        """끝난 문장까지는 번역에 넘기고, 끝나지 않은 꼬리는 다음 말을 기다린다.

        끝난 문장이라도 짧으면(_MIN_UNIT_WORDS 단어 미만) 다음 말과 묶으려고 기다린다 (_check_pending 이 마무리)."""
        combined = self._pending_text()
        if len(combined) >= _HOLD_MAX_CHARS:
            self._submit_pending()
            return
        # 즉시 번역: 빠른 외장 GPU 면 끝난 문장은 길이와 상관없이 바로, NPU 면 4단어 이상이면 바로
        min_words = (1 if self._mt_fast() else _LIVE_MIN_WORDS) if self.cfg.mt_live else _MIN_UNIT_WORDS
        if sentence_complete(combined):
            if unit_size(combined) >= min_words:
                self._submit_pending()
            return
        head, tail = split_complete(combined)
        if not head or unit_size(head) < min_words:
            return
        ids = [i for i, _ in self._pending if i is not None]
        speaker = self._pending_speaker
        carry = self._carry_from if not ids else None
        self._mt_q.put(_MTJob(ids, head, speaker, carry, person=self._pending_person))
        self._pending = [(None, tail)]  # 꼬리는 마지막 문장 것: 다음 말과 합쳐 번역
        self._carry_from = ids[-1] if ids else self._carry_from
        self._pending_since = time.monotonic()

    def _is_echo(self, text: str, t0: float, t1: float) -> bool:
        for a, b, other in self._recent_other:
            if b >= t0 - _ECHO_WINDOW_S and a <= t1 + _ECHO_WINDOW_S and _similar(text, other) >= _ECHO_SIMILARITY:
                return True
        return False

    def _submit_pending(self) -> None:
        """기다리던 말을 모두 번역에 넘긴다. 문장이 끝나지 않았으면 끊긴 조각임을 '…' 로 알린다
        (그냥 넘기면 "And it doesn't," → "그리고 그것은 아닙니다." 처럼 끝맺어 버린다)."""
        if not self._pending:
            return
        ids = [i for i, _ in self._pending if i is not None]
        text = mark_cut(self._pending_text())
        carry = self._carry_from if not ids else None
        # 넣은 뒤에 비운다 (그사이 wait_idle 이 '할 일 없음' 으로 보지 않게)
        self._mt_q.put(_MTJob(ids, text, self._pending_speaker, carry, person=self._pending_person))
        self._pending = []
        self._carry_from = None

    def translation_busy(self) -> bool:
        """번역 중이거나 번역할 문장이 기다리는 중 (요약, 중간 결과가 양보할 때 본다)."""
        return self._busy_mt or not self._mt_q.empty()

    def summary_should_wait(self) -> bool:
        """요약(SummaryWorker)이 잠시 멈춰야 하는가: 번역 중이거나, 같은 장치에서 음성 인식 중일 때."""
        if self.translation_busy() and (self._mt_shares_memory() or self._summary_on_mt_engine()):
            return True  # 외장 GPU 번역은 요약과 메모리를 다투지 않으므로 기다리지 않는다 (요약도 그 GPU 면 기다림)
        same_device = self.cfg.stt_device.upper() == (self.summary_device or self.cfg.summary_device).upper()
        return same_device and (self._busy_stt or not self._stt_q.empty())

    def _take_backlog(self, job: _MTJob) -> _MTJob:
        """번역이 밀려 대기 중인 문장이 있으면 (같은 화자끼리, 적당한 길이까지) 합쳐 한 번에 번역한다.

        번역 한 번마다 지시문, 용어집, 앞 문장 맥락을 다시 읽는 시간이 들어서, 하나씩 하면
        말이 빠른 영상, 강의에서 번역이 점점 더 뒤처진다.
        """
        while len(job.text) < _MT_MERGE_MAX_CHARS and not job.draft:
            with self._mt_q.mutex:
                if not self._mt_q.queue:
                    break
                nxt = self._mt_q.queue[0]
                if nxt.partial:  # 확정 번역이 기다리는 동안 쌓인 미리 번역은 어차피 낡았다
                    self._mt_q.queue.popleft()
                    continue
                if nxt.draft or (nxt.speaker, nxt.person) != (job.speaker, job.person) or \
                        len(job.text) + len(nxt.text) + 1 > _MT_MERGE_MAX_CHARS:
                    break
                self._mt_q.queue.popleft()
            ids = job.seg_ids + nxt.seg_ids
            job = _MTJob(ids, job.text + " " + nxt.text, job.speaker, None if ids else job.append_to,
                         person=job.person, retried=job.retried or nxt.retried)
        return job

    def _check_pending(self) -> None:
        """기다리던 말을 언제 번역할지: 말을 멈췄거나(끝난 문장은 0.6초, 끊긴 문장은 1.8초) 너무 오래 기다렸으면.
        기다리는 동안 번역이 놀고 있으면 임시 번역을 띄운다."""
        if not self._pending:
            return
        if self.mt_paused:
            self._submit_pending()
            return
        now = time.monotonic()
        seg = self.segmenters.get(self._pending_speaker)
        speaking = (seg is not None and seg.triggered) or not self._stt_q.empty()
        text = self._pending_text()
        live = self.cfg.mt_live
        wait = _SHORT_WAIT_S if sentence_complete(text) else (_LIVE_HOLD_WAIT_S if live else _HOLD_WAIT_S)
        # 즉시 번역: 기다리는 말도 임시 번역을 먼저 (빠른 장치는 바로, NPU 는 조금 이어지지 않을 때)
        draft_after = (0.0 if self._mt_fast() else _LIVE_DRAFT_AFTER_SLOW_S) if live else _DRAFT_AFTER_S
        if (now - self._pending_last > wait and not speaking) or now - self._pending_since > _HOLD_MAX_S:
            self._submit_pending()
        elif sentence_complete(text) and not self._mt_fast():
            pass  # 끝난 짧은 문장은 곧(0.6초) 확정 번역하므로 NPU 로 임시 번역하지 않는다
        elif now - self._pending_since >= draft_after and not self._final_mt_waiting():
            ids = self._pending_ids()
            if ids and ids != self._drafted:
                self._drafted = ids
                self._mt_q.put(_MTJob(list(ids), mark_cut(text), self._pending_speaker, draft=True,
                                      person=self._pending_person))

    def _newer_preview_queued(self, speaker: str) -> bool:
        with self._mt_q.mutex:
            return any(j.partial and j.speaker == speaker for j in self._mt_q.queue)

    def _final_queued(self) -> bool:
        with self._mt_q.mutex:
            return any(not j.partial for j in self._mt_q.queue)

    def _final_mt_waiting(self) -> bool:
        """확정 번역이 돌고 있거나 기다리는 중인가 (미리 번역은 치지 않는다: 새 임시 번역이 그것을 밀어낸다)."""
        with self._mt_q.mutex:
            queued = any(not j.draft for j in self._mt_q.queue)
        return queued or (self._busy_mt and not self._busy_draft)

    def _pending_ids(self) -> tuple[int, ...]:
        return tuple(i for i, _ in self._pending if i is not None)

    def _translate_draft(self, job: _MTJob) -> None:
        """임시 번역: 확정 번역이 기다리면 바로 그만두고, 그사이 말이 이어졌으면(낡았으면) 버린다."""
        target = job.target()

        if job.partial:
            sp, latest = job.speaker, job.text

            def stale() -> bool:  # 더 새 중간 결과가 왔거나 문장이 끝났거나 다른 번역이 기다리면
                cur = self._live_partial.get(sp)
                return self._final_queued() or self._newer_preview_queued(sp) or cur is None or \
                    cur[0] != target or mark_cut(cur[1]) != latest
        else:
            def stale() -> bool:  # 확정 번역이 기다리거나, 그사이 말이 이어졌으면 (미리 번역 대기는 상관없다)
                return self._final_queued() or self._pending_ids() != tuple(job.seg_ids)

        if stale() or filler_only(job.text):
            return
        stream = self.cfg.mt_stream
        if stream:
            for i in job.seg_ids[:-1]:  # 앞 조각에 먼저 띄운 임시 번역은 이번 것(앞 조각 포함)으로 바꾼다
                self.ev.translation(i, "", False)
        on_partial = (lambda t: None if stale() else self.ev.translation(target, t, False)) if stream else None
        text, _ = (self._mt_using or self.translator).translate(job.text, on_partial=on_partial, abort=stale)
        if text and not stale():
            # 흘려 보이지 않을 때: 예전 번역을 그대로 두었다가 다 만들어진 번역으로 한 번에 바꾼다 (앞 조각도 그때 지움)
            if not stream:
                for i in job.seg_ids[:-1]:
                    self.ev.translation(i, "", False)
            self.ev.translation(target, text, False)

    # ------------------------------------------------------------------ 번역 스레드
    def _mt_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._mt_q.get(timeout=0.2)
            except queue.Empty:
                continue
            self._busy_mt = True
            self._busy_draft = job.draft
            self._mt_using = self.translator  # 이 일은 끝까지 이 번역기로 (그사이 엔진을 바꿔도)
            target_id, prefix = None, ""
            try:
                if self._mt_using is None:
                    continue
                if job.draft:
                    self._translate_draft(job)
                    continue
                job = self._take_backlog(job)
                target_id = job.target()
                if target_id is None:
                    continue
                if len(job.seg_ids) > 1:
                    self.ev.merged(job.seg_ids[:-1], target_id)
                if self.speech is not None and job.seg_ids:  # 합쳐 번역한 말들이 걸린 시간은 번역 id 로
                    self._src_secs[target_id] = sum(self._src_secs.pop(i, 0.0) for i in job.seg_ids)
                # 앞 문장에서 넘어온 꼬리만 남은 경우: 그 문장 번역 뒤에 이어 붙인다
                prefix = self._done_tr.get(target_id, "") if not job.seg_ids else ""
                if filler_only(job.text):  # "Um," "So," 뿐이면 번역하지 않는다
                    if job.seg_ids:
                        self.ev.translation(target_id, "", True)
                    continue
                # 번역은 한 줄로 차례대로 하므로, 지금까지 끝난 앞 문장 번역들이 곧 맥락이다
                n = self.cfg.mt_context_segments
                ctx = list(self._context[-n:]) if n > 0 else []
                join = (lambda t, p=prefix: f"{p} {t}".strip())
                # 흘려 보이지 않으면 화면의 미리 번역을 그대로 두었다가 확정 번역으로 한 번에 바꾼다
                on_partial = None
                show = self.cfg.mt_stream
                speak = self._local_voice() and job.speaker != "me"  # 통역 소리: 끝난 문장부터 먼저 읽는다
                if show or speak:
                    def on_partial(t, i=target_id, show=show, speak=speak):
                        if show:
                            self.ev.translation(i, join(t), False)
                        if speak:
                            self._speak_partial(i, join(t))
                text, dt = self._mt_using.translate(job.text, ctx, on_partial=on_partial)
                self._last_mt = dt
                self._mt_fails = 0
                if self._retry_jobs:  # 엔진이 되살아났다: 못 한 문장도 다시
                    self._requeue_failed()
                if text:
                    self._context.append((job.text, text))
                    self._context = self._context[-20:]
                full = join(text)
                self._done_tr[target_id] = full
                if len(self._done_tr) > 50:
                    self._done_tr.pop(next(iter(self._done_tr)))
                self.ev.translation(target_id, full, True)
                self.ev.stats(self._stt_q.qsize(), self._mt_q.qsize(), self._last_stt, self._last_mt)
            except Exception as e:  # noqa: BLE001
                external = getattr(self._mt_using, "external", False)
                if job.draft:
                    continue  # 임시, 미리 번역 실패는 조용히 넘긴다 (확정 번역이 뒤따른다)
                self.ev.error(f"번역 오류: {e}")
                if external and not job.retried and target_id is not None:
                    # llama.cpp 엔진이 죽었다: 이 문장은 엔진을 바꾸면(NPU) 다시 번역한다 (임시 번역은 그대로 둔다)
                    with self._mt_q.mutex:
                        self._retry_jobs.append(job)
                    self._mt_fails += 1
                    now = time.monotonic()
                    if self._mt_fails >= _MT_FAILS_BEFORE_FALLBACK and now - self._fallback_asked > _FALLBACK_RETRY_S:
                        self._fallback_asked = now  # 바꾸지 못했으면 20초 뒤 다시 요청한다
                        self.ev.mt_failed(str(e))
                elif target_id is not None:
                    # 회색 임시 번역이 그대로 남지 않게 마무리한다 (꼬리였으면 앞 번역은 살린다)
                    self.ev.translation(target_id, prefix, True)
            finally:
                self._busy_mt = False
                self._busy_draft = False
                self._mt_using = None
