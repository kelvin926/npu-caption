"""Gemini Live 통역 (클라우드, 고를 때만): 소리를 Google Live API 로 흘려보내 원문과 번역을 함께 받는다.

- 모델: gemini-4-live-translate (동시통역 전용). 소리를 넣으면 원문 받아 적기(input_transcription)와
  번역문(output_transcription)이 1초 안팎의 조각으로 온다. 번역은 원문보다 0.4~0.5초 늦게 따라오고,
  문장이 끝나고 2~3초 안에 번역 문장도 끝난다 (2026-12-10 측정). 이 PC 의 Whisper, 번역 모델은 쓰지 않는다.
- 입력(PC 소리, 내 마이크, 대면 마이크)마다 연결 하나. 연결은 10분 안팎에 끊기므로 서버가 주는 이어 붙이기 표
  (session resumption handle, 2시간 유효)로 맥락을 이어 다시 연결하고, 맥락 창 압축을 켜 세션 길이 제한을 없앤다.
- 조용한 동안(-60 dBFS 아래가 3초 넘게)은 소리를 보내지 않는다 (요금, 무료 등급 토큰 한도를 아끼려고).
  90초 넘게 보낼 소리가 없으면 연결을 닫고, 다시 말하면 이어 붙여 연결한다.
- 원문과 번역에는 문장 경계 표시가 없어 문장 끝(. ? !)과 시각으로 짝을 맞춘다 (LiveAligner).
  번역 문장이 끝나면 아직 번역이 없는 원문 문장들을 한 줄로 합쳐 그 번역을 붙인다 (통역이 두 문장을 한 문장으로
  옮기는 일이 있어, 하나씩 짝지으면 한 줄씩 밀린다).
- 사람(화자) 구분은 하지 않는다. 한국어로 말한 문장은 번역하지 않는다 (원문만).
- 연결이 계속 실패하면 on_fail 을 불러 이 PC 의 엔진으로 바꾸게 한다 (pipeline).
- 요금: 유료 등급은 보낸 소리 1분에 약 $0.037. 무료 등급은 요청 수 제한이 없고 1분에 2만 토큰(입력 하나에 약
  3천)까지지만, 보낸 내용을 Google 이 제품 개선에 쓸 수 있다.
"""
from __future__ import annotations

import asyncio
import collections
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .pipeline import _similar, looks_korean, split_complete

LIVE_MODELS = ["gemini-4-live-translate"]
LIVE_NOTES = {"gemini-4-live-translate": "1분에 약 $0.037, 무료 등급은 요청 수 제한 없음"}
# 번역할 언어 (설정의 이름 → Live API 의 BCP-47 코드)
TARGET_CODES = {"한국어": "ko", "영어": "en", "일본어": "ja", "중국어": "zh", "독일어": "de", "프랑스어": "fr",
                "스페인어": "es", "베트남어": "vi"}

# ---- 짝 맞추기 (LiveAligner)
LAG_S = 1.0  # 말한 때와 그 원문 조각이 오는 때의 차이 (타임스탬프에서 뺀다)
SRC_IDLE_S = 1.6  # 원문 조각이 이만큼 안 오면 말을 멈춘 것: 문장부호가 없어도 문장을 끝낸다
TR_IDLE_S = 2.5  # 번역 조각이 이만큼 안 오면 모인 번역을 한 문장으로 본다
AWAIT_IDLE_S = 5.0  # 끝낸 원문에 이만큼(마지막 번역 조각 이후) 번역이 안 오면 통역이 건너뛴 것: 번역 없이 마무리
OWN_DELTA_S = 0.25  # 번역 문장이 지금 말하는 문장의 첫 조각보다 이만큼 뒤에 시작했으면 그 문장의 번역
ECHO_WINDOW_S = 4.0  # 내 마이크 문장이 이 시간 안의 PC 소리 문장과 거의 같으면 스피커 소리가 마이크로 들어간 것
ECHO_SIMILARITY = 0.6

# ---- 보내기
SR = 16000
CHUNK_BYTES = 3200  # 100ms (16 kHz, 16비트, 모노)
GATE_DB = -60.0  # 이보다 작은 소리는 조용함
GATE_HOLD_S = 3.0  # 조용함이 이만큼 이어지면 보내기를 멈춘다
PRE_ROLL = 5  # 다시 보낼 때 바로 앞 0.5초도 함께 (말 첫머리가 잘리지 않게)
IDLE_CLOSE_S = 90.0  # 이만큼 보낼 소리가 없으면 연결을 닫는다 (서버는 2분쯤 지나면 끊는다)
QUEUE_MAX = 600  # 연결이 끊긴 동안 모아 둘 소리 조각 (60초). 넘치면 오래된 것부터 버린다
SETTLE_S = 3.0  # 마지막 말소리를 보내고 이만큼은 원문, 번역이 더 올 수 있다 (wait_idle)
# 말이 멈춘 뒤에도 원문, 번역이 다 나올 때까지 조용한 소리를 이만큼까지 더 보낸다. 소리를 끊으면 통역도 멈춰
# 마지막 문장의 번역 끝이 잘렸다 ("…다음 달 말로" 에서 멈춤, 2026-12-10 실제 연결 시험)
DRAIN_MAX_S = 10.0
SILENCE = bytes(CHUNK_BYTES)
# 소리 조각이 이만큼 오지 않으면 그 입력이 멈춘 것으로 본다 (파일 끝, 장치 멈춤): 남은 원문, 번역을 마저 받는다.
# 이게 없으면 파일 끝의 조용함이 GATE_HOLD_S 보다 짧을 때 통역이 문장 중간에 멈춘 채 확정됐다 (2026-12-10 화면 시험)
INPUT_GAP_S = 0.8
FAILS_BEFORE_FALLBACK = 3  # 연달아 이만큼 연결하지 못하고
FAIL_SPAN_S = 8.0  # 첫 실패부터 이만큼 지났으면 이 PC 의 엔진으로 바꾼다
BACKOFF_S = 0.5  # 다시 연결하기 전 기다림 (실패할수록 두 배, 4초까지)


def pcm_rate(mime: str | None) -> int:
    """'audio/pcm;rate=24000' -> 24000 (적혀 있지 않으면 Live API 의 출력 기본값 24 kHz)."""
    m = re.search(r"rate=(\d+)", mime or "")
    return int(m.group(1)) if m else 24000


def live_model(cfg) -> str:
    """설정의 Live 모델 (고를 수 없는 이름이면 기본)."""
    m = (getattr(cfg, "cloud_live_model", "") or "").strip()
    return m if m in LIVE_MODELS else LIVE_MODELS[0]


def target_code(name: str) -> str:
    return TARGET_CODES.get((name or "").strip(), "ko")


def make_client(key: str):
    from google import genai

    opts = {"api_version": "v1beta"}
    base = os.environ.get("GOOGLE_GEMINI_BASE_URL")  # 사내 프록시, 시험용 가짜 서버
    if base:
        opts["base_url"] = base
    return genai.Client(api_key=key, http_options=opts)


def probe_key(key: str, model: str = "", timeout: float = 20.0) -> None:
    """그 키로 Gemini Live 에 한 번 연결해 보고 닫는다 (처음 화면의 '확인'). 안 되면 예외 (explain_error 로 풀어 씀)."""
    from google.genai import types

    client = make_client(key)
    conf = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        translation_config=types.TranslationConfig(target_language_code="ko", echo_target_language=False))

    async def run():
        async with client.aio.live.connect(model=model or LIVE_MODELS[0], config=conf):
            pass

    asyncio.run(asyncio.wait_for(run(), timeout))


def explain_error(e: BaseException) -> str:
    """연결 실패를 처음 쓰는 사람이 알아들을 말로 (키 확인, 연결이 끊길 때)."""
    s = f"{type(e).__name__} {e}".lower()
    if "api key not valid" in s or "api_key_invalid" in s or "invalid api key" in s:
        return "키가 맞지 않습니다. AI Studio 에서 키를 다시 복사해 붙여 넣어 주세요."
    if "quota" in s or "resource_exhausted" in s or " 429" in s or "rate limit" in s:
        return "요청 한도를 넘었습니다. 잠시 뒤 다시 확인해 주세요."
    if "location" in s or "region" in s or "country" in s:
        return "이 지역에서는 Gemini API 를 쓸 수 없다고 합니다."
    if "permission" in s or " 403" in s or "forbidden" in s or "billing" in s:
        return ("이 키로는 Gemini Live 를 쓸 수 없습니다 (프로젝트 권한이나 설정). "
                "AI Studio 에서 새 프로젝트로 키를 만들어 보세요.")
    if isinstance(e, (TimeoutError, asyncio.TimeoutError)) or "timed out" in s or "timeout" in s:
        return "Google 서버가 답하지 않습니다. 인터넷 연결이나 회사 방화벽을 확인해 주세요."
    if any(k in s for k in ("getaddrinfo", "connecterror", "connection refused", "network", "ssl", "proxy")):
        return "Google 서버에 닿지 못했습니다. 인터넷 연결이나 프록시를 확인해 주세요."
    first = (str(e).strip().splitlines() or [type(e).__name__])[0]
    return f"연결하지 못했습니다: {first[:160]}"


def _join(a: str, b: str) -> str:
    """조각 잇기: 조각은 앞에 빈칸을 달고 온다 (" for joining."). 빈칸을 하나로."""
    return re.sub(r"\s+", " ", f"{a}{b}").strip()


# ====================================================================== 짝 맞추기
@dataclass
class _Open:
    """지금 말하는 중인(아직 끝나지 않은) 원문 문장."""
    id: int
    text: str
    t0: float  # 세션 시각
    t1: float
    first: float  # 첫 조각이 온 때 (monotonic)
    last: float


@dataclass
class _Wait:
    """끝났지만 아직 번역이 붙지 않은 원문 문장."""
    id: int
    at: float  # 끝낸 때 (monotonic)
    prefix: str = ""  # 문장이 끝나기 전에 먼저 끝난 번역 (통역이 한 문장을 둘로 옮긴 앞쪽)


@dataclass
class LiveAligner:
    """한 입력의 원문 조각과 번역 조각을 문장으로 묶고 짝지어 파이프라인 이벤트(partial, final, translation,
    merged)로 낸다. 화면 쪽은 이 PC 의 엔진으로 받아 적고 번역할 때와 똑같이 받는다."""

    speaker: str
    ev: object  # pipeline.Events
    ids: Callable[[], int]
    audio_time: Callable[[], float]  # 이 입력의 지금 소리 시각 (세션 시각)
    translate: Callable[[str, str], bool]  # (원문, 언어) → 번역하는가
    src_lang: str = "en"
    now: Callable[[], float] = time.monotonic
    is_echo: Callable[[str, float], bool] = lambda text, t: False
    on_final: Callable[[str, float, float], None] = lambda text, t0, t1: None
    open: _Open | None = None
    waiting: list = field(default_factory=list)
    tr: str = ""  # 아직 끝나지 않은 번역 문장
    tr_first: float = 0.0
    tr_last: float = 0.0
    resume_at: float = -1e9  # 서버에 소리를 다시 보내기 시작한 때 (조용함은 이때부터 다시 센다)
    carry: str = ""  # 지금 말하는 문장에 먼저 온 번역
    carry_id: int | None = None
    done: tuple | None = None  # (id, 번역) 마지막으로 번역을 붙인 줄 (늦게 온 번역을 이어 붙인다)

    def __post_init__(self):
        self.lock = threading.RLock()

    # ---------------------------------------------------------------- 들어오는 조각
    def on_in(self, chunk: str) -> None:
        if not chunk:
            return
        with self.lock:
            now = self.now()
            t = max(0.0, self.audio_time() - LAG_S)
            if self.open is None:
                if not chunk.strip():
                    return
                self.open = _Open(self.ids(), "", t, t, now, now)
            o = self.open
            o.text, o.last, o.t1 = _join(o.text, chunk), now, t
            done, rest = split_complete(o.text)
            if done:
                self._finalize(done)
                if rest:
                    self.open = _Open(self.ids(), rest, t, t, now, now)
            if self.open is not None:
                self.ev.partial(self.open.id, self.open.text, self.open.t0, self.speaker)

    def on_out(self, chunk: str) -> None:
        if not chunk or not self.translate("", self.src_lang):  # 번역하지 않는 입력 (번역 끔, 멈춤, 내 마이크)
            return
        with self.lock:
            now = self.now()
            if not self.tr.strip():
                self.tr_first = now
            self.tr, self.tr_last = _join(self.tr, chunk), now
            done, rest = split_complete(self.tr)
            if done:
                first = self.tr_first
                self.tr, self.tr_first = rest, (now if rest else 0.0)
                self._deliver(done, first)
            if self.tr:
                self._draft()

    def tick(self) -> None:
        """시간으로 정하는 일 (0.2초마다): 말을 멈춘 문장 끝내기, 멈춘 번역 확정, 번역이 오지 않는 문장 마무리."""
        with self.lock:
            now = self.now()
            if self.open is not None and now - self.open.last >= SRC_IDLE_S:
                self._finalize(self.open.text)
            if self.tr.strip() and now - max(self.tr_last, self.resume_at) >= TR_IDLE_S:
                text, first = self.tr, self.tr_first
                self.tr, self.tr_first = "", 0.0
                self._deliver(text, first)
            if self.waiting and not self.tr.strip():
                quiet = now - max(self.tr_last, self.waiting[-1].at, self.resume_at)
                # 번역이 문장보다 먼저 끝나 이미 붙어 있으면 조금만, 아직 없으면 통역이 건너뛴 것으로 볼 만큼 기다린다
                if quiet >= (TR_IDLE_S if all(w.prefix for w in self.waiting) else AWAIT_IDLE_S):
                    self._expire()

    def finish(self) -> None:
        """남은 것을 모두 마무리한다 (연결을 끊고 이 PC 의 엔진으로 바꿀 때, 끝낼 때)."""
        with self.lock:
            if self.open is not None:
                self._finalize(self.open.text)
            if self.tr.strip():
                text, first = self.tr, self.tr_first
                self.tr = ""
                self._deliver(text, first)
            self._expire()

    def idle(self) -> bool:
        with self.lock:
            return self.open is None and not self.waiting and not self.tr.strip()

    # ---------------------------------------------------------------- 안쪽
    def _owned_by_open(self, first: float) -> bool:
        """그 번역 문장이 지금 말하는 문장의 것인가 (그 문장이 시작된 뒤에 번역이 시작됐다)."""
        return self.open is not None and first >= self.open.first + OWN_DELTA_S

    def _finalize(self, text: str) -> None:
        o, self.open = self.open, None
        if o is None:
            return
        text = text.strip()
        carry = self.carry if self.carry_id == o.id else ""
        self.carry, self.carry_id = "", None
        t1 = max(o.t1, o.t0 + 0.2)
        if not text or self.is_echo(text, o.t0):  # 스피커 소리가 마이크로 들어간 것: 버린다
            self.ev.final(o.id, "", "", o.t0, t1, self.speaker, False, 0)
            return
        auto = self.src_lang in ("", "auto", None)
        lang = "ko" if looks_korean(text, "" if auto else self.src_lang) else ("en" if auto else self.src_lang)
        will = bool(self.translate(text, lang))
        self.ev.final(o.id, text, lang, o.t0, t1, self.speaker, will, 0)
        self.on_final(text, o.t0, t1)
        if will:
            self.waiting.append(_Wait(o.id, self.now(), carry))

    def _deliver(self, text: str, first: float) -> None:
        """끝난 번역 문장 하나를 원문 줄에 붙인다."""
        text = text.strip()
        if not text:
            return
        if self.waiting and self._owned_by_open(first) and first >= self.waiting[-1].at:
            self._expire()  # 기다리던 문장들은 통역이 건너뛰었다: 번역 없이 마무리하고 이 번역은 지금 문장 것
        if self.waiting:
            ids = [w.id for w in self.waiting]
            full = _join(" ".join(w.prefix for w in self.waiting if w.prefix), " " + text)
            if len(ids) > 1:
                self.ev.merged(ids[:-1], ids[-1])
            self.ev.translation(ids[-1], full, True)
            self.done, self.waiting = (ids[-1], full), []
        elif self.open is not None and (self._owned_by_open(first) or self.done is None):
            o = self.open
            self.carry = _join(self.carry, " " + text) if self.carry_id == o.id else text
            self.carry_id = o.id
            self.ev.translation(o.id, self.carry, False)
        elif self.done is not None:  # 원문 줄은 이미 번역을 받았다: 늦게 끝난 뒷부분을 이어 붙인다
            i, prev = self.done
            full = _join(prev, " " + text)
            self.ev.translation(i, full, True)
            self.done = (i, full)

    def _draft(self) -> None:
        """끝나지 않은 번역을 임시로 보여 준다 (그 번역이 붙을 줄에)."""
        own_open = self._owned_by_open(self.tr_first) and \
            (not self.waiting or self.tr_first >= self.waiting[-1].at)
        if self.waiting and not own_open:
            w = self.waiting[0]
            self.ev.translation(w.id, _join(w.prefix, " " + self.tr), False)
        elif self.open is not None and (own_open or self.done is None):
            pre = self.carry if self.carry_id == self.open.id else ""
            self.ev.translation(self.open.id, _join(pre, " " + self.tr), False)

    def _expire(self) -> None:
        for w in self.waiting:
            self.ev.translation(w.id, w.prefix, True)
            if w.prefix:
                self.done = (w.id, w.prefix)
        self.waiting = []


# ====================================================================== 보내기, 받기
@dataclass
class _Gate:
    """입력 하나의 소리 문: 100ms 조각으로 자르고, 조용한 동안은 보내지 않는다 (feed 스레드)."""
    buf: bytearray = field(default_factory=bytearray)
    pre: collections.deque = field(default_factory=lambda: collections.deque(maxlen=PRE_ROLL))
    open: bool = False
    last_loud: float = -1e9
    fed: float = 0.0  # 마지막으로 소리 조각이 들어온 때 (time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)


class _Stream:
    """입력 하나의 Live 연결 (이벤트 루프 스레드에서만 다룬다)."""

    def __init__(self, eng: "LiveEngine", speaker: str):
        self.eng = eng
        self.speaker = speaker
        self.q: asyncio.Queue = asyncio.Queue()
        self.handle: str | None = None  # 이어 붙이기 표
        self.pending: bytes | None = None  # 꺼냈지만 아직 못 보낸 조각 (다시 연결하면 먼저 보낸다)
        self.connected = False
        self.fails = 0
        self.fail_since = 0.0
        self.last_voice = 0.0  # 마지막으로 말소리 조각을 줄에 넣은 때
        self.got_msg = False  # 이번 연결에서 서버 메시지를 받았는가 (잘 쓰던 연결이 끊긴 것과 연결 실패를 가른다)
        self.aligner = LiveAligner(
            speaker, eng.ev, eng.ids, lambda: eng.audio_time(speaker), eng.translate_rule(speaker),
            src_lang=eng.cfg.source_language or "en",
            is_echo=(eng.is_echo if speaker == "me" else (lambda text, t: False)),
            on_final=(lambda text, t0, t1: eng.note_other(text, t0, t1)) if speaker != "me" else
            (lambda text, t0, t1: None))
        self.task = asyncio.ensure_future(self._run())

    async def _run(self) -> None:
        from google.genai import types  # noqa: F401  (첫 연결 전에 불러 둔다)

        while True:
            if self.pending is None:
                chunk = await self.q.get()
                if chunk is None:  # 연결이 없는 동안 온 '소리 끝' 표시: 보낼 것이 없다
                    continue
                self.pending = chunk
            t_conn = time.monotonic()
            self.got_msg = False
            try:
                async with self.eng.client.aio.live.connect(model=self.eng.model,
                                                            config=self.eng.config(self.handle)) as s:
                    self.connected = True
                    if self.fails:
                        self.eng.ev.status(f"Gemini Live 다시 연결됨 ({self.eng.where(self.speaker)})")
                    self.fails = 0
                    await self._pump(s)
                self.connected = False
            except asyncio.CancelledError:
                self.connected = False
                raise
            except Exception as e:  # noqa: BLE001
                self.connected = False
                if self.got_msg and time.monotonic() - t_conn > 3.0:
                    continue  # 잘 쓰던 연결이 끊겼다 (10분 제한 등): 이어 붙여 바로 다시
                now = time.monotonic()
                if not self.fails:
                    self.fail_since = now
                self.fails += 1
                if self.handle and self.fails >= 2:
                    self.handle = None  # 이어 붙이기 표가 낡았을 수 있다: 맥락 없이 새로
                if self.fails >= FAILS_BEFORE_FALLBACK and now - self.fail_since >= FAIL_SPAN_S:
                    self.eng.fail(f"{self.eng.where(self.speaker)}: {_short(e)}")
                    return
                if self.fails == 1:
                    self.eng.ev.status(f"Gemini Live 연결이 끊겨 다시 연결하는 중… ({_short(e)})")
                await asyncio.sleep(min(4.0, BACKOFF_S * 2 ** self.fails))

    async def _pump(self, s) -> None:
        send = asyncio.ensure_future(self._send(s))
        recv = asyncio.ensure_future(self._recv(s))
        try:
            done, _ = await asyncio.wait({send, recv}, return_when=asyncio.FIRST_COMPLETED)
        finally:  # 한쪽이 끝났거나 이 연결을 닫는다 (취소 포함): 다른 쪽도 멈춘다
            for t in (send, recv):
                t.cancel()
            await asyncio.gather(send, recv, return_exceptions=True)
        for t in done:
            exc = None if t.cancelled() else t.exception()
            if exc is not None:
                raise exc

    async def _send(self, s) -> None:
        from google.genai import types

        while True:
            if self.pending is None:
                try:
                    chunk = await asyncio.wait_for(self.q.get(), timeout=IDLE_CLOSE_S)
                except asyncio.TimeoutError:
                    return  # 오래 조용하다: 연결을 닫는다 (다시 말하면 이어 붙여 연결)
                if chunk is None:  # 말이 멈췄다
                    await self._drain(s, types)
                    continue
                self.pending = chunk
            await s.send_realtime_input(audio=types.Blob(data=self.pending, mime_type=f"audio/pcm;rate={SR}"))
            self.pending = None

    async def _drain(self, s, types) -> None:
        """남은 원문, 번역이 다 나올 때까지 조용한 소리를 보내고(새 말소리가 오면 그만) '소리 끝' 을 알린다."""
        end = time.monotonic() + DRAIN_MAX_S
        if not self.aligner.idle():
            self.aligner.resume_at = self.aligner.now()  # 서버가 남은 것을 내놓을 시간을 다시 준다
        while self.q.empty() and not self.aligner.idle() and time.monotonic() < end:
            await s.send_realtime_input(audio=types.Blob(data=SILENCE, mime_type=f"audio/pcm;rate={SR}"))
            await asyncio.sleep(CHUNK_BYTES / 2 / SR)
        if self.q.empty():
            await s.send_realtime_input(audio_stream_end=True)

    async def _recv(self, s) -> None:
        while True:
            async for msg in s.receive():
                self.got_msg = True
                u = msg.session_resumption_update
                if u is not None and u.resumable and u.new_handle:
                    self.handle = u.new_handle
                if msg.go_away is not None:
                    return  # 곧 끊긴다: 이어 붙여 새로 연결
                sc = msg.server_content
                if sc is None:
                    continue
                it = sc.input_transcription
                if it is not None and it.text:
                    self.aligner.on_in(it.text)
                ot = sc.output_transcription
                if ot is not None and ot.text:
                    self.aligner.on_out(ot.text)
                out = self.eng.audio_out
                mt = getattr(sc, "model_turn", None)
                if out is not None and mt is not None:  # 통역 소리 (24 kHz 16비트 PCM 조각)
                    for part in mt.parts or ():
                        blob = getattr(part, "inline_data", None)
                        if blob is not None and blob.data:
                            out(self.speaker, blob.data, pcm_rate(blob.mime_type))


def _short(e: Exception) -> str:
    return (str(e) or type(e).__name__).splitlines()[0][:160]


class LiveEngine:
    """입력마다 Gemini Live 연결을 두고 소리를 보내 원문, 번역을 이벤트로 낸다. 모든 연결은 이벤트 루프 스레드 하나에서."""

    external = True
    label = "Gemini Live"
    device = "CLOUD"

    def __init__(self, cfg, events, ids: Callable[[], int], glossary=None,
                 mt_paused: Callable[[], bool] = lambda: False, on_fail: Callable[[str], None] | None = None,
                 audio_out: Callable[[str, bytes, int], None] | None = None):
        from .cloud import get_key

        key = get_key("gemini")
        if not key:
            raise RuntimeError("Gemini API 키가 없습니다. 설정 > 클라우드 API 에서 넣어 주세요")
        self.cfg, self.ev, self.ids, self.glossary = cfg, events, ids, glossary
        self.mt_paused = mt_paused
        self.on_fail = on_fail or (lambda msg: None)
        self.audio_out = audio_out  # 통역 소리 (입력, 16비트 PCM, 표본 수): 고르면 이어폰으로 (app/speech.py)
        self.model = live_model(cfg)
        self.target = target_code(getattr(cfg, "target_language", "한국어"))
        self.client = make_client(key)
        self.streams: dict[str, _Stream] = {}
        self._gates: dict[str, _Gate] = {}
        self._audio_t: dict[str, float] = {}
        self._last_voice_put = 0.0
        self._recent_other: collections.deque = collections.deque(maxlen=20)  # (t0, t1, 원문) 에코 판정용
        self.failed = False
        self.closed = False
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, name="gemini-live", daemon=True)
        self._thread.start()
        self._tick = asyncio.run_coroutine_threadsafe(self._ticker(), self.loop)

    # ---------------------------------------------------------------- 설정
    def config(self, handle: str | None):
        from google.genai import types

        return types.LiveConnectConfig(
            response_modalities=["AUDIO"],  # 통역 모델은 소리로 답한다 (통역 소리를 켜면 이어폰으로 튼다)
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            translation_config=types.TranslationConfig(target_language_code=self.target, echo_target_language=False),
            system_instruction=self.instruction() or None,
            session_resumption=types.SessionResumptionConfig(handle=handle),
            context_window_compression=types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow()),
        )

    def instruction(self) -> str:
        parts = ["Live captions for a meeting. Keep product names, model names and paper titles in English."]
        extra = (getattr(self.cfg, "mt_extra_prompt", "") or "").strip()
        if extra:
            parts.append(extra)
        g = self.glossary
        if g:  # 용어집을 켰을 때만
            parts.append("Glossary (source → target):\n" + g.for_prompt(g.terms[:60]))
        return "\n".join(parts)

    def translate_rule(self, speaker: str) -> Callable[[str, str], bool]:
        def rule(text: str, lang: str) -> bool:
            c = self.cfg
            if not c.mt_enabled or self.mt_paused() or c.source_language == "ko":
                return False
            if speaker == "me" and not c.mic_translate:
                return False
            return not (text and looks_korean(text, lang))
        return rule

    def where(self, speaker: str) -> str:
        return {"other": "PC 소리", "me": "내 마이크", "room": "마이크"}.get(speaker, speaker)

    def audio_time(self, speaker: str) -> float:
        return self._audio_t.get(speaker, 0.0)

    def note_other(self, text: str, t0: float, t1: float) -> None:
        self._recent_other.append((t0, t1, text))

    def is_echo(self, text: str, t0: float) -> bool:
        return any(abs(t0 - a) <= ECHO_WINDOW_S and _similar(text, other) >= ECHO_SIMILARITY
                   for a, _, other in list(self._recent_other))

    # ---------------------------------------------------------------- 바깥에서 (다른 스레드)
    def check(self, timeout: float = 20.0) -> None:
        """한 번 연결해 보고 닫는다 (키, 모델, 인터넷 확인). 안 되면 예외."""
        async def probe():
            async with self.client.aio.live.connect(model=self.model, config=self.config(None)):
                pass
        asyncio.run_coroutine_threadsafe(probe(), self.loop).result(timeout)

    def feed(self, speaker: str, audio: np.ndarray, t_end: float) -> None:
        """입력 장치 스레드에서: 소리 조각 (16 kHz mono float32)."""
        if self.closed or self.failed:
            return
        self._audio_t[speaker] = t_end
        g = self._gates.setdefault(speaker, _Gate())
        g.fed = time.monotonic()
        if not audio.size:
            return
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        with g.lock:
            g.buf += pcm
            while len(g.buf) >= CHUNK_BYTES:
                chunk = bytes(g.buf[:CHUNK_BYTES])
                del g.buf[:CHUNK_BYTES]
                self._gate(speaker, g, chunk, t_end)

    def _gate(self, speaker: str, g: _Gate, chunk: bytes, t: float) -> None:
        x = np.frombuffer(chunk, "<i2").astype(np.float32) / 32768.0
        loud = 20 * np.log10(float(np.sqrt(np.mean(x * x))) + 1e-9) > GATE_DB
        if loud:
            g.last_loud = t
        if g.open:
            self._put(speaker, chunk)
            if not loud and t - g.last_loud > GATE_HOLD_S:
                g.open = False
                self._put(speaker, None)
        elif loud:
            g.open = True
            for c in g.pre:
                self._put(speaker, c)
            g.pre.clear()
            self._put(speaker, chunk)
        else:
            g.pre.append(chunk)

    def flush(self, speaker: str) -> None:
        """그 입력이 멈췄다 (떼어 냄, 일시정지): 남은 소리를 보내고 '소리 끝' 을 알린다."""
        g = self._gates.get(speaker)
        if g is None or self.closed:
            return
        with g.lock:
            if g.open and g.buf:
                self._put(speaker, bytes(g.buf))
            g.buf.clear()
            g.pre.clear()
            if g.open:
                g.open = False
                self._put(speaker, None)

    def _put(self, speaker: str, chunk: bytes | None) -> None:
        if chunk is not None:
            self._last_voice_put = time.monotonic()
        try:
            self.loop.call_soon_threadsafe(self._enqueue, speaker, chunk)
        except RuntimeError:  # 루프를 닫았다
            pass

    def idle(self) -> bool:
        """보낼 소리, 올 원문, 번역이 남아 있지 않다 (마지막 말소리 뒤 SETTLE_S 는 더 올 수 있어 바쁨)."""
        if self.failed or self.closed:
            return True
        if time.monotonic() - self._last_voice_put < SETTLE_S:
            return False
        for s in list(self.streams.values()):
            if s.pending is not None or not s.q.empty() or not s.aligner.idle():
                return False
        return True

    def set_language(self, code: str) -> None:
        for s in list(self.streams.values()):
            s.aligner.src_lang = code or "en"

    def connected(self) -> bool:
        return any(s.connected for s in list(self.streams.values()))

    def reset(self) -> None:
        """새 기록: 연결을 모두 닫고 맥락도 새로 (다음 소리에서 다시 연결)."""
        for g in list(self._gates.values()):
            with g.lock:
                g.buf.clear()
                g.pre.clear()
                g.open = False
        self._recent_other.clear()
        if not self.closed:
            try:
                asyncio.run_coroutine_threadsafe(self._drop_all(), self.loop).result(5.0)
            except Exception:  # noqa: BLE001
                pass

    def finish(self) -> None:
        """남은 문장을 모두 마무리한다 (이 PC 의 엔진으로 바꾸기 전에)."""
        for s in list(self.streams.values()):
            s.aligner.finish()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            asyncio.run_coroutine_threadsafe(self._shutdown(), self.loop).result(5.0)
        except Exception:  # noqa: BLE001
            pass
        self.loop.call_soon_threadsafe(self.loop.stop)
        if threading.current_thread() is not self._thread:
            self._thread.join(3.0)
            if not self._thread.is_alive():
                self.loop.close()

    def fail(self, msg: str) -> None:
        """(루프 스레드에서) 연결을 계속 못 한다: 남은 문장을 마무리하고 이 PC 의 엔진으로 바꾸게 알린다."""
        if self.failed:
            return
        self.failed = True
        for s in list(self.streams.values()):
            s.aligner.finish()
        threading.Thread(target=self.on_fail, args=(msg,), name="live-fallback", daemon=True).start()

    # ---------------------------------------------------------------- 루프 스레드
    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def _enqueue(self, speaker: str, chunk: bytes | None) -> None:
        if self.closed or self.failed:
            return
        s = self.streams.get(speaker)
        if s is None:
            s = self.streams[speaker] = _Stream(self, speaker)
        if chunk is not None:
            s.last_voice = time.monotonic()
        while s.q.qsize() >= QUEUE_MAX:  # 오래 끊겨 있다: 오래된 소리부터 버린다
            s.q.get_nowait()
        s.q.put_nowait(chunk)

    async def _shutdown(self) -> None:
        """연결과 시계(_ticker)를 모두 멈춘다 (루프를 닫기 전에)."""
        await self._drop_all()
        rest = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        for t in rest:
            t.cancel()
        await asyncio.gather(*rest, return_exceptions=True)

    async def _drop_all(self) -> None:
        streams, self.streams = list(self.streams.values()), {}
        for s in streams:
            s.task.cancel()
        await asyncio.gather(*(s.task for s in streams), return_exceptions=True)

    async def _ticker(self) -> None:
        warned = False
        while True:
            await asyncio.sleep(0.2)
            now = time.monotonic()
            for sp, g in list(self._gates.items()):
                if g.open and now - g.fed > INPUT_GAP_S:  # 입력이 멈췄다 (파일 끝 등): 남은 번역을 마저 받는다
                    self.flush(sp)
            for s in list(self.streams.values()):
                try:
                    s.aligner.tick()
                except Exception as e:  # noqa: BLE001
                    if not warned:
                        warned = True
                        self.ev.error(f"Gemini Live 결과를 정리하다 오류가 났습니다: {e}")
