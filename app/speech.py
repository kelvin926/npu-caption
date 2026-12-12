"""통역 소리 (고를 때만): 번역을 소리로 이어폰에 들려준다. 동시통역처럼.

- Gemini Live: 통역 모델(gemini-4-live-translate)은 번역을 소리로 답한다. 말한 사람의 억양, 빠르기, 목소리 높낮이를
  따르므로 여자가 말하면 여자 목소리, 남자가 말하면 남자 목소리로 나온다 (Google 설명). 그 소리를 그대로 튼다.
  이미 소리로 받고 있어 요금은 더 들지 않는다.
- 이 PC: 확정된 번역 문장을 Supertonic 3 (Supertone, ONNX, CPU 에서 돈다)으로 읽는다.
  말한 사람의 목소리 높이(기본 주파수)로 남녀를 가르고, 사람(화자 1, 2 …)마다 다른 목소리를 붙인다
  (남자 M1~M5, 여자 F1~F5). 말투, 감정까지 따라 하지는 않는다 (목소리 복제 모델은 무겁고 외장 GPU 가 있어야 한다).
  번역이 밀리면 조금 빠르게 읽고, 15초 넘게 밀리면 오래된 문장은 건너뛴다.
- 다시 받아 적히지 않게: 통역 소리는 이 프로그램이 내므로 'PC 전체 소리(이 프로그램 제외)', 앱 하나만 받기에는 들어가지
  않는다. 회의 앱 장치를 통째로 받을 때(새 Teams 등)는 그 장치가 가상 케이블(CABLE)이 아니면 틀지 않는다
  (pipeline.speech_blocked). 스피커 소리가 마이크로 들어온 통역은 최근에 읽은 문장과 비교해 버린다 (is_echo).
- 내 마이크('나')의 말은 읽지 않는다 (내가 한 말을 다시 들을 필요는 없다).

Supertonic 3 의 추론 코드(텍스트 전처리, 잡음에서 소리 만들기)는 Supertone 의 예제(github.com/supertone-inc/supertonic,
MIT)를 따랐다. 모델 가중치는 BigScience Open RAIL-M 라이선스 (AI 로 만든 소리임을 숨기지 않을 것 등).
"""
from __future__ import annotations

import collections
import json
import os
import queue
import re
import threading
import time
from pathlib import Path
from typing import Callable
from unicodedata import normalize

import numpy as np

from .config import MODELS_DIR

TTS_REPO = "Supertone/supertonic-3"
TTS_REVISION = "3cadd1ee6394adea1bd021217a0e650ede09a323"  # 2026-05-18 판 (받은 파일이 바뀌지 않게 고정)
TTS_PATTERNS = ["onnx/*", "voice_styles/*", "LICENSE", "config.json"]
TTS_DIR = MODELS_DIR / "supertonic-3"
TTS_SIZE_MB = 400
TTS_FILES = ("duration_predictor.onnx", "text_encoder.onnx", "vector_estimator.onnx", "vocoder.onnx",
             "tts.json", "unicode_indexer.json")
# Supertonic 3 이 읽을 수 있는 언어 (번역할 언어 코드 기준)
TTS_LANGS = {"ko", "en", "ja", "de", "fr", "es", "vi"}
MALE = ["M1", "M2", "M3", "M4", "M5"]
FEMALE = ["F1", "F2", "F3", "F4", "F5"]
F0_SPLIT = 160.0  # 목소리 높이(Hz) 가 이보다 높으면 여자 목소리로 (남자 평균 약 120, 여자 약 210)
F0_MARGIN = 15.0  # 이미 정한 목소리는 높이가 경계에서 이만큼 넘게 벗어나야 남녀를 바꾼다
# 목소리마다의 높이 (Hz, 한국어 두 문장을 읽혀 잰 값, 2026-12-11)
VOICE_F0 = {"M1": 155, "M2": 99, "M3": 103, "M4": 122, "M5": 88,
            "F1": 210, "F2": 250, "F3": 192, "F4": 190, "F5": 164}
# 잡음을 걷어 내는 단계 수. Supertone 기본은 8 이지만 6 도 알아듣기는 같다 (한국어 12문장을 Whisper 로 받아 적은
# 글자 오류율: 8 단계 0.8%, 6 단계 0%, 5 단계 0.5%, 4 단계 1.5%, 2026-12-11). 6 이면 한 문장 0.37 → 0.27초
TTS_STEPS = 6
BASE_SPEED = 1.1  # 모델을 미리 돌려 둘 때의 빠르기
# 읽는 빠르기: 상대가 말하는 빠르기에 맞춘다 (동시통역사처럼). 상대가 한 말의 통역을 목소리 본래 빠르기로 읽으면
# 몇 초인지를 상대가 그 말을 한 초로 나눈 값(pace, 사람마다 잼)에, 사용자가 메뉴 막대로 고른 '상대보다 몇 배'
# (통역을 상대 말의 몇 분의 1 시간에 끝낼지)를 곱한다. 상대가 빨리 말하면 빨라지고 천천히 말하면 느려진다.
# 목소리 본래 빠르기(1배 = 한국어 초당 6.1글자, 빈칸 빼고)보다 느리게는 읽지 않고 4배를 넘지 않는다.
# 한국어 문장을 Whisper 로 다시 받아 적은 글자 오류율 (2026-12-11):
# - 모델 자체 빠르기: 1.2배 0.3%, 1.25배 0%, 1.3배 1.7% (한 문장 17%), 1.4배 9%, 1.6배 44% → 모델은 1.25배까지만
# - 그 위는 음높이를 그대로 두고 소리를 줄인다 (WSOLA, 동영상 배속처럼). 16문장: 2배 3.9%, 2.5배 4.3%, 3배 10%,
#   3.5배 38%, 4배 55%. 모델 1배에서 다 줄이거나 (3배 20%) 문장 안 쉼을 먼저 줄여도 (3배 12%) 낫지 않았다
RATE_RANGE = (1.0, 4.0)  # 실제로 읽는 빠르기 (목소리 본래 빠르기의 몇 배)
PACE_RANGE = (1.0, 3.0)  # 상대보다 몇 배 (메뉴 막대): 1배면 상대가 말한 시간만큼, 2배면 그 절반에 읽는다
DEFAULT_PACE = 1.5
PACE_PRIOR = 1.0  # 아직 재지 못했을 때 가정하는 pace (보통 빠르기 영어 → 한국어가 0.9~1.1)
PACE_PRIOR_S = 4.0  # 그 가정을 상대 말 몇 초어치로 칠지 (재는 만큼 실제 값으로 옮겨 간다)
PACE_HALF_S = 12.0  # 최근 말일수록 크게 친다: 상대 말 이만큼 앞의 것은 절반만 (빠르기가 바뀌면 20초 안팎이면 따라간다)
PACE_JUMP = 1.25  # 지금 문장을 갑자기 빨리 말하면 이만큼까지는 바로 따라간다
CPS_KO = 6.1  # 목소리 본래 빠르기에서 초당 글자 (빈칸 뺌, 한국어). 읽을 때마다 실제 소리 길이로 고쳐 간다
MODEL_MAX_SPEED = 1.25
FAST_AFTER_S = 1.0  # 밀린 소리가 이만큼 넘으면 더 빠르게 읽는다 (그 두 배를 넘으면 더욱)
CATCHUP = (1.0, 1.1, 1.2)  # 밀린 정도에 따라 빠르기에 곱한다
PIECE_GAP_S = 0.12  # 문장 조각 사이 쉼
MIN_PIECE_CHARS = 6  # 이보다 짧은 문장("네.")은 다음 문장과 함께 만든다
# 새 문장을 읽으려 할 때 아직 틀지 않은 소리가 이만큼 넘게 밀려 있으면, 지금 나오는 문장만 마저 틀고 밀린 문장들은 버린다
# (통역이 말보다 계속 늦어지지 않게, 동시통역사처럼). 자막에는 모두 남는다.
LAG_LIMIT_S = 6.0
# 만든 소리 앞뒤의 조용한 부분: Supertonic 은 한 문장(평균 3초)에 앞 0.45초, 뒤 0.57초가 조용했다 (2026-12-11).
# 이만큼만 남기고 잘라 문장 사이가 늘어지지 않게 한다
TRIM_LEAD_S = 0.04
TRIM_TAIL_S = 0.10
JOB_GAP_S = 0.2  # 앞 문장 소리가 아직 나오는 중일 때 다음 문장 앞에 두는 쉼
LIVE_MAX_S = 8.0  # Gemini 통역 소리가 이만큼 넘게 쌓이면 (끊겼다 이어질 때 몰려옴) 오래된 것부터 버린다
LIVE_CATCHUP_S = 1.0  # Gemini 통역 소리가 이만큼 넘게 밀려 있으면 말 사이의 조용한 조각을 건너뛴다
LIVE_WINDOW_S = 30.0  # Gemini Live: 최근 이만큼 동안 들어온 말소리와 나온 통역 소리로 pace 를 잰다
ECHO_WINDOW_S = 20.0
ECHO_SIMILARITY = 0.5
_VIRTUAL = ("cable", "vb-audio", "virtual", "voicemeeter", "blackhole", "loopback")


# 소리 크기: 통역 소리를 회의 소리만큼 크게 맞춘다. Supertonic 은 말소리 RMS 약 -24 dBFS, Gemini Live 는 -19~-23 dBFS 로
# 회의, 동영상 소리(-14~-18)보다 작았다 (2026-12-11). 말소리 RMS 를 -16 dBFS 에 맞추고 사용자 크기(10~200%)를 곱한 뒤
# 넘치는 꼭대기는 부드럽게 눌러(soft limit) 찢어지지 않게 한다.
TARGET_DB = -16.0
MAX_GAIN_DB = 18.0
VOLUME_RANGE = (0.1, 2.0)
SPEECH_WAIT = "wait"  # pipeline.speech_blocked: 통역 소리 장치를 아직 여는 중


def speech_db(x: np.ndarray, sr: int) -> float | None:
    """말소리 부분(30ms 조각 중 소리가 있는 것)의 RMS (dBFS). 거의 조용하면 None."""
    n = max(1, int(sr * 0.03))
    if len(x) < n:
        return None
    fr = np.asarray(x[: len(x) // n * n], np.float32).reshape(-1, n)
    r = np.sqrt((fr * fr).mean(axis=1))
    act = r[r > max(1e-3, float(r.max()) * 0.1)]
    if not len(act):
        return None
    return float(20 * np.log10(np.sqrt((act * act).mean()) + 1e-12))


def speech_seconds(x: np.ndarray, sr: int) -> float:
    """말한 시간: 처음 말소리부터 마지막 말소리까지 (30ms 조각이 가장 큰 조각의 5%(-26dB)를 넘으면 말소리).
    문장 앞뒤에 붙은 조용한 부분(앞 0.3초, 뒤 0.5초)은 빼고, 문장 안의 짧은 쉼은 말하는 빠르기에 넣는다."""
    n = max(1, int(sr * 0.03))
    if len(x) < n:
        return 0.0
    fr = np.asarray(x[: len(x) // n * n], np.float32).reshape(-1, n)
    r = np.sqrt((fr * fr).mean(axis=1))
    on = np.flatnonzero(r > max(1e-3, float(r.max()) * 0.05))
    return float((on[-1] - on[0] + 1) * n / sr) if len(on) else 0.0


def text_chars(text: str) -> int:
    """읽는 데 드는 시간을 셀 글자 수 (빈칸 뺌)."""
    return sum(1 for c in text if not c.isspace())


class Pace:
    """상대가 말하는 빠르기 (사람마다): 상대가 한 말의 통역을 목소리 본래 빠르기로 읽으면 걸릴 초 / 상대가 말한 초.

    번역 한 덩이(key)마다 상대가 말한 초와 읽을 글자 수를 모은다. 지금 덩이를 뺀 최근 덩이들로 재되, 상대 말
    PACE_HALF_S 초 앞의 것은 절반만 친다. 덜 쟀으면 가정한 값 쪽으로 당긴다 (그 사람이 처음이면 모두의 값,
    모두 처음이면 PACE_PRIOR). 지금 덩이가 그보다 빠르면 (갑자기 빨리 말하면) 그쪽으로 PACE_JUMP 배까지 바로."""

    def __init__(self, cps: float = CPS_KO):
        self.cps = cps
        self._keys: dict = {}  # key -> [사람, 말한 초, 글자 수] (넣은 차례)
        self._auto = 0
        self._lock = threading.Lock()

    def add(self, key, who, src_s: float, chars: int):
        with self._lock:
            if key is None:
                self._auto += 1
                key = ("auto", self._auto)
            e = self._keys.get(key)
            if e is None:
                e = self._keys[key] = [who, 0.0, 0]
                if len(self._keys) > 80:
                    del self._keys[next(iter(self._keys))]
            e[1] = max(e[1], float(src_s or 0.0))
            e[2] += int(chars)
        return key

    def calibrate(self, chars: int, natural_s: float) -> None:
        """실제로 만든 소리 길이(목소리 본래 빠르기로 환산)로 초당 글자를 고친다."""
        if natural_s > 0.5 and chars > 0:
            self.cps += 0.3 * (chars / natural_s - self.cps)

    def ratio(self, who, key=None) -> float:
        with self._lock:
            items = list(self._keys.items())
        cps = max(1.0, self.cps)
        g_n = g_s = g_age = p_n = p_s = p_age = 0.0
        cur = None
        for k, (w, s, c) in reversed(items):
            if k == key:
                cur = (s, c)
                continue
            if s <= 0:
                continue
            n = c / cps
            wt = 0.5 ** (g_age / PACE_HALF_S)
            g_n, g_s, g_age = g_n + wt * n, g_s + wt * s, g_age + s
            if w == who:
                wt = 0.5 ** (p_age / PACE_HALF_S)
                p_n, p_s, p_age = p_n + wt * n, p_s + wt * s, p_age + s
        g = (g_n + PACE_PRIOR * PACE_PRIOR_S) / (g_s + PACE_PRIOR_S)
        r = (p_n + g * PACE_PRIOR_S) / (p_s + PACE_PRIOR_S)
        if cur is not None and cur[0] >= 0.5:
            r = max(r, min(cur[1] / cps / cur[0], PACE_JUMP * r))
        return min(RATE_RANGE[1], r)


class ActiveMeter:
    """소리 조각 안의 말소리 시간: 30ms 조각이 최근 가장 큰 소리보다 30dB 안쪽이고 -55dBFS 를 넘으면 말소리.
    (가장 큰 소리는 10초에 절반씩 줄여, 크기가 바뀌어도 따라간다)"""

    def __init__(self):
        self.peak = 0.0

    def __call__(self, x: np.ndarray, sr: int) -> float:
        n = max(1, int(sr * 0.03))
        if len(x) < n:
            return 0.0
        fr = np.asarray(x[: len(x) // n * n], np.float32).reshape(-1, n)
        r = np.sqrt((fr * fr).mean(axis=1))
        self.peak = max(self.peak * 0.5 ** (len(x) / sr / 10.0), float(r.max()))
        thr = max(10 ** (-55 / 20), self.peak * 10 ** (-30 / 20))
        return float((r > thr).sum() * n / sr)


class LivePace:
    """Gemini Live 의 pace: 최근 LIVE_WINDOW_S 초 동안 Gemini 통역 소리의 말소리 시간 / 상대 말소리 시간
    (Gemini 목소리 본래 빠르기 기준. 덜 쟀으면 PACE_PRIOR 쪽으로 당긴다)."""

    def __init__(self):
        self._in: collections.deque = collections.deque()
        self._out: collections.deque = collections.deque()
        self._m_in = ActiveMeter()
        self._m_out = ActiveMeter()
        self._lock = threading.Lock()

    def _add(self, q, meter, x, sr) -> None:
        s = meter(x, sr)
        if s > 0:
            with self._lock:
                q.append((time.monotonic(), s))

    def heard(self, x: np.ndarray, sr: int) -> None:
        self._add(self._in, self._m_in, x, sr)

    def made(self, x: np.ndarray, sr: int) -> None:
        self._add(self._out, self._m_out, x, sr)

    def ratio(self) -> float:
        lo = time.monotonic() - LIVE_WINDOW_S
        with self._lock:
            for q in (self._in, self._out):
                while q and q[0][0] < lo:
                    q.popleft()
            si = sum(s for _, s in self._in)
            so = sum(s for _, s in self._out)
        return min(RATE_RANGE[1], (so + PACE_PRIOR * PACE_PRIOR_S) / (si + PACE_PRIOR_S))


def gain_for(db: float | None) -> float:
    """말소리를 TARGET_DB 로 맞출 배율 (-12~+18 dB 안에서)."""
    if db is None:
        return 1.0
    return float(10 ** (min(MAX_GAIN_DB, max(-12.0, TARGET_DB - db)) / 20))


def trim_silence(x: np.ndarray, sr: int, lead: float = TRIM_LEAD_S, tail: float = TRIM_TAIL_S) -> np.ndarray:
    """앞뒤의 조용한 부분을 lead, tail 초만 남기고 잘라 낸다 (10ms 조각의 크기가 가장 큰 조각의 3% 아래면 조용함)."""
    n = max(1, int(sr * 0.01))
    if len(x) < 3 * n:
        return x
    e = np.sqrt((np.asarray(x[: len(x) // n * n], np.float32).reshape(-1, n) ** 2).mean(axis=1))
    on = np.flatnonzero(e > max(1e-4, float(e.max()) * 0.03))
    if not len(on):
        return x[:0]
    a = max(0, on[0] * n - int(lead * sr))
    b = min(len(x), (on[-1] + 1) * n + int(tail * sr))
    return x[a:b]


def soft_limit(y: np.ndarray, knee: float = 0.8) -> np.ndarray:
    """knee 를 넘는 꼭대기만 부드럽게 눌러 1.0 을 넘지 않게 (그냥 자르면 찢어지는 소리가 난다)."""
    a = np.abs(y)
    over = a > knee
    if not over.any():
        return y
    y = y.copy()
    room = 1.0 - knee
    y[over] = np.sign(y[over]) * (knee + room * np.tanh((a[over] - knee) / room))
    return y


class Stretcher:
    """음높이는 그대로 두고 빠르게 (WSOLA: 25ms 조각을 겹쳐 잇되, 이음매가 가장 비슷한 자리를 골라 잇는다).
    흘러 들어오는 소리(Gemini Live)도 조각조각 넣을 수 있다. 한 문장이면 process(x, final=True)."""

    def __init__(self, sr: int, rate: float = 1.0, frame_ms: float = 25.0, tol_ms: float = 8.0):
        self.sr = int(sr)
        self.rate = float(rate)
        self.n = max(16, int(sr * frame_ms / 1000) // 2 * 2)
        self.hs = self.n // 2
        self.tol = int(sr * tol_ms / 1000)
        self.win = np.hanning(self.n + 1)[: self.n].astype(np.float32)  # 반씩 겹치면 합이 1
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros(0, np.float32)
        self.base = 0  # buf[0] 의 입력 자리
        self.pos = 0.0  # 다음 조각의 입력 자리 (속도대로 나아감)
        self.prev: int | None = None  # 앞 조각을 가져온 입력 자리
        self.acc = np.zeros(self.n, np.float32)

    def _seg(self, a: int, b: int) -> np.ndarray:
        """입력 [a, b), 아직 없거나 끝을 넘은 부분은 0."""
        s = self.buf[max(0, a - self.base): max(0, b - self.base)]
        if len(s) < b - a:
            s = np.concatenate([s, np.zeros(b - a - len(s), np.float32)])
        return s

    def process(self, x: np.ndarray, final: bool = False) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if abs(self.rate - 1.0) < 0.01 and self.prev is None:
            return x  # 빠르게 하지 않으면 그대로
        self.buf = np.concatenate([self.buf, x])
        end = self.base + len(self.buf)
        outs = []
        while True:
            nominal = int(round(self.pos))
            if nominal >= end:
                break
            if self.prev is None:
                if nominal + self.n > end and not final:
                    break
                start = nominal
            else:
                if max(nominal + self.tol + self.n, self.prev + self.hs + self.n) > end and not final:
                    break
                tmpl = self._seg(self.prev + self.hs, self.prev + self.hs + self.n)  # 앞 조각이 이어질 소리
                lo = max(self.base, nominal - self.tol)
                region = self._seg(lo, nominal + self.tol + self.n)
                c = np.correlate(region[::2], tmpl[::2], "valid")
                start = lo + 2 * int(np.argmax(c)) if len(c) else nominal
            self.acc += self._seg(start, start + self.n) * self.win
            outs.append(self.acc[: self.hs].copy())
            self.acc = np.concatenate([self.acc[self.hs:], np.zeros(self.hs, np.float32)])
            self.prev = start
            self.pos += self.hs * self.rate
            keep = min(self.prev + self.hs, int(self.pos) - self.tol)  # 더 쓰지 않을 앞부분은 버린다
            if keep > self.base:
                self.buf = self.buf[keep - self.base:]
                self.base = keep
        if final:
            outs.append(self.acc[: self.hs].copy())
            self.reset()
        return np.concatenate(outs) if outs else np.zeros(0, np.float32)


def time_stretch(x: np.ndarray, rate: float, sr: int) -> np.ndarray:
    """한 덩어리 소리를 음높이 그대로 rate 배 빠르게."""
    if abs(rate - 1.0) < 0.01 or len(x) < sr * 0.05:
        return np.asarray(x, np.float32)
    return Stretcher(sr, rate).process(x, final=True)[: int(len(x) / rate)]


class Leveler:
    """흘러 들어오는 소리(Gemini Live)의 크기를 천천히 맞춘다: 말소리 크기를 지수 평균으로 따라가고, 배율은 조각 안에서 이어지게."""

    def __init__(self):
        self.db: float | None = None
        self.gain = 1.0

    def __call__(self, x: np.ndarray, sr: int) -> np.ndarray:
        d = speech_db(x, sr)
        if d is not None:
            self.db = d if self.db is None else 0.8 * self.db + 0.2 * d
        g = gain_for(self.db)
        ramp = np.linspace(self.gain, g, len(x), endpoint=False, dtype=np.float32) if len(x) else x
        self.gain = g
        return (x * ramp).astype(np.float32)


def is_virtual(name: str) -> bool:
    n = (name or "").lower()
    return any(k in n for k in _VIRTUAL)


def same_device(label: str, name: str) -> bool:
    """받는 소리의 표시('PC 소리 (스피커(Realtek(R) Audio))' 등)와 출력 장치 이름이 같은 장치인가."""
    inner = label[label.index(" (") + 2:-1] if " (" in label and label.endswith(")") else label

    def norm(s: str) -> str:
        return re.sub(r"\s+|\[loopback\]", "", (s or "").lower())

    a, b = norm(inner), norm(name)
    return bool(a and b) and (a in b or b in a or a[:12] == b[:12])


def tts_ready(path: Path = TTS_DIR) -> bool:
    """이 PC 의 통역 목소리 모델(Supertonic 3)을 받아 두었는가."""
    return all((path / "onnx" / f).exists() for f in TTS_FILES) and (path / "voice_styles" / "F1.json").exists()


def download_tts(path: Path = TTS_DIR) -> Path:
    """Supertonic 3 을 받는다 (약 400MB, 받은 데서 이어 받음)."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=TTS_REPO, revision=TTS_REVISION, allow_patterns=TTS_PATTERNS, local_dir=str(path))
    return path


# ---------------------------------------------------------------- 목소리 높이로 남녀 가르기
def estimate_f0(audio: np.ndarray, sr: int = 16000) -> float | None:
    """말소리의 기본 주파수(Hz) 가운데값. 유성음이 모자라면 None.

    YIN: 30ms 창마다 차이 함수 d(tau) = sum (x[j] - x[j + tau])^2 (70~400Hz 의 tau) 를 FFT 로 구하고
    누적 평균으로 정규화해 처음으로 0.15 아래로 떨어지는 골을 주기로 본다."""
    x = np.asarray(audio, np.float32).ravel()
    if len(x) < int(sr * 0.3):
        return None
    lo, hi = int(sr / 400), int(sr / 70)
    w = int(sr * 0.03)  # 창 (70Hz 주기의 두 배쯤)
    size, hop = w + hi + 1, int(sr * 0.015)
    n = 1 + (len(x) - size) // hop
    if n <= 0:
        return None
    idx = np.arange(size)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx]
    rms = np.sqrt(np.mean(frames[:, :w] ** 2, axis=1))
    loud = rms > max(0.003, 0.25 * float(np.percentile(rms, 90)))
    frames = frames[loud]
    if len(frames) < 5:
        return None
    if len(frames) > 300:  # 긴 문장은 고르게 골라 쓴다
        frames = frames[np.linspace(0, len(frames) - 1, 300).astype(int)]
    frames = frames - frames.mean(axis=1, keepdims=True)
    nfft = 1 << int(np.ceil(np.log2(size + w)))
    a = np.fft.rfft(frames[:, :w], nfft, axis=1)
    b = np.fft.rfft(frames, nfft, axis=1)
    r = np.fft.irfft(np.conj(a) * b, nfft, axis=1)[:, :hi + 1]  # r(tau) = sum x[j] x[j + tau]
    sq = np.concatenate([np.zeros((len(frames), 1), np.float32), np.cumsum(frames ** 2, axis=1)], axis=1)
    taus = np.arange(hi + 1)
    e0 = sq[:, w:w + 1]
    et = sq[:, taus + w] - sq[:, taus]
    d = np.maximum(e0 + et - 2.0 * r, 0.0)
    cum = np.cumsum(d[:, 1:], axis=1) / taus[None, 1:]
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] / np.maximum(cum, 1e-9)
    f0s = []
    for row in cmnd:
        seg = row[lo:hi + 1]
        below = np.where(seg < 0.15)[0]
        if not len(below):
            continue
        t = below[0]
        while t + 1 < len(seg) and seg[t + 1] < seg[t]:  # 그 골의 바닥까지
            t += 1
        f0s.append(sr / (lo + t))
    if len(f0s) < 5:
        return None
    return float(np.median(f0s))


class VoiceBook:
    """말한 사람마다 목소리 하나: 목소리 높이로 남녀를 가르고, 그 사람과 높이가 가장 가까운 목소리를 붙인다
    (굵은 목소리는 굵게, 높은 목소리는 높게). 다른 사람이 이미 쓰는 목소리는 되도록 피한다."""

    def __init__(self) -> None:
        self._f0: dict[tuple, collections.deque] = {}
        self._voice: dict[tuple, str] = {}
        self._anon: dict[str, str] = {}  # 누군지 모를 때 남녀별로 한 목소리 (문장마다 목소리가 바뀌지 않게)
        self._last = "F1"

    @staticmethod
    def gender(f0: float | None) -> str | None:
        if f0 is None:
            return None
        return "F" if f0 >= F0_SPLIT else "M"

    def _nearest(self, g: str, f0: float, key: tuple | None) -> str:
        names = FEMALE if g == "F" else MALE
        used = {v for k, v in self._voice.items() if k != key}
        free = [n for n in names if n not in used] or names
        return min(free, key=lambda n: abs(VOICE_F0[n] - f0))

    def voice_for(self, source: str, person: int, f0: float | None) -> str:
        key = (source, person) if person else None
        if key is None:  # 누군지 모르면 이 문장의 목소리 높이로 남녀만 (같은 쪽이면 같은 목소리)
            g = self.gender(f0)
            if g is not None:
                if g not in self._anon:
                    self._anon[g] = self._nearest(g, f0, None)
                self._last = self._anon[g]
            return self._last
        hist = self._f0.setdefault(key, collections.deque(maxlen=15))
        if f0 is not None:
            hist.append(f0)
        cur = self._voice.get(key)
        if not hist:
            return cur or self._last
        med = float(np.median(hist))
        g = self.gender(med)
        if cur is not None and cur[0] != g and abs(med - F0_SPLIT) < F0_MARGIN:
            g = cur[0]  # 경계 근처에서는 남녀를 자꾸 바꾸지 않는다
        if cur is None or cur[0] != g:
            cur = self._nearest(g, med, key)
            self._voice[key] = cur
        self._last = cur
        return cur


# ---------------------------------------------------------------- Supertonic 3 (이 PC 의 목소리)
_REPLACE = {"–": "-", "‑": "-", "—": "-", "_": " ", "“": '"', "”": '"', "‘": "'",
            "’": "'", "´": "'", "`": "'", "[": " ", "]": " ", "|": " ", "/": " ", "#": " ",
            "→": " ", "←": " ", "@": " at "}
_END = re.compile(r"[.!?;:,'\")\]}…。」』】〉》›»]$")


def clean_text(text: str) -> str:
    """읽기 좋게: 자막용 표시(…, (메모) 등)를 떼고, 따옴표와 대시를 맞추고, 끝에 마침표."""
    t = (text or "").strip()
    t = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]\s*", " ", t)  # 괄호 안 설명은 읽지 않는다
    t = t.replace("…", ",").replace("...", ",")
    for k, v in _REPLACE.items():
        t = t.replace(k, v)
    t = re.sub(r"[♥☆♡©\\*~]", "", t)
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)
    t = re.sub(r",+", ",", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    if t and not _END.search(t):
        t += "."
    return t


def split_text(text: str, max_len: int = 120, sentences: bool = False) -> list[str]:
    """한 번에 읽을 만한 길이로 (문장 끝, 쉼표에서) 나눈다. sentences 면 문장마다 따로 (짧은 문장은 다음과 묶음)."""
    out, cur = [], ""
    for part in re.split(r"(?<=[.!?,])\s+", text):
        if cur and (len(cur) + 1 + len(part) > max_len
                    or (sentences and re.search(r"[.!?]$", cur) and len(cur) >= MIN_PIECE_CHARS)):
            out.append(cur)
            cur = part
        else:
            cur = f"{cur} {part}".strip()
    if cur:
        out.append(cur)
    return out


class _OrtModel:
    """ONNX Runtime 으로 한 모델 (OpenVINO 가 없을 때)."""

    def __init__(self, path: Path, threads: int):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def __call__(self, feeds: dict) -> np.ndarray:
        return self.s.run(None, feeds)[0]


class _OvModel:
    """OpenVINO CPU 로 한 모델. 같은 ONNX 를 그대로 읽는다 (Intel CPU 에서 ONNX Runtime 보다 3배쯤 빠름)."""

    def __init__(self, core, path: Path):
        # 지연 우선: 문장 하나를 빨리 (성능 코어 위주로 알맞은 스레드 수를 OpenVINO 가 고른다)
        self.cm = core.compile_model(str(path), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        self.req = self.cm.create_infer_request()
        self.out = self.cm.output(0)

    def __call__(self, feeds: dict) -> np.ndarray:
        return np.array(self.req.infer(feeds)[self.out], copy=True)


class Supertonic:
    """Supertonic 3 으로 글을 소리로 (CPU). synth() 는 한 스레드에서만 부른다.

    OpenVINO CPU 로 돌린다 (한국어 6.5초 소리를 0.3초 안팎에, Core Ultra 7 356H, 2026-12-11).
    OpenVINO 가 없거나 실패하면 ONNX Runtime (같은 소리, 3배쯤 느림).
    내장 GPU 는 쓰지 않는다: 같은 길이를 되풀이하면 5배 빠르지만 문장 길이가 바뀔 때마다 다시 컴파일해
    실제 회의에서는 한 문장에 17초가 걸렸다 (받아 적기, 번역도 내장 GPU 를 쓴다)."""

    def __init__(self, path: Path = TTS_DIR, threads: int | None = None, backend: str = "auto"):
        onnx = Path(path) / "onnx"
        self.path = Path(path)
        names = ("duration_predictor", "text_encoder", "vector_estimator", "vocoder")
        models = None
        if backend in ("auto", "openvino"):
            try:
                import openvino as ov

                from .config import CACHE_DIR

                core = ov.Core()
                try:
                    core.set_property({"CACHE_DIR": str(CACHE_DIR / "supertonic")})  # 다음에 켤 때 빨리
                except Exception:  # noqa: BLE001
                    pass
                models = [_OvModel(core, onnx / f"{n}.onnx") for n in names]
                self.backend = "OpenVINO CPU"
            except Exception:  # noqa: BLE001
                if backend == "openvino":
                    raise
        if models is None:
            # 스레드를 늘리면 효율 코어까지 써서 오히려 느려진다 (2 가 가장 빨랐음)
            models = [_OrtModel(onnx / f"{n}.onnx", threads or 2) for n in names]
            self.backend = "ONNX Runtime CPU"
        self.dp, self.enc, self.est, self.voc = models
        cfgs = json.loads((onnx / "tts.json").read_text(encoding="utf-8"))
        self.sr = int(cfgs["ae"]["sample_rate"])
        self.chunk = int(cfgs["ae"]["base_chunk_size"]) * int(cfgs["ttl"]["chunk_compress_factor"])
        self.ldim = int(cfgs["ttl"]["latent_dim"]) * int(cfgs["ttl"]["chunk_compress_factor"])
        self.indexer = json.loads((onnx / "unicode_indexer.json").read_text(encoding="utf-8"))
        self._styles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._rng = np.random.default_rng(0)

    def style(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        if name not in self._styles:
            v = json.loads((self.path / "voice_styles" / f"{name}.json").read_text(encoding="utf-8"))
            ttl = np.array(v["style_ttl"]["data"], np.float32).reshape(1, *v["style_ttl"]["dims"][1:])
            dp = np.array(v["style_dp"]["data"], np.float32).reshape(1, *v["style_dp"]["dims"][1:])
            self._styles[name] = (ttl, dp)
        return self._styles[name]

    def _ids(self, text: str, lang: str) -> np.ndarray:
        t = f"<{lang}>{normalize('NFKD', text)}</{lang}>"
        n = len(self.indexer)
        ids = [self.indexer[c] for c in map(ord, t) if c < n and self.indexer[c] >= 0]
        return np.array([ids], np.int64)

    def _one(self, text: str, lang: str, voice: str, speed: float, steps: int) -> np.ndarray:
        ttl, dp = self.style(voice)
        ids = self._ids(text, lang)
        mask = np.ones((1, 1, ids.shape[1]), np.float32)
        dur = self.dp({"text_ids": ids, "style_dp": dp, "text_mask": mask}) / speed
        emb = self.enc({"text_ids": ids, "style_ttl": ttl, "text_mask": mask})
        n_wav = int(float(np.ravel(dur)[0]) * self.sr)
        n_lat = max(1, (n_wav + self.chunk - 1) // self.chunk)
        xt = self._rng.standard_normal((1, self.ldim, n_lat)).astype(np.float32)
        lat_mask = np.ones((1, 1, n_lat), np.float32)
        total = np.array([steps], np.float32)
        for step in range(steps):
            xt = self.est({"noisy_latent": xt, "text_emb": emb, "style_ttl": ttl, "text_mask": mask,
                           "latent_mask": lat_mask, "current_step": np.array([step], np.float32), "total_step": total})
        wav = self.voc({"latent": xt})
        return np.asarray(wav, np.float32).ravel()[:n_wav]

    def pieces(self, text: str, lang: str) -> list[str]:
        """한 번에 만들 조각: 문장마다 (긴 문장은 쉼표에서). 앞 조각을 트는 동안 다음 조각을 만든다."""
        t = clean_text(text)
        if not t or not re.search(r"\w", t):
            return []
        return split_text(t, 120 if lang in ("ko", "ja") else 300, sentences=True)

    def synth(self, text: str, lang: str, voice: str, speed: float = BASE_SPEED, steps: int = TTS_STEPS) -> np.ndarray:
        """글을 소리(self.sr, 모노, float32)로. 읽을 것이 없으면 빈 배열."""
        parts = []
        gap = np.zeros(int(PIECE_GAP_S * self.sr), np.float32)
        for piece in self.pieces(text, lang):
            if parts:
                parts.append(gap)
            parts.append(self._one(piece, lang, voice, speed, steps))
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def warm_up(self) -> None:
        """첫 문장이 늦지 않게 한 번 돌려 둔다 (OpenVINO 는 첫 추론에 준비가 더 든다)."""
        self._one("준비되었습니다.", "ko", "F1", BASE_SPEED, TTS_STEPS)


# ---------------------------------------------------------------- 소리 내기
def list_outputs() -> list[str]:
    """소리를 낼 수 있는 출력 장치 이름 (가상 케이블은 뺀다)."""
    from .osutil import IS_WIN, pyaudio as pyaudio_module

    pa_mod = pyaudio_module()
    p = pa_mod.PyAudio()
    try:
        if IS_WIN:
            w = p.get_host_api_info_by_type(pa_mod.paWASAPI)
            devs = [p.get_device_info_by_host_api_device_index(w["index"], i) for i in range(w["deviceCount"])]
        else:
            devs = [p.get_device_info_by_index(i) for i in range(p.get_device_count())]
        names = [d["name"] for d in devs if d["maxOutputChannels"] > 0 and not d.get("isLoopbackDevice")
                 and not is_virtual(d["name"])]
        return list(dict.fromkeys(names))
    finally:
        p.terminate()


def _pick_output(pa_mod, p, want: str) -> dict | None:
    """고른 이름의 출력 장치, 없으면 기본 출력 (기본이 가상 케이블이면 실제 장치 하나)."""
    from .osutil import IS_WIN

    if IS_WIN:
        w = p.get_host_api_info_by_type(pa_mod.paWASAPI)
        devs = [p.get_device_info_by_host_api_device_index(w["index"], i) for i in range(w["deviceCount"])]
        default = p.get_device_info_by_index(w["defaultOutputDevice"]) if w["defaultOutputDevice"] >= 0 else None
    else:
        devs = [p.get_device_info_by_index(i) for i in range(p.get_device_count())]
        try:
            default = p.get_default_output_device_info()
        except Exception:  # noqa: BLE001
            default = None
    outs = [d for d in devs if d["maxOutputChannels"] > 0 and not d.get("isLoopbackDevice")]
    if want:
        for d in outs:
            if want.lower() in d["name"].lower():
                return d
    if default is not None and not is_virtual(default["name"]):
        return default
    real = [d for d in outs if not is_virtual(d["name"])]
    return real[0] if real else default


class SpeechOut:
    """소리 조각을 차례로 한 출력 장치(이어폰)로 튼다. put() 은 어느 스레드에서나, 내보내기는 자체 스레드에서."""

    def __init__(self, device: str = "", volume: float = 1.0, on_status: Callable[[str], None] = lambda m: None,
                 opener=None):
        self.device = device or ""
        self.volume = float(volume)
        self.on_status = on_status
        self.device_name = ""
        self._opener = opener  # 시험용: (rate) -> 쓰기 함수 (소리를 내지 않고 받기만)
        self._q: collections.deque = collections.deque()  # (float32 소리, 표본 수 비율, 표시 글)
        self._queued = 0.0  # 줄에 있는 소리 길이 (초)
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self._reopen = threading.Event()
        self.playing_until = 0.0  # 지금까지 넘긴 소리가 끝나는 때 (time.monotonic)
        self._t = threading.Thread(target=self._run, name="speech-out", daemon=True)
        self._t.start()

    # ---- 넣기
    def put(self, samples: np.ndarray, sr: int, max_backlog: float | None = None) -> None:
        x = np.asarray(samples, np.float32).ravel()
        if not len(x):
            return
        with self._cv:
            self._q.append((x, int(sr)))
            self._queued += len(x) / sr
            if max_backlog is not None:
                while self._queued > max_backlog and len(self._q) > 1:
                    y, r = self._q.popleft()
                    self._queued -= len(y) / r
            self._cv.notify()

    def backlog(self) -> float:
        """아직 다 나가지 않은 소리 (초): 줄에 있는 것 + 장치로 넘겨 재생 중인 것."""
        with self._cv:
            return self._queued + max(0.0, self.playing_until - time.monotonic())

    def clear(self) -> float:
        """아직 틀지 않은 소리를 버린다 (지금 나오는 조각은 마저). 버린 길이(초)를 돌려준다."""
        with self._cv:
            dropped = self._queued
            self._q.clear()
            self._queued = 0.0
            return dropped

    def set_device(self, name: str) -> None:
        self.device = name or ""
        self._reopen.set()
        with self._cv:
            self._cv.notify()

    def close(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify()
        self._t.join(2.0)

    # ---- 내보내기
    def _take(self, timeout: float):
        with self._cv:
            if not self._q:
                self._cv.wait(timeout)
            if not self._q:
                return None
            x, sr = self._q.popleft()
            self._queued -= len(x) / sr
            return x, sr

    def _run(self) -> None:
        wav = os.environ.get("NPU_CAPTION_SPEECH_WAV")  # 시험용: 장치 대신 이 파일로 (소리를 내지 않는다)
        if self._opener is None and wav:
            self._opener = WavSink(wav)
            self.device_name = f"파일 {Path(wav).name}"
        while not self._stop.is_set():
            try:
                if self._opener is not None:
                    self._play(self._opener, None)
                else:
                    self._run_device()
            except Exception as e:  # noqa: BLE001
                self.on_status(f"통역 소리를 내지 못했습니다: {e}")
                self._stop.wait(2.0)

    def _run_device(self) -> None:
        from .osutil import IS_WIN, pyaudio as pyaudio_module

        if IS_WIN:
            import comtypes

            comtypes.CoInitialize()
        pa_mod = pyaudio_module()
        p = pa_mod.PyAudio()
        stream = None
        try:
            dev = _pick_output(pa_mod, p, self.device)
            if dev is None:
                self.on_status("통역 소리를 낼 이어폰, 스피커를 찾지 못했습니다")
                self._stop.wait(3.0)
                return
            rate = int(dev["defaultSampleRate"])
            ch = min(2, int(dev["maxOutputChannels"]))
            stream = p.open(format=pa_mod.paFloat32, channels=ch, rate=rate, output=True,
                            output_device_index=dev["index"], frames_per_buffer=int(rate * 0.04))
            self.device_name = dev["name"]
            self.on_status(f"통역 소리: {dev['name']}")

            def write(y: np.ndarray) -> None:
                if ch > 1:
                    y = np.repeat(y[:, None], ch, axis=1)
                stream.write(np.ascontiguousarray(y, np.float32).tobytes())

            self._play(lambda r: write if r == rate else None, (rate, dev["name"]))
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
            p.terminate()

    def _play(self, opener, dev) -> None:
        """줄의 소리를 장치 표본 수로 바꿔 40ms 씩 쓴다. 장치가 바뀌면(기본 출력이 이어폰으로 등) 돌아가 다시 연다."""
        import soxr

        rate = dev[0] if dev else 48000
        write = opener(rate)
        self._reopen.clear()
        checked = time.monotonic()
        block = int(rate * 0.04)
        while not self._stop.is_set() and not self._reopen.is_set():
            item = self._take(0.2)
            if item is not None:
                x, sr = item
                y = x if sr == rate else soxr.resample(x, sr, rate).astype(np.float32)
                y = soft_limit(y * self.volume)
                for i in range(0, len(y), block):
                    if self._stop.is_set() or self._reopen.is_set():
                        return
                    part = y[i:i + block]
                    now = time.monotonic()
                    self.playing_until = max(self.playing_until, now) + len(part) / rate
                    write(part)
            if dev is not None and not self.device and time.monotonic() - checked > 3.0:
                # 이어폰을 꽂는 등 기본 출력이 바뀌면 그쪽으로 (relay 와 같은 방법)
                checked = time.monotonic()
                if _default_changed(dev[1]):
                    return


class WavSink:
    """시험용 출력: 소리를 장치 대신 WAV 파일(48 kHz, 모노)에 쓴다. 쉬는 동안은 그만큼 조용한 소리로 채워
    파일의 시각이 실제로 들렸을 때와 맞는다."""

    def __init__(self, path: str, rate: int = 48000):
        import wave

        self.rate = rate
        self.f = wave.open(path, "wb")
        self.f.setnchannels(1)
        self.f.setsampwidth(2)
        self.f.setframerate(rate)
        self.t0 = time.monotonic()
        self.n = 0

    def __call__(self, rate: int):
        return self.write

    def write(self, y: np.ndarray) -> None:
        gap = int((time.monotonic() - self.t0) * self.rate) - self.n
        if gap > 0:
            self.f.writeframes(bytes(2 * gap))
            self.n += gap
        self.f.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
        self.n += len(y)
        self.f._file.flush()


def _default_changed(current: str) -> bool:
    from .osutil import IS_WIN

    if not IS_WIN:
        return False
    from .speaker_relay import _default_output_name

    now = _default_output_name()
    return bool(now) and not is_virtual(now) and now[:20] not in current and current[:20] not in now


# ---------------------------------------------------------------- 통역사
def _local_tts() -> Supertonic:
    if not tts_ready():
        raise RuntimeError("이 PC 모드의 통역 목소리 모델(Supertonic 3)이 없습니다. 메뉴 '통역 소리 듣기' 를 껐다 켜면 받습니다")
    return Supertonic()


class Interpreter:
    """번역을 소리로. say() 는 이 PC 번역(글 → Supertonic), live_audio() 는 Gemini 통역 소리를 그대로."""

    def __init__(self, cfg, on_status: Callable[[str], None] = lambda m: None, out: SpeechOut | None = None,
                 tts_factory: Callable[[], object] | None = None):
        self.cfg = cfg
        self.on_status = on_status
        self.out = out or SpeechOut(getattr(cfg, "speak_device", ""), getattr(cfg, "speak_volume", 1.0), on_status)
        self.voices = VoiceBook()
        self._level = Leveler()
        self._live_stretch: Stretcher | None = None
        self.pace = Pace()  # 이 PC 목소리: 사람마다 상대가 말하는 빠르기
        self.live_pace = LivePace()  # Gemini 통역 소리
        self.last_rate = 0.0  # 마지막으로 읽은 빠르기 (화면 없는 실행, 시험용)
        self._key_start: dict = {}  # 번역 덩이 -> 그 첫 소리가 나오기 시작할 때 (time.monotonic)
        self._tts = None
        self._tts_factory = tts_factory or _local_tts
        self.can_local = tts_factory is not None or tts_ready()  # 이 PC 목소리 모델이 있는가 (만들 때 한 번 봄)
        self._tts_failed = ""
        self._jobs: queue.Queue = queue.Queue()
        self._spoken: collections.deque = collections.deque(maxlen=40)  # (time.monotonic, 글) 에코 판정용
        self._lock = threading.Lock()
        self._closed = False
        self._busy = False
        self.last_voice = ""
        self.spoken: list[tuple[float, str, str, float]] = []  # (시각, 목소리, 글, 소리 길이) 화면 없는 실행, 시험용
        self.dropped = 0.0  # 너무 밀려 버린 소리 (초)
        self._worker = threading.Thread(target=self._synth_loop, name="speech-synth", daemon=True)
        self._worker.start()

    # ---- 에코 (통역 소리가 마이크나 PC 소리로 다시 들어온 것)
    def note_spoken(self, text: str) -> None:
        if text:
            with self._lock:
                self._spoken.append((time.monotonic(), text))

    def is_echo(self, text: str) -> bool:
        from .pipeline import _similar

        now = time.monotonic()
        with self._lock:
            recent = [t for ts, t in self._spoken if now - ts < ECHO_WINDOW_S]
        return any(_similar(text, t) >= ECHO_SIMILARITY or (len(text) > 6 and text in t) for t in recent)

    # ---- Gemini Live
    def heard_live(self, x: np.ndarray, sr: int) -> None:
        """Gemini Live 로 보낸 상대 소리 (말하는 빠르기를 잰다)."""
        self.live_pace.heard(x, sr)

    def live_audio(self, pcm: bytes, rate: int = 24000) -> None:
        x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
        self.live_pace.made(x, rate)
        behind = self.out.backlog()
        if behind > LIVE_CATCHUP_S and speech_db(x, rate) is None:
            return  # 밀려 있으면 말 사이의 조용한 조각은 건너뛰어 따라잡는다
        if self._live_stretch is None or self._live_stretch.sr != rate:
            self._live_stretch = Stretcher(rate)
        # 상대 말 빠르기에 맞춘다: 최근 통역 소리가 상대 말보다 길면 그만큼, 거기에 고른 배수만큼 빠르게
        self._live_stretch.rate = min(RATE_RANGE[1], max(1.0, self.live_pace.ratio() * self.multiplier())
                                      * (CATCHUP[1] if behind > 2 * LIVE_CATCHUP_S else 1.0))
        self.last_rate = self._live_stretch.rate
        # 조용한 조각에서 끝맺는다: 말 끝 조각이 다음 말이 올 때까지 남아 있지 않게
        x = self._live_stretch.process(x, final=speech_db(x, rate) is None)
        if len(x):
            self.out.put(self._level(x, rate), rate, max_backlog=LIVE_MAX_S)

    def multiplier(self) -> float:
        """사용자가 고른 '상대보다 몇 배' (통역을 상대가 말한 시간의 몇 분의 1에 끝낼지)."""
        v = getattr(self.cfg, "speak_pace", DEFAULT_PACE)
        return min(PACE_RANGE[1], max(PACE_RANGE[0], float(v or DEFAULT_PACE)))

    def rate_for(self, who=("other", 0), key=None) -> float:
        """밀리지 않았을 때 읽을 빠르기: 상대 말 빠르기 x 고른 배수 (1~4배)."""
        return min(RATE_RANGE[1], max(RATE_RANGE[0], self.pace.ratio(who, key) * self.multiplier()))

    # ---- 이 PC
    def lang(self) -> str:
        from .cloud_live import target_code

        return target_code(getattr(self.cfg, "target_language", "한국어"))

    def say(self, text: str, source: str = "other", person: int = 0, f0: float | None = None,
            key=None, src_s: float = 0.0) -> None:
        """번역(의 한 조각)을 읽는다. key = 번역 한 덩이 (같은 번역의 조각은 같은 key), src_s = 그 덩이를
        상대가 말한 초 (말하는 빠르기를 잰다)."""
        if not text or self._closed:
            return
        voice = self.voices.voice_for(source, person, f0)
        who = (source, person)
        key = self.pace.add(key, who, src_s, text_chars(text))
        self._jobs.put((time.monotonic(), text, voice, who, key))

    def _load(self):
        if self._tts is None and not self._tts_failed:
            try:
                t0 = time.perf_counter()
                tts = self._tts_factory()
                warm = getattr(tts, "warm_up", None)
                if warm is not None:
                    warm()
                self._tts = tts
                where = getattr(tts, "backend", "")
                self.on_status(f"통역 목소리 준비 완료 ({time.perf_counter() - t0:.1f}초{', ' + where if where else ''})")
            except Exception as e:  # noqa: BLE001
                self._tts_failed = str(e) or type(e).__name__
                self.on_status(f"통역 목소리 모델을 올리지 못했습니다: {self._tts_failed}")
        return self._tts

    def preload(self) -> None:
        self._jobs.put(None)

    def _synth_loop(self) -> None:
        while not self._closed:
            try:
                job = self._jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            self._busy = True
            try:
                self._synth_one(job)
            finally:
                self._busy = False

    def _synth_one(self, job) -> None:
        tts = self._load()
        if job is None or tts is None:
            return
        t_in, text, voice, who, key = job
        lang = self.lang()
        if lang not in TTS_LANGS:
            if not getattr(self, "_lang_warned", False):
                self._lang_warned = True
                self.on_status("이 PC 의 통역 목소리는 이 번역 언어를 읽지 못합니다 (한국어, 영어, 일본어, 독일어, "
                               "프랑스어, 스페인어, 베트남어만)")
            return
        start = self._key_start.get(key)
        if start is None:  # 새 번역 덩이 (이미 읽기 시작한 덩이의 다음 조각은 버리지 않는다)
            if self._jobs.qsize() and self.out.backlog() > LAG_LIMIT_S / 2:
                return  # 뒤에 더 새 문장이 기다리고 소리도 밀려 있다: 이 문장은 건너뛴다
            if self.out.backlog() > LAG_LIMIT_S:
                # 너무 밀렸다: 지금 나오는 문장만 마저 틀고 밀린 문장들은 버린 뒤 이 문장부터 (동시통역사처럼)
                self.dropped += self.out.clear()
        base = self.rate_for(who, key)  # 상대 말 빠르기에 맞춘 빠르기
        # 밀린 정도: 앞 덩이들의 소리가 아직 얼마나 남았나 (같은 번역의 앞 조각 뒤에 줄 선 것은 밀린 것이 아니다)
        ahead = self.out.backlog() if start is None else max(0.0, start - time.monotonic())
        behind = ahead + self._jobs.qsize() * 5.0 / base  # 기다리는 문장 하나 = 1배로 5초쯤
        catch = CATCHUP[0] if behind < FAST_AFTER_S else (CATCHUP[1] if behind < 2 * FAST_AFTER_S else CATCHUP[2])
        rate = min(RATE_RANGE[1], base * catch)
        self.last_rate = rate
        speed = min(rate, MODEL_MAX_SPEED)  # 모델은 1.25배까지, 나머지는 음높이 그대로 줄여서
        stretch = rate / speed
        # 문장마다 만들어 바로 넘긴다: 첫 문장을 트는 동안 다음 문장을 만든다 (긴 번역도 첫 소리가 늦지 않게)
        pieces = tts.pieces(text, lang) if hasattr(tts, "pieces") else [text]
        total = natural = 0.0
        self.note_spoken(text)
        for k, piece in enumerate(pieces):
            try:
                wav = tts.synth(piece, lang, voice, speed=speed)
            except Exception as e:  # noqa: BLE001
                self.on_status(f"통역 목소리를 만들지 못했습니다: {e}")
                return
            wav = trim_silence(wav, tts.sr)  # 앞뒤 조용한 부분이 문장의 3분의 1이었다
            natural += len(wav) / tts.sr * speed
            wav = time_stretch(wav, stretch, tts.sr)
            wav = (wav * gain_for(speech_db(wav, tts.sr))).astype(np.float32)  # 회의 소리만큼 크게
            gap = (PIECE_GAP_S if k else (JOB_GAP_S if self.out.backlog() > 0.05 else 0.0)) / stretch
            if gap and len(wav):
                wav = np.concatenate([np.zeros(int(gap * tts.sr), np.float32), wav])
            total += len(wav) / tts.sr
            if key not in self._key_start:
                self._key_start[key] = time.monotonic() + self.out.backlog()
                if len(self._key_start) > 80:
                    del self._key_start[next(iter(self._key_start))]
            self.out.put(wav, tts.sr)
        self.last_voice = voice
        self.spoken.append((time.monotonic(), voice, text, total))
        self.pace.calibrate(text_chars(text), natural)

    def wait_idle(self, timeout: float = 60.0) -> None:
        """읽을 문장, 낼 소리가 다 나갈 때까지 기다린다 (화면 없는 실행이 끝날 때)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end and (self._jobs.qsize() or self._busy or self.out.backlog() > 0.05):
            time.sleep(0.1)

    def set_device(self, name: str) -> None:
        self.out.set_device(name)

    def set_volume(self, v: float) -> None:
        self.out.volume = min(VOLUME_RANGE[1], max(VOLUME_RANGE[0], float(v)))

    def close(self) -> None:
        self._closed = True
        self.out.close()
