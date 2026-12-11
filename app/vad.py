"""음성 구간 감지 (Silero VAD, ONNX)와 문장 단위 분할.

들어오는 16 kHz 오디오를 512 샘플(32 ms) 프레임으로 잘라 말소리 확률을 구하고,
말이 시작되면 모으다가 일정 시간 조용해지면 한 문장(Segment)으로 내보낸다.
말하는 도중에는 일정 간격으로 '중간 결과' 요청을 내보내 화면에 미리 보여줄 수 있게 한다.
"""
from __future__ import annotations

import itertools
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort

SR = 16000
FRAME = 512  # 32 ms
CONTEXT = 64


class SileroVAD:
    def __init__(self, model_path: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._context, frame.reshape(1, FRAME).astype(np.float32)], axis=1)
        out, self._state = self.session.run(
            None, {"input": x, "state": self._state, "sr": np.array(SR, dtype=np.int64)}
        )
        self._context = x[:, -CONTEXT:]
        return float(out[0][0])


@dataclass
class Segment:
    seg_id: int
    audio: np.ndarray  # float32, 16 kHz mono
    t_start: float  # 세션 시작 기준 초
    t_end: float
    final: bool
    speaker: str = "other"  # "other" = PC 소리(상대), "me" = 내 마이크, "room" = 마이크만(대면, 여러 사람)
    dropped: bool = False  # 중간 결과를 보여 줬지만 잡음으로 판정돼 버려진 문장
    split: bool = False  # 말을 멈춰서가 아니라 너무 길어서 자른 조각 (말이 이어지는 중)


def loudness(audio: np.ndarray) -> float:
    """문장의 소리 크기 (dBFS): 50 ms 마다 잰 RMS 중 큰 쪽(90번째 백분위). 말소리의 크기를 보려는 것이라
    문장 안의 쉼, 무음 길이에 흔들리지 않게 평균 대신 큰 쪽을 쓴다."""
    hop = SR // 20
    n = audio.size // hop
    if n == 0:
        return -120.0
    rms = np.sqrt(np.mean(np.square(audio[: n * hop].reshape(n, hop), dtype=np.float64), axis=1))
    return float(20 * np.log10(np.percentile(rms, 90) + 1e-9))


class LevelGate:
    """대면(마이크만) 모드: 지금 대화보다 한참 작은 소리의 문장은 주변 소리로 보고 버린다.

    카페에서 써 보니 옆자리 말소리, 배경 음악도 말소리로 잡혀, Whisper 가 "감사합니다." 나 엉뚱한 영어 문장을
    지어내고 사람 구분은 그때마다 새 '화자' 를 만들었다 (3분에 13명). 노트북 앞 사람들의 말은 -12 ~ -26 dB,
    그런 구간은 -31 ~ -42 dB 였다. 받아 적힌 최근 문장들의 크기(큰 쪽 75%)를 기준으로, 그보다 margin_db
    넘게 작으면 버린다. 처음 몇 문장은 기준이 없으니 그대로 받는다.
    """

    KEEP = 30  # 기준을 잡을 최근 문장 수
    MIN_REF = 3  # 기준을 쓰기 시작할 문장 수

    def __init__(self, margin_db: float = 12.0):
        self.margin = margin_db
        self.levels: deque[float] = deque(maxlen=self.KEEP)

    def reference(self) -> float | None:
        if len(self.levels) < self.MIN_REF:
            return None
        return float(np.percentile(list(self.levels), 75))

    def accept(self, level: float) -> bool:
        ref = self.reference()
        return self.margin <= 0 or ref is None or level >= ref - self.margin

    def add(self, level: float) -> None:
        """받아 적힌(글이 나온) 문장의 크기를 기준에 보탠다."""
        self.levels.append(level)

    def reset(self) -> None:
        self.levels.clear()


class IdAllocator:
    """여러 입력(시스템 소리, 마이크)이 함께 쓰는 문장 번호.

    step=2 이면 문장마다 번호를 둘씩 잡아 둔다: 한 문장 안에서 사람이 바뀌어 둘로 나누면 뒤쪽이 다음 번호를 쓴다
    (자막 창이 번호 순서로 줄을 세우므로 나눈 뒤쪽도 바로 다음 자리에 온다)."""

    def __init__(self, start: int = 1, step: int = 1):
        self.step = step
        self._it = itertools.count(start, step)
        self._lock = threading.Lock()

    def __call__(self) -> int:
        with self._lock:
            self.last = next(self._it)
            return self.last

    def peek(self) -> int:
        """다음에 나갈 번호 (이보다 작은 번호는 이전 세션 것)."""
        with self._lock:
            return getattr(self, "last", 1 - self.step) + self.step


class Segmenter:
    """VAD 확률을 보고 오디오를 문장 단위로 자른다.

    on_segment(Segment) 는 final=True(문장 완료) 또는 final=False(말하는 중 중간 결과)로 호출된다.
    """

    def __init__(
        self,
        vad: SileroVAD,
        on_segment: Callable[[Segment], None],
        threshold: float = 0.5,
        min_silence_ms: int = 500,
        min_speech_ms: int = 250,
        max_segment_s: float = 12.0,
        pre_roll_ms: int = 300,
        partial_interval_s: float = 1.0,
        speaker: str = "other",
        next_id: Callable[[], int] | None = None,
    ):
        self.vad = vad
        self.speaker = speaker
        self.next_id = next_id or IdAllocator()
        self.on_segment = on_segment
        self.thr = threshold
        self.neg_thr = max(threshold - 0.15, 0.05)
        self.min_silence = int(min_silence_ms / 1000 * SR / FRAME)
        self.min_speech = int(min_speech_ms / 1000 * SR / FRAME)
        self.max_frames = int(max_segment_s * SR / FRAME)
        self.pre_roll = deque(maxlen=max(1, int(pre_roll_ms / 1000 * SR / FRAME)))
        self.partial_every = int(partial_interval_s * SR / FRAME) if partial_interval_s > 0 else 0

        self._buf = np.zeros(0, dtype=np.float32)  # 프레임 단위로 아직 안 자른 나머지
        self._buf_t = 0.0  # _buf 첫 샘플의 시각
        self.cur_id = 0
        self._reset_segment()

    # ------------------------------------------------------------------
    def _reset_segment(self) -> None:
        self.triggered = False
        self.frames: list[np.ndarray] = []
        self.probs: list[float] = []
        self.speech_frames = 0
        self.silence_run = 0
        self.seg_t0 = 0.0
        self.since_partial = 0
        self.partial_sent = False

    def feed(self, audio: np.ndarray, t_end: float) -> None:
        """audio: 16 kHz float32, t_end: 이 덩어리 마지막 샘플의 세션 시각(초)."""
        if audio.size == 0:
            return
        start = t_end - audio.size / SR
        expected = self._buf_t + self._buf.size / SR
        # 루프백은 소리가 멈추면 데이터가 끊겼다가 다시 온다 → 시간이 크게 어긋나면 기준을 새로 잡는다
        if self._buf.size == 0 or abs(start - expected) > 0.25:
            self._buf = np.zeros(0, dtype=np.float32)
            self._buf_t = start
        self._buf = np.concatenate([self._buf, audio.astype(np.float32, copy=False)])
        n = self._buf.size // FRAME
        for i in range(n):
            frame = self._buf[i * FRAME : (i + 1) * FRAME]
            self._process(frame, self._buf_t + i * FRAME / SR)
        self._buf = self._buf[n * FRAME :]
        self._buf_t += n * FRAME / SR

    def flush(self) -> None:
        """입력이 끊겼을 때(재생 정지 등) 진행 중인 문장을 마무리한다."""
        if self.triggered:
            self._finalize(len(self.frames))
        self.vad.reset()

    # ------------------------------------------------------------------
    def _process(self, frame: np.ndarray, t: float) -> None:
        p = self.vad(frame)
        if not self.triggered:
            self.pre_roll.append((frame, t))
            if p >= self.thr:
                self.triggered = True
                self.frames = [f for f, _ in self.pre_roll]
                self.probs = [0.0] * (len(self.frames) - 1) + [p]
                self.seg_t0 = self.pre_roll[0][1]
                self.pre_roll.clear()
                self.speech_frames = 1
                self.silence_run = 0
                self.since_partial = 0
                self.partial_sent = False
                self.cur_id = self.next_id()
            return

        self.frames.append(frame)
        self.probs.append(p)
        if p >= self.neg_thr:
            self.speech_frames += 1
            self.silence_run = 0
        else:
            self.silence_run += 1

        if self.silence_run >= self.min_silence:
            # 끝의 무음은 150 ms 정도만 남긴다
            keep_tail = max(1, int(0.15 * SR / FRAME))
            self._finalize(len(self.frames) - self.silence_run + keep_tail)
            return

        if len(self.frames) >= self.max_frames:
            self._split_long()
            return

        if self.partial_every:
            self.since_partial += 1
            if self.since_partial >= self.partial_every and len(self.frames) * FRAME >= SR:
                self.since_partial = 0
                self.partial_sent = True
                self.on_segment(self._make(len(self.frames), final=False))

    def _split_long(self) -> None:
        """너무 길어진 문장을 가장 조용한 지점에서 자른다 (최근 40% 구간에서 탐색)."""
        n = len(self.frames)
        lo = int(n * 0.6)
        cut = lo + int(np.argmin(self.probs[lo:])) + 1
        rest_frames = self.frames[cut:]
        rest_probs = self.probs[cut:]
        t_cut = self.seg_t0 + cut * FRAME / SR
        self._finalize(cut, keep_triggered=True)
        self.frames = rest_frames
        self.probs = rest_probs
        self.seg_t0 = t_cut
        self.speech_frames = sum(1 for q in rest_probs if q >= self.neg_thr)
        self.cur_id = self.next_id()
        self.partial_sent = False

    def _make(self, n_frames: int, final: bool) -> Segment:
        audio = np.concatenate(self.frames[:n_frames]) if n_frames else np.zeros(0, np.float32)
        return Segment(
            seg_id=self.cur_id,
            audio=audio,
            t_start=self.seg_t0,
            t_end=self.seg_t0 + audio.size / SR,
            final=final,
            speaker=self.speaker,
        )

    def _finalize(self, n_frames: int, keep_triggered: bool = False) -> None:
        if self.speech_frames >= self.min_speech and n_frames > 0:
            seg = self._make(n_frames, final=True)
            seg.split = keep_triggered
            self.on_segment(seg)
        elif self.partial_sent:
            # 너무 짧은 잡음이라 버리지만, 화면에 중간 결과가 떠 있으면 지우도록 알린다
            seg = self._make(0, final=True)
            seg.dropped = True
            self.on_segment(seg)
        if keep_triggered:
            self.silence_run = 0
            self.since_partial = 0
        else:
            self._reset_segment()
