"""화자 구분: 문장마다 목소리 특징(임베딩)을 뽑아 지금까지 나온 사람들과 견주어 '화자 1, 2, …'를 붙인다.

- 목소리 특징: WeSpeaker ResNet34-LM (VoxCeleb, 256차원, ONNX 26MB). 내장 GPU 에서 문장당 평균 30~40ms
  (CPU 는 100~400ms 라 인식이 밀린다). 입력은 Kaldi 방식 80차원 fbank (25ms 창, 10ms 간격, 해밍 창) 에서 평균을 뺀 것.
- 묶기: 실시간이라 한 번 붙인 이름은 바꾸지 않는다. 지금까지 나온 사람마다 평균 목소리(중심)를 두고,
  새 문장이 가장 가까운 사람과 충분히 비슷하면 그 사람, 아니면 (문장이 충분히 길 때만) 새 사람.
  짧은 문장("Yeah.")은 목소리 특징이 불안정해서 새 사람을 만들지 않고, 애매하면 바로 앞 사람으로 둔다.
- 쉬지 않고 말을 주고받으면 한 문장(음성 구간) 안에 두 사람이 섞인다 ("…in the bookstore. And none of these
  novels …?"). 긴 문장은 1.5초 창으로 훑어 앞뒤 목소리가 뚜렷이 다르면 가장 조용한 곳에서 둘로 나눈다.
- 입력(PC 소리 / 마이크만)마다 따로 묶되 번호는 한 줄로 이어 준다 (입력을 바꿔도 '화자 1'이 겹치지 않게).
  내 마이크('나')는 한 사람이라 구분하지 않는다.
"""
from __future__ import annotations

import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

SAMPLE_RATE = 16000
_WIN, _HOP, _NFFT, _NMEL = 400, 160, 512, 80
_EPS = float(np.finfo(np.float32).eps)

# 목소리를 견줄 때 쓰는 기준 (코사인 유사도). 3분 인터뷰 녹음에서 같은 사람 문장은 0.55~0.94,
# 다른 사람은 -0.07~0.35 였다. 영상, 회의 소리는 잡음, 압축 때문에 같은 사람도 낮게 나올 수 있어 여유를 둔다.
MATCH = 0.45  # 이 이상이면 그 사람
WEAK = 0.30  # 짧은 문장은 이 이상이면 가장 가까운 사람, 아니면 바로 앞 사람
MIN_EMBED_S = 0.6  # 이보다 짧으면 목소리 특징을 뽑지 않는다 (바로 앞 사람으로)
MIN_NEW_S = 1.6  # 이보다 짧은 문장으로는 새 사람을 만들지 않는다
MAX_EMBED_S = 15.0  # 이보다 긴 덩어리는 창 간격을 넓힌다
BATCH = 8  # 한 번에 넣는 창 수 (모양 고정)
WIN_SAMPLES = int(1.5 * SAMPLE_RATE)  # 창 길이 1.5초
WIN_FRAMES = 1 + (WIN_SAMPLES - _WIN) // _HOP  # 148
HOP_SAMPLES = int(0.5 * SAMPLE_RATE)
_CENTROID_MAX = 40  # 사람마다 최근 문장 몇 개의 목소리로 중심을 잡는다 (목소리, 마이크 상태가 바뀌어도 따라가게)

# 한 문장 안에서 사람이 바뀌었는지 볼 때
SPLIT_MIN_S = 4.5  # 이보다 짧은 문장은 나누지 않는다
SPLIT_SIDE_S = 1.5  # 나눈 앞뒤가 각각 이 이상
SPLIT_SIM = 0.25  # 앞쪽과 뒤쪽 평균 목소리가 이보다 다르면 (그리고 각 쪽은 고르면) 나눌 후보
SPLIT_SIDE_SIM = 0.45  # 한쪽 안의 창들은 서로 이만큼은 비슷해야 (한 사람이어야) 한다
SPLIT_NEW_S = 3.0  # 처음 듣는 목소리 쪽이 이보다 짧으면 나누지 않는다 (웃음, 흉내, 감탄을 새 사람으로 오해)
# 대면 모드(노트북 마이크): 카페에서 두 사람이 3분 이야기한 녹음은 같은 사람끼리도 목소리 유사도가 0.3~0.5 로
# 흩어져 (다른 사람과는 0.28 안팎), 기준(0.45) 아래면 곧 새 사람으로 만들던 방식으로는 9~13명이 됐다.
# 마이크에서는 가장 닮은 사람과도 (기준 - 0.15) 보다 덜 닮고 2.5초 넘게 말했을 때만 새 사람으로 만들고,
# 그 사이면 가장 닮은 사람으로 둔다. 잘못된 '화자 N' 이 쏟아지는 것보다 덜 나누는 편이 낫다.
ROOM_NEW_GAP = 0.15
ROOM_MIN_NEW_S = 2.5

def _mel_banks() -> np.ndarray:
    """Kaldi(torchaudio.compliance.kaldi) 와 같은 삼각 mel 필터 (80 x 257, 마지막 나이퀴스트 칸은 0)."""
    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f, np.float64) / 700.0)

    n_bins = _NFFT // 2
    lo, hi = mel(20.0), mel(SAMPLE_RATE / 2)
    delta = (hi - lo) / (_NMEL + 1)
    m = mel(SAMPLE_RATE / _NFFT * np.arange(n_bins))
    banks = np.zeros((_NMEL, n_bins + 1), np.float64)
    for i in range(_NMEL):
        left, center, right = lo + i * delta, lo + (i + 1) * delta, lo + (i + 2) * delta
        up = (m - left) / (center - left)
        down = (right - m) / (right - center)
        banks[i, :n_bins] = np.maximum(0.0, np.minimum(up, down))
    return banks


_BANKS = _mel_banks()
_WINDOW = np.hamming(_WIN)


def fbank(audio: np.ndarray) -> np.ndarray:
    """16kHz float 소리 → (프레임 수, 80) log-mel. torchaudio.compliance.kaldi.fbank(dither=0, hamming) 과 같은 계산."""
    x = np.asarray(audio, np.float64) * 32768.0
    if x.size < _WIN:
        return np.zeros((0, _NMEL), np.float32)
    n = 1 + (x.size - _WIN) // _HOP
    frames = np.lib.stride_tricks.sliding_window_view(x, _WIN)[::_HOP][:n].copy()
    frames -= frames.mean(axis=1, keepdims=True)  # 직류 성분 제거
    frames[:, 1:] -= 0.97 * frames[:, :-1].copy()  # 고역 강조 (첫 칸은 자기 자신 기준)
    frames[:, 0] -= 0.97 * frames[:, 0]
    frames *= _WINDOW
    power = np.abs(np.fft.rfft(frames, n=_NFFT)) ** 2
    return np.log(np.maximum(power @ _BANKS.T, _EPS)).astype(np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class VoiceEmbedder:
    """목소리 특징 추출기 (OpenVINO). 여러 스레드에서 불러도 된다.

    모양을 [8, 1.5초, 80] 하나로 고정한다: 내장 GPU 는 처음 보는 길이마다 0.4~1.9초씩 새로 컴파일해서
    문장 길이가 매번 다르면 오히려 느렸다. 고정하면 창 8개를 한 번에 10ms 안팎에 처리하고 컴파일 결과도 캐시된다.
    문장은 1.5초 창들로 나눠 넣고, 창 목소리들의 평균을 그 문장 목소리로 쓴다 (짧은 문장은 되풀이해 채움)."""

    def __init__(self, model_path: Path, device: str = "GPU.0", cache_dir: Path | None = None):
        import openvino as ov

        core = ov.Core()
        model = core.read_model(str(model_path))
        model.reshape({model.inputs[0].get_any_name(): [BATCH, WIN_FRAMES, _NMEL]})
        self.device = device
        try:
            cfg = {"PERFORMANCE_HINT": "LATENCY"}
            if cache_dir is not None:
                cfg["CACHE_DIR"] = str(cache_dir)
            self.model = core.compile_model(model, device, cfg)
        except Exception as e:  # noqa: BLE001 — 내장 GPU 를 못 쓰면 CPU 로 (느려도 동작은 한다)
            if device.upper() == "CPU":
                raise
            print(f"[화자 구분] {device} 를 쓸 수 없어 CPU 로 돌립니다: {e}", file=sys.stderr, flush=True)
            self.device = "CPU"
            self.model = core.compile_model(model, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        self._req = self.model.create_infer_request()
        self._lock = threading.Lock()
        self.windows(np.zeros(WIN_SAMPLES, np.float32))  # 첫 문장이 늦지 않게 미리 한 번

    @staticmethod
    def _feats(audio: np.ndarray) -> np.ndarray:
        f = fbank(audio)[:WIN_FRAMES]
        return f - f.mean(axis=0, keepdims=True)  # 평균 빼기 (CMN)

    def _infer(self, feats: list[np.ndarray]) -> np.ndarray:
        out = []
        with self._lock:
            for i in range(0, len(feats), BATCH):
                chunk = feats[i:i + BATCH]
                x = np.stack(chunk + [chunk[-1]] * (BATCH - len(chunk)))  # 모자란 칸은 채우고 버린다
                res = self._req.infer({0: x})
                out.append(np.asarray(next(iter(res.values())), np.float32)[:len(chunk)])
        e = np.concatenate(out)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)

    def windows(self, audio: np.ndarray, hop: int = HOP_SAMPLES) -> tuple[list[int], np.ndarray]:
        """1.5초 창마다 목소리. (창 시작 샘플들, (창 수, 256) 단위 벡터들). 1.5초보다 짧으면 되풀이해 한 창."""
        audio = np.asarray(audio, np.float32)
        cap = int(MAX_EMBED_S * SAMPLE_RATE)
        if audio.size > cap * 2:  # 아주 긴 덩어리는 창 간격을 넓혀 시간을 아낀다
            hop = max(hop, (audio.size - WIN_SAMPLES) // 40)
        if audio.size < WIN_SAMPLES:
            reps = int(np.ceil(WIN_SAMPLES / max(1, audio.size)))
            return [0], self._infer([self._feats(np.tile(audio, reps)[:WIN_SAMPLES])])
        starts = list(range(0, audio.size - WIN_SAMPLES + 1, hop))
        if starts[-1] + WIN_SAMPLES < audio.size - hop // 2:
            starts.append(audio.size - WIN_SAMPLES)  # 끝부분도 빠짐없이
        return starts, self._infer([self._feats(audio[s:s + WIN_SAMPLES]) for s in starts])

    def embed(self, audio: np.ndarray) -> np.ndarray | None:
        """문장 하나의 목소리 (창들의 평균). 너무 짧으면 None."""
        if len(audio) < MIN_EMBED_S * SAMPLE_RATE:
            return None
        _, e = self.windows(audio)
        return _unit(e.mean(axis=0))


@dataclass
class _Person:
    num: int
    recent: list[np.ndarray] = field(default_factory=list)
    seconds: float = 0.0
    centroid: np.ndarray | None = None
    heard: int = 0  # 마지막으로 이 사람이 말한 문장 순번

    def add(self, e: np.ndarray, seconds: float) -> None:
        self.recent.append(e)
        del self.recent[:-_CENTROID_MAX]
        self.seconds += seconds
        self.centroid = _unit(np.mean(self.recent, axis=0))


class SpeakerTracker:
    """한 입력(PC 소리 또는 마이크) 안에서 사람을 실시간으로 나눈다. 번호는 1부터, 0 은 '아직 모름'.

    한꺼번에 기억하는 사람 수는 max_people 까지다. 넘치면 (예고편처럼 목소리가 잔뜩 나오면) 가장 적게, 가장 오래전에
    말한 사람을 잊고 새 사람에게는 새 번호를 준다. 번호를 돌려쓰면 '화자 3' 이 엉뚱한 사람이 되기 때문."""

    def __init__(self, match: float = MATCH, weak: float = WEAK, min_new_s: float = MIN_NEW_S,
                 max_people: int = 10, numbers: Callable[[], int] | None = None,
                 new_gap: float = 0.0):
        self.match, self.weak, self.min_new_s, self.max_people = match, weak, min_new_s, max_people
        # 새 사람은 가장 닮은 사람과도 (match - new_gap) 보다 덜 닮았을 때만 (0 이면 그 사람이 아니면 곧 새 사람)
        self.new_gap = new_gap
        self.people: list[_Person] = []
        self.last = 0
        self.prev_last = 0  # last 바로 전 값 (undo 로 되돌릴 때)
        self.created = 0  # 마지막 assign 이 새로 만든 사람 번호 (아니면 0)
        self._added: _Person | None = None  # 마지막 assign 이 목소리를 보탠 사람
        self.next_num = 1
        self._numbers = numbers  # 새 번호를 주는 곳 (여러 입력이 번호를 나눠 쓸 때)
        self.turn = 0

    def scores(self, e: np.ndarray) -> list[float]:
        return [float(np.dot(p.centroid, e)) for p in self.people]

    def _new(self, e: np.ndarray, seconds: float) -> _Person:
        if len(self.people) >= self.max_people:
            # 잊을 사람: 최근 20문장 동안 말하지 않은 사람 중 말한 시간이 가장 짧은 사람 (없으면 가장 오래전에 말한 사람)
            idle = [q for q in self.people if self.turn - q.heard > 20]
            drop = min(idle, key=lambda q: q.seconds) if idle else min(self.people, key=lambda q: q.heard)
            self.people.remove(drop)
        if self._numbers is not None:
            p = _Person(self._numbers())
        else:
            p = _Person(self.next_num)
            self.next_num += 1
        p.add(e, seconds)
        self.people.append(p)
        return p

    def assign(self, e: np.ndarray | None, seconds: float) -> int:
        self.turn += 1
        self.created = 0
        self._added = None
        if e is None:  # 너무 짧아 목소리를 모름: 바로 앞 사람
            return self.last
        sims = self.scores(e)
        best = int(np.argmax(sims)) if sims else -1
        top = sims[best] if sims else -1.0
        new_sim = self.match - max(0.0, self.new_gap)
        if top >= self.match:
            p = self.people[best]
            if seconds >= 1.0:  # 짧은 문장의 목소리는 중심을 흔들기만 한다
                p.add(e, seconds)
                self._added = p
        elif seconds >= self.min_new_s and top < new_sim:
            p = self._new(e, seconds)
            self.created = p.num
        elif best >= 0 and (top >= self.weak or self.last == 0):
            p = self.people[best]
        elif self.last:
            return self.last
        else:
            return 0
        p.heard = self.turn
        self.prev_last, self.last = self.last, p.num
        return p.num

    def undo(self, person: int) -> None:
        """마지막 assign 을 되돌린다: 그 문장은 받아 적어 보니 비었다 (잡음, 음악)."""
        if self.last != person:
            return
        if self.created == person and self.people and self.people[-1].num == person:
            self.people.pop()
        elif self._added is not None and self._added.recent:
            self._added.recent.pop()
            if self._added.recent:
                self._added.centroid = _unit(np.mean(self._added.recent, axis=0))
        self.last = self.prev_last if any(p.num == self.prev_last for p in self.people) else 0
        self.created, self._added = 0, None


def find_change(starts: list[int], embs: np.ndarray, win: int, n: int, side: int) -> tuple[int, float] | None:
    """창 목소리들로 사람이 바뀐 곳을 찾는다: (경계 샘플 위치, 앞뒤 유사도) 또는 None.

    경계 c 의 앞쪽은 c 전에 끝나는 창들, 뒤쪽은 c 뒤에 시작하는 창들. 앞뒤 평균이 가장 다른 경계를 고르고,
    그 차이가 뚜렷하고 각 쪽 창들이 서로 비슷할(한 사람일) 때만 받아들인다."""
    if len(starts) < 4:
        return None
    best: tuple[int, float] | None = None
    for c in sorted(set(starts[1:])):
        left = [i for i, s in enumerate(starts) if s + win <= c + win // 3]
        right = [i for i, s in enumerate(starts) if s >= c - win // 3]
        if c < side or n - c < side or len(left) < 2 or len(right) < 2:
            continue
        sim = float(np.dot(_unit(embs[left].mean(0)), _unit(embs[right].mean(0))))
        if best is None or sim < best[1]:
            best = (c, sim)
    if best is None or best[1] >= SPLIT_SIM:
        return None
    c = best[0]
    for idx in ([i for i, s in enumerate(starts) if s + win <= c + win // 3],
                [i for i, s in enumerate(starts) if s >= c - win // 3]):
        m = embs[idx]
        if len(idx) >= 2 and float(np.mean(m @ _unit(m.mean(0)))) < SPLIT_SIDE_SIM:
            return None  # 한쪽이 고르지 않음 (잡음, 음악, 여러 사람): 나누지 않는다
    return best


def quietest(audio: np.ndarray, center: int, radius: int, frame: int = 800) -> int:
    """center 근처(±radius)에서 가장 조용한 50ms 의 가운데 (말을 자르지 않게)."""
    lo, hi = max(0, center - radius), min(len(audio) - frame, center + radius)
    if hi <= lo:
        return center
    best, best_e = center, float("inf")
    for s in range(lo, hi, frame // 2):
        e = float(np.mean(audio[s:s + frame] ** 2))
        if e < best_e:
            best, best_e = s + frame // 2, e
    return best


class Diarizer:
    """입력별 SpeakerTracker 묶음 + 목소리 특징 추출기."""

    def __init__(self, embedder: VoiceEmbedder | None, max_people: int = 10, match: float = MATCH):
        self.embedder = embedder
        self.max_people = max_people
        self.match = match
        self.trackers: dict[str, SpeakerTracker] = {}
        self._lock = threading.Lock()
        self._next_num = 1

    def reset(self) -> None:
        """새 기록: 사람, 번호를 처음부터."""
        with self._lock:
            self.trackers.clear()
            self._next_num = 1

    def configure(self, match: float | None = None, max_people: int | None = None) -> None:
        """설정 창에서 바꾼 기준을 지금 기록에도 바로 적용한다."""
        with self._lock:
            if match is not None:
                self.match = match
            if max_people is not None:
                self.max_people = max(2, int(max_people))
            for t in self.trackers.values():
                t.match, t.max_people = self.match, self.max_people

    def _number(self) -> int:  # _lock 안에서만 불린다 (assign → _new)
        n = self._next_num
        self._next_num += 1
        return n

    def _tracker(self, source: str) -> SpeakerTracker:
        t = self.trackers.get(source)
        if t is None:
            if source == "room":  # 노트북 마이크: 목소리 특징이 흐려 새 사람을 아껴 만든다 (ROOM_NEW_SIM 참고)
                t = SpeakerTracker(match=self.match, max_people=self.max_people, numbers=self._number,
                                   new_gap=ROOM_NEW_GAP, min_new_s=ROOM_MIN_NEW_S)
            else:
                t = SpeakerTracker(match=self.match, max_people=self.max_people, numbers=self._number)
            self.trackers[source] = t
        return t

    def process(self, source: str, audio: np.ndarray) -> list[tuple[int, int]]:
        """문장 하나 → [(끝 샘플, 화자 번호)]. 보통 한 칸, 안에서 사람이 바뀌었으면 두 칸 (앞, 뒤)."""
        n = len(audio)
        if self.embedder is None:
            return [(n, 0)]
        if n < MIN_EMBED_S * SAMPLE_RATE:
            with self._lock:
                return [(n, self._tracker(source).assign(None, n / SAMPLE_RATE))]
        starts, embs = self.embedder.windows(audio)
        with self._lock:
            t = self._tracker(source)
            cut = self._split(t, audio, starts, embs) if n >= SPLIT_MIN_S * SAMPLE_RATE else None
            if cut is None:
                return [(n, t.assign(_unit(embs.mean(axis=0)), n / SAMPLE_RATE))]
            c, left, right = cut
            return [(c, t.assign(left, c / SAMPLE_RATE)), (n, t.assign(right, (n - c) / SAMPLE_RATE))]

    def _split(self, t: SpeakerTracker, audio: np.ndarray, starts: list[int], embs: np.ndarray):
        """사람이 바뀐 곳: (나눌 샘플, 앞 목소리, 뒤 목소리) 또는 None.

        앞뒤 목소리가 뚜렷이 달라도, 이미 아는 두 사람으로 각각 맞거나 (한쪽은 아는 사람, 다른 쪽은 처음 듣는
        목소리가 3초 이상) 일 때만 나눈다. 한 사람이 웃거나 흉내 내는 짧은 대목을 새 사람으로 자르지 않게."""
        n = len(audio)
        found = find_change(starts, embs, WIN_SAMPLES, n, int(SPLIT_SIDE_S * SAMPLE_RATE))
        if found is None:
            return None
        c0 = found[0]
        left = _unit(embs[[i for i, s in enumerate(starts) if s + WIN_SAMPLES <= c0 + WIN_SAMPLES // 3]].mean(0))
        right = _unit(embs[[i for i, s in enumerate(starts) if s >= c0 - WIN_SAMPLES // 3]].mean(0))
        if not t.people:
            return None  # 아직 아무도 모름: 나누지 않고 한 사람으로 시작
        sl, sr = t.scores(left), t.scores(right)
        bl, br = int(np.argmax(sl)), int(np.argmax(sr))
        known_l, known_r = sl[bl] >= t.match, sr[br] >= t.match
        c = quietest(np.asarray(audio, np.float32), c0, HOP_SAMPLES)
        if known_l and known_r and bl != br:
            return c, left, right
        if known_l and sr[br] < t.weak and (n - c) >= SPLIT_NEW_S * SAMPLE_RATE:
            return c, left, right
        if known_r and sl[bl] < t.weak and c >= SPLIT_NEW_S * SAMPLE_RATE:
            return c, left, right
        return None

    def discard(self, source: str, person: int) -> None:
        """방금 person 으로 정한 문장이 받아 적어 보니 비었다 (잡음, 음악, 옆자리 소리).
        그 목소리를 그 사람에게서 빼고, 그 문장으로 새로 만든 사람이면 없던 일로 한다 (번호도 돌려 쓴다:
        글이 없으니 아직 어느 줄에도 그 번호가 붙지 않았다). 잡음마다 '화자 N' 이 늘어나던 것을 막는다."""
        with self._lock:
            t = self.trackers.get(source)
            if t is None or not person:
                return
            created = t.created == person
            t.undo(person)
            if created and self._next_num - 1 == person and all(p.num != person for p in t.people):
                self._next_num = person  # 번호도 돌려 다음 사람이 이 번호를 쓴다 (아직 아무 줄에도 안 붙었다)

    def count(self) -> int:
        """지금까지 나온 사람 수 (모든 입력, 잊은 사람 포함)."""
        return self._next_num - 1
