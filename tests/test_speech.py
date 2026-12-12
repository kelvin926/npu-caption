"""통역 소리 (app/speech.py) 시험: 소리를 내지 않고.

- 목소리 높이 재기, 남녀 가르기, 사람마다 목소리 나눠 주기
- 소리 내기(SpeechOut): 장치 대신 받기만 하는 쓰기 함수, WAV 파일
- 통역사(Interpreter): 가짜 목소리 모델로 밀리면 빠르게, 너무 밀리면 건너뛰기, 에코 판정
- 파이프라인: 확정 번역만 읽기, 꼬리만 더 읽기, 내 마이크 말은 읽지 않기, Gemini Live 소리 넘기기, 다시 받아 적힘 막기
- 지연 줄이기: 번역이 흐르는 동안 끝난 문장부터 읽기, 문장마다 만들어 바로 틀기, 처음에 한 번 돌려 두기
- 소리 크기: 말소리를 -16 dBFS 로 맞추기, 꼭대기 부드럽게 누르기, Gemini 소리는 천천히 맞추기, 크기 10~200%
- 빠른 말 따라가기: 앞뒤 무음 자르기, 6초 넘게 밀리면 밀린 문장 버리기, Gemini 소리는 밀리면 조용한 조각 건너뛰기,
  마침표가 없어도 말을 멈춘 곳에서 번역
- Gemini Live: 통역 모델이 보낸 소리 조각을 통역 소리로 넘긴다
- 받아 둔 모델이 있으면: Supertonic 3 으로 남녀 목소리를 만들어 높이를 잰다

  python -m unittest tests.test_speech -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import cloud_live, speech  # noqa: E402
from app.config import Config  # noqa: E402
from app.pipeline import Events, Pipeline, _MTJob, ready_cut, speakable, unspoken  # noqa: E402
from app.speech import (  # noqa: E402
    SPEECH_WAIT, ActiveMeter, Interpreter, LivePace, Pace, SpeechOut, VoiceBook, WavSink, clean_text, estimate_f0,
    is_virtual, same_device, speech_seconds, split_text, text_chars, tts_ready,
)

try:
    from test_live import FakeServer, Recorder, _engine, _wait  # discover -s tests
except ImportError:  # python -m unittest tests.test_speech
    from tests.test_live import FakeServer, Recorder, _engine, _wait


def voiced(f0: float, sec: float = 1.2, sr: int = 16000) -> np.ndarray:
    """목소리 비슷한 소리: 기본 주파수와 배음, 약간의 떨림."""
    t = np.arange(int(sr * sec)) / sr
    f = f0 * (1 + 0.02 * np.sin(2 * np.pi * 3 * t))
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = 0.3 * np.sin(ph) + 0.2 * np.sin(2 * ph) + 0.1 * np.sin(3 * ph) + 0.05 * np.sin(4 * ph)
    return (x + 0.005 * np.random.default_rng(1).standard_normal(len(x))).astype(np.float32)


class PitchTest(unittest.TestCase):
    def test_estimates_male_and_female_pitch(self):
        for f0 in (90, 120, 150, 190, 230, 290):
            got = estimate_f0(voiced(f0))
            self.assertIsNotNone(got)
            self.assertLess(abs(got - f0) / f0, 0.06, (f0, got))
        self.assertEqual(VoiceBook.gender(estimate_f0(voiced(110))), "M")
        self.assertEqual(VoiceBook.gender(estimate_f0(voiced(215))), "F")

    def test_no_pitch_for_silence_noise_or_short(self):
        self.assertIsNone(estimate_f0(np.zeros(16000, np.float32)))
        self.assertIsNone(estimate_f0(voiced(150, sec=0.2)))
        noise = (0.2 * np.random.default_rng(0).standard_normal(16000)).astype(np.float32)
        self.assertIsNone(estimate_f0(noise))


class VoiceBookTest(unittest.TestCase):
    def test_each_person_gets_own_voice_close_to_their_pitch(self):
        b = VoiceBook()
        deep = [b.voice_for("other", 1, f) for f in (95, 100, 92)]
        self.assertEqual(len(set(deep)), 1)
        self.assertTrue(deep[0].startswith("M"))
        self.assertLess(abs(speech.VOICE_F0[deep[0]] - 95), 15)
        high = b.voice_for("other", 2, 240)
        self.assertTrue(high.startswith("F"))
        other_man = b.voice_for("other", 3, 100)
        self.assertTrue(other_man.startswith("M"))
        self.assertNotEqual(other_man, deep[0])  # 다른 사람은 되도록 다른 목소리
        self.assertEqual(b.voice_for("other", 1, None), deep[0])  # 높이를 못 재도 그 사람 목소리

    def test_borderline_voice_does_not_flip(self):
        b = VoiceBook()
        first = b.voice_for("room", 1, 150)
        self.assertTrue(first.startswith("M"))
        for f in (165, 168, 162, 170):  # 경계(160) 근처를 오가도 그대로
            self.assertEqual(b.voice_for("room", 1, f), first)
        for _ in range(10):  # 한참 높은 쪽으로 기울면 바꾼다
            v = b.voice_for("room", 1, 230)
        self.assertTrue(v.startswith("F"))

    def test_unknown_person_keeps_one_voice_per_gender(self):
        b = VoiceBook()
        vs = [b.voice_for("other", 0, f) for f in (100, 230, 120, 205, None)]
        self.assertTrue(vs[0].startswith("M") and vs[1].startswith("F"))
        self.assertEqual(vs[0], vs[2])
        self.assertEqual(vs[1], vs[3])
        self.assertEqual(vs[4], vs[3])  # 못 재면 바로 앞 목소리


class TextTest(unittest.TestCase):
    def test_clean_text(self):
        self.assertEqual(clean_text("회의를 시작합니다"), "회의를 시작합니다.")
        self.assertEqual(clean_text("일정이… 늦어졌습니다 (확인 필요)"), "일정이, 늦어졌습니다.")
        self.assertEqual(clean_text("“좋아요” — 그렇게 합시다!"), '"좋아요" - 그렇게 합시다!')
        self.assertEqual(clean_text("  "), "")

    def test_split_into_sentence_pieces(self):
        self.assertEqual(split_text("네. 그렇게 하겠습니다. 오늘 오후에, 팀 전체에 보내겠습니다.", sentences=True),
                         ["네. 그렇게 하겠습니다.", "오늘 오후에, 팀 전체에 보내겠습니다."])  # 아주 짧은 문장은 다음과 함께
        self.assertEqual(split_text("하나입니다. 둘입니다."), ["하나입니다. 둘입니다."])  # 나누지 않으면 그대로

    def test_split_long_text(self):
        text = "첫 문장입니다. " * 30
        parts = split_text(text.strip(), 120)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(p) <= 120 for p in parts))
        self.assertEqual(" ".join(parts), text.strip())

    def test_devices(self):
        self.assertTrue(is_virtual("CABLE Input (VB-Audio Virtual Cable)"))
        self.assertTrue(is_virtual("BlackHole 2ch"))
        self.assertFalse(is_virtual("Headphones (AirPods Pro)"))
        self.assertTrue(same_device("PC 소리 (스피커(Realtek(R) Audio))", "스피커(Realtek(R) Audio)"))
        self.assertTrue(same_device("Microsoft Teams 소리 (Headphones (AirPods))", "Headphones (AirPods)"))
        self.assertFalse(same_device("PC 소리 (스피커(Realtek(R) Audio))", "Headphones (AirPods)"))
        self.assertFalse(same_device("PC 소리", ""))


class Sink:
    """소리를 내지 않고 받기만 하는 장치."""

    def __init__(self):
        self.parts: list[np.ndarray] = []
        self.rates: list[int] = []

    def __call__(self, rate):
        self.rates.append(rate)
        return self.parts.append

    def total(self):
        return sum(len(p) for p in self.parts)


class SpeechOutTest(unittest.TestCase):
    def test_plays_in_order_resampled_with_volume(self):
        sink = Sink()
        out = SpeechOut(volume=0.5, opener=sink)
        try:
            out.put(np.full(12000, 0.8, np.float32), 24000)  # 0.5초
            out.put(np.full(4800, -0.4, np.float32), 48000)  # 0.1초
            self.assertTrue(_wait(lambda: sink.total() >= 24000 + 4800 - 200, 5))
            self.assertEqual(sink.rates, [48000])
            y = np.concatenate(sink.parts)
            self.assertAlmostEqual(float(np.median(y[1000:20000])), 0.4, places=2)
            self.assertAlmostEqual(float(np.median(y[-3000:])), -0.2, places=2)
            self.assertTrue(_wait(lambda: out.backlog() < 0.05, 3))
        finally:
            out.close()

    def test_drops_oldest_when_over_limit(self):
        out = SpeechOut(opener=lambda r: (lambda y: time.sleep(10)))  # 장치가 멈춘 것처럼
        try:
            for _ in range(5):
                out.put(np.zeros(24000, np.float32), 24000, max_backlog=2.5)
            self.assertLessEqual(out._queued, 2.5 + 1e-6)
            out.clear()
            self.assertEqual(out._queued, 0.0)
        finally:
            out._stop.set()

    def test_wav_sink_for_headless_runs(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.wav")
            with mock.patch.dict(os.environ, {"NPU_CAPTION_SPEECH_WAV": path}):
                out = SpeechOut()
            try:
                out.put(np.full(4800, 0.25, np.float32), 48000)
                self.assertTrue(_wait(lambda: out.backlog() < 0.01, 3))
                self.assertIn("out.wav", out.device_name)
            finally:
                out.close()
                out._opener.f.close()
            with wave.open(path) as w:
                self.assertEqual(w.getframerate(), 48000)
                data = np.frombuffer(w.readframes(w.getnframes()), np.int16)
            self.assertGreaterEqual(len(data), 4800)
            self.assertAlmostEqual(float(data[-100:].mean()) / 32767, 0.25, places=2)


def _db(x, sr=44100):
    return speech.speech_db(np.asarray(x, np.float32), sr)


class LoudnessTest(unittest.TestCase):
    def tone(self, amp, sec=1.0, sr=44100):
        t = np.arange(int(sr * sec)) / sr
        return (amp * np.sin(2 * np.pi * 200 * t)).astype(np.float32)

    def test_quiet_speech_is_raised_to_target(self):
        x = self.tone(0.06)  # RMS 약 -27 dBFS (Supertonic 보다 조금 작음)
        y = x * speech.gain_for(_db(x))
        self.assertAlmostEqual(_db(y), speech.TARGET_DB, delta=0.5)
        self.assertIsNone(_db(np.zeros(4410)))
        self.assertEqual(speech.gain_for(None), 1.0)
        self.assertLessEqual(speech.gain_for(-90.0), 10 ** (speech.MAX_GAIN_DB / 20) + 1e-6)  # 잡음을 한없이 키우지 않음

    def test_trim_silence_keeps_short_margins(self):
        sr = 44100
        x = np.concatenate([np.zeros(int(0.5 * sr)), self.tone(0.3, 1.0), np.zeros(int(0.6 * sr))]).astype(np.float32)
        y = speech.trim_silence(x, sr)
        self.assertAlmostEqual(len(y) / sr, 1.0 + speech.TRIM_LEAD_S + speech.TRIM_TAIL_S, delta=0.03)
        self.assertEqual(len(speech.trim_silence(np.zeros(sr, np.float32), sr)), 0)

    def test_soft_limit_never_exceeds_full_scale(self):
        y = speech.soft_limit(self.tone(1.0) * 2.0)
        self.assertLessEqual(float(np.abs(y).max()), 1.0)
        small = self.tone(0.5)
        np.testing.assert_array_equal(speech.soft_limit(small), small)  # 작은 소리는 그대로

    def test_leveler_follows_stream_smoothly(self):
        lv = speech.Leveler()
        chunks = [lv(self.tone(0.05, 0.25, 24000), 24000) for _ in range(12)]
        self.assertAlmostEqual(_db(np.concatenate(chunks[-4:]), 24000), speech.TARGET_DB, delta=1.0)
        joined = np.concatenate(chunks)
        self.assertLess(float(np.abs(np.diff(joined)).max()), 0.1)  # 배율이 조각 경계에서 튀지 않음
        silence = lv(np.zeros(6000, np.float32), 24000)
        self.assertEqual(float(np.abs(silence).max()), 0.0)


class StretchTest(unittest.TestCase):
    sr = 24000

    def voice(self, sec=2.0):
        t = np.arange(int(self.sr * sec)) / self.sr
        return (0.4 * np.sin(2 * np.pi * 220 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)

    def f0(self, y):
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        return np.argmax(spec) * self.sr / len(y)

    def test_faster_but_same_pitch(self):
        x = self.voice()
        for rate in (1.5, 2.0, 3.0):
            y = speech.time_stretch(x, rate, self.sr)
            self.assertEqual(len(y), int(len(x) / rate))
            self.assertAlmostEqual(self.f0(y), 220.0, delta=2.0)  # 목소리 높이는 그대로
            self.assertLess(float(np.abs(np.diff(y)).max()), 0.05)  # 이음매가 튀지 않음
        np.testing.assert_array_equal(speech.time_stretch(x, 1.0, self.sr), x)

    def test_stream_matches_whole(self):
        x = self.voice()
        st = speech.Stretcher(self.sr, 2.0)
        parts = [st.process(x[i:i + 2400]) for i in range(0, len(x), 2400)]
        y = np.concatenate(parts + [st.process(np.zeros(0, np.float32), final=True)])
        whole = speech.time_stretch(x, 2.0, self.sr)
        np.testing.assert_allclose(y[:len(whole)], whole, atol=1e-6)  # 조각조각 넣어도 한 번에 한 것과 같다


class FakeTTS:
    sr = 44100

    def __init__(self, sec=0.5):
        self.calls = []
        self.sec = sec

    def synth(self, text, lang, voice, speed=1.05):
        self.calls.append((text, lang, voice, round(speed, 2)))
        return np.full(int(self.sr * self.sec), 0.1, np.float32)


class FakeOut:
    def __init__(self, backlog=0.0):
        self.items = []
        self._backlog = backlog
        self.device_name = "Headphones"
        self.volume = 1.0

    def put(self, x, sr, max_backlog=None):
        self.items.append((len(x), sr, max_backlog))

    def backlog(self):
        return self._backlog

    def clear(self):
        dropped, self._backlog = self._backlog, 0.0
        return dropped

    def set_device(self, name):
        self.device = name

    def close(self):
        pass


class PaceTest(unittest.TestCase):
    def test_speech_seconds_leaves_out_padding(self):
        x = np.concatenate([np.zeros(4800, np.float32), voiced(150, sec=1.5), np.zeros(8000, np.float32)])
        self.assertAlmostEqual(speech_seconds(x, 16000), 1.5, delta=0.06)
        self.assertEqual(speech_seconds(np.zeros(16000, np.float32), 16000), 0.0)
        self.assertEqual(text_chars("일정이 늦어졌습니다."), 10)

    def test_fast_and_slow_speakers_get_their_own_pace(self):
        p = Pace(cps=6.0)
        line = "일정이 이틀 늦어졌습니다 금요일까지 마칩니다"  # 21글자 = 본래 빠르기로 3.5초
        for k in range(10):
            p.add(("f", k), ("other", 1), 2.0, text_chars(line))  # 2초에 말한 것: 1.75
            p.add(("s", k), ("other", 2), 7.0, text_chars(line))  # 7초에 말한 것: 0.5
        fast, slow = p.ratio(("other", 1)), p.ratio(("other", 2))
        self.assertGreater(fast, 1.4)
        self.assertLess(slow, 0.65)
        new = p.ratio(("other", 3))  # 처음 듣는 사람은 모두의 값에서 시작
        self.assertTrue(slow < new < fast)

    def test_starts_from_prior_and_follows_a_sudden_speed_up(self):
        p = Pace(cps=6.0)
        self.assertEqual(p.ratio(("other", 1)), speech.PACE_PRIOR)
        key = p.add(None, ("other", 1), 1.0, 12)  # 지금 덩이: 1초에 2초어치를 말했다
        self.assertAlmostEqual(p.ratio(("other", 1), key), speech.PACE_JUMP * speech.PACE_PRIOR)  # 조금만 바로 따라간다
        for k in range(12):  # 계속 그렇게 빨리 말하면 그 빠르기로 옮겨 간다
            p.add(("n", k), ("other", 1), 2.0, 24)
        self.assertGreater(p.ratio(("other", 1)), 1.6)
        p.calibrate(12, 1.5)  # 실제로는 초당 8글자였다
        self.assertAlmostEqual(p.cps, 6.6)

    def test_live_pace_compares_model_voice_with_what_was_heard(self):
        lp = LivePace()
        self.assertEqual(lp.ratio(), speech.PACE_PRIOR)
        v16, v24 = voiced(150, sec=10.0), voiced(150, sec=15.0, sr=24000)
        for k in range(0, len(v16), 1600):
            lp.heard(v16[k:k + 1600], 16000)
        for k in range(0, len(v24), 2400):
            lp.made(v24[k:k + 2400], 24000)
        self.assertAlmostEqual(lp.ratio(), (15 + speech.PACE_PRIOR_S) / (10 + speech.PACE_PRIOR_S), delta=0.05)
        m = ActiveMeter()
        self.assertEqual(m(np.zeros(1600, np.float32), 16000), 0.0)
        self.assertAlmostEqual(m(v16[:1600], 16000), 0.09, delta=0.01)


class InterpreterTest(unittest.TestCase):
    def make(self, backlog=0.0, lang="한국어", pace=None):
        cfg = Config()
        cfg.target_language = lang
        if pace is not None:
            cfg.speak_pace = pace
        self.tts, self.out, self.status = FakeTTS(), FakeOut(backlog), []
        it = Interpreter(cfg, on_status=self.status.append, out=self.out, tts_factory=lambda: self.tts)
        self.addCleanup(it.close)
        return it

    def test_reads_with_voice_by_pitch(self):
        it = self.make()
        it.say("데이터베이스 이전이 늦어졌습니다.", "other", 1, 105.0)
        it.say("보안 검토는 금요일까지 하겠습니다.", "other", 2, 225.0)
        it.wait_idle(5)
        self.assertEqual([c[1] for c in self.tts.calls], ["ko", "ko"])
        self.assertTrue(self.tts.calls[0][2].startswith("M"))
        self.assertTrue(self.tts.calls[1][2].startswith("F"))
        self.assertEqual([i[1] for i in self.out.items], [44100, 44100])
        self.assertEqual([v for _, v, _, _ in it.spoken], [c[2] for c in self.tts.calls])
        self.assertTrue(it.is_echo("데이터베이스 이전이 늦어졌습니다"))  # 방금 읽은 문장이 다시 들어오면
        self.assertFalse(it.is_echo("전혀 다른 이야기입니다"))

    def test_speeds_up_when_behind(self):
        it = self.make(backlog=1.5, pace=1.0)
        it.say("밀린 문장입니다.", "other", 1, 110.0)
        it.wait_idle(5)
        self.assertEqual(self.tts.calls[0][3], 1.1)
        self.out._backlog = 4.0
        it.say("더 밀린 문장입니다.", "other", 1, 110.0)
        it.wait_idle(5)
        self.assertEqual(self.tts.calls[1][3], 1.2)

    def test_next_piece_of_same_translation_is_not_counted_as_behind(self):
        it = self.make(pace=1.0)
        it.say("첫 문장입니다.", "other", 1, 110.0, key=1, src_s=4.0)
        self.assertTrue(_wait(lambda: len(self.tts.calls) == 1 and len(self.out.items) == 1))
        self.out._backlog = 3.0  # 첫 조각 소리가 아직 나오는 중
        it.say("이어지는 문장입니다.", "other", 1, 110.0, key=1, src_s=4.0)
        self.assertTrue(_wait(lambda: len(self.out.items) == 2))
        self.assertEqual(self.tts.calls[1][3], 1.0)  # 같은 번역의 다음 조각: 밀린 것이 아니다
        it.say("새 번역입니다.", "other", 1, 110.0, key=2, src_s=4.0)
        self.assertTrue(_wait(lambda: len(self.out.items) == 3))
        self.assertEqual(self.tts.calls[2][3], 1.2)  # 새 번역 앞에 3초 밀려 있다: 더 빠르게

    def test_reads_at_chosen_rate_with_model_and_stretch(self):
        n = int(FakeTTS.sr * FakeTTS().sec)
        for rate in (1.0, 2.0, 3.0):  # 아직 잰 것이 없으면 상대 말 빠르기 = 1 이라 고른 배수 그대로
            it = self.make(pace=rate)
            it.say("빠르게 읽을 문장입니다.", "other", 1, 110.0)
            it.wait_idle(5)
            self.assertEqual(self.tts.calls[0][3], min(rate, speech.MODEL_MAX_SPEED))  # 모델은 1.25배까지
            self.assertAlmostEqual(self.out.items[0][0], n / rate * min(rate, 1.25), delta=2)  # 나머지는 늘이기로

    def test_follows_how_fast_each_person_speaks(self):
        it = self.make(pace=1.5)
        it.pace.calibrate = lambda chars, sec: None  # 가짜 목소리는 글 길이와 상관없이 0.5초라 초당 글자를 고치지 않게
        line = "공급업체가 스키마를 바꿔서 이전이 이틀 늦어졌습니다."  # 24글자 = 본래 빠르기로 약 4초
        for k in range(4):
            it.say(line, "other", 1, 110.0, key=("f", k), src_s=2.5)  # 빨리 말하는 사람
            it.say(line, "other", 2, 220.0, key=("s", k), src_s=8.0)  # 천천히 말하는 사람
        it.wait_idle(5)
        fast, slow = it.rate_for(("other", 1)), it.rate_for(("other", 2))
        self.assertGreater(fast, 1.8)  # 상대 말보다 1.5배 빨리 끝나게
        self.assertEqual(slow, speech.RATE_RANGE[0])  # 목소리 본래 빠르기보다 느리게는 읽지 않는다
        it.cfg.speak_pace = 1.0
        self.assertLess(it.rate_for(("other", 1)), fast)

    def test_rate_is_kept_in_range(self):
        it = self.make(pace=9.0)
        self.assertEqual(it.multiplier(), speech.PACE_RANGE[1])
        it.cfg.speak_pace = 0.2
        self.assertEqual(it.multiplier(), speech.PACE_RANGE[0])
        self.assertEqual(Config().speak_pace, speech.DEFAULT_PACE)
        it.cfg.speak_pace = 3.0
        it.pace.add("k", ("other", 1), 1.0, 60)  # 아주 빨리 말해도 4배까지
        it.pace.add("k2", ("other", 1), 1.0, 60)
        self.assertEqual(it.rate_for(("other", 1)), speech.RATE_RANGE[1])

    def test_unsupported_language_is_skipped_once_with_notice(self):
        it = self.make(lang="중국어")
        it.say("会议开始。", "other", 1, 110.0)
        it.say("下一句。", "other", 1, 110.0)
        it.wait_idle(5)
        self.assertEqual(self.tts.calls, [])
        self.assertEqual(sum("읽지 못합니다" in s for s in self.status), 1)

    def test_plays_each_sentence_as_soon_as_made(self):
        it = self.make(pace=1.0)
        self.tts.pieces = lambda text, lang: speech.split_text(text, sentences=True)
        warmed = []
        self.tts.warm_up = lambda: warmed.append(1)
        it.say("일정이 이틀 늦어졌습니다. 금요일까지 검토를 마치겠습니다.", "other", 1, 110.0)
        it.wait_idle(5)
        self.assertEqual(warmed, [1])  # 모델을 올리고 한 번 돌려 둔다
        self.assertEqual([c[0] for c in self.tts.calls], ["일정이 이틀 늦어졌습니다.", "금요일까지 검토를 마치겠습니다."])
        n = int(FakeTTS.sr * FakeTTS().sec)
        gap = int(speech.PIECE_GAP_S * FakeTTS.sr)
        self.assertEqual([i[0] for i in self.out.items], [n, n + gap])  # 문장마다 따로 넘긴다 (둘째부터 앞에 쉼)
        self.assertEqual(len(it.spoken), 1)

    def test_drops_backlog_when_far_behind(self):
        it = self.make(backlog=speech.LAG_LIMIT_S + 2)
        it.say("새 문장입니다.", "other", 1, 110.0)
        it.wait_idle(5)
        self.assertAlmostEqual(it.dropped, speech.LAG_LIMIT_S + 2)  # 밀린 소리는 버리고
        self.assertEqual(len(self.tts.calls), 1)  # 새 문장부터 읽는다
        self.assertEqual(self.tts.calls[0][3], speech.MODEL_MAX_SPEED)

    def test_live_audio_skips_silence_only_when_behind(self):
        it = self.make()
        quiet = np.zeros(6000, np.int16).tobytes()
        it.live_audio(quiet, 24000)
        self.assertEqual(len(self.out.items), 1)  # 밀리지 않았으면 쉼도 그대로
        self.out._backlog = speech.LIVE_CATCHUP_S + 1
        it.live_audio(quiet, 24000)
        self.assertEqual(len(self.out.items), 1)  # 밀려 있으면 조용한 조각은 건너뛴다
        it.live_audio((np.full(6000, 3000, np.int16)).tobytes(), 24000)
        self.assertEqual(len(self.out.items), 2)  # 말소리는 그대로

    def test_volume_is_kept_in_range(self):
        it = self.make()
        it.set_volume(5.0)
        self.assertEqual(self.out.volume, speech.VOLUME_RANGE[1])
        it.set_volume(0.0)
        self.assertEqual(self.out.volume, speech.VOLUME_RANGE[0])

    def test_live_audio_is_sped_up_and_ends_at_pause(self):
        it = self.make(pace=1.5)
        it.live_pace.ratio = lambda: 1.4  # Gemini 통역 소리가 상대 말보다 1.4배 길다
        t = np.arange(24000) / 24000
        voice = (8000 * np.sin(2 * np.pi * 180 * t)).astype(np.int16)
        for i in range(0, 24000, 2400):
            it.live_audio(voice[i:i + 2400].tobytes(), 24000)
        got = sum(n for n, _, _ in self.out.items)
        rate = 1.4 * 1.5
        self.assertAlmostEqual(it.last_rate, rate)
        self.assertLess(got, 24000 / rate)  # 말 끝 조금은 다음 조각을 기다린다
        it.live_audio(np.zeros(2400, np.int16).tobytes(), 24000)  # 조용한 조각에서 끝맺는다
        got = sum(n for n, _, _ in self.out.items)
        self.assertAlmostEqual(got, 26400 / rate, delta=600)
        self.assertEqual({(sr, mb) for _, sr, mb in self.out.items}, {(24000, speech.LIVE_MAX_S)})

    def test_missing_model_reports_once(self):
        cfg = Config()
        status = []
        it = Interpreter(cfg, on_status=status.append, out=FakeOut(),
                         tts_factory=mock.Mock(side_effect=RuntimeError("모델이 없습니다")))
        self.addCleanup(it.close)
        it.say("하나", "other", 1, 110.0)
        it.say("둘", "other", 1, 110.0)
        it.wait_idle(5)
        self.assertEqual(sum("올리지 못했습니다" in s for s in status), 1)


class FakeSpeech:
    def __init__(self, can_local=True):
        self.said, self.noted, self.live, self.keys = [], [], [], []
        self.heard = 0
        self.can_local = can_local
        self.out = types.SimpleNamespace(device_name="Headphones (AirPods)")

    def say(self, text, source, person, f0, key=None, src_s=0.0):
        self.said.append((text, source, person, f0))
        self.keys.append((key, round(src_s, 1)))

    def heard_live(self, x, sr):
        self.heard += len(x)

    def note_spoken(self, text):
        self.noted.append(text)

    def live_audio(self, pcm, rate):
        self.live.append((len(pcm), rate))

    def is_echo(self, text):
        return False

    def preload(self):
        pass

    def close(self):
        pass


class PipelineSpeechTest(unittest.TestCase):
    def make(self, live=False, **cfg_kw):
        cfg = Config()
        for k, v in cfg_kw.items():
            setattr(cfg, k, v)
        self.shown, self.status = [], []
        pipe = Pipeline(cfg, Events(translation=lambda i, t, d: self.shown.append((i, t, d)),
                                    status=self.status.append))
        pipe.speech = FakeSpeech()
        if live:
            pipe.live = mock.Mock()
        return pipe

    def test_reads_only_finished_translations_and_new_tail(self):
        pipe = self.make()
        pipe._remember_voice(3, "other", 2, voiced(220))
        pipe.ev.translation(3, "일정이", False)  # 생성 중인 번역은 읽지 않는다
        pipe.ev.translation(3, "일정이 늦어졌습니다.", True)
        pipe.ev.translation(3, "일정이 늦어졌습니다.", True)  # 같은 번역을 다시 알려도 한 번만
        pipe.ev.translation(3, "일정이 늦어졌습니다. 금요일까지 마칩니다.", True)  # 꼬리가 붙으면 붙은 만큼만
        self.assertEqual(len(self.shown), 4)  # 화면에는 그대로 보인다
        said = pipe.speech.said
        self.assertEqual([s[0] for s in said], ["일정이 늦어졌습니다.", "금요일까지 마칩니다."])
        self.assertEqual(said[0][1:3], ("other", 2))
        self.assertGreater(said[0][3], 180)

    def test_speaks_finished_sentences_while_translation_streams(self):
        pipe = self.make()
        pipe._remember_voice(4, "other", 1, voiced(110))
        for t in ("일정이", "일정이 늦어졌", "일정이 늦어졌습니다.", "일정이 늦어졌습니다. 금요", "일정이 늦어졌습니다. 금요일까지 마칩니다."):
            pipe._speak_partial(4, t)
        self.assertEqual([s[0] for s in pipe.speech.said], ["일정이 늦어졌습니다."])  # 다음 글이 이어져야 끝난 문장
        pipe.ev.translation(4, "일정이 늦어졌습니다. 금요일까지 마칩니다.", True)
        self.assertEqual([s[0] for s in pipe.speech.said], ["일정이 늦어졌습니다.", "금요일까지 마칩니다."])
        self.assertEqual(pipe.speech.said[1][1:3], ("other", 1))

    def test_streaming_through_translation_loop(self):
        pipe = self.make()
        order = []

        class StreamMT:
            fast = True

            def translate(self, text, ctx, on_partial=None):
                for t in ("공급업체가 스키마를 바꿔서, ", "공급업체가 스키마를 바꿔서, 이전이 이틀 늦어졌습니다. 그래서",
                          "공급업체가 스키마를 바꿔서, 이전이 이틀 늦어졌습니다. 그래서 금요일에 다시 봅니다."):
                    if on_partial:
                        on_partial(t)
                        order.append(("partial", len(pipe.speech.said)))
                order.append(("done", len(pipe.speech.said)))
                return "공급업체가 스키마를 바꿔서, 이전이 이틀 늦어졌습니다. 그래서 금요일에 다시 봅니다.", 0.1

        pipe.translator = StreamMT()
        pipe._remember_voice(5, "other", 2, voiced(220))
        pipe._remember_voice(6, "other", 2, voiced(220))
        pipe._note_src(5, voiced(220, sec=1.5))  # 두 문장을 합쳐 번역: 상대가 말한 시간도 합친다
        pipe._note_src(6, voiced(220, sec=2.0))
        pipe._remember_voice(8, "me", 0, None)
        t = threading.Thread(target=pipe._mt_loop, daemon=True)
        t.start()
        try:
            pipe._mt_q.put(_MTJob([5, 6], "The vendor changed the schema, so the migration slipped two days."))
            self.assertTrue(_wait(lambda: len(pipe.speech.said) == 2))
            pipe._mt_q.put(_MTJob([8], "I will check.", speaker="me"))  # 내 마이크 말의 번역은 읽지 않는다
            self.assertTrue(_wait(lambda: 8 in pipe._spoken_tr))
        finally:
            pipe._stop.set()
            t.join(2)
        self.assertEqual([s[0] for s in pipe.speech.said],
                         ["공급업체가 스키마를 바꿔서, 이전이 이틀 늦어졌습니다.", "그래서 금요일에 다시 봅니다."])
        self.assertEqual(pipe.speech.keys, [(6, 3.5), (6, 3.5)])  # 같은 번역 덩이, 상대가 3.5초에 말한 것
        self.assertEqual(order[1], ("partial", 1))  # 번역이 끝나기 전에 앞 문장을 읽기 시작했다
        self.assertEqual(self.shown[-1][2], True)  # 화면은 흘려 보이지 않고 확정만 (설정대로)
        self.assertTrue(all(done for _, _, done in self.shown))

    def test_stream_helpers(self):
        self.assertEqual(ready_cut("일정이 늦어졌"), 0)
        self.assertEqual(ready_cut("늦어졌습니다. 금"), len("늦어졌습니다. "))
        self.assertEqual(ready_cut("하나. 둘! 셋"), len("하나. 둘! "))  # 끝난 문장은 모두
        self.assertEqual(ready_cut("짧은 마디, 이어서"), 0)  # 짧은 마디는 기다린다
        long = "공급업체가 데이터베이스 스키마를 바꿔서, 이전이"
        self.assertEqual(ready_cut(long), long.index("이전"))
        self.assertTrue(speakable("일정이 늦어졌습니다.", "한국어"))
        self.assertFalse(speakable("The schedule slipped.", "한국어"))  # 다시 번역할 만한 출력은 확정을 기다린다
        self.assertFalse(speakable("일정이 遅れ 늦어졌습니다.", "한국어"))
        self.assertFalse(speakable("일정이 \ufffd 늦어", "한국어"))
        self.assertTrue(speakable("The schedule slipped.", "영어"))
        self.assertEqual(unspoken("", "전부"), "전부")
        self.assertEqual(unspoken("하나입니다. ", "하나입니다. 둘입니다."), "둘입니다.")
        self.assertEqual(unspoken("하나입니다.  ", "하나입니다. 둘입니다."), " 둘입니다.")
        self.assertEqual(unspoken("일정이 늦어졌습니다. ", "일정이 늦어졌어요. 금요일에 봅니다."), " 금요일에 봅니다.")
        self.assertEqual(unspoken("일정이, 늦어졌습니다, ", "일정이, 늦어졌어요, 금요일에 봅니다."), " 금요일에 봅니다.")
        self.assertEqual(unspoken("완전히 다른 번역입니다.", "새로 번역한 문장입니다."), "")

    def test_translates_at_pause_without_period_when_speaking(self):
        from app.stt import STTResult
        from app.vad import Segment

        def run(speech_on, split=False):
            pipe = self.make()
            if not speech_on:
                pipe.speech = None
            pipe.translator = mock.Mock(fast=True)
            pipe.stt = mock.Mock()
            pipe.stt.transcribe.return_value = STTResult("Okay let's get started we have a lot to cover today", "en", 0.1)
            seg = Segment(seg_id=1, audio=voiced(110), t_start=0.0, t_end=1.2, final=True, speaker="other")
            seg.split = split
            pipe._transcribe_final(seg, 1)
            jobs = [j for j in list(pipe._mt_q.queue) if not j.draft]
            return [j.text for j in jobs], pipe._pending

        jobs, pending = run(True)
        # 마침표가 없어도 바로 (끊긴 말일 수도 있다고 번역기에 '…' 로 알린다)
        self.assertEqual(jobs, ["Okay let's get started we have a lot to cover today…"])
        self.assertEqual(pending, [])
        jobs, pending = run(False)
        self.assertEqual(jobs, [])  # 통역 소리가 꺼져 있으면 예전처럼 이어지는 말을 기다린다
        self.assertEqual(len(pending), 1)
        jobs, pending = run(True, split=True)
        self.assertEqual(jobs, [])  # 너무 길어 자른 조각(말하는 중)은 기다린다

    def test_my_mic_is_not_read_and_unknown_uses_nearest_sentence(self):
        pipe = self.make()
        pipe._voice_meta[5] = ("me", 0, 120.0)
        pipe.ev.translation(5, "제가 말한 것", True)
        self.assertEqual(pipe.speech.said, [])
        pipe._voice_meta[7] = ("other", 1, 100.0)
        pipe.ev.translation(8, "합쳐 번역한 문장", True)  # 합친 줄: 바로 앞 문장의 사람으로
        self.assertEqual(pipe.speech.said[0][1:], ("other", 1, 100.0))

    def test_live_mode_plays_model_audio_and_only_notes_text(self):
        pipe = self.make(live=True)
        feed = pipe.feeder("other")
        feed(voiced(150, sec=0.5), 0.5)
        pipe.feeder("me")(voiced(150, sec=0.5), 0.5)
        self.assertEqual(pipe.speech.heard, 8000)  # 상대 소리만 재어 통역 소리 빠르기를 맞춘다
        pipe.ev.translation(1, "안녕하세요.", True)
        self.assertEqual(pipe.speech.said, [])
        self.assertEqual(pipe.speech.noted, ["안녕하세요."])
        pipe._live_audio("other", b"\0\0" * 100, 24000)
        pipe._live_audio("me", b"\0\0" * 100, 24000)  # 내 마이크 말의 통역은 틀지 않는다
        pipe.mt_paused = True
        pipe._live_audio("other", b"\0\0" * 100, 24000)  # 번역을 멈추면 통역 소리도
        self.assertEqual(pipe.speech.live, [(200, 24000)])

    def test_live_mode_with_this_pc_voice(self):
        pipe = self.make(live=True, speak_live_voice="local")
        feed = pipe.feeder("other")
        a = voiced(210, sec=2.0)
        for k in range(20):  # 0.1초씩
            feed(a[k * 1600:(k + 1) * 1600], 0.1 * (k + 1))
        pipe._live_audio("other", b"\0\0" * 100, 24000)
        self.assertEqual(pipe.speech.live, [])  # 통역 모델 소리는 쓰지 않는다
        pipe.ev.final(9, "Good morning.", "en", 0.4, 1.8, "other", True, 0)
        pipe.ev.translation(9, "좋은 아침입니다.", True)
        text, source, person, f0 = pipe.speech.said[0]
        self.assertEqual((text, source, person), ("좋은 아침입니다.", "other", 0))
        self.assertLess(abs(f0 - 210), 15)
        self.assertEqual(pipe.speech.keys[0][0], 9)
        self.assertGreater(pipe.speech.keys[0][1], 1.0)  # 말한 시간도 넘긴다
        self.assertEqual(pipe.speech.heard, 0)  # 이 PC 목소리로 읽으면 Gemini 소리 빠르기는 재지 않는다
        pipe.speech.can_local = False  # 이 PC 목소리 모델이 없으면 통역 모델 목소리로
        pipe._live_audio("other", b"\0\0" * 100, 24000)
        self.assertEqual(len(pipe.speech.live), 1)

    def test_blocks_when_capture_would_hear_it_again(self):
        pipe = self.make()
        src = types.SimpleNamespace(excludes_self=True, device_name="PC 전체 소리")
        pipe.sources["other"] = src
        self.assertEqual(pipe.speech_blocked(), "")  # 이 프로그램 소리는 빠진다
        src.excludes_self = False
        src.device_name = "PC 소리 (CABLE Output (VB-Audio Virtual Cable))"
        self.assertEqual(pipe.speech_blocked(), "")  # 회의 소리는 가상 케이블로
        with mock.patch("app.osutil.IS_WIN", True):
            src.device_name = "Microsoft Teams 소리 (Headphones (AirPods))"
            self.assertNotEqual(pipe.speech_blocked(), "")  # 같은 이어폰으로 내면 다시 받아 적힌다
            pipe._voice_meta[1] = ("other", 1, 110.0)
            pipe.ev.translation(1, "읽으면 안 됩니다.", True)
            pipe.ev.translation(3, "이것도", True)
            self.assertEqual(pipe.speech.said, [])
            self.assertEqual(sum("CABLE Input" in s for s in self.status), 1)  # 알림은 한 번
            src.device_name = "Microsoft Teams 소리 (스피커(Realtek(R) Audio))"
            self.assertEqual(pipe.speech_blocked(), "")  # 회의는 스피커, 통역은 이어폰
            pipe.speech.out.device_name = ""
            self.assertEqual(pipe.speech_blocked(), SPEECH_WAIT)  # 장치를 여는 중: 알리지 않고 기다린다
        with mock.patch("app.osutil.IS_WIN", False):  # Linux: 기본 출력 모니터
            src.device_name = "PC 소리 (Built-in Audio Analog Stereo)"
            self.assertNotEqual(pipe.speech_blocked(), "")
            pipe.cfg.speak_device = "USB Headset"
            self.assertEqual(pipe.speech_blocked(), "")

    def test_set_speech_creates_and_closes_interpreter(self):
        pipe = self.make()
        pipe.speech = None
        made = mock.Mock()
        made.can_local = True
        with mock.patch("app.speech.Interpreter", return_value=made) as cls:
            pipe.set_speech(True)
            cls.assert_called_once()
            made.preload.assert_called_once()
            pipe.set_speech(False)
        made.close.assert_called_once()
        self.assertIsNone(pipe.speech)


def _audio_msg(pcm: bytes, mime="audio/pcm;rate=24000"):
    part = types.SimpleNamespace(inline_data=types.SimpleNamespace(data=pcm, mime_type=mime))
    sc = types.SimpleNamespace(input_transcription=None, output_transcription=None,
                               model_turn=types.SimpleNamespace(parts=[part]))
    return types.SimpleNamespace(server_content=sc, session_resumption_update=None, go_away=None)


class LiveAudioTest(unittest.TestCase):
    def test_model_audio_is_passed_on(self):
        self.assertEqual(cloud_live.pcm_rate("audio/pcm;rate=16000"), 16000)
        self.assertEqual(cloud_live.pcm_rate(None), 24000)
        server = FakeServer(go_away=False)
        server.script = lambda n: [_audio_msg(b"\1\0" * 480), _audio_msg(b"\2\0" * 240, "audio/pcm")]
        got = []
        eng = _engine(server, Recorder(), audio_out=lambda sp, pcm, rate: got.append((sp, len(pcm), rate)))
        try:
            loud = np.full(1600, 0.1, np.float32)
            for k in range(10):
                eng.feed("other", loud, 0.1 * (k + 1))
            self.assertTrue(_wait(lambda: len(got) == 2))
            self.assertEqual(got, [("other", 960, 24000), ("other", 480, 24000)])
        finally:
            eng.close()


@unittest.skipUnless(tts_ready(), "Supertonic 3 모델을 받아 두지 않음")
class SupertonicTest(unittest.TestCase):
    def test_male_and_female_voices_differ_in_pitch(self):
        import soxr

        tts = speech.Supertonic()
        f0 = {}
        for v in ("M2", "F1"):
            wav = tts.synth("회의를 시작하겠습니다. 오늘 안건은 두 가지입니다.", "ko", v)
            self.assertGreater(len(wav) / tts.sr, 1.5)
            self.assertLess(float(np.abs(wav).max()), 1.01)
            f0[v] = estimate_f0(soxr.resample(wav, tts.sr, 16000))
        self.assertEqual(VoiceBook.gender(f0["M2"]), "M")
        self.assertEqual(VoiceBook.gender(f0["F1"]), "F")
        self.assertEqual(len(tts.synth("...", "en", "F1")), 0)  # 읽을 것이 없으면 빈 소리


if __name__ == "__main__":
    unittest.main()
