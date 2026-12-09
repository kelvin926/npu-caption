"""NPU 없이 파이프라인, 세션, 녹음 흐름을 확인하는 테스트 (가짜 인식기/번역기 사용).

  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Config  # noqa: E402
from app.pipeline import (  # noqa: E402
    Events, Pipeline, filler_only, looks_korean, mark_cut, sentence_complete, split_complete, unit_size,
)
from app.session import MemoLine, Recorder, Session  # noqa: E402
from app.stt import (  # noqa: E402
    STTResult, clean_context, context_loop, mostly_prompt_terms, script_language, strip_context_echo,
)
from app.vad import Segment  # noqa: E402


class FakeSTT:
    def __init__(self, script: dict[int, tuple[str, str]]):
        self.script = script  # seg_id -> (text, lang)
        self.contexts: dict[int, str] = {}  # seg_id -> 받은 앞말 (Whisper 프롬프트)

    def transcribe(self, audio, context=""):
        seg_id = int(audio[0])  # 테스트에서는 오디오 첫 샘플 값에 seg_id 를 실어 보낸다
        self.contexts[seg_id] = context
        text, lang = self.script[seg_id]
        return STTResult(text, lang, 0.01)

    def set_language(self, code):
        pass


class FakeTranslator:
    def __init__(self):
        self.jobs: list[tuple[str, list[str]]] = []

    def translate(self, text, context=(), on_partial=None, abort=None):
        self.jobs.append((text, list(context)))
        if on_partial:
            on_partial("부분")
        return f"KO({text})", 0.01


def seg(i: int, final: bool = True, speaker: str = "other", t: float | None = None) -> Segment:
    t0 = float(i) if t is None else t
    return Segment(i, np.full(16000, float(i), np.float32), t0, t0 + 1.0, final, speaker)


class PipelineFlowTest(unittest.TestCase):
    def make(self, script, diarizer=None, **cfg_kw):
        cfg = Config()
        cfg.diarize = diarizer is not None  # 진짜 목소리 모델은 읽지 않는다 (가짜를 넣을 때만 켠다)
        cfg.mt_live = False  # 아래 테스트들은 문장 끝을 기다려 묶는 방식 (즉시 번역은 LiveTranslationTest)
        for k, v in cfg_kw.items():
            setattr(cfg, k, v)
        self.finals, self.translations, self.merged, self.partials, self.shown = [], {}, [], [], []
        lock = threading.Lock()

        def on_tr(i, t, done):
            with lock:
                if done:
                    self.translations[i] = t
                else:
                    self.shown.append((i, t))

        ev = Events(
            final=lambda i, t, lang, a, b, sp, will, person=0: self.finals.append((i, t, lang, sp, will)),
            translation=on_tr,
            merged=lambda ids, into: self.merged.append((list(ids), into)),
            partial=lambda i, t, ts, sp: self.partials.append((i, t)),
        )
        p = Pipeline(cfg, ev)
        p.stt = FakeSTT(script)
        p.translator = FakeTranslator()
        p.diarizer, p._diarizer_tried = diarizer, True
        p.start_workers()
        return p

    def test_fragment_merged_with_next_sentence(self):
        p = self.make({
            1: ("Good morning everyone,", "en"),
            2: ("thanks for joining today's project sync.", "en"),
            3: ("Let's start.", "en"),
        })
        for i in (1, 2):
            p._on_segment(seg(i))
        time.sleep(0.3)
        p.wait_idle(5)
        p._on_segment(seg(3))  # 앞 번역이 끝난 뒤에 온 문장은 따로 번역
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        texts = [t for t, _ in p.translator.jobs]
        self.assertEqual(texts[0], "Good morning everyone, thanks for joining today's project sync.")
        self.assertEqual(self.merged, [([1], 2)])
        self.assertIn(2, self.translations)
        self.assertNotIn(1, self.translations)
        self.assertEqual(texts[1], "Let's start.")
        self.assertEqual(p.translator.jobs[1][1], [(texts[0], f"KO({texts[0]})")])  # 앞 문장과 그 번역이 맥락으로

    def test_backlog_is_merged_when_translation_falls_behind(self):
        p = self.make({
            1: ("We've read a lot of interviews about your childhood in South Africa.", "en"),
            2: ("I was just trying to understand the nature of reality.", "en"),
            3: ("What is the origin of the universe, and what is its end?", "en"),
            4: ("Could you say that again, please?", "en"),
        })
        slow = p.translator.translate
        p.translator.translate = lambda *a, **k: (time.sleep(0.4), slow(*a, **k))[1]
        p._on_segment(seg(1))
        time.sleep(0.15)  # 1번을 번역하는 동안 2, 3, 4번이 밀려 들어온다
        p._on_segment(seg(2))
        p._on_segment(seg(3))
        p._on_segment(seg(4, speaker="me"))
        self.assertTrue(p.translation_busy())
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        texts = [t for t, _ in p.translator.jobs]
        self.assertEqual(texts, [
            "We've read a lot of interviews about your childhood in South Africa.",
            "I was just trying to understand the nature of reality. What is the origin of the universe, and what is its end?",
            "Could you say that again, please?",  # 다른 사람(마이크) 말과는 합치지 않는다
        ])
        self.assertEqual(self.merged, [([2], 3)])
        self.assertEqual(sorted(self.translations), [1, 3, 4])
        self.assertFalse(p.translation_busy())

    def test_partials_back_off_while_translating(self):
        cfg = Config()
        cfg.partial_interval_s = 0.5
        p = Pipeline(cfg, Events())  # 작업 스레드 없이 판단만 본다
        p._last_partial_at["other"] = time.monotonic() - 1.0
        p._partials["other"] = seg(9, final=False)
        p._busy_mt = True
        self.assertIsNone(p._take_partial())  # 번역 중에는 3초 간격
        p._busy_mt = False
        self.assertIsNotNone(p._take_partial())

    def test_summary_pauses_while_translating(self):
        from app.summarizer import SummaryWorker

        busy = [True]
        w = SummaryWorker(Config(), None, clock=lambda: 0.0, yield_to=lambda: busy[0])
        threading.Timer(0.3, lambda: busy.__setitem__(0, False)).start()
        t0 = time.monotonic()
        self.assertFalse(w._should_stop())  # 번역이 끝날 때까지 기다렸다가 계속
        self.assertGreaterEqual(time.monotonic() - t0, 0.25)
        busy[0] = True
        w._abort = True
        t0 = time.monotonic()
        self.assertTrue(w._should_stop())  # 멈추라는 요청은 기다리지 않고 바로
        self.assertLess(time.monotonic() - t0, 0.1)

    def test_lonely_fragment_flushed_after_wait(self):
        p = self.make({1: ("However,", "en")})
        p._on_segment(seg(1))
        time.sleep(1.0)
        self.assertEqual(p.translator.jobs, [])  # 끝나지 않은 말은 이어지는 말을 기다린다
        time.sleep(1.4)  # 말이 이어지지 않으면 1.8초 뒤, 끊긴 말임을 '…' 로 알리고 번역
        p.wait_idle(5)
        p.stop()
        self.assertEqual([t for t, _ in p.translator.jobs], ["However…"])
        self.assertEqual(self.translations[1], "KO(However…)")

    def test_long_unfinished_sentence_waits_for_the_rest(self):
        # 길어도 문장이 끝나지 않았으면 따로 번역하지 않는다 (예전에는 48자 넘으면 바로 번역해서 뒷말을 지어냈다)
        p = self.make({
            1: ("It's hard to imagine the future that where there's not", "en"),
            2: ("an overwhelming amount of artificial intelligence.", "en"),
        })
        p._on_segment(seg(1))
        time.sleep(0.4)
        self.assertEqual(p.translator.jobs, [])
        p._on_segment(seg(2))
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        self.assertEqual([t for t, _ in p.translator.jobs], [
            "It's hard to imagine the future that where there's not an overwhelming amount of artificial intelligence."])
        self.assertEqual(self.merged, [([1], 2)])

    def test_unfinished_tail_moves_to_next_sentence(self):
        p = self.make({
            1: ("Let's see where we stand in 2036 and what the world looks like. Now, of course, there are things "
                "that could", "en"),
            2: ("derail this like a massive global war.", "en"),
        })
        p._on_segment(seg(1))
        time.sleep(0.5)
        self.assertEqual([t for t, _ in p.translator.jobs],
                         ["Let's see where we stand in 2036 and what the world looks like."])  # 끝난 데까지 먼저
        p._on_segment(seg(2))
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        self.assertEqual(p.translator.jobs[1][0],
                         "Now, of course, there are things that could derail this like a massive global war.")
        self.assertEqual(self.merged, [])  # 1번 번역은 그대로 두고, 꼬리 번역은 2번에
        self.assertEqual(self.translations[1], "KO(Let's see where we stand in 2036 and what the world looks like.)")
        self.assertIn(2, self.translations)

    def test_draft_shown_while_waiting_for_long_continuation(self):
        import types

        p = self.make({
            1: ("When I first read Animal Farm, I thought it was a", "en"),
            2: ("book about talking animals.", "en"),
        })
        p.segmenters["other"] = types.SimpleNamespace(triggered=True)  # 뒷말이 길게 이어지는 중
        p._on_segment(seg(1))
        time.sleep(2.0)
        self.assertEqual(p.translator.jobs, [])  # 아직은 뒷말을 기다린다
        time.sleep(1.0)  # 2.5초가 지나도 말이 이어지는 중이면 임시 번역을 먼저 띄운다 (끊긴 말이라 '…')
        self.assertEqual([t for t, _ in p.translator.jobs], ["When I first read Animal Farm, I thought it was a…"])
        self.assertIn((1, "KO(When I first read Animal Farm, I thought it was a…)"), self.shown)
        self.assertNotIn(1, self.translations)  # 확정 번역은 아니다
        time.sleep(0.5)
        self.assertEqual(len(p.translator.jobs), 1)  # 같은 대기 문장에 임시 번역은 한 번만
        p.segmenters["other"].triggered = False
        p._on_segment(seg(2))  # 뒷말이 오면 문장 전체를 다시 번역해 확정한다
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        self.assertEqual(p.translator.jobs[1][0],
                         "When I first read Animal Farm, I thought it was a book about talking animals.")
        self.assertEqual(self.merged, [([1], 2)])
        self.assertIn(2, self.translations)
        self.assertEqual(p._context, [(p.translator.jobs[1][0], self.translations[2])])  # 임시 번역은 맥락에 안 넣는다

    def test_lonely_tail_is_appended_to_its_sentence(self):
        p = self.make({1: ("We tested the new planner on the highway last week. And the reason was", "en")})
        p._on_segment(seg(1))
        time.sleep(2.4)  # 꼬리 뒤로 말이 이어지지 않으면 꼬리만 번역해서 같은 줄 번역 뒤에 붙인다
        p.wait_idle(5)
        p.stop()
        self.assertEqual([t for t, _ in p.translator.jobs],
                         ["We tested the new planner on the highway last week.", "And the reason was…"])
        self.assertEqual(self.translations[1],
                         "KO(We tested the new planner on the highway last week.) KO(And the reason was…)")

    def test_short_head_stays_with_its_tail(self):
        # 끝난 문장이 짧으면 꼬리와 떼어 따로 번역하지 않는다 (짧은 문장 홀로는 주어, 시제를 잘못 짚는다)
        p = self.make({1: ("We tested it last week. And the reason was", "en")})
        p._on_segment(seg(1))
        time.sleep(0.5)
        self.assertEqual(p.translator.jobs, [])
        time.sleep(1.9)
        p.wait_idle(5)
        p.stop()
        self.assertEqual([t for t, _ in p.translator.jobs], ["We tested it last week. And the reason was…"])

    def test_short_sentence_waits_for_the_next_while_speaking(self):
        import types

        p = self.make({
            1: ("That would drive me crazy.", "en"),
            2: ("So I just read continuously from morning till night.", "en"),
        })
        p.segmenters["other"] = types.SimpleNamespace(triggered=True)  # 바로 다음 말을 하는 중
        p._on_segment(seg(1))
        time.sleep(1.2)
        self.assertEqual(p.translator.jobs, [])  # 짧은 문장은 다음 문장과 묶으려고 기다린다
        p.segmenters["other"].triggered = False
        p._on_segment(seg(2))
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        self.assertEqual([t for t, _ in p.translator.jobs],
                         ["That would drive me crazy. So I just read continuously from morning till night."])
        self.assertEqual(self.merged, [([1], 2)])

    def test_short_sentence_translated_when_speaker_pauses(self):
        p = self.make({1: ("That would drive me crazy.", "en")})
        p._on_segment(seg(1))
        time.sleep(0.3)
        self.assertEqual(p.translator.jobs, [])
        time.sleep(0.8)  # 말이 이어지지 않으면 0.6초 뒤 그대로 (끝난 문장이라 '…' 없음)
        p.wait_idle(5)
        p.stop()
        self.assertEqual([t for t, _ in p.translator.jobs], ["That would drive me crazy."])

    def test_whisper_gets_previous_words_when_speech_continues(self):
        p = self.make({
            1: ("I didn't actually get a lot of", "en"),
            2: ("tutoring from my parents or anything.", "en"),
            3: ("Next question, please.", "en"),
        })
        p._on_segment(seg(1, t=0.0))
        p._on_segment(seg(2, t=1.4))  # 0.4초 쉬고 이어 말함
        p._on_segment(seg(3, t=9.0))  # 한참 뒤
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        self.assertEqual(p.stt.contexts[1], "")
        self.assertEqual(p.stt.contexts[2], "I didn't actually get a lot of")
        self.assertEqual(p.stt.contexts[3], "")

    def test_translation_pause_keeps_transcribing(self):
        p = self.make({1: ("This sentence is long enough to be translated right away by itself.", "en"),
                       2: ("And this one comes after the translation was paused by the user.", "en")})
        p._on_segment(seg(1))
        time.sleep(0.3)
        p.wait_idle(5)
        p.set_mt_paused(True)
        p._on_segment(seg(2))
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        self.assertEqual(len(p.translator.jobs), 1)
        self.assertEqual([f[4] for f in self.finals], [True, False])  # 받아 적기는 계속, 번역 예정만 꺼짐

    def test_filler_only_is_not_translated(self):
        p = self.make({1: ("Um,", "en"), 2: ("오늘 회의를 시작하겠습니다.", "ko")})
        p._on_segment(seg(1))
        time.sleep(0.2)
        p._on_segment(seg(2))  # 한국어 문장이 끼면 미뤄 둔 말은 바로 번역에 넘어가지만, 군말뿐이면 건너뛴다
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        self.assertEqual(p.translator.jobs, [])
        self.assertEqual(self.translations[1], "")

    def test_korean_not_translated(self):
        p = self.make({1: ("오늘 회의를 시작하겠습니다.", "ko")})
        p._on_segment(seg(1))
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        self.assertEqual(p.translator.jobs, [])
        self.assertEqual(self.finals[0][1], "오늘 회의를 시작하겠습니다.")
        self.assertFalse(self.finals[0][4])  # 번역 예정 아님

    def test_partial_then_final_same_id(self):
        p = self.make({1: ("Hello there.", "en")})
        p._on_segment(seg(1, final=False))
        time.sleep(0.4)
        p._on_segment(seg(1, final=True))
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        self.assertTrue(all(i == 1 for i, _ in self.partials))
        self.assertEqual(self.finals, [(1, "Hello there.", "en", "other", True)])

    def test_mic_echo_is_dropped(self):
        p = self.make({
            1: ("We still see occasional drift in tunnels.", "en"),
            2: ("we still see occasional drift in tunnels", "en"),  # 스피커 소리가 마이크로 다시 들어옴
            3: ("제가 데이터 수집을 맡겠습니다.", "ko"),
        })
        p._on_segment(seg(1, speaker="other", t=10.0))
        time.sleep(0.3)
        p._on_segment(seg(2, speaker="me", t=10.4))
        p._on_segment(seg(3, speaker="me", t=13.0))
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        by_id = {f[0]: f for f in self.finals}
        self.assertEqual(by_id[2][1], "")  # 에코라서 버려짐
        self.assertEqual(by_id[3][1], "제가 데이터 수집을 맡겠습니다.")
        self.assertEqual(by_id[3][3], "me")

    def test_fragments_not_merged_across_speakers(self):
        p = self.make({1: ("So,", "en"), 2: ("Yes, I agree with that plan.", "en")})
        p._on_segment(seg(1, speaker="other"))
        time.sleep(0.2)
        p._on_segment(seg(2, speaker="me"))
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        self.assertEqual(self.merged, [])
        # "So," 는 다른 사람 말과 합치지 않고, 군말뿐이라 번역하지도 않는다
        self.assertEqual([t for t, _ in p.translator.jobs], ["Yes, I agree with that plan."])
        self.assertEqual(self.translations[1], "")

    def test_dropped_segment_clears_partial(self):
        p = self.make({})
        s = seg(7)
        s.dropped = True
        s.audio = np.zeros(0, np.float32)
        p._on_segment(s)
        p.stop()
        self.assertEqual(self.finals, [(7, "", "", "other", False)])

    def test_helpers(self):
        self.assertFalse(sentence_complete("However,"))
        self.assertTrue(sentence_complete("This is done."))
        self.assertTrue(sentence_complete("Is it done?"))
        self.assertFalse(sentence_complete("An overwhelming amount of artificial intelligence"))
        self.assertEqual(split_complete("Ten years, so 2036. Yep. Now, of course, there are things that could"),
                         ("Ten years, so 2036. Yep.", "Now, of course, there are things that could"))
        self.assertEqual(split_complete("I met Dr. Kim and Mr. Lee"), ("", "I met Dr. Kim and Mr. Lee"))
        self.assertEqual(split_complete("It costs 2.5 million and"), ("", "It costs 2.5 million and"))
        self.assertTrue(filler_only("Um,"))
        self.assertTrue(filler_only("I mean, you know,"))
        self.assertFalse(filler_only("However,"))
        self.assertTrue(looks_korean("안녕하세요 여러분", ""))
        self.assertFalse(looks_korean("Hello everyone", "en"))
        self.assertEqual(script_language("호드 모어닝 에브리원"), "ko")
        self.assertEqual(script_language("Good morning"), "latin")
        self.assertEqual(script_language("おはようございます"), "ja")

    def test_trailing_off_is_not_a_sentence_end(self):
        # Whisper 는 말을 잇다 쉰 곳에 "..." 을 찍는다 ("So I was like five years old and...")
        self.assertFalse(sentence_complete("So I was like five years old and..."))
        self.assertEqual(split_complete("Why are we here? Just the sort of the basic…"),
                         ("Why are we here?", "Just the sort of the basic…"))
        self.assertEqual(mark_cut("And it doesn't,"), "And it doesn't…")
        self.assertEqual(mark_cut("This is done."), "This is done.")
        self.assertEqual(mark_cut("I was like five and..."), "I was like five and...")
        self.assertEqual(unit_size("That would drive me crazy."), 5)
        self.assertEqual(unit_size("今日は会議を始めます"), 5)

    def test_whisper_context_helpers(self):
        self.assertEqual(clean_context("David Pérez, M.D.: Interviews in which you talk about"),
                         "Interviews in which you talk about")
        self.assertEqual(clean_context(" ".join(f"w{i}" for i in range(40))).split()[0], "w15")  # 끝 25단어만
        self.assertEqual(strip_context_echo("the sort of the basic existential questions.",
                                            "You know, just the sort of the basic"), "existential questions.")
        self.assertEqual(strip_context_echo("you know, just the sort of", "You know, just the sort of the basic"), "")
        self.assertEqual(strip_context_echo("existential questions.", "just the sort of the basic"),
                         "existential questions.")
        looped = ("being 11 or 12. David Pérez, M.D.: Yeah. David Pérez, M.D.: You're having a crisis. "
                  "David Pérez, M.D.: Yeah.")
        self.assertTrue(context_loop(looped, "David Pérez, M.D.: Interviews in which you talk about", 8.7))
        self.assertTrue(context_loop("one two three four five six seven eight nine ten eleven twelve thirteen", "x", 2.0))
        self.assertFalse(context_loop("I couldn't spell a word, and I thought, I must be just a complete idiot",
                                      "I couldn't actually spell a word. And I remember the first day of class.", 7.9))

    def test_glossary_echo_detected(self):
        hint = "Glossary: SimLingo, LinkVLA, VLA."
        self.assertTrue(mostly_prompt_terms("Glossary, SimLingo, LinkVLA,", hint))
        self.assertTrue(mostly_prompt_terms("Glossary.", hint))
        self.assertFalse(mostly_prompt_terms("SimLingo", hint))  # 용어 하나만 말한 것은 정상
        self.assertFalse(mostly_prompt_terms("SimLingo and LinkVLA", hint))
        self.assertFalse(mostly_prompt_terms("We compared SimLingo with LinkVLA on the benchmark.", hint))


class NoisyRoomTest(unittest.TestCase):
    """카페(노트북 마이크)에서 써 보고 고친 것: 영어 용어 힌트, 잡음에 지어낸 문장, 주변 소리 거르기."""

    def recognizer(self, language="ko"):
        from collections import deque

        from app.stt import SpeechRecognizer

        r = SpeechRecognizer.__new__(SpeechRecognizer)  # 모델 없이 판단 부분만
        r.language, r._recent_scripts, r._lock = language, deque(maxlen=6), threading.Lock()
        return r

    def test_english_glossary_hint_not_used_for_korean(self):
        r = self.recognizer()
        self.assertFalse(r._hint_ok("ko"))
        self.assertFalse(r._hint_ok("ja"))
        self.assertTrue(r._hint_ok("en"))
        self.assertTrue(r._hint_ok("auto"))  # 아직 모름: 넣는다
        r._recent_scripts.extend(["ko", "ko", "latin"])
        self.assertFalse(r._hint_ok("auto"))  # 요즘 한국어가 대부분
        hints = []
        r._run = lambda audio, lang, ctx="", hint=True: hints.append(hint) or "이거 하나는 깊게 해야겠다."
        self.assertEqual(r.transcribe(np.ones(16000, np.float32)).text, "이거 하나는 깊게 해야겠다.")
        self.assertEqual(hints, [False])

    def test_chinese_inside_korean_is_retried_without_context(self):
        r = self.recognizer()
        calls = []

        def run(audio, lang, ctx="", hint=True):
            calls.append(ctx)
            return "근데 실폐的特性 괜찮은 시즌" if ctx else "근데 실패해도 괜찮은 식으로"

        r._run = run
        self.assertEqual(r.transcribe(np.ones(16000, np.float32), "그게 문제긴 하지").text, "근데 실패해도 괜찮은 식으로")
        self.assertEqual(calls, ["그게 문제긴 하지", ""])

    def test_lone_thanks_on_noise_is_dropped_whatever_the_length(self):
        from app.stt import SpeechRecognizer

        long = np.zeros(16000 * 12, np.float32)  # 카페 녹음: 12초 옆자리 소리 → "감사합니다."
        for t in ("감사합니다.", "감사합니다", "Thank you very much.", "Thank you.", "okay"):
            self.assertTrue(SpeechRecognizer._is_hallucination(t, long), t)
        self.assertFalse(SpeechRecognizer._is_hallucination("발표 들어 주셔서 감사합니다.", long))
        self.assertFalse(SpeechRecognizer._is_hallucination("Thank you for the question.", long))

    @unittest.skipUnless(sys.platform == "win32", "Windows 마이크 원음(WASAPI RAW) 시험")
    def test_room_mic_falls_back_when_raw_capture_fails(self):
        from unittest import mock

        from app import audio_io

        class FakeMic:
            def __init__(self, on_audio, clock, on_status=None):
                self.device_name, self.paused, self.started = "기본 마이크", False, False

            def start(self):
                self.started = True

            def stop(self):
                pass

        class BrokenRaw:
            def __init__(self, *a, **k):
                pass

            def start(self):
                raise OSError("원음 안 됨")

        msgs = []
        with mock.patch.object(audio_io, "MicCapture", FakeMic), \
                mock.patch("app.winaudio.RawMicCapture", BrokenRaw):
            m = audio_io.RoomMic(lambda y, t: None, time.monotonic, on_status=msgs.append, raw=True)
            m.paused = True
            m.start()
        self.assertIsInstance(m.inner, FakeMic)
        self.assertTrue(m.inner.started and m.inner.paused)  # 멈춤 상태도 넘겨받는다
        self.assertFalse(m.raw)
        self.assertEqual(m.device_name, "기본 마이크")
        self.assertIn("기본 방식", msgs[0])
        m.paused = False
        self.assertFalse(m.inner.paused)

    def test_level_gate(self):
        from app.vad import LevelGate, loudness

        self.assertAlmostEqual(loudness(np.full(16000, 0.1, np.float32)), -20.0, places=1)
        self.assertLess(loudness(np.zeros(100, np.float32)), -100)
        g = LevelGate(12)
        self.assertTrue(g.accept(-40))  # 기준이 없을 때(처음 몇 문장)는 받는다
        for lv in (-15, -18, -20):
            g.add(lv)
        self.assertTrue(g.accept(-26))  # 조금 먼 사람
        self.assertFalse(g.accept(-35))  # 옆자리 말소리, 음악
        g.margin = 0
        self.assertTrue(g.accept(-60))  # 0 이면 끔
        g.reset()
        self.assertIsNone(g.reference())


class SessionTest(unittest.TestCase):
    def test_save_load_export(self):
        with tempfile.TemporaryDirectory() as d:
            s = Session.new(root=Path(d))
            s.add_final(1, "Good morning,", "en", 1.0, 2.0)
            s.add_final(2, "thanks for joining.", "en", 2.5, 4.0)
            s.merge([1], 2)
            s.add_translation(2, "안녕하세요, 참석해 주셔서 감사합니다.")
            s.add_final(3, "제가 맡겠습니다.", "ko", 70.0, 72.0, "me")
            s.set_memo([MemoLine(3.2, "인사 후 시작"), MemoLine(-1, "시각 없는 줄")])
            s.set_summary("### 한 줄 요약\n회의 시작", 60.0)
            s.finish(80.0)
            lines, cur = s.new_lines(0)
            self.assertEqual(cur, 3)
            self.assertTrue(lines[2].startswith("[01:10] 나:"))
            t = Session.load(s.folder)
            self.assertEqual(len(t.entries), 3)
            self.assertEqual(t.entries[1].merged_into, 2)
            self.assertEqual(t.entries[2].ko, "안녕하세요, 참석해 주셔서 감사합니다.")
            self.assertEqual(t.memo[0].t, 3.2)
            self.assertIn("[--:--] 시각 없는 줄", t.memo_lines())
            md = t.export_markdown().read_text(encoding="utf-8")
            self.assertIn("## 요약", md)
            self.assertIn("**[00:03]** 인사 후 시작", md)
            self.assertIn("→ 안녕하세요", md)
            # 요약 입력에는 번역이 함께 들어가고, 한국어 원문은 번역을 덧붙이지 않는다
            lines, _ = t.new_lines(0)
            self.assertEqual(lines[1], "[00:02] 상대: 안녕하세요, 참석해 주셔서 감사합니다. (원문: thanks for joining.)")
            self.assertEqual(lines[2], "[01:10] 나: 제가 맡겠습니다.")

    def test_csv_and_srt_export_join_merged_fragments(self):
        import csv

        with tempfile.TemporaryDirectory() as d:
            s = Session.new(root=Path(d))
            s.add_final(1, "Good morning,", "en", 1.0, 2.0)
            s.add_final(2, "thanks for joining.", "en", 2.5, 4.0)
            s.merge([1], 2)
            s.add_translation(2, "안녕하세요, 참석해 주셔서 감사합니다.")
            s.add_final(3, "Let's begin.", "en", 3725.0, 3726.5)
            rows = s.lines_for_export()
            self.assertEqual([r["text"] for r in rows], ["Good morning, thanks for joining.", "Let's begin."])
            self.assertEqual(rows[0]["t0"], 1.0)
            with s.export_csv().open(encoding="utf-8-sig", newline="") as f:
                table = list(csv.reader(f))
            self.assertEqual(table[0], ["시작", "끝", "화자", "원문", "번역"])
            self.assertEqual(table[1][3:], ["Good morning, thanks for joining.", "안녕하세요, 참석해 주셔서 감사합니다."])
            srt = s.export_srt().read_text(encoding="utf-8")
            self.assertIn("1\n00:00:01,000 --> 00:00:04,000\n안녕하세요, 참석해 주셔서 감사합니다.\n"
                          "Good morning, thanks for joining.\n", srt)
            self.assertIn("2\n01:02:05,000 --> 01:02:06,500\nLet's begin.\n", srt)  # 번역 없으면 원문
            ko = s.export_srt(Path(d) / "ko.srt", with_source=False).read_text(encoding="utf-8")
            self.assertNotIn("Good morning", ko)


class ConfigMigrationTest(unittest.TestCase):
    def test_old_default_mt_model_and_discrete_gpu_are_replaced(self):
        import json

        from app import config as C

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            old = (C.CONFIG_PATH, C.PROJECT_CONFIG)
            C.CONFIG_PATH, C.PROJECT_CONFIG = path, Path(d) / "none.json"
            try:
                path.write_text(json.dumps({"mt_model": C.OLD_MT_MODEL, "summary_device": "GPU.1"}), encoding="utf-8")
                cfg = C.Config.load()
                self.assertEqual(cfg.mt_model, C.MT_MODEL)  # 예전 설정 파일에 저장된 예전 기본값은 새 기본값으로
                self.assertEqual(cfg.summary_device, "GPU.0")  # 외장 GPU 는 쓰지 않는다
                self.assertEqual(cfg.mt_device, "IGPU")  # 기본 번역은 내장 GPU 의 Gemma 4
                # 예전 기본값 NPU 로 저장된 설정은 내장 GPU 로, 새 설정에서 NPU 를 고른 것은 그대로
                path.write_text(json.dumps({"mt_device": "NPU", "config_version": 7}), encoding="utf-8")
                self.assertEqual(C.Config.load().mt_device, "IGPU")
                path.write_text(json.dumps({"mt_device": "NPU", "config_version": 8}), encoding="utf-8")
                self.assertEqual(C.Config.load().mt_device, "NPU")
                path.write_text(json.dumps({"mt_device": "NVIDIA", "config_version": 7}), encoding="utf-8")
                self.assertEqual(C.Config.load().mt_device, "NVIDIA")
                path.write_text(json.dumps({"mt_model": C.OLD_MT_MODEL, "config_version": 2}), encoding="utf-8")
                self.assertEqual(C.Config.load().mt_model, C.OLD_MT_MODEL)  # 새 설정에서 직접 고른 것은 그대로
                # 예전 기본값 '3문장' 은 '창 높이만큼(0)' 으로, 새 설정에서 고른 값은 그대로
                path.write_text(json.dumps({"overlay_lines": 3, "config_version": 2}), encoding="utf-8")
                self.assertEqual(C.Config.load().overlay_lines, 0)
                path.write_text(json.dumps({"overlay_lines": 3, "config_version": C.CONFIG_VERSION}), encoding="utf-8")
                self.assertEqual(C.Config.load().overlay_lines, 3)
            finally:
                C.CONFIG_PATH, C.PROJECT_CONFIG = old

    def test_new_migrations_and_cli_values_not_saved(self):
        import json
        import types

        from app import config as C
        from app.main import build_config

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            old = (C.CONFIG_PATH, C.PROJECT_CONFIG, C.DATA_DIR)
            C.CONFIG_PATH, C.PROJECT_CONFIG, C.DATA_DIR = path, Path(d) / "none.json", Path(d)
            try:
                # 버전 3 설정: 실행하자마자 녹음하던 것을 끄고, 지연 시간은 밀릴 때만
                path.write_text(json.dumps({"auto_start": True, "overlay_show_stats": True, "config_version": 3}),
                                encoding="utf-8")
                cfg = C.Config.load()
                self.assertFalse(cfg.auto_start)
                self.assertFalse(cfg.overlay_show_stats)
                self.assertTrue(cfg.migrated)  # 파일에도 써 두게 (build_config 가 저장)
                # 명령줄로 이번 실행에만 바꾼 값은 저장하지 않는다
                path.write_text(json.dumps({"mt_enabled": True, "mt_device": "NVIDIA",
                                            "config_version": C.CONFIG_VERSION}), encoding="utf-8")
                args = types.SimpleNamespace(no_mt=True, no_summary=False, stt_device=None, mt_device="NPU",
                                             summary_device=None, lang=None)
                from unittest import mock

                from app import hardware

                # 시험하는 PC 의 장치와 상관없게: NPU, Intel GPU 가 있는 PC 로 본다 (없으면 장치를 바꿔 쓰므로)
                fake = hardware.Hardware(npu=True, ov_gpus={"GPU.0": ("Intel(R) Graphics", False)}, ram_gb=32)
                with mock.patch.object(hardware, "detect", return_value=fake):
                    cfg = build_config(args)
                self.assertFalse(cfg.mt_enabled)
                self.assertEqual(cfg.mt_device, "NPU")
                cfg.overlay_opacity = 0.5  # 화면에서 다른 것을 바꿔 저장해도
                cfg.save()
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertTrue(saved["mt_enabled"])
                self.assertEqual(saved["mt_device"], "NVIDIA")
                self.assertEqual(saved["overlay_opacity"], 0.5)
                cfg.mt_device = "GPU.0"  # 그 뒤 메뉴에서 직접 바꾼 장치는 저장한다
                cfg.save()
                self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["mt_device"], "GPU.0")
            finally:
                C.CONFIG_PATH, C.PROJECT_CONFIG, C.DATA_DIR = old


class TranslatorRetryTest(unittest.TestCase):
    """맥락을 넣은 번역이 이상하면 맥락 없이 다시 번역한다 (모델 없이 가짜 LLM 으로)."""

    def make(self, replies):
        from app.translator import Translator

        class FakeLLM:
            def __init__(self):
                self.calls = []

            def chat(self, system, user, max_new_tokens=256, on_partial=None, should_stop=None, history=()):
                self.calls.append((user, list(history)))
                return replies[len(self.calls) - 1]

        t = Translator.__new__(Translator)
        t.cfg, t.glossary, t.llm, t.system = Config(), None, FakeLLM(), "sys"
        return t

    def test_extra_instruction_is_added_to_system_prompt(self):
        t = self.make(["좋습니다."])
        t.cfg.mt_extra_prompt = "존댓말로 번역하세요."
        self.assertEqual(t._system(), "sys 존댓말로 번역하세요.")
        t.cfg.mt_extra_prompt = ""
        self.assertEqual(t._system(), "sys")

    def test_question_answered_instead_of_translated_is_retried(self):
        t = self.make(["바로 그만이죠.", "얼마나 걸릴까요?"])
        out, _ = t.translate("How long would it take?", [("That makes sense.", "일리가 있네요.")])
        self.assertEqual(out, "얼마나 걸릴까요?")
        self.assertEqual(t.llm.calls[0][0], "How long would it take?")  # 원문만 (앞 문장은 넘기지 않는다)
        self.assertEqual(t.llm.calls[0][1], [])
        self.assertIn("번역하세요", t.llm.calls[1][0])  # 다시 할 때는 번역하라는 지시를 붙여서

    def test_meta_answer_is_retried_or_skipped(self):
        t = self.make(["지금 말씀하신 내용을 한국어로 자연스럽게 번역하면 다음과 같습니다.", "저는 그냥 뭔가 만드는 게 좋아요."])
        self.assertEqual(t.translate("I just like building things.")[0], "저는 그냥 뭔가 만드는 게 좋아요.")
        # 안내문 뒤에 빈 줄을 두고 번역을 붙였으면 번역 쪽만
        t = self.make(["다음은 자연스러운 한국어 번역입니다:\n\n저는 그냥 뭔가 만드는 게 좋아요."])
        self.assertEqual(t.translate("I just like building things.")[0], "저는 그냥 뭔가 만드는 게 좋아요.")
        self.assertEqual(len(t.llm.calls), 1)
        # 원문이 번역 이야기면 그대로 둔다
        t = self.make(["한국어로 번역하면 뜻이 달라집니다."])
        self.assertEqual(t.translate("It means something else when translated into Korean.")[0],
                         "한국어로 번역하면 뜻이 달라집니다.")
        self.assertEqual(len(t.llm.calls), 1)

    def test_glossary_line_has_only_terms_in_the_sentence(self):
        from app.glossary import Glossary
        from app.translator import Translator

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "g.txt"
            path.write_text("LiDAR = 라이다\nVLA\nSimLingo\n", encoding="utf-8")
            t = Translator.__new__(Translator)
            t.glossary = Glossary(path)
            self.assertEqual(t._request("We fused LiDAR with a VLA."), "(용어: LiDAR = 라이다, VLA)\nWe fused LiDAR with a VLA.")
            self.assertEqual(t._request("Nothing special here."), "Nothing special here.")

    def test_foreign_script_is_retried_then_stripped(self):
        t = self.make(["아직 chưaทราบ합니다.", "아직 ทราบ 모릅니다."])
        out, _ = t.translate("Not yet.", [("Do we know?", "알고 있나요?")])
        self.assertEqual(out, "아직 모릅니다.")

    def test_broken_character_is_retried_even_without_context(self):
        t = self.make(["닫힌 � 환경에서 측정했습니다.", "closed-loop 환경에서 측정했습니다."])
        out, _ = t.translate("We measured it in closed loop.")
        self.assertEqual(out, "closed-loop 환경에서 측정했습니다.")
        self.assertIn("번역하세요", t.llm.calls[1][0])
        # 다시 해도 깨지면 그 글자만 지운다
        t = self.make(["닫힌 � 환경", "닫힌 � 환경"])
        self.assertEqual(t.translate("closed loop")[0], "닫힌 환경")

    def test_untranslated_english_is_retried(self):
        t = self.make(["riding odometry drifts a lot.", "라이다 오도메트리가 많이 틀어집니다."])
        self.assertEqual(t.translate("The rider odometry drifts a lot.")[0], "라이다 오도메트리가 많이 틀어집니다.")
        t = self.make(["OK."])  # 짧은 말이나 이름만 있는 말은 영어 그대로여도 된다
        self.assertEqual(t.translate("OK.")[0], "OK.")
        self.assertEqual(len(t.llm.calls), 1)

    def test_repetition_loop_is_cut_early(self):
        from app.translator import Translator

        class LoopingLLM:
            def __init__(self):
                self.steps = 0
                self.budget = None
                self.calls = 0

            def chat(self, system, user, max_new_tokens=256, on_partial=None, should_stop=None, history=()):
                self.calls += 1
                if self.calls == 2:  # 맥락 없이 다시 하면 제대로 나오는 경우
                    on_partial("이건 다른 책들과는 달라요, 그 말을 죽였거든요.")
                    return "이건 다른 책들과는 달라요, 그 말을 죽였거든요."
                self.budget, self.user = max_new_tokens, user
                acc = "이건 다른 책과는 달라요, 그 말이"
                while self.steps < max_new_tokens:  # 토큰마다 스트리밍하고 멈출지 묻는 실제 흐름을 흉내
                    self.steps += 1
                    acc += ", 그 말이"
                    on_partial(acc)
                    if should_stop():
                        break
                return acc

        t = Translator.__new__(Translator)
        t.cfg, t.glossary, t.llm, t.system = Config(), None, LoopingLLM(), "sys"
        shown = []
        out, _ = t.translate("This is not like other, other, other books, you know, the horse.", on_partial=shown.append)
        self.assertLessEqual(t.llm.steps, 6)  # 끝까지(수십~수백 토큰) 가지 않고 바로 멈춤
        self.assertEqual(t.llm.calls, 2)  # 되풀이로 멈추면 뒷부분이 잘렸으므로 맥락 없이 한 번 더
        self.assertEqual(out, "이건 다른 책들과는 달라요, 그 말을 죽였거든요.")
        self.assertFalse(any("그 말이, 그 말이, 그 말이, 그 말이" in s for s in shown))  # 화면에도 되풀이가 안 보인다
        self.assertLess(t.llm.budget, 256)  # 짧은 문장은 길이 한도도 짧게
        self.assertIn("This is not like other books", t.llm.user)  # 더듬는 말은 하나로 줄여서 넘긴다

    def test_repeat_helpers(self):
        from app.translator import collapse_repeats, destutter, looping

        self.assertEqual(destutter("Yeah, this is, this, this guy's demented. I, I think so."),
                         "Yeah, this is, this guy's demented. I think so.")
        self.assertTrue(looping("나는, 어, 어, 어, 어, 어, 어"))
        self.assertFalse(looping("정상적인 번역입니다. 그래, 그래, 그래."))
        self.assertEqual(collapse_repeats("가격은 10000원, 1111번 버스"), "가격은 10000원, 1111번 버스")
        self.assertEqual(collapse_repeats("그건, 그건, 그건, 그건, 그건 아니에요"), "그건 아니에요")

    def test_good_translation_is_kept(self):
        t = self.make(["아직 아닙니다."])
        out, _ = t.translate("Not yet.", [("Do we know?", "알고 있나요?")])
        self.assertEqual(out, "아직 아닙니다.")
        self.assertEqual(len(t.llm.calls), 1)


class SummaryCleanTest(unittest.TestCase):
    def test_format_slips_are_fixed(self):
        from app.summarizer import clean_summary

        raw = ("### 한 줄 요약  \n(정렬 오차 30% 감소)\n\n### 주요 내용\n- [00,14] 정렬 오차 감소\n"
               "- [0:23] 터널 드리프트\n- [00关心] 깨진 시각\n- 00:08 [00:08] 겹친 시각\n- [1:05:12] 한 시간 넘음")
        out = clean_summary(raw).splitlines()
        self.assertEqual(out[1], "정렬 오차 30% 감소")
        self.assertIn("- [00:14] 정렬 오차 감소", out)
        self.assertIn("- [00:23] 터널 드리프트", out)
        self.assertIn("- 깨진 시각", out)
        self.assertIn("- [00:08] 겹친 시각", out)
        self.assertIn("- [1:05:12] 한 시간 넘음", out)
        self.assertIn("92%에서 71%, 2,000장", clean_summary("92%에서 71%, 2,000장").replace("9,2%", "92%"))
        self.assertEqual(clean_summary("- 회복율 9,2%에서 71%로"), "- 회복율 92%에서 71%로")
        self.assertEqual(clean_summary("- 장비 이야기. [00:01, 00:05, 01:44]"), "- 장비 이야기. [00:01]")

    def test_missing_sections_and_memo_bullets(self):
        from app.summarizer import ensure_sections

        raw = ("### 한 줄 요약\n위치 인식 실패.\n### 주요 내용\n- [00:08] 고속도로 테스트 실패\n"
               "- [00:33] 우리 차량도 같은지 확인 (메모)\n- [00:40] 민수가 월요일에 보고 (메모)")
        out = ensure_sections(raw).replace("\n\n", "\n")
        heads = [ln for ln in out.splitlines() if ln.startswith("### ")]
        self.assertEqual(heads, ["### 핵심 요약", "### 주요 내용", "### 할 일", "### 질문과 확인할 것"])
        main = out.split("### 할 일")[0]
        self.assertNotIn("(메모)", main)
        self.assertIn("### 할 일\n- 민수가 월요일에 보고 (메모) [00:40]", out)
        self.assertIn("### 질문과 확인할 것\n- 우리 차량도 같은지 확인 (메모) [00:33]", out)
        self.assertNotIn("결정 사항", out)  # 내용 없는 칸은 제목째 뺀다
        # '아직 없음', '없음', '확정된 것은 없다' 같은 줄만 있는 칸도 뺀다
        ok = ("### 핵심 요약\n요약.\n### 주요 내용\n- **내용**: 설명. [00:08]\n### 결정 사항\n- 아직 없음\n"
              "### 할 일\n- 보고하기\n- 없음\n### 질문과 확인할 것\n- 현재 확정된 것은 없다.")
        self.assertEqual(ensure_sections(ok).replace("\n\n", "\n"),
                         "### 핵심 요약\n요약.\n### 주요 내용\n- **내용**: 설명. [00:08]\n### 할 일\n- 보고하기")
        from app.summarizer import _is_none_bullet

        for none in ("- 아직 없음", "- 없음.", "(해당 없음)", "- 확정된 것은 없다.", "- 없음 (메모)"):
            self.assertTrue(_is_none_bullet(none), none)
        for real in ("- 없어진 데이터를 다시 모으기로 했다", "- 없음표 처리 방식 확인", "- 아직 없는 기능 목록 정리"):
            self.assertFalse(_is_none_bullet(real), real)

    def test_copied_lines_decisions_and_duplicates(self):
        from app.summarizer import ensure_sections

        raw = ("### 한 줄 요약\n요약.\n### 주요 내용\n"
               "- [01:04] 요소 그래프 업데이트를 최우선 과제로 결정했습니다.\n"
               "- [02:38] I will check with the legal team. (법무팀에 확인하겠습니다.)\n"
               "- [02:40] 데이터 2,000장 추가 수집 (원문: collect 2,000 more)\n"
               "- [02:36] Code Point\n"
               "### 결정 사항\n- 아직 없음\n"
               "### 할 일\n- [02:18] 법무팀 결과 공유받기 (메모)\n"
               "### 질문과 확인할 것\n- [02:18] 법무팀 결과 공유받기 (메모)")
        out = ensure_sections(raw)
        self.assertIn("- 법무팀에 확인하겠습니다. [02:38]", out)
        self.assertIn("- 데이터 2,000장 추가 수집 [02:40]\n", out)
        self.assertNotIn("Code Point", out)
        self.assertNotIn("I will", out)
        self.assertIn("### 결정 사항\n- 요소 그래프 업데이트를 최우선 과제로 결정했습니다. [01:04]", out)
        self.assertEqual(out.count("법무팀 결과 공유받기"), 1)
        self.assertNotIn("질문과 확인할 것", out)

    def test_memo_tags_carry_over_and_spoken_decisions(self):
        from app.summarizer import ensure_sections

        memos = ["[01:23] 민수 담당, 월요일 진행 보고"]
        prev = ("### 한 줄 요약\n.\n### 주요 내용\n- [00:08] 내용\n### 결정 사항\n- [01:04] 요소 그래프 업데이트를 최우선으로\n"
                "### 할 일\n- 민수: 월요일까지 진행 보고 (메모)\n### 질문과 확인할 것\n- 아직 없음")
        new = ("### 한 줄 요약\n.\n### 주요 내용\n- [02:18] 밤 데이터 추가 수집\n### 결정 사항\n- 아직 없음\n"
               "### 할 일\n- 민소 담당, 월요일까지 진행 보고 (메모)\n- 밤 데이터 2,000개 수집 요청 (메모)\n"
               "### 질문과 확인할 것\n- 아직 없음")
        out = ensure_sections(new, memos=memos, previous=prev)
        self.assertIn("- 밤 데이터 2,000개 수집 요청\n", out + "\n")           # 메모와 상관없어 (메모) 를 뗌
        self.assertIn("- 민소 담당, 월요일까지 진행 보고 (메모)", out)           # 비슷한 메모는 그대로
        self.assertIn("### 결정 사항\n- 요소 그래프 업데이트를 최우선으로 [01:04]", out)  # 빠진 결정 되살림
        self.assertEqual(out.count("진행 보고"), 1)                              # 비슷한 할 일은 되살리지 않음
        lines = ["[01:19] 상대: 그럼 요소 그래프 업데이트로 결정합시다. (원문: Then let's decide ...)",
                 "[01:20] 상대: 좋습니다. (원문: Sounds good.)"]
        out = ensure_sections(new, memos=[], new_lines=lines)
        self.assertIn("### 결정 사항\n- 그럼 요소 그래프 업데이트로 결정합시다. [01:19]", out)
        self.assertNotIn("(메모)", out)

    def test_wrong_minutes_and_similar_duplicates(self):
        from app.summarizer import ensure_sections

        known = [8.0, 51.0, 57.2, 71.0, 73.2, 103.8, 138.1]
        raw = ("### 한 줄 요약\n.\n### 주요 내용\n- [00:51] 가\n- [00:57] 나\n- [00:11] 다\n- [00:13] 라\n- [01:43] 마\n"
               "### 결정 사항\n- 아직 없음\n### 할 일\n- [02:18] 밤 데이터 수집을 데이터 팀에 요청\n"
               "### 질문과 확인할 것\n- [02:18] 밤 데이터 수집, 데이터 팀에 요청\n- [00:33] 우리 차량도 같은지 (메모)")
        out = ensure_sections(raw, memos=["[00:33] 우리 차량도 같은지"], known_times=known)
        self.assertIn("- 다 [01:11]\n- 라 [01:13]\n- 마 [01:43]", out)
        self.assertIn("- 우리 차량도 같은지 (메모) [00:33]", out)  # 메모 시각은 그대로
        self.assertEqual(out.count("데이터 팀에 요청"), 1)

    def test_time_inside_an_utterance_snaps_to_its_start(self):
        from app.summarizer import _fix_times

        known = [0.0, 8.1, 29.7, 55.4, 67.1, 77.2, 89.2, 110.9]
        out = _fix_times(["- **협력 주행**: x. [01:00]", "- **지도**: y. [01:56]"], known)
        self.assertEqual(out, ["- **협력 주행**: x. [00:55]", "- **지도**: y. [01:50]"])  # 예전에는 [00:55] 로 되돌아갔다

    def test_repeated_and_empty_bullets(self):
        from app.summarizer import count_main_items, ensure_sections

        raw = ("### 한 줄 요약\n.\n### 주요 내용\n"
               "- [00:16] 차량이 공항 근처의 긴 터널에 진입했을 때, GPS 신호가 약 40초 동안 사라졌습니다.\n"
               "- [00:38] 터널 내부의 포인트 클라우드가 매우 반복적이어서, 스캔 매칭에 잠금할 수 있는 특징이 거의 없습니다.\n"
               "- [00:08] 터널 내부의 포인트 클라우드가 반복적이기 때문에, 스캔 매칭에서 잠금할 수 있는 특징이 거의 없어 문제.\n"
               "- [00:00] 회의 시작을 알리며, 참석자들에게 인사를 건넸습니다.\n"
               "- [00:21] GPS 신호 중단으로 인한 차량 이동에 대해 세부적인 설명을 진행했습니다.\n"
               "- [01:43] 낮 팀 92%에서 밤 팀 71%로 회복율 감소, 데이터 부족으로 추정.\n"
               "- [02:06] 트레이닝 세트에 밤 이미지 300개만 있어, 데이터 부족으로 인한 문제.\n"
               "### 결정 사항\n- 아직 없음\n### 할 일\n- 아직 없음\n### 질문과 확인할 것\n- 아직 없음")
        out = ensure_sections(raw)
        self.assertEqual(count_main_items(out), 4)
        for gone in ("[00:08]", "인사를", "설명을 진행"):
            self.assertNotIn(gone, out)
        for kept in ("[00:16]", "[00:38]", "[01:43]", "[02:06]"):
            self.assertIn(kept, out)

    def test_compact_keeps_other_sections(self):
        from app.summarizer import Summarizer, count_main_items

        long = ("### 핵심 요약\n긴 요약.\n### 주요 내용\n"
                + "\n".join(f"- 문장 {i} (메모: 적은 것) [00:{i:02d}]" for i in range(10, 26))
                + "\n### 결정 사항\n- 결정 하나 [00:20]\n### 할 일\n- 할 일 하나 (메모)\n### 질문과 확인할 것\n- 질문 하나")

        class FakeLLM:
            def __init__(self, reply):
                self.reply = reply

            def chat(self, system, user, max_new_tokens=0, on_partial=None, should_stop=None, history=()):
                if on_partial:
                    on_partial(self.reply)
                return self.reply

        summ = Summarizer.__new__(Summarizer)
        summ.llm = FakeLLM("### 핵심 요약\n짧은 요약.\n### 주요 내용\n- **주제 A**: 설명. [00:10]\n- [00:18] 주제 B")
        seen = []
        out, _ = summ.compact(long, ["[00:30] 할 일 하나"], 10, on_partial=seen.append)
        self.assertEqual(count_main_items(out), 2)
        self.assertIn("짧은 요약.", out)
        for kept in ("- 결정 하나 [00:20]", "- 할 일 하나 (메모)", "- 질문 하나"):
            self.assertIn(kept, out)
            self.assertIn(kept, seen[-1])  # 정리 중에도 다른 칸은 계속 보인다
        self.assertIn("- 주제 B [00:18]", out)  # 모델이 줄머리에 둔 시각도 끝으로
        # 결과가 줄지 않으면 원래 요약 그대로
        summ.llm = FakeLLM("### 주요 내용\n" + "\n".join(f"- [00:{i:02d}] x" for i in range(10, 30)))
        self.assertEqual(summ.compact(long, [], 10)[0], long)
        self.assertEqual(count_main_items(long), 16)

    def test_bullets_read_as_topics_not_quotes(self):
        from app.summarizer import ensure_sections

        # 시각은 불릿 끝에 하나만 (줄머리 시각은 발언을 하나씩 옮겨 적게 만든다)
        raw = ("### 핵심 요약\n로봇과 AI 이야기.\n### 주요 내용\n"
               "- [02:54] **AI와 로봇**: 디지털 지능에 로봇이 더해지면 빨라진다고 봤다. [03:14]\n"
               "- **경제**: 경제를 재화와 서비스로 정의했다. ([03:43])\n"
               # 카페 요약처럼 발언을 따옴표로 옮긴 불릿
               '- [01:23] 화자 3: "근데 이거는 확신이 안 들어가지고 그게 문제긴 하지" – 장치에 대한 불확실성을 이야기했다.\n'
               '- [01:02] 화자 3: "Glossary, Man, He\'s a good one." – 혼란스러운 대화.\n'
               "- [00:01] 참석자: 그를 한다고 하라. (의미 불명확)\n"
               '- "엔드투엔드" 방식을 쓰기로 한 이유를 설명했다 [04:10]\n')
        out = ensure_sections(raw)
        self.assertIn("- **AI와 로봇**: 디지털 지능에 로봇이 더해지면 빨라진다고 봤다. [02:54]\n", out)
        self.assertIn("- **경제**: 경제를 재화와 서비스로 정의했다. [03:43]", out)
        self.assertIn("- 장치에 대한 불확실성을 이야기했다. [01:23]", out)
        for gone in ("Glossary", "혼란스러운", "의미 불명확", "그를 한다고", "화자 3"):
            self.assertNotIn(gone, out)
        self.assertIn('"엔드투엔드" 방식', out)  # 용어를 감싼 따옴표는 둔다

    def test_earlier_topics_are_kept_in_time_order(self):
        from app.summarizer import ensure_sections

        prev = ("### 핵심 요약\n.\n### 주요 내용\n- **AI와 영혼**: 기계가 감정을 가질 수 있는지 물었다. [02:24]\n"
                "- **과학과 종교**: 둘은 같은 진리를 좇는 두 얼굴이라고 봤다. [02:05]\n"
                "- **어린 시절 독서**: 볼거리가 없어 책을 많이 읽었다. [04:40]")
        new = ("### 핵심 요약\n..\n### 주요 내용\n- **동물농장**: 공산주의를 풍자한 책이라고 소개했다. [05:04]\n"
               "- **독서 경험**: 어릴 때 볼거리가 없어 책을 많이 읽었다고 했다. [04:40]")
        out = ensure_sections(new, previous=prev)
        main = out.split("### 주요 내용\n")[1].splitlines()
        self.assertEqual([ln.split("**")[1] for ln in main], ["과학과 종교", "AI와 영혼", "독서 경험", "동물농장"])

    def test_echoed_request_is_not_saved_and_lines_are_retried(self):
        from app.summarizer import Summarizer, SummaryWorker

        class FakeLLM:
            def __init__(self):
                self.replies = ["[경과 시간] 02:00\n[이전 요약]\n(아직 없음 — 처음 작성)\n[새로 들은 내용]\n[00:29] 나: 안녕",
                                "### 핵심 요약\n인사를 나눴다.\n### 주요 내용\n- **시작**: 회의를 시작했다. [00:01]"]
                self.users = []

            def chat(self, system, user, max_new_tokens=0, on_partial=None, should_stop=None, history=()):
                self.users.append(user)
                reply = self.replies.pop(0)
                if on_partial:
                    on_partial(reply)
                return reply

        summ = Summarizer.__new__(Summarizer)
        summ.llm, summ.glossary = FakeLLM(), None
        with tempfile.TemporaryDirectory() as d:
            s = Session.new(root=Path(d))
            s.add_final(1, "회의를 시작하겠습니다. 오늘은 일정 이야기를 하겠습니다.", "ko", 1.0, 3.0)
            shown = []
            w = SummaryWorker(Config(), summ, clock=lambda: 120.0, on_partial=shown.append)
            w.attach(s)
            w.run_once(forced=True)
            self.assertEqual(s.summary, "")  # 되풀이는 요약으로 저장하지 않는다
            self.assertEqual(w.cursor, 0)  # 이 문장은 다음에 다시
            self.assertFalse(any("[경과 시간]" in t for t in shown))  # 생성 중에도 보이지 않는다
            w.run_once(forced=True)
            self.assertIn("인사를 나눴다.", s.summary)
            self.assertIn("회의를 시작하겠습니다", summ.llm.users[1])
            self.assertEqual(w.cursor, 1)

    def test_compact_that_drops_early_topics_is_rejected(self):
        from app.summarizer import Summarizer

        long = "### 핵심 요약\n.\n### 주요 내용\n" + "\n".join(f"- **주제 {i}**: 내용 {i}. [0{i}:00]" for i in range(9))

        class FakeLLM:
            def chat(self, system, user, max_new_tokens=0, on_partial=None, should_stop=None, history=()):
                return "### 핵심 요약\n뒤쪽만.\n### 주요 내용\n- **뒤**: 뒤쪽 내용. [07:00]\n- **끝**: 끝 내용. [08:00]"

        summ = Summarizer.__new__(Summarizer)
        summ.llm = FakeLLM()
        self.assertEqual(summ.compact(long, [], 5)[0], long)

    def test_copied_transcript_and_made_up_items(self):
        from app.summarizer import ensure_sections

        # 카페 기록처럼 알아듣기 어려운 입력에서 8B 모델이 낸 것들
        raw = ("### 핵심 요약\n노트북 이야기를 했다.\n[00:05] 화자 1: 3D.\n### 주요 내용\n- **장비**\n"
               "  노트북만 들고 다닌다고 했다.\n  [00:01] 화자 1: 다른 것도 문제고\n  [00:39] 화자 6: 감사합니다.\n"
               "- **결정된 내용**: 실무가 없다는 말로 현재 상태를 확인했다. [01:04]\n"
               "### 결정 사항\n- \"할까 생각해. 최고 100mm\"라는 말로 기준이 제시되었다. [01:05]\n"
               "- 다음 회의는 목요일 오후 두 시. [02:41]\n"
               "### 질문과 확인할 것\n- 한 두 달 차 어떤지에 대한 구체적인 내용은 논의되지 않았다.\n")
        out = ensure_sections(raw)
        self.assertIn("### 핵심 요약\n노트북 이야기를 했다.\n\n", out)
        self.assertIn("- **장비**: 노트북만 들고 다닌다고 했다.\n", out)
        self.assertIn("### 결정 사항\n- 다음 회의는 목요일 오후 두 시. [02:41]", out)
        for gone in ("화자", "감사합니다", "결정된 내용", "100mm", "논의되지", "질문과 확인할 것"):
            self.assertNotIn(gone, out)
        # '정리할 내용이 없다' 는 핵심 요약에만 (불릿으로 남으면 주제처럼 계속 되살아난다)
        empty = ("### 핵심 요약\n알아들을 내용이 거의 없어 정리할 것이 없다.\n### 주요 내용\n"
                 "- **음성 인식 오류**: 대부분 오류라 정리할 내용이 부족하다.\n- **메모**: 메모가 없어 추가 내용 없음.\n"
                 "- **결론**: 내용이 부족하여 요약할 내용이 없음.\n- **과학과 종교**: 같은 진리를 좇는다고 봤다. [02:05]\n"
                 "- **짧은 대화**: 간단한 말들이 오갔으나, 구체적인 내용은 없어 요약 대상이 되지 않는다. [02:01]\n"
                 "### 질문과 확인할 것\n- 내용이 불충분하여 추가할 것이 없음.")
        self.assertEqual(ensure_sections(empty).replace("\n\n", "\n"),
                         "### 핵심 요약\n알아들을 내용이 거의 없어 정리할 것이 없다.\n### 주요 내용\n"
                         "- **과학과 종교**: 같은 진리를 좇는다고 봤다. [02:05]")
        # 받은 요청을 답 앞에 되풀이한 것
        echo = ("[경과 시간] 01:00\n[이전 요약]\n(아직 없음 — 처음 작성)\n[새로 들은 내용]\n[00:01] 다른 것도 문제고\n"
                "[사용자 메모]\n(메모 없음)\n### 핵심 요약\n알아들을 내용이 거의 없다.")
        self.assertEqual(ensure_sections(echo), "### 핵심 요약\n알아들을 내용이 거의 없다.")
        # 마지막 정리에서 본 것: 핵심 요약을 두 번 쓰고, 주요 내용에 요청 조각이 끼었다
        final = ("### 핵심 요약\n우주를 이해하는 것이 삶의 의미라고 봤다.\n"
                 "우주를 이해하는 것이 삶의 의미라고 봤다. 이 관점이 모든 일을 잇는다.\n"
                 "### 주요 내용\n[새로 들은 내용]\n[사용자 메모]\n(메모 없음)\n- **우주**: 우주를 이해하려 한다. [08:06]")
        self.assertEqual(ensure_sections(final).replace("\n\n", "\n"),
                         "### 핵심 요약\n우주를 이해하는 것이 삶의 의미라고 봤다. 이 관점이 모든 일을 잇는다.\n"
                         "### 주요 내용\n- **우주**: 우주를 이해하려 한다. [08:06]")


class RecorderTest(unittest.TestCase):
    def test_gaps_are_filled_and_sources_mixed(self):
        with tempfile.TemporaryDirectory() as d:
            now = {"t": 0.0}
            rec = Recorder(Path(d) / "a.wav", lambda: now["t"], lag=0.0)
            sr = 16000
            # PC 소리: 0~1초 0.5, (1~2초 끊김), 2~3초 0.5
            rec.add("other", np.full(sr, 0.5, np.float32), 1.0)
            rec.add("other", np.full(sr, 0.5, np.float32), 3.0)
            # 마이크: 0.5~1.5초 0.25
            rec.add("me", np.full(sr, 0.25, np.float32), 1.5)
            now["t"] = 3.0
            rec.close()
            with wave.open(str(Path(d) / "a.wav")) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32767
            self.assertEqual(x.size, 3 * sr)  # 파일 길이 = 세션 시간
            self.assertAlmostEqual(float(x[int(0.25 * sr)]), 0.5, places=2)
            self.assertAlmostEqual(float(x[int(0.75 * sr)]), 0.75, places=2)  # 섞임
            self.assertAlmostEqual(float(x[int(1.75 * sr)]), 0.0, places=2)  # 끊긴 구간은 무음
            self.assertAlmostEqual(float(x[int(2.5 * sr)]), 0.5, places=2)


class MemoEditTest(unittest.TestCase):
    def test_lines_get_timestamp_when_typed(self):
        from PySide6.QtGui import QTextCursor
        from PySide6.QtWidgets import QApplication

        from app.memo_edit import MemoEdit

        app = QApplication.instance() or QApplication([])  # noqa: F841
        now = {"t": 12.3}
        ed = MemoEdit(clock=lambda: now["t"])
        cur = ed.textCursor()
        cur.insertText("첫 줄")
        now["t"] = 45.0
        cur.insertBlock()
        now["t"] = 47.5
        cur.insertText("둘째 줄")
        ed.setTextCursor(cur)
        lines = ed.lines()
        self.assertEqual([(m.t, m.text) for m in lines], [(12.3, "첫 줄"), (47.5, "둘째 줄")])
        # 이미 시각이 붙은 줄은 고쳐도 시각이 바뀌지 않는다
        now["t"] = 99.0
        cur.movePosition(QTextCursor.MoveOperation.Start)
        cur.insertText("수정 ")
        self.assertEqual(ed.lines()[0].t, 12.3)
        ed.set_lines([MemoLine(5.0, "a"), MemoLine(-1, "b")])
        self.assertEqual([(m.t, m.text) for m in ed.lines()], [(5.0, "a"), (-1.0, "b")])
        ed.add_line("★ 중요", 60.0)
        self.assertEqual(ed.lines()[-1].t, 60.0)


class GlossaryTest(unittest.TestCase):
    TEXT = """# 주석
VLA
SimLingo
Sim Lingo = SimLingo
closed-loop
trajectory = 궤적
CAN
ROS
IV
IEEE IV
LoRA
wheel-legged robot = 휠-다리 로봇
"""

    def _load(self, text=TEXT):
        from app.glossary import Glossary

        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = Path(d.name) / "glossary.txt"
        p.write_text(text, encoding="utf-8")
        return Glossary(p)

    def _found(self, g, text, limit=30):
        return [t.source for t in g.relevant(text, limit=limit)]

    def test_parse(self):
        g = self._load()
        self.assertEqual(len(g.terms), 11)
        self.assertEqual((g.terms[2].source, g.terms[2].target), ("Sim Lingo", "SimLingo"))
        self.assertEqual(g.terms[10].target, "휠-다리 로봇")  # 번역어 안의 하이픈은 그대로
        self.assertEqual(g.for_prompt(g.terms[1:3]), "- SimLingo\n- Sim Lingo → SimLingo")

    def test_relevant_word_boundaries_and_case(self):
        g = self._load()
        self.assertEqual(self._found(g, "we can send it across the bus, five times"), [])  # can, across, five
        self.assertEqual(self._found(g, "we read the CAN bus from ROS"), ["CAN", "ROS"])
        self.assertEqual(self._found(g, "submitted to IEEE IV"), ["IV", "IEEE IV"])
        self.assertEqual(self._found(g, "fine-tuned with lora"), ["LoRA"])  # 약어 모양이 아니면 대소문자 무시

    def test_relevant_hyphen_plural_alias_limit(self):
        g = self._load()
        self.assertEqual(self._found(g, "in closed loop evaluation"), ["closed-loop"])
        self.assertEqual(self._found(g, "a wheel legged robot"), ["wheel-legged robot"])
        self.assertEqual(self._found(g, "most VLAs predict trajectories"), ["VLA", "trajectory"])
        self.assertEqual(self._found(g, "Sim Lingo is a VLA"), ["VLA", "Sim Lingo"])
        self.assertEqual(self._found(g, "VLA SimLingo trajectory CAN ROS", limit=2), ["VLA", "SimLingo"])

    def test_strip_prompt_echo(self):
        from app.glossary import strip_prompt_echo

        p = self._load().whisper_prompt()
        self.assertEqual(strip_prompt_echo("VLA, SimLingo, shaping atoms.", p), "shaping atoms.")
        self.assertEqual(strip_prompt_echo("VLA, SimLingo,", p), "")
        self.assertEqual(strip_prompt_echo("Glossary: VLA, CAN, ROS.", p), "")
        self.assertEqual(strip_prompt_echo("VLA, as you know, predicts actions.", p),
                         "VLA, as you know, predicts actions.")  # 용어 하나로 시작하는 말은 그대로
        self.assertEqual(strip_prompt_echo("We used ROS, CAN, and LoRA.", p), "We used ROS, CAN, and LoRA.")

    def test_translator_uses_only_terms_in_the_sentence(self):
        from app.translator import Translator

        many = "\n".join(f"term{i} = 용어{i}" for i in range(40))
        tr = Translator.__new__(Translator)
        tr.glossary = self._load(many)
        self.assertEqual(tr._glossary_block("we tested term7 and term33"), "(용어: term7 = 용어7, term33 = 용어33)\n")
        self.assertEqual(tr._glossary_block("nothing here"), "")  # 문장에 없는 용어는 넣지 않는다
        tr.glossary = self._load(self.TEXT)
        self.assertEqual(tr._glossary_block("Sim Lingo is a VLA"), "(용어: VLA, Sim Lingo = SimLingo)\n")
        many = " ".join(f"term{i}" for i in range(40))
        tr.glossary = self._load("\n".join(f"term{i}" for i in range(40)))
        self.assertEqual(tr._glossary_block(many).count(","), 9)  # 많아도 10개까지


class LiveTranslationTest(PipelineFlowTest.__base__):
    """즉시 번역 (cfg.mt_live): 문장이 끝나기를 기다리지 않고 받아 적는 대로 번역을 띄운다."""

    make = PipelineFlowTest.make

    def test_sentence_translated_right_away_while_speaking(self):
        import types

        p = self.make({1: ("That would drive me crazy.", "en")}, mt_live=True)
        p.segmenters["other"] = types.SimpleNamespace(triggered=True)  # 바로 다음 말을 하는 중이어도
        p._on_segment(seg(1))
        time.sleep(0.4)
        p.wait_idle(3)
        p.stop()
        self.assertEqual([t for t, _ in p.translator.jobs], ["That would drive me crazy."])
        self.assertIn(1, self.translations)

    def test_updates_swap_in_whole_without_streaming(self):
        """번역이 갱신될 때 앞에서부터 다시 써 내려가지 않는다: 다 만든 번역으로 한 번에 바꾼다 (mt_stream 끔이 기본)."""
        import types

        for stream in (False, True):
            p = self.make({
                1: ("When I first read Animal Farm, I thought it was a", "en"),
                2: ("book about talking animals.", "en"),
            }, mt_live=True, mt_stream=stream)
            p.translator.fast = True
            p.segmenters["other"] = types.SimpleNamespace(triggered=True)
            p._on_segment(seg(1))
            time.sleep(0.5)
            p._on_segment(seg(2))
            time.sleep(0.5)
            p.wait_idle(3)
            p.stop()
            streamed = [t for _, t in self.shown if t == "부분"]  # 만드는 도중의 글 (가짜 번역기가 흘려 보냄)
            self.assertEqual(bool(streamed), stream, f"mt_stream={stream}")
            self.assertIn((1, "KO(When I first read Animal Farm, I thought it was a…)"), self.shown)
            self.assertTrue(any(v.startswith("KO(") for v in self.translations.values()))

    def test_unfinished_words_get_a_draft_at_once_then_the_full_sentence(self):
        import types

        p = self.make({
            1: ("When I first read Animal Farm, I thought it was a", "en"),
            2: ("book about talking animals.", "en"),
        }, mt_live=True)
        p.translator.fast = True  # 빠른 외장 GPU: 끊긴 말도 바로 임시 번역
        p.segmenters["other"] = types.SimpleNamespace(triggered=True)
        p._on_segment(seg(1))
        time.sleep(0.5)  # 2.5초를 기다리지 않고 바로 임시 번역
        self.assertEqual([t for t, _ in p.translator.jobs], ["When I first read Animal Farm, I thought it was a…"])
        self.assertIn((1, "KO(When I first read Animal Farm, I thought it was a…)"), self.shown)
        self.assertNotIn(1, self.translations)
        p.segmenters["other"].triggered = False
        p._on_segment(seg(2))
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        self.assertEqual(p.translator.jobs[-1][0],
                         "When I first read Animal Farm, I thought it was a book about talking animals.")
        self.assertIn(2, self.translations)

    def test_slow_translator_drafts_after_a_short_pause_only(self):
        import types

        p = self.make({1: ("When I first read Animal Farm, I thought it was a", "en")}, mt_live=True)
        p.segmenters["other"] = types.SimpleNamespace(triggered=True)  # NPU: 바로 임시 번역하면 NPU 를 붙잡는다
        p._on_segment(seg(1))
        time.sleep(0.5)
        self.assertEqual(p.translator.jobs, [])
        time.sleep(1.2)  # 1.2초 이어지지 않으면 임시 번역 (예전 2.5초보다 빨리)
        self.assertEqual([t for t, _ in p.translator.jobs], ["When I first read Animal Farm, I thought it was a…"])
        p.stop()

    def test_fast_translator_sends_even_one_word_sentence_at_once(self):
        import types

        p = self.make({1: ("Sure.", "en")}, mt_live=True)
        p.translator.fast = True
        p.segmenters["other"] = types.SimpleNamespace(triggered=True)
        p._on_segment(seg(1))
        time.sleep(0.4)
        p.wait_idle(3)
        p.stop()
        self.assertEqual([t for t, _ in p.translator.jobs], ["Sure."])
        self.assertIn(1, self.translations)

    def test_failed_translation_closes_the_line(self):
        p = self.make({1: ("This sentence will fail to translate.", "en")}, mt_live=True)
        def boom(*a, **k):
            raise RuntimeError("engine gone")
        p.translator.translate = boom
        errors = []
        p.ev.error = errors.append
        p._on_segment(seg(1))
        time.sleep(0.5)
        p.wait_idle(3)
        p.stop()
        self.assertEqual(self.translations.get(1), "")  # 회색 '번역 중' 으로 남지 않게 마무리
        self.assertTrue(any("engine gone" in e for e in errors))

    def test_sentence_lost_by_dead_gpu_engine_is_retried_on_the_next_engine(self):
        p = self.make({1: ("This sentence hits a dead engine.", "en")}, mt_live=True)
        dead = p.translator
        dead.fast = True
        dead.external = True  # 따로 띄운 llama.cpp 엔진 (외장 GPU, 내장 GPU)
        def boom(*a, **k):
            raise RuntimeError("engine gone")
        dead.translate = boom
        failed = []
        p.ev.mt_failed = failed.append
        p.ev.error = lambda m: None
        p._on_segment(seg(1))
        time.sleep(0.5)
        self.assertNotIn(1, self.translations)  # 아직 마무리하지 않고 다시 할 것으로 남겨 둔다
        good = FakeTranslator()
        p.set_translator(good)  # 화면이 NPU 로 바꾸면
        time.sleep(0.5)
        p.wait_idle(3)
        p.stop()
        self.assertEqual(self.translations.get(1), "KO(This sentence hits a dead engine.)")

    def test_late_partial_of_dropped_segment_is_not_shown(self):
        p = self.make({}, mt_live=True)
        dropped = seg(9)
        dropped.dropped = True
        p._on_segment(dropped)  # VAD 가 잡음으로 버림 (인식 스레드는 그 문장의 중간 결과를 처리 중)
        p.stt = FakeSTT({9: ("Thank you for watching.", "en")})
        p._transcribe(seg(9, final=False))
        p.stop()
        self.assertNotIn((9, "Thank you for watching."), self.partials)

    def test_very_short_sentence_still_waits_a_moment(self):
        import types

        p = self.make({1: ("Sure.", "en"), 2: ("Let me share my screen now.", "en")}, mt_live=True)
        p.segmenters["other"] = types.SimpleNamespace(triggered=True)
        p._on_segment(seg(1))
        time.sleep(0.3)
        p.segmenters["other"].triggered = False
        p._on_segment(seg(2))
        time.sleep(0.3)
        p.wait_idle(5)
        p.stop()
        self.assertEqual(p.translator.jobs[-1][0], "Sure. Let me share my screen now.")
        self.assertEqual(self.merged, [([1], 2)])

    def test_partial_results_are_previewed_with_a_fast_translator(self):
        p = self.make({}, mt_live=True)
        p.translator.fast = True
        r = STTResult("So what we found is that the latency", "en", 0.01)
        p._translate_partial(seg(7, final=False), r)
        time.sleep(0.4)
        p.wait_idle(3)
        self.assertIn((7, "KO(So what we found is that the latency…)"), self.shown)
        self.assertNotIn(7, self.translations)  # 미리 번역은 확정이 아니다
        p.translator.fast = False  # NPU 처럼 느린 번역: 번역이 놀 때만, 6단어 이상, 2.5초에 한 번까지
        n = len(p.translator.jobs)
        p._translate_partial(seg(8, final=False), STTResult("and then the planner", "en", 0.01))
        time.sleep(0.3)
        self.assertEqual(len(p.translator.jobs), n)  # 너무 짧다
        p._busy_mt = True
        p._translate_partial(seg(8, final=False), STTResult("and then the planner takes over the car", "en", 0.01))
        p._busy_mt = False
        time.sleep(0.3)
        self.assertEqual(len(p.translator.jobs), n)  # 번역이 바쁘면 하지 않는다
        p._translate_partial(seg(8, final=False), STTResult("and then the planner takes over the car", "en", 0.01))
        time.sleep(0.3)
        p._translate_partial(seg(8, final=False), STTResult("and then the planner takes over the car now", "en", 0.01))
        time.sleep(0.3)
        p.stop()
        self.assertEqual(len(p.translator.jobs), n + 1)  # 놀 때 한 번, 바로 뒤(2.5초 안)는 건너뜀

    def test_preview_is_dropped_once_the_sentence_is_final(self):
        p = self.make({}, mt_live=True)
        p.translator.fast = True
        p._live_partial["other"] = (7, "something newer")  # 그사이 더 새 중간 결과가 왔다
        from app.pipeline import _MTJob

        p._translate_draft(_MTJob([7], "So what we found…", "other", draft=True, partial=True))
        p.stop()
        self.assertEqual(p.translator.jobs, [])

    def test_summary_does_not_wait_for_translation_on_the_external_gpu(self):
        cfg = Config()
        p = Pipeline(cfg, Events())
        p._busy_mt = True
        self.assertTrue(p.summary_should_wait())  # NPU 번역은 요약과 메모리를 나눠 쓴다
        p.translator = types_ns(device="NVIDIA", fast=True)
        self.assertFalse(p.summary_should_wait())

    def test_switching_translator_closes_the_old_one(self):
        p = Pipeline(Config(), Events())
        closed = []
        old = types_ns(device="NPU", close=lambda: closed.append("old"))
        p.translator = old
        p.set_translator(types_ns(device="NVIDIA", fast=True))
        self.assertEqual(closed, ["old"])
        self.assertEqual(p.translator.device, "NVIDIA")


def types_ns(**kw):
    import types

    return types.SimpleNamespace(**kw)


@unittest.skipUnless(sys.platform == "win32", "Windows 앱 소리 받기(WASAPI) 시험")
class AppCaptureChoiceTest(unittest.TestCase):
    """앱 소리 받기 방식 고르기 (실제 장치 없이 winaudio 를 가짜로 바꿔 확인)."""

    def setUp(self):
        from app import audio_io, winaudio

        self.audio_io, self.w = audio_io, winaudio
        self.saved = {k: getattr(winaudio, k) for k in (
            "is_supported", "find_app_pid", "app_output_device", "EndpointLoopbackCapture", "ProcessLoopbackCapture")}
        self.saved_loop = audio_io.LoopbackCapture
        self.made = []
        made = self.made

        class Fake:
            def __init__(self, *a, label="", **k):
                self.args, self.device_name, self.paused = a, label or "기본 루프백", False
                made.append(self)

            def start(self):
                pass

            def stop(self):
                pass

        class FakeEndpoint(Fake):
            kind = "장치"

        class FakeProcess(Fake):
            kind = "프로세스"

        class FakeLoop(Fake):
            kind = "기본 루프백"

        self.running = {"ms-teams.exe": 500, "zoom.exe": 600}
        winaudio.is_supported = lambda: True
        winaudio.find_app_pid = lambda exe: self.running.get(exe.lower())
        self.device = ("{cable}", "CABLE Input(VB-Audio Virtual Cable)")
        winaudio.app_output_device = lambda pid, active_only=False: self.device
        winaudio.EndpointLoopbackCapture = FakeEndpoint
        winaudio.ProcessLoopbackCapture = FakeProcess
        audio_io.LoopbackCapture = FakeLoop

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(self.w, k, v)
        self.audio_io.LoopbackCapture = self.saved_loop

    def _cap(self, mode, exe):
        c = self.audio_io.SystemCapture(mode, exe, lambda y, t: None, lambda: 0.0)
        c._start_inner()
        return c

    def test_new_teams_is_taken_from_its_output_device(self):
        # 새 Teams 는 프로세스 루프백(INCLUDE, EXCLUDE)에 소리가 잡히지 않아 -90 dB 빈 소리만 왔다
        c = self._cap("app", "ms-teams.exe")
        self.assertEqual(c.inner.kind, "장치")
        self.assertEqual(c.inner.args[0], "{cable}")
        self.assertIn("CABLE Input", c.device_name)
        self.assertFalse(c.excludes_self)  # 장치 소리 전체라 녹음 재생 소리도 들어온다 → 재생 때 잠시 막는다
        self.assertEqual(c._device, "{cable}")

    def test_other_apps_still_use_process_capture(self):
        c = self._cap("app", "zoom.exe")
        self.assertEqual(c.inner.kind, "프로세스")
        self.assertTrue(c.excludes_self)

    def test_whole_pc_mode_takes_teams_device_while_teams_runs(self):
        # 새 Teams 는 앱 단위 방식(EXCLUDE)에 소리가 안 잡혀, Teams 가 소리 내는 장치를 통째로 받고 따라간다
        c = self._cap("system", "")
        self.assertEqual(c.inner.kind, "장치")
        self.assertEqual(c._follow_pid, 500)
        self.assertEqual(c._device, "{cable}")
        del self.running["ms-teams.exe"]
        c = self._cap("system", "")
        self.assertEqual(c.inner.kind, "프로세스")
        self.assertTrue(c.excludes_self)

    def test_follows_teams_to_another_device(self):
        c = self._cap("app", "ms-teams.exe")
        c._pid = 500
        self.device = ("{speaker}", "스피커")
        c._switch()
        self.assertEqual(c._device, "{speaker}")
        self.assertIn("스피커", c.device_name)




class SpeakerTagHallucinationTest(unittest.TestCase):
    """12-08 Teams 회의에서 나온 지어낸 화자 이름표 ('VLADIMIR …', 번역에 '블라디미르 …' 로 따라감)."""

    def test_made_up_speaker_tags_are_removed(self):
        from app.stt import caps_gibberish, seeded_by_hint, strip_speaker_tag

        self.assertEqual(strip_speaker_tag("VLADIMIR GORGESEN, MD, Thank you."), "Thank you.")
        self.assertEqual(strip_speaker_tag("VLADIMIR GORGESON, Ph.D.: That's what I got from the comments."),
                         "That's what I got from the comments.")
        self.assertEqual(strip_speaker_tag("VLADIMIR GARCIA, You mean recently?"), "You mean recently?")
        self.assertEqual(strip_speaker_tag("VLADIMIR GLAZERWALTZOVIC."), "")
        # 진짜 말은 그대로: 약어 하나, 보통 문장, 고유명사가 든 문장
        self.assertEqual(strip_speaker_tag("VLA, the model we use, runs at 10 Hz."),
                         "VLA, the model we use, runs at 10 Hz.")
        self.assertEqual(strip_speaker_tag("OK, so let's start."), "OK, so let's start.")
        self.assertEqual(strip_speaker_tag("We tested it on CARLA and Bench2Drive."),
                         "We tested it on CARLA and Bench2Drive.")
        self.assertTrue(caps_gibberish("VLADIMIR GLAZERJANI, PROSECKER, RANGANI, PROSECKER, RANGANI, PROSECKER"))
        self.assertFalse(caps_gibberish("We compared CARLA, LIDAR and NUSCENES results today with the team", 
                                        {"CARLA", "LIDAR"}))
        self.assertTrue(seeded_by_hint("VLADIMIR said so", "Glossary: VLA, SimLingo, LinkVLA, CARLA"))
        self.assertFalse(seeded_by_hint("The VLA model works", "Glossary: VLA, SimLingo, LinkVLA, CARLA"))


class SummaryTimestampTest(unittest.TestCase):
    def test_parenthesised_times_become_clickable(self):
        from app.summarizer import clean_summary

        out = clean_summary("### 주요 내용\n- **협력 주행**: 공유 지도 (00:55, 01:50)\n- 요점 (00:08)\n"
                            "- 메모 연결 (메모: 00:26)")
        self.assertIn("[00:55]", out)
        self.assertIn("[00:08]", out)
        self.assertIn("(메모: 00:26)", out)  # 시각만 든 괄호가 아니면 그대로
        self.assertNotIn("<요약>", clean_summary("<요약>\n### 핵심 요약\n회의 내용이다.\n</요약>"))


class TitleTest(unittest.TestCase):
    def test_clean_title(self):
        from app.summarizer import clean_title

        self.assertEqual(clean_title('제목: "라이다 전처리 지연 줄이기".\n설명은 없습니다'), "라이다 전처리 지연 줄이기")
        self.assertEqual(clean_title("### 협력 주행 공유 지도"), "협력 주행 공유 지도")
        self.assertEqual(clean_title(""), "")
        self.assertTrue(clean_title("가" * 50).endswith("…"))


if __name__ == "__main__":
    unittest.main()
