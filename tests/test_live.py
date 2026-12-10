"""Gemini Live (app/cloud_live.py) 시험: 실제 서버 없이.

- 짝 맞추기(LiveAligner): 2026-12-10 실제 Live Translate 가 보낸 조각의 시각표를 그대로 다시 흘려 본다.
- 엔진(LiveEngine): 가짜 Live 연결로 소리 보내기, 조용할 때 멈추기, 이어 붙여 다시 연결하기, 이 PC 엔진으로 바꾸기.
- 파이프라인: Live 를 켜면 이 PC 의 모델을 올리지 않고 소리를 Live 로 보낸다.

  python -m unittest tests.test_live -v
"""
from __future__ import annotations

import asyncio
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import cloud_live  # noqa: E402
from app.cloud_live import LiveAligner, LiveEngine  # noqa: E402
from app.config import Config  # noqa: E402
from app.pipeline import Events, Pipeline  # noqa: E402
from app.vad import IdAllocator  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Recorder:
    """파이프라인 이벤트를 기록하고, 화면처럼 줄(원문, 번역)을 맞춰 둔다."""

    def __init__(self):
        self.log = []
        self.rows: dict[int, dict] = {}

    def events(self) -> Events:
        return Events(partial=self.partial, final=self.final, translation=self.translation, merged=self.merged)

    def partial(self, i, text, ts, sp):
        self.log.append(("partial", i, text))

    def final(self, i, text, lang, t0, t1, sp, will, person):
        self.log.append(("final", i, text, lang, will))
        if text:
            self.rows[i] = {"src": text, "tr": "", "done": not will, "lang": lang}
        else:
            self.rows.pop(i, None)

    def translation(self, i, text, done):
        self.log.append(("translation", i, text, done))
        row = self.rows.setdefault(i, {"src": "", "tr": "", "done": False, "lang": ""})
        row["tr"], row["done"] = text, done

    def merged(self, ids, into):
        self.log.append(("merged", list(ids), into))
        olds = [self.rows.pop(i) for i in ids if i in self.rows]
        row = self.rows[into]
        row["src"] = " ".join([r["src"] for r in olds] + [row["src"]])

    def table(self):
        return [(r["src"], r["tr"], r["done"]) for _, r in sorted(self.rows.items())]


def replay(aligner: LiveAligner, clock: Clock, script, until: float) -> None:
    """(시각, "IN"/"OUT", 조각) 시각표대로 흘리고, 사이사이 0.1초마다 tick."""
    script = sorted(script, key=lambda x: x[0])
    k = 0
    t = 0.0
    while t <= until:
        clock.t = t
        while k < len(script) and script[k][0] <= t + 1e-9:
            _, kind, text = script[k]
            (aligner.on_in if kind == "IN" else aligner.on_out)(text)
            k += 1
        aligner.tick()
        t = round(t + 0.05, 2)


def make_aligner(rec: Recorder, clock: Clock, speaker="other", translate=None, src="en") -> LiveAligner:
    rule = translate or (lambda text, lang: not (text and lang == "ko"))
    return LiveAligner(speaker, rec.events(), IdAllocator(step=2), clock, rule, src_lang=src, now=clock)


# 2026-12-10 실제 gemini-4-live-translate 응답 (SAPI 영어 음성, 실시간으로 보냄)
TIMELINE_EN = [
    (1.50, "IN", "So, the main"), (1.87, "OUT", "그래서"), (2.55, "IN", " bottleneck right now is"),
    (3.06, "OUT", " 지금 가장"), (3.65, "IN", " the latency between the"), (4.06, "OUT", " 큰 병목 현상은"),
    (4.67, "IN", " perception module"), (5.07, "OUT", " 인식"), (5.77, "IN", " and the planner."),
    (6.06, "OUT", " 모듈과 플래너"), (6.79, "IN", " We"), (7.33, "OUT", " 사이의 지연"),
    (7.84, "IN", " tried running the lidar"), (8.31, "OUT", " 시간입니다."), (8.96, "IN", " point cloud through the"),
    (9.31, "OUT", " 라이다"), (10.00, "IN", " new backbone."), (10.32, "OUT", " 포인트 클라우드를"),
    (11.07, "IN", " But the recall"), (11.56, "OUT", " 새로운 백본을"), (12.10, "IN", " dropped by about"),
    (12.57, "OUT", " 통해 실행해"), (13.17, "IN", " 3%."), (13.56, "OUT", " 보았지만"), (14.26, "IN", " Can we"),
    (14.86, "OUT", " 재현율이 약"), (15.37, "IN", " push the deadline for the"), (15.81, "OUT", " 3% 떨어졌습니다."),
    (16.38, "IN", " field test to the end"), (16.81, "OUT", " 현장"), (17.43, "IN", " of next month?"),
    (17.83, "OUT", " 테스트 마감일을"), (19.06, "OUT", " 다음 달 말까지"), (20.09, "OUT", " 미룰 수 있을까요?"),
]
# 영어, 쉼, 한국어(번역 없음), 쉼, 짧은 영어 문장들
TIMELINE_MIXED = [
    (1.50, "IN", "Thanks everyone"), (1.86, "OUT", "모두"), (2.55, "IN", " for joining."), (3.05, "OUT", " 참여해 주셔서"),
    (3.61, "IN", " Today we"), (4.05, "OUT", " 감사합니다."), (4.72, "IN", " will review the planner"),
    (5.07, "OUT", " 오늘은"), (5.78, "IN", " results and then talk"), (6.05, "OUT", " 플래너 결과를"),
    (6.84, "IN", " about the data"), (7.30, "OUT", " 검토하고"), (7.90, "IN", " pipeline."),
    (8.31, "OUT", " 데이터 파이프라인에"), (9.30, "OUT", " 대해 이야기하겠습니다."),
    (12.19, "IN", " 이번 회의"), (13.25, "IN", " 자료는"), (14.38, "IN", " 한국어로 정리해서"), (15.40, "IN", " 보내"),
    (16.50, "IN", " 드리겠습니다."),
    (20.87, "IN", " Okay."), (21.31, "OUT", " 네."), (21.92, "IN", " One more thing."), (22.30, "OUT", " 한 가지"),
    (22.99, "IN", " The"), (23.30, "OUT", " 더요."), (24.08, "IN", " sensor"), (24.56, "OUT", " 센서"),
    (25.19, "IN", " calibration failed twice"), (25.55, "OUT", " 보정이"), (26.34, "IN", " yesterday, so"),
    (26.80, "OUT", " 어제 두 번"), (27.37, "IN", " we need a new"), (27.80, "OUT", " 실패해서"),
    (28.48, "IN", " procedure before Friday."), (28.81, "OUT", " 금요일"), (30.05, "OUT", " 전에 새로운"),
    (31.06, "OUT", " 절차가 필요합니다."),
]


class AlignerTest(unittest.TestCase):
    def test_real_timeline_pairs_sentences(self):
        rec, clock = Recorder(), Clock()
        a = make_aligner(rec, clock)
        replay(a, clock, TIMELINE_EN, 30)
        self.assertEqual(rec.table(), [
            ("So, the main bottleneck right now is the latency between the perception module and the planner.",
             "그래서 지금 가장 큰 병목 현상은 인식 모듈과 플래너 사이의 지연 시간입니다.", True),
            # 통역이 두 문장을 한 문장으로 옮겼다: 두 원문을 한 줄로 합쳐 그 번역을 붙인다 (한 줄씩 밀리지 않게)
            ("We tried running the lidar point cloud through the new backbone. But the recall dropped by about 3%.",
             "라이다 포인트 클라우드를 새로운 백본을 통해 실행해 보았지만 재현율이 약 3% 떨어졌습니다.", True),
            ("Can we push the deadline for the field test to the end of next month?",
             "현장 테스트 마감일을 다음 달 말까지 미룰 수 있을까요?", True),
        ])
        self.assertTrue(a.idle())
        merges = [e for e in rec.log if e[0] == "merged"]
        self.assertEqual(len(merges), 1)

    def test_drafts_show_on_the_sentence_being_translated(self):
        rec, clock = Recorder(), Clock()
        a = make_aligner(rec, clock)
        replay(a, clock, TIMELINE_EN, 10.5)
        first_id = min(rec.rows)
        drafts = [e for e in rec.log if e[0] == "translation" and not e[3]]
        self.assertEqual(drafts[0][1:3], (first_id, "그래서"))  # 문장이 끝나기 전에도 번역이 보인다
        # '라이다 …' 는 두 번째 문장(지금 말하는 문장) 줄에 임시로
        self.assertTrue(any(e[1] == first_id + 2 and e[2].startswith("라이다") for e in drafts))

    def test_korean_speech_and_short_sentences(self):
        rec, clock = Recorder(), Clock()
        a = make_aligner(rec, clock)
        replay(a, clock, TIMELINE_MIXED, 40)
        self.assertEqual(rec.table(), [
            ("Thanks everyone for joining.", "모두 참여해 주셔서 감사합니다.", True),
            ("Today we will review the planner results and then talk about the data pipeline.",
             "오늘은 플래너 결과를 검토하고 데이터 파이프라인에 대해 이야기하겠습니다.", True),
            ("이번 회의 자료는 한국어로 정리해서 보내 드리겠습니다.", "", True),  # 한국어: 번역하지 않음
            ("Okay.", "네.", True),
            ("One more thing.", "한 가지 더요.", True),
            ("The sensor calibration failed twice yesterday, so we need a new procedure before Friday.",
             "센서 보정이 어제 두 번 실패해서 금요일 전에 새로운 절차가 필요합니다.", True),
        ])
        ko = [e for e in rec.log if e[0] == "final" and e[3] == "ko"]
        self.assertEqual(len(ko), 1)
        self.assertFalse(ko[0][4])  # 번역 예정 아님

    def test_skipped_sentence_does_not_shift_translations(self):
        """통역이 'Okay.' 를 건너뛰고 다음 문장을 옮기면, 그 번역은 다음 문장 줄에 붙는다."""
        rec, clock = Recorder(), Clock()
        a = make_aligner(rec, clock)
        replay(a, clock, [(1.0, "IN", "Okay."), (2.0, "IN", " Let's start the"), (2.4, "OUT", "회의를"),
                          (3.0, "OUT", " 시작합시다."), (3.2, "IN", " meeting now.")], 12)
        self.assertEqual(rec.table(), [("Okay.", "", True),
                                       ("Let's start the meeting now.", "회의를 시작합시다.", True)])

    def test_one_sentence_translated_as_two(self):
        rec, clock = Recorder(), Clock()
        a = make_aligner(rec, clock)
        replay(a, clock, [(1.0, "IN", "We missed the deadline,"), (1.4, "OUT", "마감을 놓쳤습니다."),
                          (2.0, "IN", " so we will ship next week."), (2.4, "OUT", " 그래서 다음 주에 내보냅니다.")], 12)
        self.assertEqual(rec.table(), [("We missed the deadline, so we will ship next week.",
                                        "마감을 놓쳤습니다. 그래서 다음 주에 내보냅니다.", True)])

    def test_sentence_without_punctuation_ends_on_silence(self):
        rec, clock = Recorder(), Clock()
        a = make_aligner(rec, clock)
        replay(a, clock, [(1.0, "IN", "and then the planner"), (1.4, "OUT", "그리고 플래너")], 12)
        self.assertEqual(rec.table(), [("and then the planner", "그리고 플래너", True)])

    def test_no_translation_for_mic_when_off(self):
        rec, clock = Recorder(), Clock()
        a = make_aligner(rec, clock, speaker="me", translate=lambda text, lang: False)
        replay(a, clock, [(1.0, "IN", "I agree."), (1.4, "OUT", "동의합니다.")], 6)
        self.assertEqual(rec.table(), [("I agree.", "", True)])
        self.assertFalse([e for e in rec.log if e[0] == "translation"])

    def test_echo_from_speaker_is_dropped(self):
        rec, clock = Recorder(), Clock()
        a = make_aligner(rec, clock, speaker="me")
        a.is_echo = lambda text, t: "planner" in text
        replay(a, clock, [(1.0, "IN", "The planner is late."), (2.5, "IN", " I see.")], 8)
        self.assertEqual([r[0] for r in rec.table()], ["I see."])

    def test_finish_wraps_up(self):
        rec, clock = Recorder(), Clock()
        a = make_aligner(rec, clock)
        replay(a, clock, [(1.0, "IN", "Hello there."), (1.2, "IN", " How are"), (1.5, "OUT", "안녕하세요")], 1.6)
        a.finish()
        self.assertTrue(a.idle())
        self.assertTrue(all(r[2] for r in rec.table()))


# ====================================================================== 가짜 Live 연결
class FakeSession:
    def __init__(self, server, n):
        self.server, self.n = server, n
        self.msgs: asyncio.Queue = asyncio.Queue()
        self.audio = 0
        self.ends = 0

    async def send_realtime_input(self, audio=None, audio_stream_end=None):
        if audio_stream_end:
            self.ends += 1
            return
        self.audio += 1
        self.server.audio += 1
        if self.audio == 3:  # 소리가 들어오면 원문, 번역, 이어 붙이기 표를 보낸다
            for m in self.server.script(self.n):
                await self.msgs.put(m)

    async def receive(self):
        while True:
            m = await self.msgs.get()
            if m == "close":
                raise RuntimeError("1011 connection closed")
            yield m


def _msg(i=None, o=None, handle=None, go_away=False):
    sc = None
    if i or o:
        sc = types.SimpleNamespace(input_transcription=types.SimpleNamespace(text=i) if i else None,
                                   output_transcription=types.SimpleNamespace(text=o) if o else None)
    upd = types.SimpleNamespace(resumable=True, new_handle=handle) if handle else None
    return types.SimpleNamespace(server_content=sc, session_resumption_update=upd,
                                 go_away=types.SimpleNamespace(time_left="1s") if go_away else None)


class FakeServer:
    def __init__(self, fail_times=0, go_away=True):
        self.handles = []
        self.sessions = []
        self.audio = 0
        self.fail_times = fail_times
        self.go_away = go_away

    def script(self, n):
        if n == 0:
            return [_msg(i="Hello everyone."), _msg(o="여러분 안녕하세요."), _msg(handle="h1")] + \
                ([_msg(go_away=True)] if self.go_away else [])
        return [_msg(i=" Second part."), _msg(o=" 두 번째입니다.")]

    def client(self):
        server = self

        class Conn:
            def __init__(self, model, config):
                self.config = config

            async def __aenter__(self):
                if server.fail_times:
                    server.fail_times -= 1
                    raise RuntimeError("1007 API key not valid")
                server.handles.append(self.config.session_resumption.handle)
                s = FakeSession(server, len(server.sessions))
                server.sessions.append(s)
                return s

            async def __aexit__(self, *a):
                return False

        return types.SimpleNamespace(aio=types.SimpleNamespace(live=types.SimpleNamespace(
            connect=lambda model, config: Conn(model, config))))


def _engine(server, rec, cfg=None, **kw):
    cfg = cfg or Config()
    with mock.patch("app.cloud.get_key", return_value="AIza-test"):
        eng = LiveEngine(cfg, rec.events(), IdAllocator(step=2), **kw)
    eng.client = server.client()
    return eng


def _wait(cond, timeout=8.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.patches = [mock.patch.object(cloud_live, n, v) for n, v in (
            ("SRC_IDLE_S", 0.3), ("TR_IDLE_S", 0.3), ("AWAIT_IDLE_S", 0.5), ("SETTLE_S", 0.2),
            ("BACKOFF_S", 0.01), ("FAIL_SPAN_S", 0.0), ("GATE_HOLD_S", 0.3))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_streams_reconnects_with_handle_and_goes_idle(self):
        server, rec = FakeServer(), Recorder()
        eng = _engine(server, rec)
        try:
            loud = np.full(1600, 0.1, np.float32)
            t = 0.0
            for _ in range(10):  # 1초 말소리
                t += 0.1
                eng.feed("other", loud, t)
            self.assertTrue(_wait(lambda: rec.table() and rec.table()[0][2]))
            self.assertEqual(rec.table()[0][:2], ("Hello everyone.", "여러분 안녕하세요."))
            # go_away 를 받았다: 다음 소리에서 이어 붙이기 표(h1)로 다시 연결
            for _ in range(10):
                t += 0.1
                eng.feed("other", loud, t)
            self.assertTrue(_wait(lambda: len(server.sessions) >= 2))
            self.assertEqual(server.handles[:2], [None, "h1"])
            self.assertTrue(_wait(lambda: len(rec.table()) == 2 and rec.table()[1][2]))
            self.assertEqual(rec.table()[1][:2], ("Second part.", "두 번째입니다."))
            eng.flush("other")
            self.assertTrue(_wait(eng.idle))
        finally:
            eng.close()

    def test_silence_is_not_sent(self):
        server, rec = FakeServer(go_away=False), Recorder()
        eng = _engine(server, rec)
        try:
            quiet = np.zeros(1600, np.float32)
            for k in range(30):
                eng.feed("other", quiet, 0.1 * (k + 1))
            time.sleep(0.2)
            self.assertEqual(server.audio, 0)  # 조용한 3초: 연결도 하지 않는다
            self.assertEqual(server.sessions, [])
            loud = np.full(1600, 0.1, np.float32)
            eng.feed("other", loud, 3.1)
            self.assertTrue(_wait(lambda: server.audio >= 6))  # 바로 앞 0.5초(5조각)도 함께
            for k in range(10):  # 다시 조용함: 잠시 뒤 보내기를 멈추고 '소리 끝' 을 알린다
                eng.feed("other", quiet, 3.2 + 0.1 * k)
            self.assertTrue(_wait(lambda: server.sessions and server.sessions[0].ends == 1))
        finally:
            eng.close()

    def test_input_that_stops_is_drained_with_silence(self):
        """파일이 끝나 소리가 더 오지 않으면, 조용한 소리를 보내 남은 번역을 마저 받는다."""
        server, rec = FakeServer(go_away=False), Recorder()
        server.script = lambda n: [_msg(i="Can we push the deadline?"), _msg(o="마감을")]
        p = mock.patch.object(cloud_live, "TR_IDLE_S", 1.5)  # 실제(2.5초)처럼 입력 멈춤(0.8초)보다 길게
        p.start()
        self.addCleanup(p.stop)
        eng = _engine(server, rec)
        try:
            loud = np.full(1600, 0.1, np.float32)
            for k in range(5):
                eng.feed("other", loud, 0.1 * (k + 1))
            self.assertTrue(_wait(lambda: server.audio >= 5))
            sent = server.audio
            # 소리가 끊겼다 (feed 없음): 조용한 소리를 이어 보낸다
            self.assertTrue(_wait(lambda: server.audio > sent + 3, timeout=3))
            sess = server.sessions[0]
            sess.msgs.put_nowait(_msg(o=" 미룰 수 있을까요?"))
            self.assertTrue(_wait(lambda: rec.table() and rec.table()[0][2]))
            self.assertEqual(rec.table()[0][:2], ("Can we push the deadline?", "마감을 미룰 수 있을까요?"))
            self.assertTrue(_wait(lambda: sess.ends == 1))
        finally:
            eng.close()

    def test_falls_back_after_repeated_failures(self):
        server, rec = FakeServer(fail_times=99), Recorder()
        failed = threading.Event()
        eng = _engine(server, rec, on_fail=lambda msg: failed.set())
        try:
            eng.feed("other", np.full(1600, 0.1, np.float32), 0.1)
            self.assertTrue(failed.wait(5))
            self.assertTrue(eng.failed)
            self.assertTrue(eng.idle())
        finally:
            eng.close()

    def test_instruction_has_extra_prompt_and_glossary_only_when_on(self):
        from app.glossary import Glossary

        server, rec = FakeServer(), Recorder()
        cfg = Config()
        cfg.mt_extra_prompt = "자율주행 연구실 회의"
        g = Glossary(enabled=False)
        g.terms = [types.SimpleNamespace(source="SimLingo", target="")]
        eng = _engine(server, rec, cfg=cfg, glossary=g)
        try:
            self.assertIn("자율주행 연구실 회의", eng.instruction())
            self.assertNotIn("SimLingo", eng.instruction())
            g.enabled = True
            self.assertIn("SimLingo", eng.instruction())
            conf = eng.config("h9")
            self.assertEqual(conf.translation_config.target_language_code, "ko")
            self.assertEqual(conf.session_resumption.handle, "h9")
        finally:
            eng.close()


class PipelineLiveTest(unittest.TestCase):
    def test_live_mode_skips_local_models_and_routes_audio(self):
        cfg = Config()
        cfg.cloud_live = True
        fake = mock.Mock()
        fake.idle.return_value = False
        with mock.patch("app.cloud_live.LiveEngine", return_value=fake):
            pipe = Pipeline(cfg, Events())
            pipe.load_models()
        self.assertIs(pipe.live, fake)
        self.assertIsNone(pipe.stt)  # 이 PC 의 Whisper, 번역 모델은 올리지 않는다
        self.assertIsNone(pipe.translator)
        fake.check.assert_called_once()
        audio = np.zeros(800, np.float32)
        pipe.feeder("other")(audio, 0.05)
        fake.feed.assert_called_once()
        self.assertTrue(pipe._audio_q.empty())  # 이 PC 의 문장 나누기로는 보내지 않는다
        self.assertFalse(pipe._idle())  # Live 가 아직 바쁘다
        fake.idle.return_value = True
        self.assertTrue(pipe._idle())
        pipe.detach_source("other")
        fake.flush.assert_called_with("other")
        pipe.reset_session()
        fake.reset.assert_called_once()

    def test_falls_back_to_local_when_live_cannot_connect(self):
        cfg = Config()
        cfg.cloud_live = True
        errors = []
        fake = mock.Mock()
        fake.check.side_effect = RuntimeError("1007 API key not valid")
        with mock.patch("app.cloud_live.LiveEngine", return_value=fake), \
                mock.patch.object(Pipeline, "_load_local") as local:
            pipe = Pipeline(cfg, Events(error=errors.append))
            pipe.load_models()
        local.assert_called_once()
        self.assertIsNone(pipe.live)
        self.assertTrue(pipe.live_fell_back)
        fake.close.assert_called_once()
        self.assertIn("Gemini Live", errors[0])

    def test_failure_while_recording_switches_to_local(self):
        cfg = Config()
        cfg.cloud_live = True
        fake = mock.Mock()
        with mock.patch("app.cloud_live.LiveEngine", return_value=fake):
            pipe = Pipeline(cfg, Events())
            pipe.load_models()
        with mock.patch.object(Pipeline, "_load_local") as local:
            pipe._live_failed("끊김")
        self.assertIsNone(pipe.live)
        local.assert_called_once()
        audio = np.zeros(800, np.float32)
        pipe.feeder("other")(audio, 0.05)
        self.assertFalse(pipe._audio_q.empty())  # 이제 이 PC 의 엔진으로


if __name__ == "__main__":
    unittest.main()
