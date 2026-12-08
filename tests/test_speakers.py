"""사람(화자) 구분: 묶기 · 문장 안에서 나누기 · 파이프라인 · 기록·내보내기 · 자막 이름표.

진짜 목소리 모델 없이 가짜 목소리 벡터로 확인한다 (256차원 무작위 벡터는 서로 거의 직교: 다른 사람).

  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Config  # noqa: E402
from app.pipeline import Events, Pipeline, _MTJob  # noqa: E402
from app.session import Session, person_color, person_label  # noqa: E402
from app.speakers import (  # noqa: E402
    HOP_SAMPLES, SAMPLE_RATE, WIN_SAMPLES, Diarizer, SpeakerTracker, find_change,
)
from app.stt import STTResult  # noqa: E402
from app.vad import IdAllocator, Segment  # noqa: E402


def voice(k: int) -> np.ndarray:
    """사람 k 의 목소리 (단위 벡터)."""
    v = np.random.default_rng(100 + k).normal(size=256)
    return v / np.linalg.norm(v)


def near(v: np.ndarray, seed: int = 1, noise: float = 0.3) -> np.ndarray:
    """같은 사람의 다른 문장 (유사도 0.95 안팎)."""
    w = v + np.random.default_rng(seed).normal(size=v.size) * noise / np.sqrt(v.size)
    return w / np.linalg.norm(w)


def speech(*parts: tuple[int, float]) -> np.ndarray:
    """(사람, 초) … 를 이어 붙인 가짜 소리: 샘플 값이 곧 사람 번호."""
    return np.concatenate([np.full(int(sec * SAMPLE_RATE), float(k), np.float32) for k, sec in parts])


class FakeEmbedder:
    """창 가운데 샘플 값을 그 창의 목소리(사람)로 본다."""

    def windows(self, audio, hop=HOP_SAMPLES):
        audio = np.asarray(audio)
        if audio.size < WIN_SAMPLES:
            starts = [0]
        else:
            starts = list(range(0, audio.size - WIN_SAMPLES + 1, hop))
            if starts[-1] + WIN_SAMPLES < audio.size - hop // 2:
                starts.append(audio.size - WIN_SAMPLES)
        mid = [min(s + WIN_SAMPLES // 2, audio.size - 1) for s in starts]
        return starts, np.stack([near(voice(int(round(float(audio[m])))), seed=s) for m, s in zip(mid, starts)])


class TrackerTest(unittest.TestCase):
    def test_same_voice_same_number_and_short_sentences_stay_with_previous(self):
        t = SpeakerTracker()
        self.assertEqual(t.assign(voice(1), 3.0), 1)
        self.assertEqual(t.assign(voice(2), 3.0), 2)
        self.assertEqual(t.assign(near(voice(1), seed=2), 2.0), 1)
        self.assertEqual(t.assign(None, 0.4), 1)  # 너무 짧아 목소리를 모름: 바로 앞 사람
        self.assertEqual(t.assign(voice(3), 1.0), 1)  # 짧은데 처음 듣는 목소리: 새 사람을 만들지 않는다
        self.assertEqual(t.assign(voice(3), 2.5), 3)
        self.assertEqual(t.assign(near(voice(2), seed=5), 1.0), 2)
        self.assertEqual(len(t.people), 3)

    def test_forgets_idle_people_but_never_reuses_numbers(self):
        t = SpeakerTracker(max_people=3)
        for k in (1, 2, 3):
            t.assign(voice(k), 3.0)
        for i in range(25):  # 1 만 계속 말하고 2, 3 은 조용
            t.assign(near(voice(1), seed=i), 2.0)
        self.assertEqual(t.assign(voice(4), 3.0), 4)  # 새 사람은 새 번호 ('화자 2' 를 돌려쓰지 않는다)
        nums = sorted(p.num for p in t.people)
        self.assertEqual(len(nums), 3)
        self.assertIn(1, nums)  # 많이 말한 사람은 잊지 않는다
        self.assertIn(4, nums)

    def test_room_mic_makes_new_people_sparingly(self):
        # 노트북 마이크 (카페): 같은 사람끼리도 0.3~0.5 로 흐리다. 기준 0.45 아래라고 바로 새 사람을 만들지 않는다
        v1 = voice(1)
        u = voice(2) - float(voice(2) @ v1) * v1
        blurred = 0.38 * v1 + np.sqrt(1 - 0.38 ** 2) * u / np.linalg.norm(u)  # 사람 1 과 유사도 0.38
        plain = SpeakerTracker()
        plain.assign(v1, 3.0)
        self.assertEqual(plain.assign(blurred, 3.0), 2)  # PC 소리: 지금처럼 새 사람
        room = SpeakerTracker(new_gap=0.15, min_new_s=2.5)
        self.assertEqual(room.assign(v1, 3.0), 1)
        self.assertEqual(room.assign(blurred, 3.0), 1)  # 가장 닮은 사람으로
        self.assertEqual(room.assign(voice(3), 2.0), 1)  # 확실히 다른 목소리라도 짧으면 (2.5초 미만)
        self.assertEqual(room.assign(voice(3), 3.0), 2)
        self.assertEqual(len(room.people), 2)

    def test_find_change_between_two_voices(self):
        n = 8 * SAMPLE_RATE
        starts = list(range(0, n - WIN_SAMPLES + 1, HOP_SAMPLES))
        mid = n // 2
        embs = np.stack([near(voice(1) if s + WIN_SAMPLES // 2 < mid else voice(2), seed=i)
                         for i, s in enumerate(starts)])
        c, sim = find_change(starts, embs, WIN_SAMPLES, n, int(1.5 * SAMPLE_RATE))
        self.assertLess(abs(c - mid), SAMPLE_RATE)
        self.assertLess(sim, 0.25)
        same = np.stack([near(voice(1), seed=i) for i in range(len(starts))])
        self.assertIsNone(find_change(starts, same, WIN_SAMPLES, n, int(1.5 * SAMPLE_RATE)))


class DiarizerTest(unittest.TestCase):
    def test_splits_sentence_when_known_people_take_turns(self):
        d = Diarizer(FakeEmbedder())
        self.assertEqual(d.process("other", speech((1, 3))), [(3 * SAMPLE_RATE, 1)])
        self.assertEqual(d.process("other", speech((2, 3))), [(3 * SAMPLE_RATE, 2)])
        parts = d.process("other", speech((1, 4), (2, 4)))  # 쉬지 않고 말을 주고받음
        self.assertEqual([p for _, p in parts], [1, 2])
        self.assertLess(abs(parts[0][0] - 4 * SAMPLE_RATE), 0.6 * SAMPLE_RATE)
        self.assertEqual(parts[-1][0], 8 * SAMPLE_RATE)

    def test_short_new_voice_not_split_and_numbers_shared_across_inputs(self):
        d = Diarizer(FakeEmbedder())
        d.process("other", speech((1, 3)))
        # 끝에 처음 듣는 목소리 2초 (웃음·흉내일 수 있음): 나누지 않고 하던 사람으로
        self.assertEqual(d.process("other", speech((1, 4), (3, 2))), [(6 * SAMPLE_RATE, 1)])
        self.assertEqual(d.process("room", speech((5, 3))), [(3 * SAMPLE_RATE, 2)])  # 입력이 달라도 번호는 이어서
        self.assertEqual(d.count(), 2)
        d.configure(match=0.6, max_people=4)
        self.assertEqual((d.trackers["other"].match, d.trackers["room"].max_people), (0.6, 4))
        d.reset()  # 새 기록은 '화자 1' 부터
        self.assertEqual(d.process("other", speech((2, 3))), [(3 * SAMPLE_RATE, 1)])

    def test_empty_sentence_undoes_its_person(self):
        d = Diarizer(FakeEmbedder())
        d.process("room", speech((1, 3)))
        self.assertEqual(d.process("room", speech((4, 3))), [(3 * SAMPLE_RATE, 2)])
        d.discard("room", 2)  # 받아 적어 보니 잡음: '화자 2' 는 없던 일
        self.assertEqual((d.count(), len(d.trackers["room"].people), d.trackers["room"].last), (1, 1, 1))
        self.assertEqual(d.process("room", speech((5, 3))), [(3 * SAMPLE_RATE, 2)])  # 번호 2 를 다시 쓴다
        p1 = d.trackers["room"].people[0]
        n = len(p1.recent)
        d.process("room", speech((1, 3)))
        self.assertEqual(len(p1.recent), n + 1)
        d.discard("room", 1)  # 아는 사람에게 보탠 잡음 목소리도 뺀다
        self.assertEqual(len(p1.recent), n)
        d.discard("room", 9)  # 엉뚱한 번호는 무시
        d.discard("other", 1)
        self.assertEqual(d.count(), 2)

    def test_id_allocator_keeps_room_for_split(self):
        a = IdAllocator(step=2)
        self.assertEqual(a.peek(), 1)
        self.assertEqual((a(), a()), (1, 3))
        self.assertEqual(a.peek(), 5)
        self.assertEqual(IdAllocator().peek(), 1)


class FakeSTT:
    def __init__(self, script):
        self.script = script  # 첫 샘플 값(seg_id) -> 글

    def transcribe(self, audio, context=""):
        return STTResult(self.script[int(audio[0])], "en", 0.01)

    def set_language(self, code):
        pass


class FakeTranslator:
    def __init__(self):
        self.jobs: list[str] = []

    def translate(self, text, context=(), on_partial=None, abort=None):
        self.jobs.append(text)
        return f"KO({text})", 0.01


class FakeDiarizer:
    def __init__(self, plan):
        self.plan = plan  # seg_id -> [(끝 샘플, 사람)]
        self.calls: list[str] = []
        self.discarded: list[tuple[str, int]] = []

    def process(self, source, audio):
        self.calls.append(source)
        return self.plan.get(int(audio[0]), [(len(audio), 1)])

    def discard(self, source, person):
        self.discarded.append((source, person))

    def reset(self):
        pass


def seg(i: int, speaker: str = "other", audio=None) -> Segment:
    a = np.full(16000, float(i), np.float32) if audio is None else audio
    return Segment(i, a, float(i), float(i) + len(a) / 16000, True, speaker)


class PipelinePersonTest(unittest.TestCase):
    def make(self, script, plan):
        cfg = Config()
        cfg.diarize = True
        cfg.mt_live = False  # 문장 끝을 기다려 묶는 방식에서 사람별로 나뉘는지
        self.finals, self.translations, self.merged = {}, {}, []
        lock = threading.Lock()

        def on_final(i, t, lang, a, b, sp, will, person):
            with lock:
                self.finals[i] = (t, sp, person, round(a, 2), round(b, 2))

        def on_tr(i, t, done):
            if done:
                with lock:
                    self.translations[i] = t

        p = Pipeline(cfg, Events(final=on_final, translation=on_tr,
                                 merged=lambda ids, into: self.merged.append((list(ids), into))))
        p.stt = FakeSTT(script)
        p.translator = FakeTranslator()
        p.diarizer, p._diarizer_tried = FakeDiarizer(plan), True
        p.start_workers()
        self.addCleanup(p.stop)
        return p

    def run_segments(self, p, segs):
        for s in segs:
            p._on_segment(s)
            time.sleep(0.05)
        time.sleep(0.3)
        p.wait_idle(10)

    def test_other_persons_words_are_not_merged(self):
        p = self.make({1: "So the main idea", 3: "is that we need more data."},
                      {1: [(16000, 1)], 3: [(16000, 2)]})
        self.run_segments(p, [seg(1), seg(3)])
        self.assertEqual(p.translator.jobs, ["So the main idea…", "is that we need more data."])
        self.assertEqual(self.merged, [])
        self.assertEqual((self.finals[1][2], self.finals[3][2]), (1, 2))

    def test_same_person_still_merged(self):
        p = self.make({1: "So the main idea", 3: "is that we need more data."},
                      {1: [(16000, 1)], 3: [(16000, 1)]})
        self.run_segments(p, [seg(1), seg(3)])
        self.assertEqual(p.translator.jobs, ["So the main idea is that we need more data."])
        self.assertEqual(self.merged, [([1], 3)])

    def test_sentence_split_where_person_changes(self):
        audio = np.concatenate([np.full(8000, 5.0, np.float32), np.full(8000, 6.0, np.float32)])
        p = self.make({5: "Thanks for having me.", 6: "Of course, welcome to the show."},
                      {5: [(8000, 1), (16000, 2)]})
        self.run_segments(p, [seg(5, audio=audio)])
        self.assertEqual(self.finals[5], ("Thanks for having me.", "other", 1, 5.0, 5.5))
        self.assertEqual(self.finals[6], ("Of course, welcome to the show.", "other", 2, 5.5, 6.0))
        self.assertEqual(self.translations[5], "KO(Thanks for having me.)")
        self.assertEqual(self.translations[6], "KO(Of course, welcome to the show.)")

    def test_my_mic_is_not_diarized_but_room_mic_is(self):
        p = self.make({7: "I agree with that point completely, let's move on to the next one.",
                       9: "Could you share the slides with everyone in the room please?"}, {})
        self.run_segments(p, [seg(7, "me"), seg(9, "room")])
        self.assertEqual(self.finals[7][1:3], ("me", 0))
        self.assertEqual(self.finals[9][1:3], ("room", 1))
        self.assertEqual(p.diarizer.calls, ["room"])
        self.assertIn(9, self.translations)  # 대면 모드 말은 '내 말 번역' 설정과 상관없이 번역

    def test_room_background_is_dropped_before_diarizing(self):
        def room(i, amp):  # 첫 샘플은 문장 번호 (FakeSTT 용), 나머지는 소리 크기
            a = np.full(16000, amp, np.float32)
            a[0] = i
            return seg(i, "room", a)

        p = self.make({1: "처음 문장입니다.", 3: "둘째 문장이에요.", 5: "셋째 문장입니다.", 7: "감사합니다", 9: "넷째 문장."}, {})
        self.run_segments(p, [room(1, 0.1), room(3, 0.08), room(5, 0.1), room(7, 0.003), room(9, 0.05)])
        self.assertEqual(self.finals[7][:3], ("", "room", 0))  # -50 dB: 옆자리 소리 (받아 적지도 세지도 않음)
        self.assertEqual(self.finals[9][0], "넷째 문장.")  # -26 dB: 조금 먼 사람은 받는다
        self.assertEqual(p.diarizer.calls, ["room"] * 4)
        p.cfg.room_gate_db = 0  # 끄면 그대로
        p.stt.script[11] = "작은 소리"
        self.run_segments(p, [room(11, 0.003)])
        self.assertEqual(self.finals[11][0], "작은 소리")

    def test_empty_sentence_does_not_keep_its_person(self):
        p = self.make({1: "", 3: "정상 문장입니다."}, {1: [(16000, 3)], 3: [(16000, 1)]})
        self.run_segments(p, [seg(1, "room"), seg(3, "room")])
        self.assertEqual(p.diarizer.discarded, [("room", 3)])
        self.assertEqual(self.finals[1][2], 0)  # 빈 줄에는 사람 번호도 붙이지 않는다
        self.assertEqual(self.finals[3][2], 1)

    def test_backlog_merges_only_same_person(self):
        p = Pipeline(Config(), Events())
        p._mt_q.put(_MTJob([3], "b.", "other", person=2))
        self.assertEqual(p._take_backlog(_MTJob([1], "a.", "other", person=1)).text, "a.")
        p._mt_q.get_nowait()
        p._mt_q.put(_MTJob([3], "b.", "other", person=1))
        job = p._take_backlog(_MTJob([1], "a.", "other", person=1))
        self.assertEqual((job.text, job.seg_ids, job.person), ("a. b.", [1, 3], 1))


class SessionPersonTest(unittest.TestCase):
    def test_labels_rename_and_exports(self):
        with tempfile.TemporaryDirectory() as d:
            s = Session.new(root=Path(d))
            s.add_final(1, "Hello everyone.", "en", 1.0, 2.0, "other", 1)
            lines, _ = s.new_lines(0)
            self.assertTrue(lines[0].startswith("[00:01] 상대:"))  # 한 사람뿐이면 예전처럼 '상대'
            s.add_final(3, "Thanks for having me.", "en", 3.0, 4.0, "other", 2)
            s.add_final(5, "제 생각에는 좋습니다.", "ko", 5.0, 6.0, "me")
            self.assertEqual([s.who(e) for e in s.ordered_entries()], ["화자 1", "화자 2", "나"])
            self.assertEqual(s.people(), [(1, 1), (2, 1)])
            s.rename_speaker(2, "  김   교수 ")
            t = Session.load(s.folder)
            self.assertEqual(t.speaker_names, {"2": "김 교수"})
            self.assertEqual(t.entries[3].person, 2)
            self.assertEqual([t.who(e) for e in t.ordered_entries()], ["화자 1", "김 교수", "나"])
            lines, _ = t.new_lines(0)
            self.assertTrue(lines[1].startswith("[00:03] 김 교수: Thanks"))
            # 요약 모델에는 '화자 1' 같은 번호를 넘기지 않는다 (요약이 번호를 늘어놓았다): 이름 없는 사람은 '상대'
            self.assertTrue(lines[0].startswith("[00:01] 상대: Hello"))
            t.add_final(7, "네 좋습니다.", "ko", 8.0, 9.0, "room", 4)
            self.assertEqual(t.new_lines(3)[0], ["[00:08] 네 좋습니다."])  # 대면 모드는 이름이 없으면 비운다
            srt = t.export_srt().read_text(encoding="utf-8")
            self.assertIn("[화자 1] Hello everyone.", srt)
            self.assertIn("[김 교수] Thanks for having me.", srt)
            self.assertIn("[나] 제 생각에는", srt)
            md = t.export_markdown().read_text(encoding="utf-8")
            self.assertIn("## 참석자", md)
            self.assertIn("- 김 교수: 1문장", md)
            self.assertIn("**[00:03] 김 교수**", md)
            t.rename_speaker(2, "")
            self.assertEqual(Session.load(s.folder).speaker_names, {})

    def test_colors_and_labels(self):
        self.assertEqual(person_color(0), "#8a93a3")
        self.assertNotEqual(person_color(1), person_color(2))
        self.assertEqual(person_color(1), person_color(9))  # 8색을 돌려 쓴다
        self.assertEqual(person_label(3), "화자 3")
        self.assertEqual(person_label(3, {"3": "민수"}), "민수")


class OverlayLabelTest(unittest.TestCase):
    def test_label_shown_once_two_people_heard(self):
        from PySide6.QtWidgets import QApplication

        from app.overlay import CaptionOverlay

        app = QApplication.instance() or QApplication([])  # noqa: F841
        cfg = Config()
        ov = CaptionOverlay(cfg)
        self.addCleanup(ov.deleteLater)
        f, c = ov._fonts(), ov._colors()
        ov.on_final(1, "Hello.", "en", 0, 1, "other", False, 1)
        self.assertEqual(ov._blocks(ov.rows[1], f, c)[0][2], "Hello.")  # 한 사람뿐: 이름표 없음
        ov.on_final(3, "Hi there.", "en", 1, 2, "other", False, 2)
        self.assertEqual(ov._blocks(ov.rows[1], f, c)[0][2], "화자 1 · Hello.")
        ov.set_names({"2": "민수"})
        self.assertEqual(ov._blocks(ov.rows[3], f, c)[0][2], "민수 · Hi there.")
        ov.on_final(5, "제 생각에는", "ko", 2, 3, "me", False, 0)
        self.assertEqual(ov._blocks(ov.rows[5], f, c)[0][2], "나 · 제 생각에는")
        ov.resize(600, 200)
        for outline in (0, 2):  # 그리기 (테두리 있음/없음) 에서 오류가 나지 않는지
            cfg.overlay_outline = outline
            self.assertFalse(ov.grab().isNull())
        ov.clear()
        ov.on_final(7, "Again.", "en", 3, 4, "other", False, 1)
        self.assertEqual(ov._blocks(ov.rows[7], ov._fonts(), ov._colors())[0][2], "Again.")


if __name__ == "__main__":
    unittest.main()
