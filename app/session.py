"""회의 한 번(세션)의 기록: 인식, 번역 결과, 메모, 요약, 녹음.

세션마다 폴더 하나 (~/.npu-caption/sessions/20261205_093000/):
  meta.json          제목, 시작, 종료 시각, 입력 장치, 화자 이름 {"1": "김 교수"}
  transcript.jsonl   인식, 번역 결과 (추가만 하는 로그, 다시 읽으면 재구성)
  memo.json          메모 [{t, text}]  (t = 녹음 시작 기준 초)
  summary.md         최신 요약
  audio.wav          녹음 (16 kHz mono, 세션 시각과 1:1 로 맞춰 무음 구간도 채운다)
  notes.md           읽기용으로 정리한 회의록 (종료, 내보내기 때 생성)
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import wave
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import SESSIONS_DIR

SR = 16000


def fmt_ts(sec: float) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


SPEAKER_LABEL = {"other": "상대", "me": "나", "room": "참석자"}

# 사람(화자)마다 쓰는 색: 어두운 배경에서 잘 보이고 서로 잘 구별되는 밝은 색
PERSON_COLORS = ["#7FD8FF", "#FFB86B", "#A6F07A", "#FF9EC7", "#C9A7FF", "#FFE45C", "#6EE7D8", "#FF8A80"]


def person_color(person: int) -> str:
    return PERSON_COLORS[(person - 1) % len(PERSON_COLORS)] if person > 0 else "#8a93a3"


def person_label(person: int, names: dict | None = None) -> str:
    """사용자가 붙인 이름, 없으면 '화자 N'."""
    name = (names or {}).get(str(person), "").strip()
    return name or f"화자 {person}"


@dataclass
class Entry:
    id: int
    t0: float
    t1: float
    speaker: str
    lang: str
    text: str
    ko: str = ""
    merged_into: int | None = None  # 짧은 조각이 뒤 문장과 합쳐져 번역된 경우
    person: int = 0  # 목소리로 나눈 사람 번호 (0 = 모름 / 구분 안 함)


@dataclass
class MemoLine:
    t: float
    text: str


@dataclass
class Session:
    folder: Path
    started: datetime
    title: str = ""
    source: str = ""
    ended: str = ""
    duration: float = 0.0
    entries: dict[int, Entry] = field(default_factory=dict)
    memo: list[MemoLine] = field(default_factory=list)
    summary: str = ""
    summary_at: float = 0.0  # 요약이 마지막으로 반영한 세션 시각
    speaker_names: dict[str, str] = field(default_factory=dict)  # 사람 번호(문자열) → 이름
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # ------------------------------------------------------------------ 생성/불러오기
    @classmethod
    def new(cls, source: str = "", root: Path = SESSIONS_DIR) -> "Session":
        started = datetime.now()
        folder = root / started.strftime("%Y%m%d_%H%M%S")
        n = 1
        while folder.exists():
            n += 1
            folder = root / f"{started:%Y%m%d_%H%M%S}_{n}"
        folder.mkdir(parents=True)
        s = cls(folder=folder, started=started, title=f"{started:%Y-%m-%d %H:%M} 회의", source=source)
        s.save_meta()
        return s

    @classmethod
    def load(cls, folder: Path) -> "Session":
        folder = Path(folder)
        meta = {}
        if (folder / "meta.json").exists():
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        started = datetime.fromisoformat(meta["started"]) if "started" in meta else \
            datetime.fromtimestamp(folder.stat().st_ctime)
        s = cls(folder=folder, started=started, title=meta.get("title", folder.name), source=meta.get("source", ""),
                ended=meta.get("ended", ""), duration=float(meta.get("duration", 0.0)),
                speaker_names={str(k): str(v) for k, v in (meta.get("speakers") or {}).items() if str(v).strip()})
        tp = folder / "transcript.jsonl"
        if tp.exists():
            for line in tp.read_text(encoding="utf-8").splitlines():
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = ev.get("type")
                if kind == "segment":
                    s.entries[ev["id"]] = Entry(ev["id"], ev["t0"], ev["t1"], ev.get("speaker", "other"),
                                                ev.get("lang", ""), ev["text"], ev.get("ko", ""),
                                                person=int(ev.get("person", 0) or 0))
                elif kind == "translation" and ev["id"] in s.entries:
                    s.entries[ev["id"]].ko = ev["ko"]
                elif kind == "merge":
                    for i in ev["ids"]:
                        if i in s.entries:
                            s.entries[i].merged_into = ev["into"]
        mp = folder / "memo.json"
        if mp.exists():
            s.memo = [MemoLine(float(m["t"]), m["text"]) for m in json.loads(mp.read_text(encoding="utf-8"))]
        sp = folder / "summary.md"
        if sp.exists():
            s.summary = sp.read_text(encoding="utf-8")
        s.summary_at = float(meta.get("summary_at", 0.0))
        if not s.duration and s.audio_path.exists():
            s.duration = s.audio_seconds()
        return s

    # ------------------------------------------------------------------ 경로
    @property
    def audio_path(self) -> Path:
        return self.folder / "audio.wav"

    @property
    def notes_path(self) -> Path:
        return self.folder / "notes.md"

    def audio_seconds(self) -> float:
        p = self.audio_path
        if not p.exists():
            return 0.0
        return max(0.0, (p.stat().st_size - 44) / 2 / SR)

    # ------------------------------------------------------------------ 저장
    def _append(self, obj: dict) -> None:
        with self._lock, (self.folder / "transcript.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def save_meta(self) -> None:
        """여러 스레드(정리, 제목 붙이기와 화면)가 함께 써도 깨지지 않게: 잠그고, 임시 파일에 쓴 뒤 바꿔 끼운다."""
        with self._lock:
            meta = {"title": self.title, "started": self.started.isoformat(timespec="seconds"), "source": self.source,
                    "ended": self.ended, "duration": round(self.duration, 1), "summary_at": round(self.summary_at, 1),
                    "speakers": self.speaker_names}
            text = json.dumps(meta, ensure_ascii=False, indent=2)
            tmp = self.folder / "meta.json.tmp"
            tmp.write_text(text, encoding="utf-8")
            for attempt in range(5):  # 다른 프로그램(목록 창, 백신)이 잠깐 열고 있으면 바꿔 끼우기가 실패한다
                try:
                    os.replace(tmp, self.folder / "meta.json")
                    return
                except PermissionError:
                    time.sleep(0.05 * (attempt + 1))
            (self.folder / "meta.json").write_text(text, encoding="utf-8")  # 그래도 안 되면 바로 쓴다
            tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------------ 인식, 번역
    def add_final(self, seg_id: int, text: str, lang: str, t0: float, t1: float, speaker: str = "other",
                  person: int = 0) -> None:
        if not text:
            return
        with self._lock:
            e = Entry(seg_id, round(t0, 2), round(t1, 2), speaker, lang, text, person=person)
            self.entries[seg_id] = e
            self._append({"type": "segment", **{k: v for k, v in asdict(e).items() if k != "merged_into"}})

    def add_translation(self, seg_id: int, ko: str) -> None:
        with self._lock:
            if seg_id in self.entries:
                self.entries[seg_id].ko = ko
            self._append({"type": "translation", "id": seg_id, "ko": ko})

    def merge(self, ids: list[int], into: int) -> None:
        with self._lock:
            for i in ids:
                if i in self.entries:
                    self.entries[i].merged_into = into
            self._append({"type": "merge", "ids": list(ids), "into": into})

    def ordered_entries(self) -> list[Entry]:
        with self._lock:
            return sorted(self.entries.values(), key=lambda e: (e.t0, e.id))

    # ------------------------------------------------------------------ 화자 (사람) 이름
    def multi_people(self) -> bool:
        """목소리로 두 사람 이상을 나눴는가 (한 사람뿐이면 '화자 1' 대신 예전처럼 '상대' 로 적는다)."""
        with self._lock:
            people = {e.person for e in self.entries.values() if e.person and e.speaker != "me"}
        return len(people) >= 2

    def who(self, e: Entry, multi: bool | None = None) -> str:
        """기록, 내보내기에 적을 말한 사람: 나 / 이름 / 화자 N / 상대."""
        if e.speaker == "me":
            return SPEAKER_LABEL["me"]
        if e.person > 0:
            if str(e.person) in self.speaker_names:
                return person_label(e.person, self.speaker_names)
            if multi if multi is not None else self.multi_people():
                return person_label(e.person)
        return SPEAKER_LABEL.get(e.speaker, e.speaker)

    def people(self) -> list[tuple[int, int]]:
        """[(사람 번호, 문장 수)] 번호 순."""
        counts: dict[int, int] = {}
        with self._lock:
            for e in self.entries.values():
                if e.person > 0 and e.speaker != "me":
                    counts[e.person] = counts.get(e.person, 0) + 1
        return sorted(counts.items())

    def rename_speaker(self, person: int, name: str) -> None:
        """화자 이름 붙이기 (빈 이름이면 '화자 N' 으로 되돌린다)."""
        with self._lock:
            name = " ".join(name.split())[:30]
            if name:
                self.speaker_names[str(person)] = name
            else:
                self.speaker_names.pop(str(person), None)
            self.save_meta()

    def new_lines(self, cursor: int, limit_chars: int = 6000) -> tuple[list[str], int]:
        """요약용: 확정된 순서대로 cursor 이후 문장들을 '[mm:ss] 화자: 번역 (원문: …)' 으로. (줄들, 새 cursor)"""
        with self._lock:
            items = list(self.entries.values())[cursor:]
        out, used, n = [], 0, 0
        for e in items:
            line = self._summary_line(e)
            if out and used + len(line) > limit_chars:
                break
            out.append(line)
            used += len(line) + 1
            n += 1
        return out, cursor + n

    def lines_between(self, t_from: float, t_to: float) -> list[str]:
        """요약용: [mm:ss] 화자: 번역 (원문: …)"""
        return [self._summary_line(e) for e in self.ordered_entries() if t_from <= e.t0 < t_to]

    def summary_who(self, e: "Entry") -> str:
        """요약 모델에 넘길 말한 사람: 나 / 사용자가 붙인 이름 / 상대. 대면 모드에서 이름 없는 사람은 비운다.

        '화자 3' 같은 번호는 자주 틀리고, 넘기면 요약이 '화자 1과 화자 3이…' 처럼 번호를 늘어놓았다."""
        if e.speaker == "me":
            return SPEAKER_LABEL["me"]
        if e.person > 0 and str(e.person) in self.speaker_names:
            return person_label(e.person, self.speaker_names)
        return "" if e.speaker == "room" else SPEAKER_LABEL.get(e.speaker, e.speaker)

    def _summary_line(self, e: "Entry") -> str:
        # 번역을 앞에 두면 요약 모델이 한국어로 정리한다 (원문을 앞에 두면 영어 문장을 그대로 옮겨 적곤 했다).
        # 원문은 잘못 들린 말, 어색한 번역을 바로잡는 참고용으로 뒤에 붙인다.
        who = self.summary_who(e)
        line = f"[{fmt_ts(e.t0)}] " + (f"{who}: " if who else "")
        if e.ko and e.ko.strip() != e.text.strip():
            return line + f"{e.ko} (원문: {e.text})"
        return line + e.text

    # ------------------------------------------------------------------ 메모, 요약
    def set_memo(self, lines: list[MemoLine]) -> None:
        with self._lock:
            self.memo = list(lines)
            data = [{"t": round(m.t, 2), "text": m.text} for m in self.memo]
            (self.folder / "memo.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    def memo_lines(self) -> list[str]:
        return [f"[{fmt_ts(m.t) if m.t >= 0 else '--:--'}] {m.text}" for m in self.memo if m.text.strip()]

    def set_summary(self, text: str, at: float) -> None:
        with self._lock:
            self.summary = text
            self.summary_at = at
            (self.folder / "summary.md").write_text(text, encoding="utf-8")
            with (self.folder / "summary_history.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"at": round(at, 1), "summary": text}, ensure_ascii=False) + "\n")
            self.save_meta()

    # ------------------------------------------------------------------ 종료, 내보내기
    def finish(self, duration: float) -> None:
        with self._lock:
            self.duration = duration
            self.ended = datetime.now().isoformat(timespec="seconds")
            self.save_meta()

    def export_markdown(self) -> Path:
        with self._lock:
            out = [f"# {self.title}", ""]
            dur = fmt_ts(self.duration) if self.duration else ""
            out.append(f"- 시작: {self.started:%Y-%m-%d %H:%M}" + (f", 길이 {dur}" if dur else ""))
            if self.source:
                out.append(f"- 입력: {self.source}")
            out.append("")
            out += ["## 요약", "", self.summary.strip() or "(요약 없음)", ""]
            memos = [m for m in self.memo if m.text.strip()]
            out += ["## 메모", ""]
            out += [f"- **[{fmt_ts(m.t) if m.t >= 0 else '--:--'}]** {m.text}" for m in memos] or ["(메모 없음)"]
            people = self.people()
            if len(people) >= 2 or self.speaker_names:
                out += ["", "## 참석자 (목소리로 나눔)", ""]
                out += [f"- {person_label(n, self.speaker_names)}: {c}문장" for n, c in people]
            out += ["", "## 전체 기록", ""]
            multi = self.multi_people()
            for t0, text, e in self.display_rows():  # 뒤 문장과 합쳐 번역한 조각은 그 문장과 한 줄로
                who = self.who(e, multi)
                out.append(f"**[{fmt_ts(t0)}] {who}** {text}  ")
                if e.ko:
                    out.append(f"→ {e.ko}")
                out.append("")
            self.notes_path.write_text("\n".join(out), encoding="utf-8")
            return self.notes_path

    def display_rows(self) -> list[tuple[float, str, "Entry"]]:
        """화면용 줄: (시작 시각, 원문, 대표 문장). 뒤 문장과 합쳐 번역한 앞 조각들은 그 문장 줄에 원문을 이어 붙인다
        (따로 보이면 앞 조각에 번역이 없어 보인다). 번역, 화자는 대표(합쳐진 뒤) 문장 것."""
        rows: list[tuple[float, str, Entry]] = []
        pending: dict[int, list[Entry]] = {}
        for e in self.ordered_entries():
            if e.merged_into is not None and e.merged_into in self.entries:
                pending.setdefault(e.merged_into, []).append(e)
                continue
            parts = pending.pop(e.id, []) + [e]
            rows.append((parts[0].t0, " ".join(p.text for p in parts if p.text).strip(), e))
        for parts in pending.values():  # 합칠 대상이 아직 오지 않은 조각 (기록 중)
            rows.extend((p.t0, p.text, p) for p in parts)
        rows.sort(key=lambda r: (r[0], r[2].id))
        return rows

    def lines_for_export(self) -> list[dict]:
        """내보내기용 줄: 합쳐 번역한 조각들은 한 줄로 (시작은 첫 조각, 원문은 이어 붙임)."""
        rows: list[dict] = []
        pending: dict[int, list[Entry]] = {}
        multi = self.multi_people()
        for e in self.ordered_entries():
            if e.merged_into is not None and e.merged_into in self.entries:
                pending.setdefault(e.merged_into, []).append(e)
                continue
            parts = pending.pop(e.id, []) + [e]
            row = {"t0": parts[0].t0, "t1": e.t1, "speaker": self.who(e, multi), "person": e.person,
                   "text": " ".join(p.text for p in parts).strip(), "ko": e.ko}
            rows.append(row)
        for into, parts in pending.items():  # 합칠 대상이 아직 없는 조각 (기록 중) 은 그대로
            for p in parts:
                rows.append({"t0": p.t0, "t1": p.t1, "speaker": self.who(p, multi), "person": p.person,
                             "text": p.text, "ko": p.ko})
        rows.sort(key=lambda r: r["t0"])
        return rows

    def export_csv(self, path: Path | None = None) -> Path:
        """엑셀에서 바로 열리는 표 (UTF-8 BOM): 시작, 끝, 화자, 원문, 번역."""
        import csv

        path = path or self.folder / "transcript.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["시작", "끝", "화자", "원문", "번역"])
            for r in self.lines_for_export():
                w.writerow([fmt_ts(r["t0"]), fmt_ts(r["t1"]), r["speaker"], r["text"], r["ko"]])
        return path

    def export_srt(self, path: Path | None = None, with_source: bool = True) -> Path:
        """녹음(audio.wav)이나 원본 영상에 맞춰 볼 수 있는 자막 파일. 번역 아래 줄에 원문.
        여러 사람을 나눴으면 첫 줄 앞에 [화자 1] 처럼 말한 사람을 붙인다."""
        def ts(sec: float) -> str:
            ms = int(round(max(0.0, sec) * 1000))
            h, ms = divmod(ms, 3_600_000)
            m, ms = divmod(ms, 60_000)
            s, ms = divmod(ms, 1000)
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

        path = path or self.folder / "subtitles.srt"
        out = []
        tag = self.multi_people() or bool(self.speaker_names)
        for n, r in enumerate(self.lines_for_export(), 1):
            lines = [r["ko"]] if r["ko"] else []
            if with_source or not lines:
                lines.append(r["text"])
            if tag and (r["person"] or r["speaker"] == SPEAKER_LABEL["me"]):
                lines[0] = f"[{r['speaker']}] {lines[0]}"
            out += [str(n), f"{ts(r['t0'])} --> {ts(max(r['t1'], r['t0'] + 0.8))}", *lines, ""]
        path.write_text("\n".join(out), encoding="utf-8")
        return path


# ====================================================================== 녹음
class _Track:
    """한 입력(시스템 소리 또는 마이크)의 오디오 조각들. 시각이 거의 이어지면 빈틈 없이 붙인다."""

    def __init__(self):
        self.chunks: list[tuple[float, np.ndarray]] = []
        self.next_t: float | None = None

    def add(self, audio: np.ndarray, t_end: float) -> None:
        start = t_end - audio.size / SR
        if self.next_t is not None and abs(start - self.next_t) < 0.25:
            start = self.next_t  # 콜백 시각의 흔들림은 무시하고 이어 붙인다
        self.chunks.append((start, audio.astype(np.float32, copy=False)))
        self.next_t = start + audio.size / SR

    def take(self, w0: float, n: int) -> np.ndarray:
        """[w0, w0 + n/SR) 구간을 꺼내고(없으면 0), 그 이전 조각은 버린다."""
        out = np.zeros(n, np.float32)
        w1 = w0 + n / SR
        keep: list[tuple[float, np.ndarray]] = []
        for start, x in self.chunks:
            end = start + x.size / SR
            if end <= w0:
                continue
            if start >= w1:
                keep.append((start, x))
                continue
            i0 = int(round((start - w0) * SR))
            a = max(0, -i0)
            b = min(x.size, n - i0)
            if b > a:
                out[i0 + a:i0 + b] += x[a:b]
            if end > w1:  # 남는 뒷부분은 다음에
                cut = int(round((w1 - start) * SR))
                keep.append((start + cut / SR, x[cut:]))
        self.chunks = keep
        return out


class Recorder:
    """여러 입력을 세션 시각에 맞춰 섞어서 audio.wav 로 쓴다. 파일 시각 = 세션 시각."""

    def __init__(self, path: Path, clock, lag: float = 1.0):
        self.path = path
        self.clock = clock
        self.lag = lag  # 늦게 도착하는 조각을 기다리는 여유
        self._w = wave.open(str(path), "wb")
        self._w.setnchannels(1)
        self._w.setsampwidth(2)
        self._w.setframerate(SR)
        self._written = 0.0
        self._tracks: dict[str, _Track] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, name="recorder", daemon=True)
        self._t.start()

    def add(self, source: str, audio: np.ndarray, t_end: float) -> None:
        if audio.size == 0:
            return
        with self._lock:
            self._tracks.setdefault(source, _Track()).add(audio, t_end)

    def _flush_to(self, t: float) -> None:
        with self._lock:
            n = int((t - self._written) * SR)
            if n <= 0 or self._w is None:
                return
            mix = np.zeros(n, np.float32)
            for tr in self._tracks.values():
                mix += tr.take(self._written, n)
            self._written += n / SR
            np.clip(mix, -1.0, 1.0, out=mix)
            self._w.writeframes((mix * 32767).astype(np.int16).tobytes())

    def _loop(self) -> None:
        while not self._stop.wait(0.5):
            try:
                self._flush_to(self.clock() - self.lag)
            except Exception:
                pass

    def close(self) -> None:
        self._stop.set()
        self._t.join(timeout=2.0)
        self._flush_to(self.clock())
        with self._lock:
            if self._w is not None:
                self._w.close()
                self._w = None


def move_to_recycle_bin(folders: list[Path]) -> list[tuple[Path, str]]:
    """기록 폴더들을 휴지통으로 옮긴다 (Windows 휴지통에서 되살릴 수 있다). 실패한 것만 (폴더, 이유) 로 돌려준다."""
    failed: list[tuple[Path, str]] = []
    if sys.platform != "win32":  # macOS, Linux 휴지통 (app/osutil.py)
        from .osutil import move_to_trash

        for f in folders:
            why = move_to_trash(f)
            if why:
                failed.append((Path(f), why))
        return failed
    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR),
                    ("pTo", wintypes.LPCWSTR), ("fFlags", ctypes.c_uint16), ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]

    shell32 = ctypes.windll.shell32
    for f in folders:
        f = Path(f)
        if not f.exists():
            continue
        op = SHFILEOPSTRUCTW()
        op.wFunc = 3  # FO_DELETE
        op.pFrom = str(f.resolve()) + "\0\0"
        # FOF_ALLOWUNDO(휴지통) | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
        op.fFlags = 0x40 | 0x10 | 0x4 | 0x400
        rc = shell32.SHFileOperationW(ctypes.byref(op))
        if rc != 0 or op.fAnyOperationsAborted or f.exists():
            failed.append((f, f"오류 코드 {rc} (녹음을 재생 중이거나 다른 프로그램이 파일을 쓰는 중일 수 있습니다)"))
    return failed
