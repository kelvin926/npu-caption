"""실시간 요약: 이전 요약 + 새로 들은 내용 + 사용자 메모 → 갱신된 전체 요약 (기본 내장 GPU)."""
from __future__ import annotations

import re
import threading
import time
from typing import Callable, Sequence

from .config import Config
from .llm import get_llm

_SYSTEM = """너는 회의·강연 내용을 한국어로 정리하는 비서다. 사용자는 회의를 들으면서 이 정리를 옆 화면에 띄워 참고한다.
[이전 요약]에 [새로 들은 내용]과 [사용자 메모]를 합쳐, 지금까지 전체를 정리한 요약을 새로 작성하라.

반드시 지킬 것:
- 모든 내용을 자연스러운 한국어로 쓴다. 들은 문장을 그대로 옮겨 적거나 영어 문장으로 쓰지 않는다 (고유명사·기술 용어만 원어 병기 가능).
- 발언을 한 줄씩 옮기지 말고, 같은 주제의 발언을 하나로 묶어 핵심만 짧게 쓴다. 인사·진행 멘트처럼 내용 없는 말은 뺀다.
- 들은 내용에 없는 사실은 지어내지 않는다.
- 음성 인식 결과라 잘못 들린 단어가 있을 수 있다. 문맥과 [용어집]에 맞게 바로잡는다.
- 앞으로 하기로 한 일·계획은 '할 일'에, 합의되거나 확정된 것은 '결정 사항'에, 답이 필요한 질문이나 불확실한 점은 '질문·확인할 것'에 쓴다. 담당자·기한은 실제로 언급된 경우에만 적는다.
- [사용자 메모]는 사용자가 직접 적은 것으로, 중요하게 여긴 부분이다. 메모와 관련된 들은 내용을 더 구체적으로 정리하되, 메모 문장 자체를 '주요 내용'에 옮겨 적지는 않는다. 메모의 질문·할 일은 해당 항목에 넣고 그 불릿 끝에 (메모)를 붙인다.
- 같은 내용을 여러 항목에 겹쳐 쓰지 않는다.
- '주요 내용'의 각 불릿은 그 내용이 나온 시각 [mm:ss] 로 시작한다.
- [새로 들은 내용]의 각 줄은 '번역 (원문: 원래 말)' 이다. 번역이 어색하면 원문을 참고해 바로잡되, 원문 영어를 옮겨 적지는 않는다.
- 줄 앞의 '화자 1', '화자 2' 나 사람 이름은 목소리로 나눈 말한 사람이다('나' 는 사용자 본인). 누가 제안·질문·결정했는지가 중요할 때만 그 이름을 붙이고, 번호가 틀릴 수 있으니 이름만 보고 내용을 추측하지 않는다.
- 화면 하나에 들어오도록 전체 25줄 이내로 쓴다. '주요 내용'은 불릿 10개 이내로, 관련된 여러 발언을 한 불릿에 합친다. 오래된 세부 사항은 묶어서 줄인다.

형식 (제목 다섯 개를 그대로 쓴다):
### 한 줄 요약
지금까지의 핵심을 한두 문장으로.
### 주요 내용
- [mm:ss] 주제별 핵심
### 결정 사항
- 없으면 "- 아직 없음"
### 할 일
- 없으면 "- 아직 없음"
### 질문·확인할 것
- 없으면 "- 아직 없음"
"""

_FINAL_NOTE = (
    "\n\n이번이 회의가 끝난 뒤의 마지막 정리다. [이전 요약]과 [새로 들은 내용]을 주제별로 다시 묶어, "
    "빠진 내용 없이 완결된 회의 요약으로 다듬어라. '주요 내용'은 불릿 12개 이내, 전체 40줄 이내. "
    "내용이 적으면 짧게 쓴다. 같은 내용을 되풀이하거나 '~에 대해 설명했다', '인사를 나눴다' 같은 빈 불릿을 덧붙이지 않는다."
)


_COMPACT_SYSTEM = """너는 회의 요약을 다듬는 편집자다. 아래 [요약]의 '주요 내용'은 발언을 거의 한 줄씩 옮겨 적어 너무 길다.
같은 주제의 불릿을 합쳐서 '주요 내용'을 주제별 불릿 {n}개 이내로 다시 써라.

반드시 지킬 것:
- 자연스러운 한국어로 짧게 쓴다. 문장을 그대로 옮기지 말고 핵심만 요약한다.
- 각 불릿은 그 주제가 처음 나온 시각 [mm:ss] 로 시작한다. 시각은 [요약]에 있던 것만 쓴다.
- 인사, 진행 멘트, 내용 없는 짧은 대답은 뺀다. 같은 내용을 되풀이한 불릿, '~에 대해 설명했다'처럼 내용 없는 불릿도 뺀다.
- 숫자, 이름, 기술 용어는 그대로 살린다. [요약]에 없는 사실은 지어내지 않는다.
- '한 줄 요약'은 전체를 보고 한두 문장으로 다시 쓴다.

형식 (이 두 칸만 쓴다):
### 한 줄 요약
지금까지의 핵심을 한두 문장으로.
### 주요 내용
- [mm:ss] 주제별 핵심
"""


_TS_LOOSE = re.compile(r"\[\s*(\d{1,2})\s*[:：,.;]\s*(\d{2})\s*\]")
_TS_BROKEN = re.compile(r"^(\s*[-*]\s*)\[(?!\d{2}:\d{2}\]|\d+:\d{2}:\d{2}\])[^\]\n]{1,10}\]\s*", re.M)
_TS_DOUBLE = re.compile(r"^(\s*[-*]\s*)\d{1,2}:\d{2}\s+(\[\d{2}:\d{2}\])", re.M)


def clean_summary(text: str) -> str:
    """작은 모델이 가끔 내는 형식 실수를 바로잡는다: [0,23] → [00:23], 깨진 시각 표시 제거, 괄호로 감싼 한 줄 요약."""
    text = _TS_LOOSE.sub(lambda m: f"[{int(m.group(1)):02d}:{m.group(2)}]", text)
    text = _TS_DOUBLE.sub(r"\1\2", text)
    text = _TS_BROKEN.sub(r"\1", text)
    text = re.sub(r"(?<![\d,])(\d),(\d{1,2})%", r"\1\2%", text)  # 9,2% → 92% (작은 모델의 숫자 실수)
    text = re.sub(r" ?�+", "", text)  # 한글 한 글자를 다 내지 못한 깨진 글자
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("### 한 줄 요약") and i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            if nxt.startswith("(") and nxt.endswith(")"):
                lines[i + 1] = nxt[1:-1].strip()
            break
    return "\n".join(line.rstrip() for line in lines).strip()


_SECTIONS = ("한 줄 요약", "주요 내용", "결정 사항", "할 일", "질문·확인할 것")
_NONE = "- 아직 없음"


def _section_key(title: str) -> str | None:
    t = title.replace(" ", "")
    for name in _SECTIONS:
        if t.startswith(name.replace(" ", "")[:2]):
            return name
    return None


def _is_none_bullet(line: str) -> bool:
    return line.strip().lstrip("-*• ").strip().strip('"').startswith("아직 없음")


_BULLET = ("-", "*", "•")
_TS_HEAD = re.compile(r"^[-*•]\s*(\[\d{1,2}:\d{2}(?::\d{2})?\]\s*)?")
_REF = re.compile(r"\s*[(\[]\s*(?:원문|번역)\s*[:：][^)\]]*[)\]]")
_PAREN_KO = re.compile(r"\(([^()]*[가-힣][^()]*)\)")
_GREETING = re.compile(r"인사(를|말을)?\s*(건넸|나눴|했|전했)|회의\s*시작을\s*알리|(감사|마무리)\s*인사")
_META = re.compile(r"(설명|소개|언급)(을|를)?\s*(진행)?했|에\s*대해\s*(간단히|구체적으로|자세히|세부적으로)?\s*(설명|이야기)")
_DECIDED = re.compile(r"결정(?:했|하였|됐|되었|함|하기로)|확정(?:했|하였|됐|되었|함)|합의(?:했|하였|함)|기로\s*(?:했|함|합의|결정)")


def _norm(line: str) -> str:
    return re.sub(r"\W", "", _TS_HEAD.sub("", line.strip()).replace("(메모)", ""))


def _fix_bullet(line: str) -> str | None:
    """들은 문장을 그대로 옮긴 불릿을 고친다. 영어 원문 + (한국어) 꼴이면 한국어만, 한글이 하나도 없으면 버린다."""
    s = _REF.sub("", line.rstrip()).strip()
    head = _TS_HEAD.match(s)
    prefix = head.group(0).strip() if head else ""
    body = s[len(head.group(0)):].strip() if head else s
    hangul = len(re.findall(r"[가-힣]", body))
    latin = len(re.findall(r"[A-Za-z]", body))
    if hangul == 0:
        return None
    m = _PAREN_KO.search(body)
    if m:
        outside = body[:m.start()] + body[m.end():]
        copied = not re.search(r"[가-힣]", outside.replace("(메모)", "")) and re.search(r"[A-Za-z]{3}", outside)
        if copied or latin > 2 * hangul:
            memo = " (메모)" if body.endswith("(메모)") and "메모" not in m.group(1) else ""
            body = m.group(1).strip() + memo
    return f"{prefix} {body}" if prefix else body


_DECIDE_SAID = re.compile(r"결정합시다|결정하죠|결정하자|결정했습니다|하기로 합시다|하기로 하죠|하기로 결정|로 확정")
_LINE = re.compile(r"^\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s*[^:]{1,8}:\s*(.*?)(?:\s*\(원문:.*\))?\s*$")


def _bigrams(text: str) -> set[str]:
    t = re.sub(r"\W", "", _TS_HEAD.sub("", text.strip()).replace("(메모)", "")).lower()
    return {t[i:i + 2] for i in range(len(t) - 1)}


def _similar(a: str, b: str, threshold: float) -> bool:
    ba, bb = _bigrams(a), _bigrams(b)
    if not ba or not bb:
        return False
    return len(ba & bb) / min(len(ba), len(bb)) >= threshold


def _parse(text: str):
    head: list[str] = []
    order: list[str] = []
    body: dict[str, list[str]] = {}
    titles: dict[str, str] = {}
    cur = None
    for line in text.splitlines():
        if line.startswith("### "):
            key = _section_key(line[4:].strip()) or line[4:].strip()
            if key not in body:
                order.append(key)
                body[key] = []
                titles[key] = line[4:].strip() if key not in _SECTIONS else key
            cur = key
        elif cur is None:
            head.append(line)
        else:
            body[cur].append(line)
    return head, order, body, titles


_TS_IN = re.compile(r"^(\s*[-*•]\s*\[)(\d{1,2}):(\d{2})(\])")


def _fix_times(lines: list[str], known: Sequence[float]) -> list[str]:
    """[00:11] 처럼 분만 틀린 시각을 실제 발언 시각에 맞춘다. 실제 발언 시각과 맞는 표시는 건드리지 않는다."""
    out, prev = [], 0.0
    for line in lines:
        m = _TS_IN.match(line)
        if not m:
            out.append(line)
            continue
        sec = int(m.group(2)) * 60 + int(m.group(3))
        if not any(abs(sec - t) <= 2.5 for t in known):
            ss = int(m.group(3))
            cands = [t for t in known if abs(int(t) % 60 - ss) <= 1 or abs(int(t) % 60 - ss) >= 59]
            if cands:
                best = min(cands, key=lambda t: (t < prev - 2.5, abs(t - prev)))
                sec = int(best)
                line = f"{m.group(1)}{sec // 60:02d}:{sec % 60:02d}{m.group(4)}" + line[m.end():]
        prev = float(sec)
        out.append(line)
    return out


def _items(lines: list[str]) -> list[str]:
    return [ln for ln in lines if ln.strip().startswith(_BULLET) and not _is_none_bullet(ln)]


def count_main_items(text: str) -> int:
    """'주요 내용' 칸의 불릿 수."""
    _, _, body, _ = _parse(text)
    return len(_items(body.get("주요 내용", [])))


def ensure_sections(text: str, memos: Sequence[str] | None = None, previous: str = "",
                    new_lines: Sequence[str] = (), known_times: Sequence[float] = ()) -> str:
    """요약의 칸 구성을 바로잡는다 (작은 모델이 가끔 하는 실수들).

    - (메모) 표시가 실제 메모와 상관없는 불릿에 붙어 있으면 뗀다 (memos 를 줄 때).
    - 들은 영어 문장을 그대로 옮긴 불릿은 한국어 부분만 남기거나 지운다.
    - 메모에서 온 불릿((메모))이 '주요 내용' 에 있으면 할 일 / 질문·확인할 것으로 옮긴다.
    - '결정 사항' 이 비었는데 '주요 내용' 에 "…로 결정했다" 같은 불릿이 있거나, 이번에 들은 말에
      "…로 결정합시다" 가 있으면 결정 사항에 넣는다.
    - [이전 요약]의 결정 사항·할 일이 새 요약에서 통째로 빠졌으면 되살린다 (이미 정한 일은 사라지지 않는다).
    - 불릿의 [mm:ss] 가 실제 발언 시각(known_times) 어디에도 없고 분만 틀린 것 같으면 (예: 01:11 → 00:11) 바로잡는다.
    - 여러 칸에 같은(비슷한) 불릿이 겹치면 앞 칸 것만 남긴다.
    - 빠진 칸은 "- 아직 없음" 으로 채우고, 내용이 있는 칸의 "아직 없음" 은 지운다.
    """
    if "### " not in text:
        return text
    head, order, body, titles = _parse(text)
    if known_times:
        known = list(known_times)
        for m in memos or ():  # 메모 시각도 맞는 시각이다
            mt = re.match(r"\[(\d{1,2}):(\d{2})\]", m.strip())
            if mt:
                known.append(int(mt.group(1)) * 60 + int(mt.group(2)))
        for key, lines in body.items():
            body[key] = _fix_times(lines, known)
    # 0) 엉뚱한 (메모) 표시
    if memos is not None:
        memo_texts = [_TS_HEAD.sub("", "- " + m.strip()) for m in memos]
        memo_texts = [re.sub(r"^\[[^\]]*\]\s*", "", m) for m in memo_texts]
        for key, lines in body.items():
            for i, line in enumerate(lines):
                if "(메모)" in line and not any(_similar(line, m, 0.3) for m in memo_texts):
                    lines[i] = re.sub(r"\s*\(메모\)", "", line)
    # 1) 옮겨 적은 영어 문장
    for key, lines in body.items():
        if key == "한 줄 요약":
            continue
        fixed = []
        for line in lines:
            if key == "주요 내용":
                line = re.sub(r"\s*\(메모\s*[:：][^)]*\)", "", line)
            if line.strip().startswith(_BULLET) and not _is_none_bullet(line):
                line = _fix_bullet(line)
                if line is None:
                    continue
            fixed.append(line)
        body[key] = fixed
    # 1b) '주요 내용' 의 되풀이·빈 불릿: 거의 같은 불릿, 인사·진행 멘트, 다른 불릿을 "설명했다" 로만 되풀이한 것
    if body.get("주요 내용"):
        bullets = _items(body["주요 내용"])
        keep, kept_items = [], []
        for line in body["주요 내용"]:
            if line in bullets:
                others = [b for b in bullets if b is not line]
                if (_GREETING.search(line)
                        or any(_similar(line, k, 0.55) for k in kept_items)
                        or (_META.search(line) and any(_similar(line, o, 0.2) for o in others))):
                    bullets.remove(line)
                    continue
                kept_items.append(line)
            keep.append(line)
        body["주요 내용"] = keep
    # 2) '주요 내용' 의 메모 불릿 → 할 일 / 질문·확인할 것
    main = body.get("주요 내용")
    if main:
        keep = []
        for line in main:
            s = line.strip()
            if s.startswith(_BULLET) and s.endswith("(메모)"):
                item = _TS_HEAD.sub("", s)
                dest = "질문·확인할 것" if ("?" in item or "확인" in item) else "할 일"
                body.setdefault(dest, []).append(f"- {item}")
            else:
                keep.append(line)
        body["주요 내용"] = keep
    # 3) 비어 있는 '결정 사항' 채우기: 주요 내용의 "…로 결정했다" 불릿, 아니면 이번에 들은 "…로 결정합시다"
    if not _items(body.get("결정 사항", [])):
        keep = []
        for line in body.get("주요 내용", []):
            if line.strip().startswith(_BULLET) and _DECIDED.search(line):
                body.setdefault("결정 사항", []).append(line.strip())
            else:
                keep.append(line)
        if "주요 내용" in body:
            body["주요 내용"] = keep
    if not _items(body.get("결정 사항", [])):
        for raw in new_lines:
            m = _LINE.match(raw.strip())
            if m and _DECIDE_SAID.search(m.group(2)):
                body.setdefault("결정 사항", []).append(f"- [{m.group(1)}] {m.group(2).strip()}")
    # 4) 이전 요약에 있던 결정 사항·할 일이 통째로 빠졌으면 되살린다
    if previous.strip():
        _, _, prev_body, _ = _parse(previous)
        now_items = [ln for lines in body.values() for ln in _items(lines)]
        for name in ("결정 사항", "할 일"):
            for line in _items(prev_body.get(name, [])):
                if len(_items(body.get(name, []))) >= 12:
                    break
                if not any(_similar(line, other, 0.4) for other in now_items):
                    body.setdefault(name, []).append(line.strip())
                    now_items.append(line)
    # 5) 칸끼리 겹치는 불릿
    seen: set[str] = set()
    kept: list[str] = []  # 결정 사항·할 일·질문에 남긴 불릿
    for name in _SECTIONS[1:]:
        if name not in body:
            continue
        uniq = []
        for line in body[name]:
            if line.strip().startswith(_BULLET) and not _is_none_bullet(line):
                key = _norm(line)
                if key in seen:
                    continue
                if name != "주요 내용":
                    if any(_similar(line, other, 0.6) for other in kept):
                        continue
                    kept.append(line)
                seen.add(key)
            uniq.append(line)
        body[name] = uniq
    # 6) 빈 칸·'아직 없음'
    for name in _SECTIONS[2:]:
        lines = body.setdefault(name, [])
        real = [ln for ln in lines if ln.strip() and not _is_none_bullet(ln)]
        body[name] = [ln for ln in lines if not _is_none_bullet(ln)] if real else [_NONE]
    known = [n for n in _SECTIONS if n in body]
    extra = [k for k in order if k not in _SECTIONS]
    out = [ln for ln in head if ln.strip()]
    for key in known + extra:
        if out:
            out.append("")
        out.append(f"### {titles.get(key, key)}")
        out.extend(ln for ln in body[key] if ln.strip())
    return "\n".join(out).strip()


class Summarizer:
    def __init__(self, cfg: Config, glossary=None):
        self.cfg = cfg
        self.glossary = glossary
        self.llm = get_llm(cfg.summary_model, cfg.summary_device, 4096)

    def summarize(
        self,
        previous: str,
        new_lines: Sequence[str],
        memos: Sequence[str],
        elapsed: str,
        final: bool = False,
        on_partial: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        known_times: Sequence[float] = (),
    ) -> tuple[str, float]:
        """known_times: 지금까지 발언들의 시작 시각(초). 요약의 [mm:ss] 를 검사하는 데 쓴다."""
        t0 = time.perf_counter()
        parts = [f"[경과 시간] {elapsed}"]
        if self.glossary:
            terms = self.glossary.terms
            if len(terms) > 30:  # 많으면 지금까지 요약·새 내용·메모에 나온 용어만
                terms = self.glossary.relevant("\n".join([previous, *new_lines, *memos]), limit=40)
            if terms:
                parts.append("[용어집]\n" + self.glossary.for_prompt(terms))
        parts.append("[이전 요약]\n" + (previous.strip() or "(아직 없음 — 처음 작성)"))
        parts.append("[새로 들은 내용]\n" + ("\n".join(new_lines) if new_lines else "(새 내용 없음)"))
        parts.append("[사용자 메모]\n" + ("\n".join(memos) if memos else "(메모 없음)"))
        system = _SYSTEM + (_FINAL_NOTE if final else "")
        out = self.llm.chat(system, "\n\n".join(parts), max_new_tokens=1000 if final else 800,
                            on_partial=on_partial, should_stop=should_stop)
        out = clean_summary(out)
        if out.strip():  # 멈춤(should_stop)으로 빈 결과면 그대로
            out = ensure_sections(out, memos=memos, previous=previous, new_lines=new_lines,
                                  known_times=known_times)
        return out, time.perf_counter() - t0


    def compact(
        self,
        summary: str,
        memos: Sequence[str],
        max_items: int,
        on_partial: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        known_times: Sequence[float] = (),
    ) -> tuple[str, float]:
        """너무 길어진 '주요 내용' 을 주제별로 묶어 다시 쓴다.

        8B 모델은 새 발언을 기존 요약에 합칠 때 한 줄씩 덧붙이기 쉽지만, 이미 쓴 목록을 묶어 다시 쓰는 일은
        잘한다. 한 줄 요약과 주요 내용만 새로 쓰고, 결정 사항·할 일·질문·확인할 것은 원래 것을 그대로 둔다.
        결과가 이상하면 (비었거나 줄지 않았으면) 원래 요약을 돌려준다.
        """
        t0 = time.perf_counter()
        _, _, body, _ = _parse(summary)
        rest = "\n\n".join(f"### {name}\n" + "\n".join(ln for ln in body.get(name, []) if ln.strip())
                           for name in _SECTIONS[2:] if name in body)
        source = "### 주요 내용\n" + "\n".join(ln for ln in body.get("주요 내용", []) if ln.strip())
        one = "\n".join(ln for ln in body.get("한 줄 요약", []) if ln.strip())
        user = f"[요약]\n### 한 줄 요약\n{one}\n{source}"
        partial_cb = (lambda t: on_partial(t.rstrip() + "\n\n" + rest)) if on_partial else None
        out = self.llm.chat(_COMPACT_SYSTEM.format(n=max_items), user, max_new_tokens=700,
                            on_partial=partial_cb, should_stop=should_stop)
        out = clean_summary(out)
        dt = time.perf_counter() - t0
        _, _, new_body, _ = _parse(out)
        new_main = _items(new_body.get("주요 내용", []))
        if not new_main or len(new_main) >= count_main_items(summary):
            return summary, dt
        new_one = [ln for ln in new_body.get("한 줄 요약", []) if ln.strip()] or [one]
        merged = ("### 한 줄 요약\n" + "\n".join(new_one) + "\n\n### 주요 내용\n" + "\n".join(new_main)
                  + ("\n\n" + rest if rest else ""))
        return ensure_sections(merged, memos=memos, known_times=known_times), dt


_MAX_DEFER_S = 60.0  # 번역 중이라 요약 시작을 미루는 최대 시간
_MAX_PAUSE_S = 8.0  # 요약 생성 중 번역에 양보하는 한 번의 최대 시간 (그 뒤엔 한 토큰 진행하고 다시 본다)


class SummaryWorker:
    """세션에 새 내용이 쌓이면 주기적으로 요약을 갱신한다.

    on_partial(text): 생성 중인 요약 (스트리밍), on_done(text, seconds), on_state(busy: bool)
    """

    def __init__(self, cfg: Config, summarizer: Summarizer, clock: Callable[[], float],
                 on_partial: Callable[[str], None] = lambda t: None,
                 on_done: Callable[[str, float], None] = lambda t, s: None,
                 on_state: Callable[[bool], None] = lambda b: None,
                 on_error: Callable[[str], None] = lambda m: None,
                 yield_to: Callable[[], bool] = lambda: False):
        self.cfg = cfg
        # 번역이 돌고 있으면 True. 요약(GPU)과 번역(NPU)은 같은 메모리를 나눠 써서 동시에 돌면
        # 번역이 크게 느려진다. 실시간 자막이 먼저이므로 요약이 기다린다.
        self.yield_to = yield_to
        self.summarizer = summarizer
        self.clock = clock
        self.on_partial = on_partial
        self.on_done = on_done
        self.on_state = on_state
        self.on_error = on_error
        self.session = None
        self.cursor = 0
        self.memo_seen: list[str] = []  # 마지막 요약에 반영한 메모
        self.last_run = 0.0
        self.busy = False
        self._force = threading.Event()
        self._stop = threading.Event()
        self._abort = False
        self._t: threading.Thread | None = None

    def attach(self, session) -> None:
        self.session = session
        self.cursor = 0
        self.memo_seen = []
        self.last_run = self.clock()

    def start(self) -> None:
        self._stop.clear()
        self._t = threading.Thread(target=self._loop, name="summary", daemon=True)
        self._t.start()

    def request_now(self) -> None:
        self._force.set()

    def stop(self, abort: bool = True) -> None:
        """주기 갱신을 멈춘다. abort=False 면 진행 중인 요약은 끝까지 기다린다 (마지막 정리 전에)."""
        self._abort = abort
        self._stop.set()
        self._force.set()
        if self._t is not None:
            self._t.join(timeout=3.0 if abort else 120.0)
        self._abort = False

    def pending_chars(self) -> int:
        if self.session is None:
            return 0
        lines, _ = self.session.new_lines(self.cursor, limit_chars=10 ** 9)
        return sum(len(x) for x in lines)

    def seconds_until_next(self) -> float:
        return max(0.0, self.cfg.summary_interval_s - (self.clock() - self.last_run))

    def _loop(self) -> None:
        while not self._stop.is_set():
            forced = self._force.wait(2.0)
            self._force.clear()
            if self._stop.is_set() or self.session is None:
                continue
            late = self.clock() - self.last_run
            due = late >= self.cfg.summary_interval_s
            if due and not forced and self.yield_to() and late < self.cfg.summary_interval_s + _MAX_DEFER_S:
                continue  # 번역 중이면 시작을 잠깐 미룬다 (너무 오래 밀리면 그냥 시작하고, 생성 중에 양보)
            if forced or (due and self.pending_chars() >= self.cfg.summary_min_new_chars):
                self.run_once(final=False, forced=forced)

    def _should_stop(self) -> bool:
        """요약 생성 중 토큰마다 불린다: 번역이 돌면 잠시 멈춰 기다린다 (최대 _MAX_PAUSE_S 씩)."""
        waited = 0.0
        while not self._abort and waited < _MAX_PAUSE_S and self.yield_to():
            time.sleep(0.05)
            waited += 0.05
        return self._abort

    def run_once(self, final: bool = False, forced: bool = False, at: float | None = None) -> str:
        """새 내용을 모두 반영할 때까지 (길면 여러 번 나눠) 요약을 갱신한다. 다른 스레드에서 직접 불러도 된다.

        at: 요약 기준 시각 (기록을 끝낸 뒤 마지막 정리라면 녹음 길이). 없으면 지금 시각.
        """
        now = (lambda: at) if at is not None else self.clock
        s = self.session
        if s is None:
            return ""
        self.busy = True
        self.on_state(True)
        try:
            while True:
                lines, new_cursor = s.new_lines(self.cursor)
                more = new_cursor < len(s.entries)
                if not lines:
                    has_content = bool(s.entries) or bool(s.memo_lines())
                    if not has_content or not (final or forced):
                        break
                    if final and not forced and s.summary.strip() and s.memo_lines()[-40:] == self.memo_seen:
                        break  # 마지막 정리인데 새 내용·메모가 없으면 지금 요약을 그대로 쓴다 (다시 쓰면 지어내기 쉽다)
                elapsed = _fmt(now())
                memos = s.memo_lines()[-40:]
                text, dt = self.summarizer.summarize(
                    s.summary, lines, memos, elapsed, final=final and not more,
                    on_partial=self.on_partial, should_stop=self._should_stop,
                    known_times=[e.t0 for e in s.ordered_entries() if e.text],
                )
                if self._abort:
                    break
                last = final and not more
                # 마지막 정리는 8줄만 넘어도 한 번 더 묶는다 (마지막 패스는 칸을 채우려 되풀이하기 쉽다)
                if text and count_main_items(text) > (8 if last else 14):
                    text2, dt2 = self.summarizer.compact(
                        text, memos, 12 if last else 10,
                        on_partial=self.on_partial, should_stop=self._should_stop,
                        known_times=[e.t0 for e in s.ordered_entries() if e.text],
                    )
                    if not self._abort:
                        text, dt = text2, dt + dt2
                if text:
                    s.set_summary(text, now())
                    self.memo_seen = memos
                    self.on_done(text, dt)
                self.cursor = new_cursor
                if not more:
                    break
        except Exception as e:  # noqa: BLE001
            self.on_error(f"요약 오류: {e}")
        finally:
            self.last_run = self.clock()
            self.busy = False
            self.on_state(False)
        return s.summary


def _fmt(sec: float) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
