"""실시간 요약: 이전 요약 + 새로 들은 내용 + 사용자 메모 → 갱신된 전체 요약 (기본 내장 GPU)."""
from __future__ import annotations

import re
import threading
import time
from typing import Callable, Sequence

from .config import Config
from .llm import get_llm

_SYSTEM = """너는 회의, 강연 내용을 한국어로 정리하는 비서다. 사용자는 회의를 들으면서 이 정리를 옆 화면에 띄워 두고, 흐름을 놓쳤을 때 한눈에 따라잡는 데 쓴다.
[이전 요약]에 [새로 들은 내용]과 [사용자 메모]를 합쳐, 지금까지 전체를 정리한 요약을 새로 써라. 맨 아래 예시들처럼 쓴다.

- 들은 말을 옮겨 적거나 따옴표로 인용하지 않는다. 무슨 이야기였고 요점이 무엇인지 네 말로 짧게 쓴다.
- 비슷한 이야기는 한 주제로 묶는다. 인사, 감사, 맞장구, 진행 멘트는 뺀다.
- 음성 인식 결과라 잘못 들린 말이 섞여 있다. 문맥과 [용어집]으로 바로잡을 수 있으면 바로잡고, 뜻이 통하지 않는 말은 버린다. 정리할 내용이 적으면 짧게 쓴다.
- 들은 내용에 없는 사실은 지어내지 않는다. 영어 문장은 옮기지 않는다 (고유명사, 기술 용어만 원어 그대로).
- 가운데 점은 쓰지 않는다. 낱말을 이을 때는 쉼표나 '와/과' 를 쓴다.
- 이전 요약에 있던 주제는 지우지 않는다. 새 내용이 그 주제에 속하면 그 주제를 고쳐 쓰고, 새 주제면 하나 더한다. 주제는 많아야 5개다.

형식:
### 핵심 요약
지금까지의 흐름과 요점을 2~3문장의 이어지는 글로.
### 주요 내용
- **주제**: 요점 한두 문장. [mm:ss]
('주요 내용' 끝의 [mm:ss] 는 그 주제가 처음 나온 시각)
회의에서 실제로 정한 것, 누가 하기로 한 일, 답이 나지 않은 질문이 있을 때만 그 아래에 '### 결정 사항', '### 할 일', '### 질문과 확인할 것' 칸을 덧붙인다. 없으면 그 칸은 쓰지 않는다.

그 밖에:
- [새로 들은 내용]의 각 줄은 '[시각] 말한 사람: 번역 (원문: 원래 말)' 이다. 말한 사람이 없는 줄도 있다. 번역이 어색하면 원문을 참고한다. '나' 는 사용자 본인이다.
- [사용자 메모]는 사용자가 중요하게 여긴 부분이다. 메모와 관련된 내용은 더 구체적으로 정리하되 메모 문장을 '주요 내용'에 옮겨 적지는 않는다. 메모의 질문, 할 일은 해당 칸에 넣고 그 불릿 끝에 (메모)를 붙인다.
- 같은 내용을 여러 칸에 겹쳐 쓰지 않는다.
"""

# 예시 (8B 모델은 규칙보다 예시를 훨씬 잘 따른다). 실제 회의와 섞이지 않도록 이 프로그램의 사용처
# (연구실 회의, 강연)와 먼 주제로 둔다. ① 처음 요약 ② 이어서 요약 (이전 주제를 지우지 않고 고쳐 씀)
# ③ 인식이 엉망인 짧은 잡담 (억지로 채우지 않음).
# 예시를 앞선 대화(history)로 넣으면 알아듣기 어려운 입력에서 모델이 받은 요청을 그대로 되풀이했다
# (강연 앞부분, 카페 녹음에서 3번 중 2번). 지시문 안에 넣으면 같은 입력에서 형식이 늘 맞았다.
_EX1_LINES = [
    "[00:04] 상대: 다들 들리시죠? 그럼 시작할게요.",
    "[00:09] 나: 네.",
    "[00:15] 상대: 지난주 배포 뒤로 결제 페이지 오류가 하루 30건쯤 나와요.",
    "[00:24] 상대: 로그를 보면 대부분 카드사 응답이 5초를 넘겨서 시간 초과가 나는 거예요.",
    "[00:33] 나: 시간 초과를 10초로 늘리면 안 되나요?",
    "[00:38] 상대: 늘리면 오류는 줄 텐데, 그동안 빈 화면만 보이니까 로딩 표시를 같이 넣어야 해요.",
    "[01:02] 나: 그럼 10초로 늘리고 로딩 표시를 넣는 걸로 하죠.",
    "[01:05] 상대: 좋아요. 로딩 표시는 제가 금요일까지 할게요.",
    "[01:20] 상대: 그리고 다음 달 할인 행사 때 접속이 세 배쯤 늘 텐데, 서버를 늘려야 할지 모르겠어요.",
    "[01:31] 나: 작년 행사 기록을 보고 다음 회의에서 정하죠.",
    "[01:36] 상대: 음, 네.",
]
_EX1_MEMOS = ["[01:25] 작년 행사 접속량 찾아보기"]
_EX1_OUT = """### 핵심 요약
지난주 배포 뒤 결제 페이지에서 시간 초과 오류가 하루 30건쯤 나는 문제를 다뤘다. 카드사 응답이 5초를 넘는 것이 원인이라 시간 초과를 10초로 늘리고, 기다리는 동안 로딩 표시를 보여 주기로 했다. 다음 달 할인 행사에 맞춘 서버 증설은 작년 기록을 보고 다음 회의에서 정한다.
### 주요 내용
- **결제 오류**: 카드사 응답이 5초를 넘으면 시간 초과로 결제가 실패한다. 시간 초과만 늘리면 빈 화면이 길어지므로 로딩 표시를 함께 넣는다. [00:15]
- **할인 행사 대비**: 다음 달 행사 때 접속이 세 배쯤 늘 것으로 보여 서버를 늘릴지 따져 봐야 한다. [01:20]
### 결정 사항
- 결제 시간 초과를 10초로 늘리고 로딩 표시를 넣는다. [01:02]
### 할 일
- 로딩 표시 넣기 (상대, 금요일까지) [01:05]
- 작년 행사 접속량 찾아보기 (메모)
### 질문과 확인할 것
- 행사 때 서버를 늘려야 하는가 (다음 회의에서 정함) [01:20]"""

_EX2_LINES = [
    "[01:52] 상대: 아, 그리고 로딩 표시는 결제 버튼 누르자마자 바로 떠야 해요.",
    "[02:03] 나: 네, 그렇게 할게요.",
    "[02:10] 상대: 결제 오류 알림도 문제예요. 지금은 실패해도 아무도 몰라요.",
    "[02:18] 나: 오류가 한 시간에 다섯 건을 넘으면 메신저로 알림이 오게 하죠.",
    "[02:25] 상대: 좋네요. 그건 제가 이번 주 안에 붙일게요.",
    "[02:41] 나: 마지막으로 다음 회의는 목요일 오후로 할까요?",
    "[02:44] 상대: 네, 목요일 오후 두 시요.",
]
_EX2_OUT = """### 핵심 요약
결제 페이지 시간 초과 오류를 줄이려고 시간 초과를 10초로 늘리고, 결제 버튼을 누르자마자 로딩 표시를 띄우기로 했다. 실패를 아무도 모르던 문제는 한 시간에 다섯 건이 넘으면 메신저로 알리게 해서 막는다. 할인 행사 대비 서버 증설은 다음 회의(목요일 오후 두 시)에서 정한다.
### 주요 내용
- **결제 오류**: 카드사 응답이 5초를 넘으면 시간 초과로 결제가 실패한다. 시간 초과를 늘리되 빈 화면이 길어지지 않게 버튼을 누르는 즉시 로딩 표시를 띄운다. [00:15]
- **할인 행사 대비**: 다음 달 행사 때 접속이 세 배쯤 늘 것으로 보여 서버를 늘릴지 따져 봐야 한다. [01:20]
- **오류 알림**: 지금은 결제가 실패해도 알 길이 없어, 한 시간에 다섯 건이 넘으면 메신저로 알림을 보낸다. [02:10]
### 결정 사항
- 결제 시간 초과를 10초로 늘리고 로딩 표시를 넣는다. [01:02]
- 다음 회의는 목요일 오후 두 시. [02:41]
### 할 일
- 로딩 표시 넣기, 버튼을 누르자마자 뜨게 (상대, 금요일까지) [01:05]
- 결제 오류 알림 붙이기 (상대, 이번 주 안) [02:25]
- 작년 행사 접속량 찾아보기 (메모)
### 질문과 확인할 것
- 행사 때 서버를 늘려야 하는가 (다음 회의에서 정함) [01:20]"""

_EX3_LINES = [
    "[00:02] 아 이거 켜졌나?",
    "[00:06] 네.",
    "[00:11] Thank you for the stand, okay.",
    "[00:19] 그거 그거 아까 그",
    "[00:23] 응? 뭐라고?",
    "[00:31] 그를 맞게 한다고 그래서",
    "[00:40] 아 진짜?",
    "[00:44] So, yeah.",
    "[00:52] 감사합니다.",
]
# 답에 구체적인 내용을 넣으면, 정리할 게 없는 실제 기록에서 모델이 이 예시 답을 그대로 옮겨 적었다
_EX3_OUT = """### 핵심 요약
짧은 말만 몇 마디 오갔고 알아들을 수 있는 내용이 거의 없어, 아직 정리할 것이 없다."""


def _user_message(elapsed: str, previous: str, new_lines: Sequence[str], memos: Sequence[str],
                  glossary: str = "") -> str:
    parts = [f"[경과 시간] {elapsed}"]
    if glossary:
        parts.append("[용어집]\n" + glossary)
    parts.append("[이전 요약]\n" + (previous.strip() or "(아직 없음 — 처음 작성)"))
    parts.append("[새로 들은 내용]\n" + ("\n".join(new_lines) if new_lines else "(새 내용 없음)"))
    parts.append("[사용자 메모]\n" + ("\n".join(memos) if memos else "(메모 없음)"))
    return "\n\n".join(parts)


_EXAMPLES = (
    (_user_message("01:40", "", _EX1_LINES, _EX1_MEMOS), _EX1_OUT),
    (_user_message("02:50", _EX1_OUT, _EX2_LINES, _EX1_MEMOS), _EX2_OUT),
    (_user_message("01:00", "", _EX3_LINES, []), _EX3_OUT),
)
_EXAMPLES_TEXT = "\n\n예시 (내용은 쓰지 말고 쓰는 법만 본다):\n\n" + "\n\n".join(
    f"<예시 {i} 요청>\n{u}\n<예시 {i} 답>\n{a}" for i, (u, a) in enumerate(_EXAMPLES, 1))

_FINAL_NOTE = (
    "\n\n이번이 회의가 끝난 뒤의 마지막 정리다. 처음부터 끝까지 전체를 다시 보고, 나중에 이 요약만 읽어도 "
    "무슨 회의였는지 알 수 있게 다듬어라. '핵심 요약'은 3~4문장, '주요 내용'은 주제 2~6개. "
    "내용이 적으면 짧게 쓴다. 칸을 채우려고 같은 내용을 되풀이하거나 '~에 대해 설명했다' 같은 빈 문장을 덧붙이지 않는다."
)


_COMPACT_SYSTEM = """너는 회의 요약을 다듬는 편집자다. 아래 [요약]의 '주요 내용'은 발언을 거의 하나씩 옮겨 적어 너무 길고 나열식이다.
같은 주제를 하나로 묶어 '주요 내용'을 주제 {n}개 이내로 다시 쓰고, '핵심 요약'도 전체를 보고 다시 써라.
앞부분 주제도 버리지 말고, 처음부터 끝까지 모든 시간대의 내용이 남도록 묶는다.

반드시 지킬 것:
- 각 주제는 '- **주제 이름**: 요점 한두 문장. [mm:ss]' 꼴로 쓴다. 끝의 시각은 그 주제가 처음 나온 시각 하나만, [요약]에 있던 시각으로.
- '~했다', '~이다' 로 끝나는 자연스러운 문장으로 핵심만 쓴다. 따옴표와 '화자 3' 같은 말한 사람 번호는 쓰지 않는다.
- 인사, 감사, 진행 멘트, 뜻이 통하지 않는 말, '~에 대해 설명했다'처럼 알맹이 없는 문장은 뺀다.
- 숫자, 이름, 기술 용어는 그대로 살린다. [요약]에 없는 사실은 지어내지 않는다.

형식 (이 두 칸만 쓴다):
### 핵심 요약
지금까지의 흐름과 요점을 2~3문장의 이어지는 글로.
### 주요 내용
- **주제 이름**: 요점. [mm:ss]
"""


_TS_LOOSE = re.compile(r"\[\s*(\d{1,2})\s*[:：,.;]\s*(\d{2})\s*\]")
_TS_BROKEN = re.compile(r"^(\s*[-*]\s*)\[(?!\d{2}:\d{2}\]|\d+:\d{2}:\d{2}\])[^\]\n]{1,10}\]\s*", re.M)
_TS_DOUBLE = re.compile(r"^(\s*[-*]\s*)\d{1,2}:\d{2}\s+(\[\d{2}:\d{2}\])", re.M)
_TS_ANY = re.compile(r"\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]")
_TS_PAREN = re.compile(r"\((\d{1,2}:\d{2}(?::\d{2})?(?:\s*[,，~\-–]\s*\d{1,2}:\d{2}(?::\d{2})?)*)\)")
_TS_MULTI = re.compile(r"\[(\d{1,2}:\d{2}(?::\d{2})?)(?:\s*[,，~\-–]\s*\d{1,2}:\d{2}(?::\d{2})?)+\]")


def clean_summary(text: str) -> str:
    """작은 모델이 가끔 내는 형식 실수를 바로잡는다: [0,23] → [00:23], [00:01, 00:05] → [00:01], 깨진 시각 표시 제거,
    괄호로 감싼 핵심 요약."""
    text = re.sub(r"</?\s*(?:요약|summary|정리)\s*>", "", text, flags=re.I)  # 모델이 감싼 꼬리표 <요약> … </요약>
    text = re.sub(r"[ \t]*·[ \t]*", ", ", text)  # 가운데 점은 쓰지 않는다 (2026-12-09 요청): 쉼표로
    text = _TS_PAREN.sub(r"[\1]", text)  # (00:08), (00:55, 01:50) → [00:08], [00:55, 01:50] (누를 수 있는 시각으로)
    text = _TS_LOOSE.sub(lambda m: f"[{int(m.group(1)):02d}:{m.group(2)}]", text)
    text = _TS_MULTI.sub(lambda m: f"[{m.group(1)}]", text)  # [00:01, 00:05, 01:44] → [00:01]
    text = _TS_DOUBLE.sub(r"\1\2", text)
    text = _TS_BROKEN.sub(r"\1", text)
    text = re.sub(r"(?<![\d,])(\d),(\d{1,2})%", r"\1\2%", text)  # 9,2% → 92% (작은 모델의 숫자 실수)
    text = re.sub(r" ?�+", "", text)  # 한글 한 글자를 다 내지 못한 깨진 글자
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("### ") and _section_key(line.strip()[4:]) == "핵심 요약" and i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            if nxt.startswith("(") and nxt.endswith(")"):
                lines[i + 1] = nxt[1:-1].strip()
            break
    return "\n".join(line.rstrip() for line in lines).strip()


_SECTIONS = ("핵심 요약", "주요 내용", "결정 사항", "할 일", "질문과 확인할 것")
# 예전 요약(한 줄 요약)이나 모델이 바꿔 쓴 제목도 같은 칸으로 본다
_ALIASES = {"한줄": "핵심 요약", "요약": "핵심 요약", "전체": "핵심 요약", "주제": "주요 내용", "내용": "주요 내용",
            "합의": "결정 사항", "질의": "질문과 확인할 것", "확인": "질문과 확인할 것"}


def _section_key(title: str) -> str | None:
    t = title.replace(" ", "").replace("*", "")
    for name in _SECTIONS:
        if t.startswith(name.replace(" ", "")[:2]):
            return name
    return _ALIASES.get(t[:2])


_NONE_RE = re.compile(r"^(?:아직|현재|지금까지|특별히|별도로|따로|이번에)?\s*(?:는|은)?\s*"
                      r"(?:정해진|확정된|언급된|나온|결정된|합의된)?\s*(?:것|내용|사항|바|항목)?\s*(?:은|이|는)?\s*"
                      r"(?:해당\s*)?(?:사항\s*)?없(?:음|다|습니다|어요)?$")


def _is_none_bullet(line: str) -> bool:
    """'- 아직 없음', '- 없음', '(해당 없음)', '- 확정된 것은 없다.' 처럼 내용이 없다는 줄 ('없어진 …' 같은 문장은 아님)."""
    s = _TS_ANY.sub("", line).replace("(메모)", "").strip().lstrip("-*• ").strip()
    s = s.strip("\"'“”()[].。!").strip()
    return len(s) <= 25 and bool(_NONE_RE.match(s))


_BULLET = ("-", "*", "•")
_MARK = re.compile(r"^\s*[-*•]\s*")
_TS_HEAD = re.compile(r"^[-*•]\s*(\[\d{1,2}:\d{2}(?::\d{2})?\]\s*)?")
_REF = re.compile(r"\s*[(\[]\s*(?:원문|번역)\s*[:：][^)\]]*[)\]]")
_PAREN_KO = re.compile(r"\(([^()]*[가-힣][^()]*)\)")
_GREETING = re.compile(r"인사(를|말을)?\s*(건넸|나눴|했|전했)|회의\s*시작을\s*알리|(감사|마무리)\s*인사")
_META = re.compile(r"(설명|소개|언급)(을|를)?\s*(진행)?했|에\s*대해\s*(간단히|구체적으로|자세히|세부적으로)?\s*(설명|이야기)")
_DECIDED = re.compile(r"결정(?:했|하였|됐|되었|함|하기로)|확정(?:했|하였|됐|되었|함)|합의(?:했|하였|함)|기로\s*(?:했|함|합의|결정)")
# 발언을 그대로 옮긴 불릿: '화자 3: "…"', '참석자: …', 뜻을 모르겠다는 불릿
_SPEAKER_HEAD = re.compile(r"^(?:\*\*)?(?:화자\s*\d+|참석자\s*\d*|상대|나|발언자\s*\d*)(?:\*\*)?\s*[:：]\s*")
# '"들은 말" – 설명' 꼴: 인용 뒤에 줄표, 쌍점으로 설명이 붙은 불릿
_QUOTED_LEAD = re.compile(r"^[\"“”'‘’][^\"“”'‘’]+[\"“”'‘’]\s*[,.]?\s*(?:[–—:]|-\s)\s*")
_UNCLEAR = re.compile(r"의미\s*(?:가\s*)?불(?:명확|분명)|뜻을?\s*알\s*수\s*없|알아듣기\s*어려|인식\s*오류로\s*보"
                      r"|혼란스러운\s*(?:대화|발언|분위기)|감사(?:의)?\s*(?:표현|인사)")


def _ts_sec(m: re.Match) -> int:
    a, b, c = int(m.group(1)), int(m.group(2)), m.group(3)
    return a * 3600 + b * 60 + int(c) if c else a * 60 + b


def _strip_ts(text: str) -> str:
    return re.sub(r"\s{2,}", " ", _TS_ANY.sub("", text)).strip()


def _ts_to_end(line: str) -> str:
    """불릿의 시각 표시를 끝으로 모은다: '- [02:54] **주제**: 내용' → '- **주제**: 내용 [02:54]'.
    여러 개면 가장 이른 것 하나만 (시각을 줄머리에 두면 모델이 발언을 하나씩 옮겨 적는다)."""
    mark = _MARK.match(line)
    if not mark:
        return line
    stamps = list(_TS_ANY.finditer(line))
    if not stamps:
        return line.rstrip()
    first = min(stamps, key=_ts_sec)
    body = _TS_ANY.sub("", line[mark.end():])
    body = re.sub(r"\(\s*[,·~\-–\s]*\)", "", body)  # 시각만 들어 있던 괄호
    body = re.sub(r"\s{2,}", " ", body).strip().rstrip(",;·—–-").strip()
    if body.startswith((":", "：", "—", "–")):
        body = body[1:].strip()
    return f"- {body} {first.group(0)}" if body else ""


_INPUT_MARKS = ("[경과 시간]", "[이전 요약]", "[새로 들은 내용]", "[사용자 메모]", "[용어집]")
_INPUT_FILLERS = ("(메모 없음)", "(새 내용 없음)", "(아직 없음 — 처음 작성)")
# 들은 기록 줄을 그대로 옮긴 것 ('[00:01] 화자 1: …', 불릿이 아님)
_COPIED_LINE = re.compile(r"^\s*\[\d{1,2}:\d{2}(?::\d{2})?\]\s")
_NOT_DONE = re.compile(r"(?:논의|확인|명시|언급|제시|결정|합의|답변)(?:되|하)지\s*않았")
_UTTER = re.compile(r"[\"“”][^\"“”]*\s[^\"“”]*[\"“”]")  # 띄어쓰기가 든 따옴표 인용 = 들은 말
_SECTION_LABEL = re.compile(r"^\*\*\s*(?:결정|할\s*일|질문|확인|메모|결론|기타)[^*]{0,20}\*\*")
# '정리할 내용이 없다' 는 핵심 요약에 한 번이면 된다. 불릿으로 남으면 주제처럼 계속 되살아난다
_EMPTY_ITEM = re.compile(r"(?:정리|요약|파악|추가)할\s*(?:만한\s*)?(?:내용|것)(?:이|은)?\s*(?:거의\s*)?(?:없|부족)"
                         r"|내용이\s*(?:부족|불충분|불분명|없어|없음|없다)|추가\s*내용\s*없"
                         r"|의미가\s*(?:분명|명확|뚜렷)하지\s*않|음성\s*인식\s*(?:오류|문제)"
                         r"|(?:구체적인|별다른|특별한|뚜렷한)\s*내용(?:은|이)?\s*(?:거의\s*)?없|요약\s*대상이\s*(?:되지\s*않|아니)")


def _tidy(lines: list[str], key: str) -> list[str]:
    """베껴 온 기록 줄, 받은 요청 조각을 지우고, 불릿 아래 줄로 이어 쓴 설명은 그 불릿에 붙인다
    ('- **장비**' + '  화자 1은 …' → '- **장비**: 화자 1은 …'). 핵심 요약에서 되풀이한 문장도 지운다."""
    out: list[str] = []
    for line in lines:
        s = line.strip()
        if _COPIED_LINE.match(s) or s.startswith(_INPUT_MARKS) or s in _INPUT_FILLERS:
            continue
        if (key != "핵심 요약" and s and not s.startswith(_BULLET) and out
                and out[-1].strip().startswith(_BULLET)):
            prev = out[-1].rstrip()
            out[-1] = prev + (": " if prev.endswith("**") else " ") + s
            continue
        out.append(line)
    if key == "핵심 요약":  # 같은 문장을 두 번 쓰거나, 앞 줄을 그대로 늘여 다시 쓴 것
        keys = [re.sub(r"\W", "", ln) for ln in out]
        out = [ln for i, ln in enumerate(out)
               if not keys[i] or not any((k == keys[i] and j < i) or (k != keys[i] and keys[i] in k)
                                         for j, k in enumerate(keys))]
    return out


def _norm(line: str) -> str:
    return re.sub(r"\W", "", _strip_ts(_MARK.sub("", line.strip())).replace("(메모)", "").replace("**", ""))


def _fix_bullet(line: str) -> str | None:
    """들은 문장을 그대로 옮긴 불릿을 고친다. 영어 원문 + (한국어) 꼴이면 한국어만, 한글이 하나도 없으면 버린다."""
    s = _REF.sub("", line.rstrip()).strip()
    mark = _MARK.match(s)
    body = s[mark.end():] if mark else s
    stamps = list(_TS_ANY.finditer(body))
    ts = f" {min(stamps, key=_ts_sec).group(0)}" if stamps else ""
    body = _strip_ts(body)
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
    return f"- {body}{ts}" if mark else body + ts


def _unquote(line: str) -> str | None:
    """'주요 내용' 에서 발언을 그대로 옮긴 불릿: '화자 3: "들은 말" – 설명' 은 설명만 남기고, 발언만 옮긴 것, 뜻을 모르겠다는 것은 버린다."""
    mark = _MARK.match(line)
    if not mark:
        return line
    stamps = list(_TS_ANY.finditer(line))
    ts = f" {min(stamps, key=_ts_sec).group(0)}" if stamps else ""
    body = _strip_ts(line[mark.end():])
    if _UNCLEAR.search(body):
        return None
    head = _SPEAKER_HEAD.match(body)
    rest = body[head.end():] if head else body
    lead = _QUOTED_LEAD.match(rest)
    if lead:  # '화자 3: "들은 말" – 설명' → 설명만 (문장 가운데의 따옴표는 문장이 깨지므로 건드리지 않는다)
        rest = rest[lead.end():].strip()
    elif head:  # '참석자: 들은 말 (풀이)' → 발언을 옮긴 불릿이라 버린다
        return None
    else:
        return line
    if len(re.findall(r"[가-힣]", rest)) < 10:  # 설명이라고 해도 '특정 장치에 대한 언급.' 정도뿐인 불릿
        return None
    return f"- {rest}{ts}"


_DECIDE_SAID = re.compile(r"결정합시다|결정하죠|결정하자|결정했습니다|하기로 합시다|하기로 하죠|하기로 결정|로 확정")
_LINE = re.compile(r"^\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s*[^:]{1,8}:\s*(.*?)(?:\s*\(원문:.*\))?\s*$")


def _bigrams(text: str) -> set[str]:
    t = re.sub(r"\W", "", _strip_ts(_MARK.sub("", text.strip())).replace("(메모)", "").replace("**", "")).lower()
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


def _fix_times(lines: list[str], known: Sequence[float]) -> list[str]:
    """[00:11] 처럼 분만 틀린 시각을 실제 발언 시각에 맞춘다. 실제 발언 시각과 맞는 표시는 건드리지 않는다."""
    out, prev = [], 0.0
    for line in lines:
        m = _TS_ANY.search(line) if _MARK.match(line) else None
        if not m or m.group(3):
            out.append(line)
            continue
        sec = _ts_sec(m)
        if not any(abs(sec - t) <= 2.5 for t in known):
            before = [t for t in known if t <= sec + 2.5]
            host = max(before) if before else None  # 그 시각을 품은 발언 (바로 앞에 시작한 발언)
            if host is not None and sec - host <= 15 and sec >= prev - 2.5:
                # 발언 도중의 시각을 적었다 (차례도 맞다): 분을 고치지 말고 그 발언이 시작한 시각으로
                # (예전에는 초만 같은 엉뚱한 앞 발언으로 바꿔 [01:56] → [00:55] 가 되었다)
                sec = int(host)
                line = line[:m.start()] + f"[{sec // 60:02d}:{sec % 60:02d}]" + line[m.end():]
            else:
                ss = int(m.group(2))
                cands = [t for t in known if abs(int(t) % 60 - ss) <= 1 or abs(int(t) % 60 - ss) >= 59]
                if cands:  # 차례가 어긋났거나 녹음보다 뒤: 분만 틀린 것으로 보고 같은 초의 발언에 맞춘다
                    best = min(cands, key=lambda t: (t < prev - 2.5, abs(t - prev)))
                    sec = int(best)
                    line = line[:m.start()] + f"[{sec // 60:02d}:{sec % 60:02d}]" + line[m.end():]
        prev = float(sec)
        out.append(line)
    return out


def _label(line: str) -> str:
    m = re.match(r"\*\*(.+?)\*\*", _MARK.sub("", line.strip()))
    return re.sub(r"\W", "", m.group(1)) if m else ""


def _first_sec(line: str) -> int | None:
    stamps = list(_TS_ANY.finditer(line))
    return min(_ts_sec(m) for m in stamps) if stamps else None


def _same_topic(a: str, b: str) -> bool:
    """같은 주제의 불릿인가: 주제 이름이 같거나, 시작 시각이 같거나, 내용이 많이 겹친다."""
    la, lb = _label(a), _label(b)
    if la and la == lb:
        return True
    ta, tb = _first_sec(a), _first_sec(b)
    if ta is not None and ta == tb:
        return True
    return _similar(a, b, 0.35)


def _by_time(lines: list[str]) -> list[str]:
    """주요 내용의 불릿을 시각 순으로 (시각 없는 불릿은 뒤로, 불릿이 아닌 줄은 앞에)."""
    plain = [ln for ln in lines if not ln.strip().startswith(_BULLET)]
    items = [ln for ln in lines if ln.strip().startswith(_BULLET)]
    order = sorted(range(len(items)), key=lambda i: (_first_sec(items[i]) is None, _first_sec(items[i]) or 0, i))
    return plain + [items[i] for i in order]


def _items(lines: list[str]) -> list[str]:
    return [ln for ln in lines if ln.strip().startswith(_BULLET) and not _is_none_bullet(ln)]


def count_main_items(text: str) -> int:
    """'주요 내용' 칸의 불릿 수."""
    _, _, body, _ = _parse(text)
    return len(_items(body.get("주요 내용", [])))


def ensure_sections(text: str, memos: Sequence[str] | None = None, previous: str = "",
                    new_lines: Sequence[str] = (), known_times: Sequence[float] = ()) -> str:
    """요약의 칸 구성을 바로잡는다 (작은 모델이 가끔 하는 실수들).

    - 불릿의 시각 표시는 끝으로 모은다 (여러 개면 가장 이른 것 하나).
    - (메모) 표시가 실제 메모와 상관없는 불릿에 붙어 있으면 뗀다 (memos 를 줄 때).
    - 들은 영어 문장을 그대로 옮긴 불릿은 한국어 부분만 남기거나 지운다.
    - '주요 내용' 에서 발언을 그대로 옮긴 불릿('화자 3: "…"')은 인용을 걷어 내고, 뜻을 모르겠다는 불릿은 지운다.
    - 메모에서 온 불릿((메모))이 '주요 내용' 에 있으면 할 일 / 질문과 확인할 것으로 옮긴다.
    - '결정 사항' 이 비었는데 '주요 내용' 에 "…로 결정했다" 같은 불릿이 있거나, 이번에 들은 말에
      "…로 결정합시다" 가 있으면 결정 사항에 넣는다.
    - [이전 요약]의 결정 사항, 할 일이 새 요약에서 통째로 빠졌으면 되살린다 (이미 정한 일은 사라지지 않는다).
    - 불릿의 [mm:ss] 가 실제 발언 시각(known_times) 어디에도 없고 분만 틀린 것 같으면 (예: 01:11 → 00:11) 바로잡는다.
    - 여러 칸에 같은(비슷한) 불릿이 겹치면 앞 칸 것만 남긴다.
    - 내용이 없는 칸('- 아직 없음', '- 없음' 뿐인 칸)은 제목째 뺀다.
    """
    if "### " not in text:
        return text
    head, order, body, titles = _parse(text)
    if any(ln.strip().startswith(_INPUT_MARKS) for ln in head):
        head = []  # 받은 요청([경과 시간] … [사용자 메모])을 답 앞에 되풀이한 것
    head = [ln for ln in _tidy(head, "핵심 요약") if not ln.strip().startswith("(")]
    for key, lines in body.items():
        lines = _tidy(lines, key)
        if key != "핵심 요약":
            lines = [x for x in (_ts_to_end(ln) for ln in lines) if x != ""]
        body[key] = lines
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
    # 1) 옮겨 적은 영어 문장, 발언 인용
    for key, lines in body.items():
        if key == "핵심 요약":
            continue
        fixed = []
        for line in lines:
            if key == "주요 내용":
                line = re.sub(r"\s*\(메모\s*[:：][^)]*\)", "", line)
            if line.strip().startswith(_BULLET) and not _is_none_bullet(line):
                line = _fix_bullet(line)
                if line is not None and _EMPTY_ITEM.search(line):
                    line = None
                if line is not None and key == "주요 내용":
                    line = _unquote(line)
                    if line is not None and _SECTION_LABEL.match(_MARK.sub("", line)):
                        line = None  # '- **결정 사항**: …' 처럼 주요 내용에 칸 이름을 주제로 세운 것
                elif line is not None and key in _SECTIONS[2:]:
                    if _NOT_DONE.search(line) or _UTTER.search(line):
                        line = None  # '…는 논의되지 않았다', '"이제 좀 되나?"' 같은 것은 결정, 할 일, 질문이 아니다
                if line is None:
                    continue
            fixed.append(line)
        body[key] = fixed
    # 1b) '주요 내용' 의 되풀이, 빈 불릿: 거의 같은 불릿, 인사, 진행 멘트, 다른 불릿을 "설명했다" 로만 되풀이한 것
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
    # 2) '주요 내용' 의 메모 불릿 → 할 일 / 질문과 확인할 것
    main = body.get("주요 내용")
    if main:
        keep = []
        for line in main:
            s = line.strip()
            if s.startswith(_BULLET) and _strip_ts(s).endswith("(메모)"):
                item = _MARK.sub("", s)
                dest = "질문과 확인할 것" if ("?" in item or "확인" in item) else "할 일"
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
                body.setdefault("결정 사항", []).append(f"- {m.group(2).strip()} [{m.group(1)}]")
    # 4) 이전 요약에 있던 주제, 결정 사항, 할 일이 통째로 빠졌으면 되살린다
    if previous.strip():
        _, _, prev_body, _ = _parse(previous)
        # 8B 모델은 새 내용을 쓰면서 앞 주제를 통째로 버리곤 했다 (9분 강연에서 앞 5분이 사라짐).
        # 빠진 주제를 되살려 시간순으로 두고, 너무 많아지면 SummaryWorker 가 묶어 다시 쓴다 (compact).
        new_main = _items(body.get("주요 내용", []))
        for line in _items(prev_body.get("주요 내용", [])):
            line = _ts_to_end(line.strip())
            if line and not any(_same_topic(line, other) for other in new_main):
                body.setdefault("주요 내용", []).append(line)
                new_main.append(line)
        if "주요 내용" in body:
            body["주요 내용"] = _by_time(body["주요 내용"])
        now_items = [ln for lines in body.values() for ln in _items(lines)]
        for name in ("결정 사항", "할 일"):
            for line in _items(prev_body.get(name, [])):
                if len(_items(body.get(name, []))) >= 12:
                    break
                if not any(_similar(line, other, 0.4) for other in now_items):
                    line = _ts_to_end(line.strip())
                    body.setdefault(name, []).append(line)
                    now_items.append(line)
    # 5) 칸끼리 겹치는 불릿
    seen: set[str] = set()
    kept: list[str] = []  # 결정 사항, 할 일, 질문에 남긴 불릿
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
    # 6) 내용 없는 칸은 뺀다 ('아직 없음' 으로 채운 칸이 줄지어 있으면 서식처럼 보인다)
    for name in _SECTIONS[1:]:
        if name in body:
            lines = [ln for ln in body[name] if ln.strip() and not _is_none_bullet(ln)]
            if lines:
                body[name] = lines
            else:
                del body[name]
    known = [n for n in _SECTIONS if n in body]
    extra = [k for k in order if k not in _SECTIONS]
    out = [ln for ln in head if ln.strip()]
    for key in known + extra:
        if out:
            out.append("")
        out.append(f"### {titles.get(key, key)}")
        out.extend(ln for ln in body[key] if ln.strip())
    return "\n".join(out).strip()


def clean_title(text: str) -> str:
    """모델이 낸 제목 다듬기: 첫 줄만, 앞의 '제목:', 따옴표, 끝의 마침표 떼기, 너무 길면 자르기."""
    line = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    line = re.sub(r"^(?:#+\s*|제목\s*[:：]\s*|[-*•]\s*)", "", line)
    line = line.strip(" \"'“”‘’「」『』.。")
    if len(line) > 30:
        line = line[:30].rstrip() + "…"
    return line if len(line) >= 2 else ""


class Summarizer:
    def __init__(self, cfg: Config, glossary=None, device: str | None = None):
        self.cfg = cfg
        self.glossary = glossary
        self.device = device or cfg.summary_device
        from .cloud import is_cloud

        from .gpu_llm import is_llama, resolve_summary_device

        self.device = resolve_summary_device(self.device, cfg.mt_device)
        if is_cloud(self.device):  # 클라우드 API
            from .cloud import CloudLLM

            self.llm = CloudLLM(cfg, "summary")
        elif is_llama(self.device):
            # NPU, Intel GPU 가 없는 PC (NVIDIA, AMD, Apple GPU): 번역과 같은 Gemma 4 엔진의 요약 슬롯에서
            from .gpu_llm import acquire

            self.llm = acquire(cfg, self.device, role="summary")
        else:
            self.llm = get_llm(cfg.summary_model, self.device, 4096)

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
        glossary = ""
        if self.glossary:
            terms = self.glossary.terms
            if len(terms) > 30:  # 많으면 지금까지 요약, 새 내용, 메모에 나온 용어만
                terms = self.glossary.relevant("\n".join([previous, *new_lines, *memos]), limit=40)
            if terms:
                glossary = self.glossary.for_prompt(terms)
        user = _user_message(elapsed, previous, new_lines, memos, glossary)
        system = _SYSTEM + _EXAMPLES_TEXT + (_FINAL_NOTE if final else "")
        def partial(text: str) -> None:  # 첫 제목부터만 보여 준다 (받은 요청을 되풀이하는 앞부분은 숨김)
            i = text.find("### ")
            if on_partial and i >= 0:
                on_partial(text[i:])

        out = self.llm.chat(system, user, max_new_tokens=1000 if final else 800,
                            on_partial=partial, should_stop=should_stop)
        out = clean_summary(out)
        if out.strip():  # 멈춤(should_stop)으로 빈 결과면 그대로
            out = ensure_sections(out, memos=memos, previous=previous, new_lines=new_lines,
                                  known_times=known_times)
            if not re.search(r"^### ", out, re.M):
                out = ""  # 요약 꼴이 아니다 (받은 요청만 되풀이하는 등): 이번 것은 버리고 다음 갱신 때 다시
        return out, time.perf_counter() - t0


    def make_title(self, summary: str) -> str:
        """회의 요약을 보고 기록 목록에 쓸 짧은 제목 (예: "라이다 전처리 지연 줄이기"). 못 만들면 ""."""
        body = _strip_ts(summary)[:1500].strip()
        if not body:
            return ""
        system = ("당신은 회의록 제목을 붙이는 도우미입니다. 요약을 읽고 회의의 주제를 6~20자의 짧은 한국어 명사구로 씁니다. "
                  "따옴표, 마침표, 날짜, '회의'라는 말 없이 제목만 출력합니다.")
        out = self.llm.chat(system, body, max_new_tokens=24)
        return clean_title(out)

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
        잘한다. 핵심 요약과 주요 내용만 새로 쓰고, 결정 사항, 할 일, 질문과 확인할 것은 원래 것을 그대로 둔다.
        결과가 이상하면 (비었거나 줄지 않았으면) 원래 요약을 돌려준다.
        """
        t0 = time.perf_counter()
        _, _, body, _ = _parse(summary)
        rest = "\n\n".join(f"### {name}\n" + "\n".join(ln for ln in body.get(name, []) if ln.strip())
                           for name in _SECTIONS[2:] if name in body)
        source = "### 주요 내용\n" + "\n".join(ln for ln in body.get("주요 내용", []) if ln.strip())
        one = "\n".join(ln for ln in body.get("핵심 요약", []) if ln.strip())
        user = f"[요약]\n### 핵심 요약\n{one}\n{source}"
        partial_cb = (lambda t: on_partial(t.rstrip() + "\n\n" + rest)) if on_partial else None
        out = self.llm.chat(_COMPACT_SYSTEM.format(n=max_items), user, max_new_tokens=700,
                            on_partial=partial_cb, should_stop=should_stop)
        out = clean_summary(out)
        dt = time.perf_counter() - t0
        _, _, new_body, _ = _parse(out)
        new_main = _items(new_body.get("주요 내용", []))
        if not new_main or len(new_main) >= count_main_items(summary):
            return summary, dt
        old_first = min((t for t in map(_first_sec, _items(body.get("주요 내용", []))) if t is not None), default=None)
        new_first = min((t for t in map(_first_sec, new_main) if t is not None), default=None)
        if old_first is not None and (new_first is None or new_first > old_first + 60):
            return summary, dt  # 묶다가 앞부분 주제를 버렸다 (다음 갱신 때 다시 묶는다)
        new_one = [ln for ln in new_body.get("핵심 요약", []) if ln.strip()] or [one]
        merged = ("### 핵심 요약\n" + "\n".join(new_one) + "\n\n### 주요 내용\n" + "\n".join(new_main)
                  + ("\n\n" + rest if rest else ""))
        return ensure_sections(merged, memos=memos, known_times=known_times), dt


_MAX_TOPICS = 7  # 중간 요약의 '주요 내용' 이 이보다 많으면 묶어 다시 쓴다 (5개로)
_MAX_TOPICS_FINAL = 6  # 마지막 정리는 6개로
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
        self._abort = False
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
        # _abort 는 여기서 되돌리지 않는다: 기다리는 사이 프로그램을 끄면(_abort=True) 마지막 요약도 건너뛰게
        # (다음 start() 에서 되돌린다)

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
                        break  # 마지막 정리인데 새 내용, 메모가 없으면 지금 요약을 그대로 쓴다 (다시 쓰면 지어내기 쉽다)
                elapsed = _fmt(now())
                memos = s.memo_lines()[-40:]
                text, dt = self.summarizer.summarize(
                    s.summary, lines, memos, elapsed, final=final and not more,
                    on_partial=self.on_partial, should_stop=self._should_stop,
                    known_times=[e.t0 for e in s.ordered_entries() if e.text],
                )
                if self._abort:
                    break
                if not text:
                    # 쓸 만한 요약이 안 나왔다: 생성 중 보이던 것을 지우고, 이 문장들은 다음 갱신 때 다시 요약한다
                    self.on_partial(s.summary)
                    break
                last = final and not more
                # 주제가 너무 많아지면 (발언을 하나씩 늘어놓기 시작했다는 뜻) 같은 주제끼리 묶어 다시 쓴다
                if text and count_main_items(text) > (_MAX_TOPICS_FINAL if last else _MAX_TOPICS):
                    text2, dt2 = self.summarizer.compact(
                        text, memos, _MAX_TOPICS_FINAL if last else _MAX_TOPICS - 2,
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
