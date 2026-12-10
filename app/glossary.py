"""용어집.

한 줄에 하나씩:
    LiDAR = 라이다          ← 원어 = 번역어 (번역할 때 이 번역어를 쓴다)
    closed-loop             ← 원어만 (정확한 철자로 인식, 번역하도록 힌트. 번역할지는 모델이 문맥으로 정한다)
    # 로 시작하면 주석

- 번역 LLM 에 "용어집" 으로 넘겨 번역어를 맞추고, 음성 인식이 비슷한 소리로 잘못 적은 단어
  (예: LiDAR → "rider")를 문맥에 맞게 바로잡게 한다.
- 음성 인식 장치가 NPU 가 아니면 Whisper 의 initial_prompt 로도 넘겨 인식 자체를 돕는다
  (NPU 의 Whisper 는 initial_prompt 를 지원하지 않는다). 다만 한국어, 일본어, 중국어를 받아 적을 때는
  넣지 않는다: 영어 힌트에 끌려 영어 문장을 지어낸다 (app/stt.py 의 _NO_HINT_LANGS).
- 요약 LLM 에도 같은 용어집을 넘긴다.
- 기본으로 끈다 (설정의 '용어집 쓰기', cfg.glossary_enabled). 끄면 용어를 적어 두어도 아무 데도 넘기지 않는다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .config import GLOSSARY_PATH


def _norm(text: str) -> str:
    """하이픈, 밑줄, 여러 칸 띄어쓰기를 한 칸으로."""
    return re.sub(r"[-‐–—_\s]+", " ", text).strip()

EXAMPLE = """# 용어집: 한 줄에 하나씩. "원어 = 번역어" 또는 원어만 적으세요.
# 예)
# LiDAR = 라이다
# perception module = 인지 모듈
# ROS 2
"""


@dataclass
class Term:
    source: str
    target: str = ""


class Glossary:
    def __init__(self, path: Path = GLOSSARY_PATH, enabled: bool = True):
        self.path = path
        self.terms: list[Term] = []
        self.enabled = enabled  # 끄면 용어가 있어도 받아 적기, 번역, 요약에 넘기지 않는다
        self.load()

    def load(self) -> None:
        self.terms = []
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for sep in ("=>", "->", "=", "→"):
                if sep in line:
                    src, tgt = line.split(sep, 1)
                    self.terms.append(Term(src.strip(), tgt.strip()))
                    break
            else:
                self.terms.append(Term(line))

    def text(self) -> str:
        return self.path.read_text(encoding="utf-8") if self.path.exists() else EXAMPLE

    def save_text(self, text: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(text, encoding="utf-8")
        self.load()

    def __bool__(self) -> bool:
        """쓸 용어가 있는가 (꺼 두었으면 False: 받아 적기, 번역, 요약이 모두 이것으로 판단한다)."""
        return self.enabled and bool(self.terms)

    def relevant(self, text: str, limit: int = 30) -> list[Term]:
        """text 에 나온 용어만 골라 준다 (용어집이 길 때 프롬프트에 다 넣지 않으려고).

        - 단어 단위로 맞춘다: "ROS" 가 "across" 에, "IV" 가 "five" 에 걸리지 않게.
        - 5글자 이하 대문자 약어(CAN, ROS, SAR …)는 대소문자까지 맞아야 한다: 일반 단어 "can" 에 걸리지 않게.
        - 하이픈과 띄어쓰기는 같게 본다: "closed-loop" 과 "closed loop".
        - 복수형도 맞춘다: "VLAs", "instructions", "trajectories".
        """
        hay = " " + _norm(text) + " "
        hay_low = hay.lower()
        out: list[Term] = []
        for t in self.terms:
            src = _norm(t.source)
            if not src:
                continue
            acronym = src.isupper() and len(src.replace(" ", "")) <= 5
            if acronym:
                body = re.escape(src) + "s?"
            else:
                src = src.lower()
                body = re.escape(src) + "(?:s|es)?"
                if src.endswith("y") and len(src) > 2:
                    body = "(?:" + body + "|" + re.escape(src[:-1]) + "ies)"
            pat = r"(?<![0-9A-Za-z])" + body + r"(?![0-9A-Za-z])"
            if re.search(pat, hay if acronym else hay_low):
                out.append(t)
                if len(out) >= limit:
                    break
        return out

    def for_prompt(self, terms: list[Term] | None = None) -> str:
        """LLM 프롬프트용 목록 (terms 를 주면 그것만).

        원어만 적은 용어는 "- 원어" 로만 넘긴다. "X → X" 로 넘겨 봤더니 8B 모델이 문장 전체를
        번역하지 않고 영어 그대로 내놓는 일이 생겼다.
        """
        lines = []
        for t in self.terms if terms is None else terms:
            lines.append(f"- {t.source} → {t.target}" if t.target else f"- {t.source}")
        return "\n".join(lines)

    def whisper_prompt(self, limit: int = 40) -> str:
        """Whisper initial_prompt 용 (바른 철자의 원어만, 짧게).

        "Sim Lingo = SimLingo" 처럼 잘못 들린 모양을 적은 줄은 넣지 않는다: 틀린 철자를 힌트로 주게 된다.
        """
        def key(s: str) -> str:
            return _norm(s).replace(" ", "").lower()

        canonical = {key(t.source): t.source for t in self.terms if " " not in t.source.strip()}
        words: list[str] = []
        for t in self.terms:
            src = t.source.strip()
            latin_target = t.target and not re.search(r"[가-힣]", t.target)
            if latin_target and key(t.target) != key(src):
                continue  # 들린 모양 = 바른 이름
            if " " in src and canonical.get(key(src), src) != src:
                continue  # "Alpa Mayo" (= Alpamayo 의 띄어 쓴 모양)
            if src not in words:
                words.append(src)
            if len(words) >= limit:
                break
        return f"Glossary: {', '.join(words)}." if words else ""


def strip_prompt_echo(text: str, prompt: str) -> str:
    """Whisper 가 initial_prompt 의 용어 나열을 받아 적은 앞부분을 떼어 낸다.

    조용하거나 잘 안 들리는 구간에서 "VLA, SimLingo, shaping atoms." 처럼 힌트의 용어를 쉼표로 늘어놓고
    시작하는 일이 있다. 맨 앞에 용어가 2개 이상 쉼표로 이어져 있을 때만 뗀다 (용어 하나로 시작하는 말은 그대로).
    """
    if not prompt or not text:
        return text
    terms = {t.strip().lower() for t in prompt.removeprefix("Glossary:").rstrip(".").split(",") if t.strip()}
    label = re.match(r"\s*glossary\s*:\s*", text, re.I)  # "Glossary:" 까지 받아 적은 경우
    rest = text[label.end():] if label else text
    n = 0
    while True:
        m = re.match(r"\s*([^,.]+?)\s*(?:,|\.(?:\s|$)|$)\s*", rest)
        if not m or not m.group(0) or m.group(1).lower() not in terms:
            break
        rest, n = rest[m.end():], n + 1
    if n >= 2 or label:
        return rest.strip()
    return text
