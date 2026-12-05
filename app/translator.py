"""번역: LLM (기본 NPU, Qwen3-8B int4-cw)."""
from __future__ import annotations

import re
import time
from typing import Callable, Sequence

from .config import Config
from .llm import get_llm

_SYSTEM = (
    "You are a professional simultaneous interpreter for meetings and lectures. "
    "Translate ONLY the text inside <source>...</source> into natural, fluent {target}.\n"
    "Rules:\n"
    "- Earlier turns are the previous sentences of the same talk and their translations. Use them only to "
    "follow the flow. Never repeat or re-translate earlier sentences.\n"
    "- The source comes from live speech recognition: it may be a fragment or contain misheard words. "
    "Translate the intended meaning. If a word sounds similar to a glossary term (a likely mishearing), "
    "treat it as that term and use its glossary translation.\n"
    "- Use the glossary translations when given. Keep names and technical terms accurate.\n"
    "- Output ONLY the {target} translation of the source. No quotes, labels, notes or explanations."
)


def _clean(text: str) -> str:
    text = text.strip()
    for tag in ("<source>", "</source>", "<translation>", "</translation>"):
        text = text.replace(tag, "")
    text = text.strip().strip('"“”').strip()
    for prefix in ("번역:", "번역 :", "Translation:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text


# 한국어 번역에 섞이면 안 되는 문자: 태국어, 베트남어 성조 라틴, 키릴, 한자·가나, 아랍, 데바나가리
# (작은 모델이 가끔 다른 언어 토큰을 섞어 낸다: "아직 chưaทราบ합니다.")
_FOREIGN = re.compile("[\u0e00-\u0e7f\u1ea0-\u1eff\u01a0-\u01b0\u0110\u0111\u0400-\u04ff"
                      "\u3040-\u30ff\u4e00-\u9fff\u0600-\u06ff\u0900-\u097f]")


def has_foreign_script(text: str, source: str = "") -> bool:
    """번역문에 원문에도 없는 엉뚱한 문자권 글자가 있는가."""
    return any(ch not in source for ch in _FOREIGN.findall(text))


# 8B 모델은 더듬는 말("this, this, this guy's")을 번역하다 "그 말이, 그 말이, 그 말이, …" 처럼 같은 말을
# 끝없이 되풀이할 때가 있다. 그대로 두면 길이 한도까지 10초 넘게 생성해서 번역이 줄줄이 밀린다.
_SEP = r"[\s,.…~·]*"
_LOOP_TAIL = re.compile(r"(\S.{1,19}?)(?:" + _SEP + r"\1){4,}" + _SEP + r"$", re.S)  # 끝에서 5번째 반복 중
_LOOP_ANY = re.compile(r"(\S.{1,19}?)(?:" + _SEP + r"\1){3,}", re.S)  # 어디든 4번 이상
_STUTTER = re.compile(r"\b(\w+)(?:,?\s+\1\b)+", re.I)  # 원문의 더듬는 말: "this, this, this" → "this"


def collapse_repeats(text: str) -> str:
    """같은 말이 4번 이상 이어진 곳을 한 번으로 줄인다 (숫자만 되풀이된 것은 그대로)."""
    return _LOOP_ANY.sub(lambda m: m.group(0) if m.group(1).strip().isdigit() else m.group(1), text)


def looping(text: str) -> bool:
    """생성 중인 번역이 같은 말을 되풀이하는 중인가 (끝부분만 본다)."""
    m = _LOOP_TAIL.search(text[-160:])
    return bool(m) and not m.group(1).strip().isdigit()


def destutter(text: str) -> str:
    """번역에 넘길 원문에서 바로 이어 되풀이한 단어를 하나로 (화면의 원문은 그대로)."""
    return _STUTTER.sub(r"\1", text)


def token_budget(text: str) -> int:
    """번역 길이 한도 (토큰): 원문 길이에 맞춰. 한국어 번역은 보통 영어 원문 글자 수의 1/3 토큰 안팎."""
    return min(256, 48 + len(text) // 2)


class Translator:
    def __init__(self, cfg: Config, glossary=None):
        self.cfg = cfg
        self.glossary = glossary
        self.llm = get_llm(cfg.mt_model, cfg.mt_device, 1024)
        self.system = _SYSTEM.format(target=cfg.target_language)

    def _glossary_block(self, text: str, context: Sequence[str]) -> str:
        if not self.glossary:
            return ""
        terms = self.glossary.terms
        if len(terms) > 30:
            # 많으면 이번 문장·맥락에 나온 것 + 맨 위 핵심 15개만 (최대 25개).
            # 핵심 용어는 문장에 안 보여도 넣는다: 음성 인식이 "LiDAR" 를 "rider" 로 적는 것처럼
            # 잘못 들린 말은 글자로는 안 걸리므로, 번역 모델이 소리를 보고 바로잡게 한다.
            found = self.glossary.relevant(text + " " + " ".join(context), limit=25)
            terms = (found + [t for t in terms[:15] if t not in found])[:25]
        lines = self.glossary.for_prompt(terms)
        return "<glossary>\n" + lines + "\n</glossary>\n" if lines else ""

    def _single(self, text: str) -> str:
        """맥락 없이 다시 번역할 때 쓰는 요청 (번역하라는 지시를 앞에 분명히 붙인다)."""
        return (self._glossary_block(text, []) +
                f"Translate into {self.cfg.target_language}:\n<source>\n{text}\n</source>")

    def _suspicious(self, out: str, text: str) -> bool:
        """번역이 이상해 보이는가: 깨진 글자(�)나 다른 문자권 글자가 섞였거나, 번역하지 않고 원문을
        그대로 냈거나, 질문을 번역하지 않고 대답한 것 같을 때."""
        if "�" in out:  # 모델이 한글 한 글자를 다 내지 못하고 넘어가면 생긴다 ("닫힌 � 환경")
            return True
        if self.cfg.target_language == "한국어":
            if has_foreign_script(out, text):
                return True
            # 영어 문장인데 번역에 한글이 하나도 없다 (8B 모델이 가끔 원문을 그대로 옮겨 적는다)
            if len(re.findall(r"[A-Za-z]{2,}", text)) >= 3 and not re.search(r"[가-힣]", out):
                return True
        return text.rstrip().endswith("?") and "?" not in out

    def translate(
        self,
        text: str,
        context: Sequence[tuple[str, str]] = (),
        on_partial: Callable[[str], None] | None = None,
    ) -> tuple[str, float]:
        """번역문과 걸린 시간(초)을 돌려준다. on_partial 이 있으면 생성 중간 결과를 계속 넘겨준다.

        context: 바로 앞 문장들의 (원문, 번역) 쌍. 앞선 대화 차례로 넣으면 모델이 '이번 차례 원문만
        번역한다' 는 흐름을 따라가서, 앞 문장을 섞어 번역하는 일이 줄어든다.
        """
        t0 = time.perf_counter()
        text = destutter(text)
        history = [(f"<source>\n{destutter(src)}\n</source>", tgt) for src, tgt in context if src and tgt]
        user = self._glossary_block(text, [src for src, _ in context])
        user += f"<source>\n{text}\n</source>"
        latest = [""]

        def partial_cb(t: str) -> None:
            latest[0] = _clean(t)
            if on_partial:
                on_partial(collapse_repeats(latest[0]))

        looped = [False]

        def stop() -> bool:  # 같은 말을 되풀이하기 시작하면 바로 멈춘다
            if looping(latest[0]):
                looped[0] = True
            return looped[0]

        budget = token_budget(text)
        out = self.llm.chat(self.system, user, max_new_tokens=budget, on_partial=partial_cb, should_stop=stop,
                            history=history)
        out = collapse_repeats(_clean(out))
        if looped[0] or self._suspicious(out, text):
            # 맥락 없이, 번역하라는 지시를 분명히 붙여 한 번 더 (되풀이로 멈췄으면 뒷부분이 잘려 있다)
            first, first_looped = out, looped[0]
            latest[0], looped[0] = "", False
            out = self.llm.chat(self.system, self._single(text), max_new_tokens=budget, on_partial=partial_cb,
                                should_stop=stop)
            out = collapse_repeats(_clean(out))
            if looped[0] and not first_looped:
                out = first  # 다시 한 번이 오히려 되풀이에 빠졌으면 처음 것
        if "�" in out or (self.cfg.target_language == "한국어" and has_foreign_script(out, text)):
            out = out.replace("�", "")
            if self.cfg.target_language == "한국어":
                out = _FOREIGN.sub("", out)
            out = re.sub(r"\s{2,}", " ", out).strip()  # 그래도 섞이면 그 글자만 지운다
        return out, time.perf_counter() - t0
