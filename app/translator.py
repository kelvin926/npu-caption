"""번역: LLM (기본 NPU, SK텔레콤 A.X 4.0 Light 7B int4-cw — 한국어 전용 모델)."""
from __future__ import annotations

import re
import time
from typing import Callable, Sequence

from .config import LANGUAGES, Config, model_dir
from .gpu_llm import is_llama
from .llm import get_llm, release_llm

# 지시문은 짧게, 사용자 차례에는 원문만 (A.X 4.0 모델 카드의 번역 예시와 같은 꼴).
# 실제 강연 40문장으로 비교해 보니, 규칙을 길게 적고 앞 문장을 <context> 로 함께 넘기던 방식은
# 7~8B 모델이 앞 문장을 다시 번역하거나 뒷이야기를 지어내는 일이 잦았다 (40문장 중 10개 안팎).
# 원문만 넘기면 그런 일이 거의 없고 프롬프트가 1/5 로 짧아 더 빠르다. 예시 문장도 넣지 않는다
# (작은 모델은 예시 번역을 그대로 베껴 냈다).
_SYSTEM = (
    "You are an AI expert who translates the sentences the user provides into natural, fluent {target}, "
    "the way an interpreter would say them at a talk or meeting. Do not add anything that is not in the "
    "original, drop filler words (um, you know, I mean), and output only the translation."
)
_SYSTEM_KO = (
    "당신은 사용자가 제공하는 영어 문장들을 한국어로 번역하는 AI 전문가입니다. "
    "강연, 회의에서 통역사가 말하듯 자연스러운 한국어 구어체 존댓말(-요, -습니다)로 옮기세요. "
    "원문에 없는 말은 덧붙이지 말고, um, you know, I mean 같은 군말은 빼고, 숫자는 아라비아 숫자로 씁니다. "
    "번역문만 출력합니다."
)

# 번역하지 않고 지시문에 대답한 말 ("지금 말씀하신 내용을 한국어로 자연스럽게 번역하면 다음과 같습니다.")
_META = re.compile(r"번역하면|번역해 ?드리|번역을 시작|번역하겠습니다|말씀하신 내용을|자연스러운 한국어|"
                   r"한국어로 (?:옮기|번역)|구어체로")

# 번역에 넘기기 전에 빼는 순수한 군소리 (화면의 원문은 그대로)
_DISFLUENCY = re.compile(r"(?<![\w'])(?:u+m+|u+h+|e+r+m*|hmm+|mm+|ah+)(?![\w'])[,.]?\s*", re.I)


def strip_disfluency(text: str) -> str:
    out = _DISFLUENCY.sub("", text).strip()
    return out or text


_LABEL = re.compile(r"(?:^|\n)\s*(?:번역문?|Translation)\s*[:：]\s*")


def _clean(text: str) -> str:
    text = re.sub(r"[ \t]*·[ \t]*", ", ", text.strip())  # 가운데 점은 쓰지 않는다 (2026-12-09 요청): 쉼표로
    for tag in ("<source>", "</source>", "<translation>", "</translation>"):
        text = text.replace(tag, "")
    text = text.strip()
    # 작은 모델이 "원문: … / 번역: …" 처럼 늘어놓으면 첫 "번역:" 뒤만
    m = _LABEL.search(text)
    if m:
        text = text[m.end():]
    text = "\n".join(ln for ln in text.splitlines() if not re.match(r"\s*(원문|Source)\s*[:：]", ln))
    # 번역 한 덩어리 뒤에 빈 줄을 두고 덧붙인 말(설명, 다음 내용 지어내기)은 버린다.
    # 다만 첫 덩어리가 "…번역하면 다음과 같습니다:" 같은 안내문이면 그다음 덩어리가 번역이다.
    paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()] or [""]
    text = paras[1] if len(paras) > 1 and _META.search(paras[0]) else paras[0]
    text = " ".join(text.split())
    return text.strip().strip('"“”').strip()


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!…。？！])\s+", text.strip()) if s.strip()]


def overlong(out: str, src: str) -> bool:
    """번역이 원문보다 지나치게 길다: 원문에 없는 말을 지어 붙였을 가능성이 크다.
    (한국어 번역은 보통 영어 원문 글자 수의 0.4~0.8배)"""
    return len(out) > max(30, 1.1 * len(src)) or len(_sentences(out)) > len(_sentences(src)) + 2


def trim_to_source(out: str, src: str) -> str:
    """그래도 길면 원문 문장 수(+1)까지만 남긴다."""
    sents = _sentences(out)
    keep = len(_sentences(src)) + 1
    return " ".join(sents[:keep]) if len(sents) > keep else out


# 한국어 번역에 섞이면 안 되는 문자: 태국어, 베트남어 성조 라틴, 키릴, 한자, 가나, 아랍, 데바나가리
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
    return min(MAX_NEW_TOKENS, 32 + len(text) // 2)


# NPU 는 프롬프트, 응답 길이를 정해 두고 컴파일한다 (정한 길이만큼 늘 계산하므로 짧을수록 빠르다).
# 번역 프롬프트는 지시문 + 용어 몇 개 + 원문 한두 문장이라 300 토큰을 넘는 일이 드물다.
# 같은 40문장 기준 (A.X 4.0 Light, NPU): 1024/256 → 평균 1.71초(첫 글자 0.96초),
# 512/192 → 1.30초(0.59초), 여기에 GENERATE_HINT=BEST_PERF → 1.25초 (첫 컴파일만 1분 정도 더 걸림).
MAX_PROMPT_TOKENS = 512
MAX_NEW_TOKENS = 192
NPU_PROPS = {"MIN_RESPONSE_LEN": MAX_NEW_TOKENS, "GENERATE_HINT": "BEST_PERF"}


class Translator:
    # 앞 문장을 참고로 함께 넘길지. 넘기면 7~8B 모델이 앞 문장까지 다시 번역하는 일이 잦아 기본은 끈다.
    use_context = False

    def __init__(self, cfg: Config, glossary=None, device: str | None = None,
                 on_status: Callable[[str], None] = lambda m: None):
        self.cfg = cfg
        self.glossary = glossary
        model = cfg.mt_model
        self.fallback = False
        self.device = device or cfg.mt_device
        from .cloud import is_cloud

        if is_cloud(self.device):  # 클라우드 API (Gemini)
            from .cloud import CloudLLM

            self.llm = CloudLLM(cfg, "mt", on_status=on_status)
        elif is_llama(self.device):
            # 내장 GPU(기본) 또는 외장 GPU (NVIDIA, AMD, Intel Arc), Apple GPU: Gemma 4 E4B GGUF 를 llama.cpp 로
            # (문장당 0.8초 / 0.4초 안팎). 요약이 같은 엔진을 함께 쓰면 그 엔진을 빌린다 (app/gpu_llm.py acquire)
            from .gpu_llm import acquire

            self.llm = acquire(cfg, self.device, on_status=on_status, role="mt")
        else:
            if not model_dir(model).exists() and model_dir(cfg.summary_model).exists():
                # 번역 모델을 아직 변환하지 않았으면 (setup.ps1 이 끝나기 전 등) 요약 모델로 대신 번역한다
                model, self.fallback = cfg.summary_model, True
            self.llm = get_llm(model, self.device, MAX_PROMPT_TOKENS, NPU_PROPS
                               if self.device.upper().startswith("NPU") else None)
        # 번역이 충분히 빨라서 말하는 도중(중간 결과)에도 미리 번역해 보여 줄 수 있는가
        self.fast = bool(getattr(self.llm, "fast", False))
        self.previews = bool(getattr(self.llm, "previews", True))  # 말하는 도중의 미리 번역을 하는가
        # 따로 띄운 엔진인가 (죽으면 못 한 문장을 다시 번역하고, 계속 실패하면 NPU 로 바꾼다)
        self.external = bool(getattr(self.llm, "external", False))
        # 화면에 보일 모델 이름 (외장 GPU 는 GGUF 파일로, NPU 는 A.X 또는 대신 쓰는 요약 모델)
        self.label = getattr(self.llm, "label", None) or ("Qwen3-8B" if self.fallback else "A.X")
        korean = cfg.target_language == "한국어"
        # 원문 언어 이름 ("영어", "일본어" …). 자동 감지면 "외국어".
        self.src_name = LANGUAGES.get(cfg.source_language, "외국어") if cfg.source_language not in ("auto", "ko") \
            else "외국어"
        self.system = (_SYSTEM_KO.replace("영어", self.src_name) if korean
                       else _SYSTEM.format(target=cfg.target_language))

    def close(self) -> None:
        """번역 엔진을 내린다 (장치를 바꿀 때): 외장 GPU 엔진은 끝내고, NPU 모델은 메모리에서 뺀다."""
        if hasattr(self.llm, "close"):
            self.llm.close()
        elif not self.fallback:  # 요약 모델로 대신 번역하던 것이면 요약이 계속 써야 하므로 내리지 않는다
            release_llm(self.llm)

    def _system(self) -> str:
        """지시문 + 설정의 '번역 지시 추가' (설정 창에서 바꾸면 다음 문장부터 바로 반영)."""
        extra = (getattr(self.cfg, "mt_extra_prompt", "") or "").strip()
        return f"{self.system} {extra}" if extra else self.system

    def _glossary_block(self, text: str) -> str:
        """이번 문장에 나온 용어만 한 줄로: "(용어: LiDAR = 라이다, VLA)".
        문장에 없는 용어까지 넣으면 모델이 그 용어로 없는 말을 지어냈다 ("VLA, SimLingo 같은 기술이 …").
        잘못 들린 말은 용어집의 "들린 모양 = 바른 이름" 줄과 음성 인식 힌트로 바로잡는다."""
        if not self.glossary:
            return ""
        found = self.glossary.relevant(text, limit=10)
        if not found:
            return ""
        return "(용어: " + ", ".join(f"{t.source} = {t.target}" if t.target else t.source for t in found) + ")\n"

    def _request(self, text: str, context: Sequence[str] = ()) -> str:
        pre = ""
        if self.use_context and context:
            pre = "(앞에서 한 말, 번역하지 마세요: " + " ".join(context[-2:]) + ")\n\n"
        return pre + self._glossary_block(text) + text

    def _single(self, text: str) -> str:
        """다시 번역할 때 쓰는 요청 (번역하라는 지시를 앞에 분명히 붙인다)."""
        ask = (f"다음 {getattr(self, 'src_name', '영어')}를 한국어로 번역하세요." if self.cfg.target_language == "한국어"
               else f"Translate into {self.cfg.target_language}:")
        return f"{ask}\n\n" + self._glossary_block(text) + text

    def _suspicious(self, out: str, text: str) -> bool:
        """번역이 이상해 보이는가: 깨진 글자(�)나 다른 문자권 글자가 섞였거나, 번역하지 않고 원문을
        그대로 냈거나, 질문을 번역하지 않고 대답한 것 같을 때."""
        if not out.strip() or "�" in out:  # 모델이 한글 한 글자를 다 내지 못하고 넘어가면 생긴다 ("닫힌 � 환경")
            return True
        if re.search(r"</?(?:context|glossary|source)", out):  # 지시문의 태그를 흘렸다
            return True
        if self.cfg.target_language == "한국어":
            if has_foreign_script(out, text):
                return True
            if _META.search(out) and not re.search(r"translat|korean", text, re.I):  # 번역 대신 안내문
                return True
            # 영어 문장인데 번역에 한글이 하나도 없다 (모델이 가끔 원문을 그대로 옮겨 적는다)
            if len(re.findall(r"[A-Za-z]{2,}", text)) >= 3 and not re.search(r"[가-힣]", out):
                return True
            if overlong(out, text):  # 앞 문장까지 번역했거나 뒷이야기를 지어냈다
                return True
        return text.rstrip().endswith("?") and "?" not in out

    def translate(
        self,
        text: str,
        context: Sequence[tuple[str, str]] = (),
        on_partial: Callable[[str], None] | None = None,
        abort: Callable[[], bool] | None = None,
    ) -> tuple[str, float]:
        """번역문과 걸린 시간(초)을 돌려준다. on_partial 이 있으면 생성 중간 결과를 계속 넘겨준다.

        context: 바로 앞 문장들의 (원문, 번역) 쌍. use_context 가 켜져 있을 때만 앞 원문을 참고로 넘긴다.
        abort: 참이 되면 생성을 멈추고 그때까지의 결과를 바로 돌려준다 (임시 번역을 그만둘 때).
        """
        t0 = time.perf_counter()
        text = strip_disfluency(destutter(text))
        ctx = [strip_disfluency(destutter(src)) for src, _ in context if src]
        user = self._request(text, ctx)
        latest = [""]

        def partial_cb(t: str) -> None:
            latest[0] = _clean(t)
            if on_partial:
                on_partial(collapse_repeats(latest[0]))

        looped = [False]

        def stop() -> bool:  # 같은 말을 되풀이하기 시작하면 바로 멈춘다
            if looping(latest[0]):
                looped[0] = True
            return looped[0] or bool(abort and abort())

        budget = token_budget(text)
        out = self.llm.chat(self._system(), user, max_new_tokens=budget, on_partial=partial_cb, should_stop=stop)
        out = collapse_repeats(_clean(out))
        if abort and abort():
            return out, time.perf_counter() - t0
        if looped[0] or self._suspicious(out, text):
            # 번역하라는 지시를 분명히 붙여 한 번 더 (되풀이로 멈췄으면 뒷부분이 잘려 있다)
            first, first_looped = out, looped[0]
            latest[0], looped[0] = "", False
            out = self.llm.chat(self._system(), self._single(text), max_new_tokens=budget, on_partial=partial_cb,
                                should_stop=stop)
            out = collapse_repeats(_clean(out))
            if (looped[0] and not first_looped) or (not out.strip() and first.strip()):
                out = first  # 다시 한 번이 오히려 되풀이에 빠졌거나 비었으면 처음 것
        out = re.sub(r"</?(?:context|glossary|source)>?", "", out).strip()
        if self.cfg.target_language == "한국어" and overlong(out, text):
            out = trim_to_source(out, text)
        if "�" in out or (self.cfg.target_language == "한국어" and has_foreign_script(out, text)):
            out = out.replace("�", "")
            if self.cfg.target_language == "한국어":
                out = _FOREIGN.sub("", out)
            out = re.sub(r"\s{2,}", " ", out).strip()  # 그래도 섞이면 그 글자만 지운다
        return out, time.perf_counter() - t0
