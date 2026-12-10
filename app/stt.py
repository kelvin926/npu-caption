"""음성 인식: OpenVINO GenAI WhisperPipeline (Intel GPU, NPU, CPU), macOS 는 whisper.cpp 를 Metal(Apple GPU) 에서."""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import openvino_genai as ov_genai

from .config import CACHE_DIR, Config, model_dir
from .glossary import strip_prompt_echo

# 무음, 잡음에서 Whisper 가 자주 지어내는 문장들 (문장부호를 뗀 모양). 이것만 단독으로 나오면 버린다.
# 카페 녹음에서는 옆자리 말소리, 음악 구간(3~12초)마다 "감사합니다." 가 나왔다: 구간 길이와 상관없이 버린다.
_HALLUCINATIONS = {
    "thank you", "thanks for watching", "thank you for watching", "thank you very much", "thank you so much",
    "you", "bye", "so", "okay", "please subscribe",
    "구독과 좋아요 부탁드립니다", "시청해주셔서 감사합니다", "시청해 주셔서 감사합니다", "감사합니다", "감사합니다 감사합니다",
    "ご視聴ありがとうございました", "字幕由amara org社区提供", "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目",
}
# 용어 힌트("Glossary: LiDAR, VLA, …")는 영어 문장이다. 한국어, 일본어, 중국어를 받아 적을 때 넣으면 Whisper 가
# 작은 소리, 잡음 구간에서 그 말투를 따라 영어 문장을 지어낸다 ("Glossary, I'll try to do this." ← 실제로는
# "이거 하나는 깊게 해야겠다"). 그래서 이 언어들에는 넣지 않는다.
_NO_HINT_LANGS = {"ko", "ja", "zh"}
_HALLUCINATION_PATTERNS = [
    re.compile(r"(mbc|kbs|sbs|ytn)\s*뉴스", re.I),
    re.compile(r"자막\s*(제공|제작)"),
    re.compile(r"amara\.org", re.I),
]
_HANGUL = re.compile(r"[가-힣]")
_KANA = re.compile(r"[぀-ヿ]")
_HAN = re.compile(r"[一-鿿]")
_LATIN = re.compile(r"[A-Za-z]")


def script_language(text: str) -> str:
    """글자 종류로 언어를 짐작한다 (Whisper NPU 파이프라인은 감지한 언어를 돌려주지 않는다)."""
    counts = {
        "ko": len(_HANGUL.findall(text)),
        "ja": len(_KANA.findall(text)),
        "zh": len(_HAN.findall(text)),
        "latin": len(_LATIN.findall(text)),
    }
    if counts["ja"]:
        counts["ja"] += counts["zh"]  # 일본어는 한자 섞임
        counts["zh"] = 0
    lang, n = max(counts.items(), key=lambda kv: kv[1])
    return lang if n else ""


def _words(text: str) -> list[str]:
    return re.findall(r"[\w']+", text.lower())


def strip_context_echo(text: str, context: str) -> str:
    """앞에서 한 말(프롬프트)을 Whisper 가 다시 받아 적은 앞부분을 뗀다.

    프롬프트 끝의 몇 단어("the sort of the basic")를 되풀이하고 시작하면 그만큼 지운다.
    프롬프트와 거의 같은 말만 나왔으면 (조용한 구간에서 프롬프트를 베낀 것) 빈 문자열.
    """
    ctx, out = _words(context), _words(text)
    if not ctx or not out:
        return text
    if len(out) >= 4 and " ".join(out) in " ".join(ctx):
        return ""
    for k in range(min(len(ctx), len(out), 12), 2, -1):
        if ctx[-k:] == out[:k]:
            m = re.match(r"\W*" + r"\W+".join(re.escape(w) for w in out[:k]) + r"\W*", text, re.I)
            if m:
                return text[m.end():].strip()
    return text


def mostly_prompt_terms(text: str, prompt: str) -> bool:
    """받아 적은 글이 거의 다 힌트의 용어("Glossary: A, B, C.")로만 되어 있는가."""
    words = _words(text)
    if not prompt or not (len(words) >= 3 or "glossary" in words):
        return False
    terms = set(_words(prompt))
    return sum(w in terms for w in words) / len(words) >= 0.75


_LABEL = re.compile(r"(?:^|(?<=[.?!]\s))[A-Z][\w.'’-]*(?:[ ,]+[A-Z][\w.'’-]*){0,4}:\s+")

# Whisper 가 자막 데이터에서 배운 '화자 이름표' 를 지어낸다: "VLADIMIR GORGESEN, MD, Thank you.",
# "VLADIMIR GORGESON, Ph.D.: That's what…" (회의에 없는 이름이 대문자로 문장 앞에 붙고 번역에도 따라갔다).
_TITLE = r"(?:M\.?\s?D\.?|PH\.?\s?D\.?|Ph\.?\s?D\.?|DR\.?|Dr\.?|PROF\.?|Prof\.?|MR\.?|MRS\.?|MS\.?|JR\.?|SR\.?)"
_CAPS = r"[A-Z][A-Z'’\-]+\.?"
_SPEAKER_TAG = re.compile(rf"^\s*(?P<name>{_CAPS}(?:\s+{_CAPS}){{0,4}})(?P<title>\s*,\s*{_TITLE})?\s*[,:]\s*")
_NAME_ONLY = re.compile(rf"^\s*{_CAPS}(?:[\s,]+{_CAPS}){{1,8}}\s*[.,:!?]*\s*$")


def strip_speaker_tag(text: str) -> str:
    """문장 앞의 지어낸 화자 이름표를 뗀다. 이름표만 있으면 "" (대문자 두 단어 이상이거나 직함이 붙은 것만:
    'VLA, the model …' 같은 약어 하나는 그대로)."""
    if _NAME_ONLY.match(text):
        return ""
    m = _SPEAKER_TAG.match(text)
    if m and (len(m.group("name").split()) >= 2 or m.group("title")):
        return text[m.end():].strip()
    return text


def caps_gibberish(text: str, known: set[str] = frozenset()) -> bool:
    """대문자 이름만 줄줄이 늘어놓은 말 ("VLADIMIR GLAZERJANI, PROSECKER, RANGANI, PROSECKER, …")."""
    words = re.findall(r"[A-Za-z'’]+", text)
    caps = [w for w in words if len(w) >= 4 and w.isupper() and w.upper() not in known]
    return len(caps) >= 3 and len(caps) >= 0.5 * len(words)


def seeded_by_hint(text: str, terms: str) -> bool:
    """용어 힌트의 대문자 약어에 끌려 지어낸 이름: 'VLA' → 'VLADIMIR'. 힌트 없이 다시 받아 적는다."""
    acronyms = {w for w in re.findall(r"[A-Za-z0-9]+", terms) if len(w) >= 2 and w.isupper()}
    if not acronyms:
        return False
    for w in re.findall(r"[A-Za-z]+", text):
        if len(w) >= 5 and w.isupper() and w not in acronyms and any(w.startswith(a) for a in acronyms):
            return True
    return False


def clean_context(text: str, max_words: int = 25) -> str:
    """프롬프트로 넘길 앞말: 끝의 몇 단어만, "David Pérez, M.D.:" 같은 화자 이름표는 빼고."""
    text = _LABEL.sub("", text)
    return " ".join(text.split()[-max_words:])


def context_loop(text: str, context: str, seconds: float) -> bool:
    """앞말을 프롬프트로 줬더니 그 일부를 되풀이하거나, 소리 길이에 비해 말이 지나치게 많이 나왔다."""
    out = _words(text)
    if seconds > 0 and len(out) / seconds > 5.5 and len(out) > 12:
        return True
    ctx = _words(context)
    grams = {tuple(ctx[i:i + 3]) for i in range(len(ctx) - 2)}
    seen: dict[tuple, int] = {}
    for i in range(len(out) - 2):
        g = tuple(out[i:i + 3])
        if g in grams:
            seen[g] = seen.get(g, 0) + 1
            if seen[g] >= 2:
                return True
    return False


@dataclass
class STTResult:
    text: str
    language: str  # "en", "ko", "ja", "zh", "latin"(라틴 문자 언어) 또는 ""
    seconds: float  # 처리에 걸린 시간


class _WhisperCppMetal:
    """macOS: whisper.cpp (pywhispercpp) 로 Apple GPU(Metal) 에서 받아 적는다. OpenVINO 판과 같은 모델(turbo)."""

    def __init__(self, path):
        from pywhispercpp.model import Model

        # 설치판의 whisper.cpp 는 Metal 을 기본으로 쓴다 (안 되면 스스로 CPU 로). 기록은 그대로 앱 기록으로
        self.model = Model(str(path), redirect_whispercpp_logs_to=False, context_params={"use_gpu": True},
                           print_progress=False, print_realtime=False, print_timestamps=False)

    def generate(self, audio: np.ndarray, language: str | None, prompt: str) -> str:
        lang = language if language and language not in ("auto", "latin") else "auto"
        segments = self.model.transcribe(audio, language=lang, initial_prompt=prompt or "", translate=False,
                                         no_context=True, temperature=0.0, max_tokens=160)
        return " ".join(s.text.strip() for s in segments).strip()


class SpeechRecognizer:
    def __init__(self, cfg: Config, glossary=None):
        self.device = cfg.stt_device
        self.cfg = cfg
        self.glossary = glossary
        self.engine = None
        if (cfg.stt_device or "").upper() == "CLOUD":  # 클라우드 API (OpenAI, Gemini)
            from .cloud import CloudSTT

            self.engine = CloudSTT(cfg)
            self.pipe = None
            self._lock = threading.Lock()
            self.language = cfg.source_language or "auto"
            self._prompt_ok = True
            self._recent_scripts: deque[str] = deque(maxlen=6)
            return
        if (cfg.stt_device or "").upper() == "METAL":
            from .config import MODELS_DIR, STT_GGML

            path = MODELS_DIR / STT_GGML
            if not path.exists():
                from .osutil import SETUP_NAME

                raise FileNotFoundError(f"Whisper 모델(Metal 용)이 없습니다: {path}\n먼저 {SETUP_NAME} 을 실행하세요.")
            self.engine = _WhisperCppMetal(path)
            self.pipe = None
            self._lock = threading.Lock()
            self.language = cfg.source_language or "auto"
            self._prompt_ok = True
            self._recent_scripts: deque[str] = deque(maxlen=6)
            return
        path = model_dir(cfg.stt_model)
        if not path.exists():
            from .osutil import SETUP_NAME

            raise FileNotFoundError(f"Whisper 모델이 없습니다: {path}\n먼저 {SETUP_NAME} 을 실행하세요.")
        cache = CACHE_DIR / f"{path.name}-{cfg.stt_device.replace('.', '_')}"
        cache.mkdir(parents=True, exist_ok=True)
        self.pipe = ov_genai.WhisperPipeline(str(path), cfg.stt_device, CACHE_DIR=str(cache))
        self._lock = threading.Lock()
        self.language = cfg.source_language or "auto"
        # NPU 의 Whisper 는 initial_prompt 를 지원하지 않는다
        self._prompt_ok = not cfg.stt_device.upper().startswith("NPU")
        self._recent_scripts: deque[str] = deque(maxlen=6)

    def set_language(self, code: str) -> None:
        self.language = code or "auto"
        self._recent_scripts.clear()

    def _hint_ok(self, language: str | None) -> bool:
        """이 언어로 받아 적을 때 영어 용어 힌트를 넣어도 되는가 (_NO_HINT_LANGS 참고).
        자동 감지면 최근 문장들이 대부분 한국어, 일본어, 중국어였는지로 정한다."""
        if language in _NO_HINT_LANGS:
            return False
        if language in (None, "", "auto") and len(self._recent_scripts) >= 2:
            recent = list(self._recent_scripts)
            return max(set(recent), key=recent.count) not in _NO_HINT_LANGS
        return True

    def _prompt(self, context: str, hint: bool = True) -> str:
        """initial_prompt: 용어 힌트 + 바로 앞에서 한 말.

        말하다 잠깐 쉬면 구간이 끊기는데, 끊긴 뒤 구간만 따로 받아 적으면 Whisper 가 새 문장처럼
        대문자로 시작하고("Tutoring from tutors of my parents"), 앞 구간 끝에도 마침표를 찍는다.
        앞에서 한 말을 프롬프트 끝에 두면 그 말에 이어서 받아 적는다 (Whisper 의 긴 녹음 받아쓰기와 같은 방식)."""
        terms = self.glossary.whisper_prompt() if self.glossary and hint else ""
        return " ".join(p for p in (terms, context.strip()) if p)

    def _config(self, language: str | None, prompt: str):
        gen = self.pipe.get_generation_config()
        gen.task = "transcribe"
        gen.return_timestamps = False
        gen.max_new_tokens = 160
        if language and language not in ("auto", "latin"):
            gen.language = f"<|{language}|>"
        if prompt:
            gen.initial_prompt = prompt
        return gen

    def _generate(self, audio: np.ndarray, language: str | None, prompt: str) -> str:
        if self.engine is not None:
            return self.engine.generate(audio, language, prompt)
        res = self.pipe.generate(audio, self._config(language, prompt))
        return (res.texts[0] if res.texts else "").strip()

    def _run(self, audio: np.ndarray, language: str | None, context: str = "", hint: bool = True) -> str:
        prompt = self._prompt(context, hint) if self._prompt_ok else ""
        try:
            text = self._generate(audio, language, prompt)
        except RuntimeError:
            if not prompt:
                raise
            self._prompt_ok = False  # 이 장치에서 initial_prompt 가 안 되면 끄고 다시
            text = self._generate(audio, language, "")
            prompt = ""
        if prompt and hint and self.glossary:
            terms = self.glossary.whisper_prompt()
            if mostly_prompt_terms(text, terms) or seeded_by_hint(text, terms):
                # 말 대신 힌트의 용어 나열만 받아 적었다 ("Glossary, SimLingo, LinkVLA,"): 12초 말이 통째로
                # 사라진 적이 있다. 힌트 없이 다시 받아 적는다.
                return self._run(audio, language, context, hint=False)
            text = strip_prompt_echo(text, terms)  # 앞부분에만 용어를 늘어놓았으면 그 부분만 뗀다
        if prompt and context:
            if context_loop(text, context, audio.size / 16000):
                # 앞에서 한 말에 끌려 그 말투("David Pérez, M.D.: Yeah.")를 되풀이했다: 앞말 없이 다시
                return self._run(audio, language, "", hint)
            text = strip_context_echo(text, context)
        return text

    def transcribe(self, audio: np.ndarray, context: str = "") -> STTResult:
        """context: 같은 사람이 바로 앞에서 한 말 (이어지는 말이면). 없으면 ""."""
        t0 = time.perf_counter()
        if audio.size < int(0.3 * 16000):
            return STTResult("", "", 0.0)
        # Whisper 는 30초 창을 쓰므로 넘치면 뒤 30초만 사용 (분할기가 12초로 자르므로 보통 해당 없음)
        audio = np.ascontiguousarray(audio[-30 * 16000:], dtype=np.float32)
        lang = self.language
        context = clean_context(context) if context else ""
        with self._lock:
            text = self._run(audio, lang, context, hint=self._hint_ok(lang))
            if lang == "ko" and context and (_HAN.search(text) or _KANA.search(text)):
                # 앞말을 프롬프트로 줬더니 한국어 문장 중간에 중국어가 끼었다 ("근데 실폐的特性 괜찮은"): 앞말 없이 다시
                text = self._run(audio, lang, "", hint=False)
            script = script_language(text)
            if lang == "auto" and text:
                # 자동 감지는 짧은 영어 문장을 한국어로 '소리 나는 대로' 적는 일이 잦다.
                # 최근 문장들이 대부분 다른 언어였는데 이번만 한국어로 나오면 그 언어로 다시 인식한다.
                majority = max(set(self._recent_scripts), key=list(self._recent_scripts).count) \
                    if len(self._recent_scripts) >= 2 else ""
                if script == "ko" and majority and majority != "ko" and audio.size < 16000 * 5:
                    retry_lang = "en" if majority == "latin" else majority
                    text = self._run(audio, retry_lang, context, hint=self._hint_ok(retry_lang))
                    script = script_language(text)
            if script:
                self._recent_scripts.append(script)
        if lang not in ("auto", ""):
            out_lang = lang
        else:
            out_lang = {"latin": "en"}.get(script, script)
        dt = time.perf_counter() - t0
        text = strip_speaker_tag(text)
        glossary = getattr(self, "glossary", None)
        known = {t.source.upper() for t in glossary.terms} if glossary else set()
        if self._is_hallucination(text, audio) or caps_gibberish(text, known):
            text = ""
        return STTResult(text=text, language=out_lang, seconds=dt)

    @staticmethod
    def _is_hallucination(text: str, audio: np.ndarray) -> bool:
        t = text.strip().lower()
        if not t:
            return True
        if re.sub(r"[\s.,!?~…。！？、]+", " ", t).strip() in _HALLUCINATIONS:
            return True
        if any(p.search(t) for p in _HALLUCINATION_PATTERNS):
            return True
        # 같은 글자/단어가 비정상적으로 반복되는 경우
        if re.search(r"(.{2,12}?)\1{5,}", t):
            return True
        return False
