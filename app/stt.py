"""음성 인식: OpenVINO GenAI WhisperPipeline (기본 NPU)."""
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

# 무음·잡음에서 Whisper 가 자주 지어내는 문장들 (짧은 구간에서 단독으로 나오면 버린다)
_HALLUCINATIONS = {
    "thank you", "thank you.", "thanks for watching", "thanks for watching!", "thank you for watching",
    "thank you for watching.", "you", "bye", "bye.", "so", "okay.", "please subscribe",
    "구독과 좋아요 부탁드립니다", "시청해주셔서 감사합니다", "시청해 주셔서 감사합니다", "감사합니다.",
    "ご視聴ありがとうございました", "字幕由amara.org社区提供", "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目",
}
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


@dataclass
class STTResult:
    text: str
    language: str  # "en", "ko", "ja", "zh", "latin"(라틴 문자 언어) 또는 ""
    seconds: float  # 처리에 걸린 시간


class SpeechRecognizer:
    def __init__(self, cfg: Config, glossary=None):
        self.cfg = cfg
        self.glossary = glossary
        path = model_dir(cfg.stt_model)
        if not path.exists():
            raise FileNotFoundError(f"Whisper 모델이 없습니다: {path}\n먼저 setup.ps1 을 실행하세요.")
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

    def _config(self, language: str | None, use_prompt: bool):
        gen = self.pipe.get_generation_config()
        gen.task = "transcribe"
        gen.return_timestamps = False
        gen.max_new_tokens = 160
        if language and language not in ("auto", "latin"):
            gen.language = f"<|{language}|>"
        if use_prompt and self.glossary:
            prompt = self.glossary.whisper_prompt()
            if prompt:
                gen.initial_prompt = prompt
        return gen

    def _run(self, audio: np.ndarray, language: str | None) -> str:
        use_prompt = self._prompt_ok and bool(self.glossary)
        try:
            res = self.pipe.generate(audio, self._config(language, use_prompt))
        except RuntimeError:
            if not use_prompt:
                raise
            self._prompt_ok = False  # 이 장치에서 initial_prompt 가 안 되면 끄고 다시
            res = self.pipe.generate(audio, self._config(language, False))
            use_prompt = False
        text = (res.texts[0] if res.texts else "").strip()
        if use_prompt:  # 힌트의 용어 나열을 그대로 받아 적었으면 그 부분은 뗀다
            text = strip_prompt_echo(text, self.glossary.whisper_prompt())
        return text

    def transcribe(self, audio: np.ndarray) -> STTResult:
        t0 = time.perf_counter()
        if audio.size < int(0.3 * 16000):
            return STTResult("", "", 0.0)
        # Whisper 는 30초 창을 쓰므로 넘치면 뒤 30초만 사용 (분할기가 12초로 자르므로 보통 해당 없음)
        audio = np.ascontiguousarray(audio[-30 * 16000:], dtype=np.float32)
        lang = self.language
        with self._lock:
            text = self._run(audio, lang)
            script = script_language(text)
            if lang == "auto" and text:
                # 자동 감지는 짧은 영어 문장을 한국어로 '소리 나는 대로' 적는 일이 잦다.
                # 최근 문장들이 대부분 다른 언어였는데 이번만 한국어로 나오면 그 언어로 다시 인식한다.
                majority = max(set(self._recent_scripts), key=list(self._recent_scripts).count) \
                    if len(self._recent_scripts) >= 2 else ""
                if script == "ko" and majority and majority != "ko" and audio.size < 16000 * 5:
                    retry_lang = "en" if majority == "latin" else majority
                    text = self._run(audio, retry_lang)
                    script = script_language(text)
            if script:
                self._recent_scripts.append(script)
        if lang not in ("auto", ""):
            out_lang = lang
        else:
            out_lang = {"latin": "en"}.get(script, script)
        dt = time.perf_counter() - t0
        if self._is_hallucination(text, audio):
            text = ""
        return STTResult(text=text, language=out_lang, seconds=dt)

    @staticmethod
    def _is_hallucination(text: str, audio: np.ndarray) -> bool:
        t = text.strip().lower()
        if not t:
            return True
        if t in _HALLUCINATIONS and audio.size < 16000 * 4:
            return True
        if any(p.search(t) for p in _HALLUCINATION_PATTERNS):
            return True
        # 같은 글자/단어가 비정상적으로 반복되는 경우
        if re.search(r"(.{2,12}?)\1{5,}", t):
            return True
        return False
