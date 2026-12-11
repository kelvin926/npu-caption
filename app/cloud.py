"""클라우드 API: 이 PC 의 하드웨어가 모자랄 때 받아 적기, 번역, 요약을 API 로 (고를 때만).

제공 회사는 Google AI Studio (Gemini) 하나: 번역, 요약, 받아 적기 (소리를 그대로 넣는다). SDK: google-genai
(Interactions API). 실시간 통역은 Gemini Live (app/cloud_live.py) 가 같은 키로 한다.
2026-12-11 Claude, OpenAI 는 뺐다 (Gemini Live 하나로 충분하다는 사용자 판단). 예전 설정에 적힌 claude, openai 는
gemini 로 읽는다 (model_for, 설정 v11). 비밀 보관함에 남은 예전 키는 지우지 않는다.

- 지연을 줄이려고 모두 스트리밍으로 받고(번역이 써지는 대로 자막에), 번역은 생각(추론)을 가장 낮게 둔다.
- 모델은 가장 싸고 빠른 것만 고를 수 있다 (Gemini Flash Lite).
- API 키는 OS 의 비밀 보관함(Windows 자격 증명 관리자, macOS 키체인, Linux Secret Service)에 둔다 (keyring).
  보관함을 쓸 수 없으면 환경 변수(GEMINI_API_KEY, GOOGLE_API_KEY)를 읽는다.
  키를 설정 파일이나 기록에 적지 않는다.
- 이 기능을 켜면 그 작업의 글(번역, 요약)이나 소리(받아 적기)가 그 회사로 나간다 (설정 창이 켜기 전에 알린다).
"""
from __future__ import annotations

import base64
import io
import os
import threading
import wave
from typing import Callable, Sequence

import numpy as np

CLOUD = "CLOUD"  # 설정의 장치 이름: 받아 적기(stt_device), 번역(mt_device), 요약(summary_device)

PROVIDER = "gemini"
PROVIDERS = {"gemini": "Gemini"}
PROVIDER_NAMES = {"gemini": "Google AI Studio (Gemini)"}
ENV_KEYS = {"gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
KEY_PAGES = {"gemini": "https://aistudio.google.com/apikey"}
STT_PROVIDERS = ("gemini",)

# 고를 수 있는 모델: 가장 싸고 빠른 것만 둔다 (2026-12-10 사용자 요청: 최대한 아끼면서 빠르게).
# 목록의 첫 번째가 기본. 예전 설정에 다른 모델(Gemini 4 등)이 적혀 있으면 기본으로 바꿔 쓴다 (model_for)
MODEL_CHOICES = {
    # 3.5 Flash Lite 가 첫 글자까지 더 빠르고(2.3초 안팎, 3.1 은 가끔 붐벼 503), 3.1 Flash Lite 는 조금 더 싸다
    "gemini": ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
}
STT_MODEL_CHOICES = {"gemini": ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]}
DEFAULT_MODELS = {
    **{(p, t): m[0] for p, m in MODEL_CHOICES.items() for t in ("mt", "summary")},
    **{(p, "stt"): m[0] for p, m in STT_MODEL_CHOICES.items()},
}
# 설정 창 목록에 모델 이름과 함께 보이는 요금 (2026-12-10 각 회사 요금표, 유료 등급, 글은 입력과 출력 백만 토큰당)
MODEL_NOTES = {
    "gemini-3.5-flash-lite": "빠름, 입력 $0.30, 출력 $2.50",
    "gemini-3.1-flash-lite": "쌈, 입력 $0.25, 출력 $1.50",
}
STT_MODEL_NOTES = {
    "gemini-3.5-flash-lite": "빠름, 1분에 약 $0.0005",
    "gemini-3.1-flash-lite": "1분에 약 $0.0008",
}
_KEYRING_SERVICE = "Live Translator"


# ====================================================================== API 키
def _keyring():
    try:
        import keyring

        return keyring
    except Exception:  # noqa: BLE001
        return None


def get_key(provider: str) -> str:
    """저장한 키(OS 비밀 보관함), 없으면 환경 변수. 없으면 ""."""
    kr = _keyring()
    if kr is not None:
        try:
            key = kr.get_password(_KEYRING_SERVICE, provider)
            if key:
                return key.strip()
        except Exception:  # noqa: BLE001  보관함이 없는 Linux 등
            pass
    for name in ENV_KEYS.get(provider, ()):
        if os.environ.get(name):
            return os.environ[name].strip()
    return ""


def key_source(provider: str) -> str:
    """키가 어디서 오는가: "saved" (보관함), "env" (환경 변수), "" (없음)."""
    kr = _keyring()
    if kr is not None:
        try:
            if kr.get_password(_KEYRING_SERVICE, provider):
                return "saved"
        except Exception:  # noqa: BLE001
            pass
    return "env" if any(os.environ.get(n) for n in ENV_KEYS.get(provider, ())) else ""


def set_key(provider: str, key: str) -> None:
    """키를 OS 비밀 보관함에 저장한다 (빈 문자열이면 지운다). 보관함이 없으면 RuntimeError."""
    kr = _keyring()
    if kr is None:
        raise RuntimeError("이 컴퓨터에서 비밀 보관함(keyring)을 쓸 수 없습니다. "
                           f"환경 변수 {ENV_KEYS[provider][0]} 로 키를 넣어 주세요")
    key = (key or "").strip()
    try:
        if key:
            kr.set_password(_KEYRING_SERVICE, provider, key)
        else:
            try:
                kr.delete_password(_KEYRING_SERVICE, provider)
            except Exception:  # noqa: BLE001  저장된 키가 없었다
                pass
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"키를 저장하지 못했습니다: {e}. 환경 변수 {ENV_KEYS[provider][0]} 로도 넣을 수 있습니다") from e


def mask(key: str) -> str:
    return (key[:7] + "…" + key[-4:]) if len(key) > 16 else ("…" if key else "")


# ====================================================================== 클라이언트
def _client(provider: str, key: str, timeout: float = 30.0):
    if provider == "gemini":
        from google import genai

        # 주소를 바꿔야 할 때 (사내 프록시, 시험용 가짜 서버)
        base = os.environ.get("GOOGLE_GEMINI_BASE_URL")
        return genai.Client(api_key=key, http_options={"base_url": base}) if base else genai.Client(api_key=key)
    raise ValueError(f"알 수 없는 API: {provider}")


def model_choices(provider: str, task: str) -> list[str]:
    """그 회사, 그 작업(mt, summary, stt)에 고를 수 있는 모델 (첫 번째가 기본)."""
    return list((STT_MODEL_CHOICES if task == "stt" else MODEL_CHOICES).get(provider, []))


def model_note(model: str, task: str) -> str:
    """설정 창 목록에 모델 이름 옆에 붙일 요금 설명."""
    return (STT_MODEL_NOTES.get(model) if task == "stt" else None) or MODEL_NOTES.get(model, "")


def model_for(cfg, task: str) -> tuple[str, str]:
    """(제공 회사, 모델): 설정에 고른 것. 비워 두었거나 고를 수 없는 모델(예전 판의 비싼 모델)이면 기본.
    제공 회사는 Gemini 하나 (예전 설정의 claude, openai 도 gemini 로)."""
    provider = getattr(cfg, f"cloud_{task}_provider", "") or PROVIDER
    if provider not in PROVIDERS:
        provider = PROVIDER
    model = (getattr(cfg, f"cloud_{task}_model", "") or "").strip()
    if model not in model_choices(provider, task):
        model = DEFAULT_MODELS.get((provider, task), "")
    return provider, model


def list_models(provider: str, key: str | None = None) -> list[str]:
    """그 회사에서 이 키로 쓸 수 있는 모델 이름들 (설정 창의 '목록 불러오기', 연결 확인). 토큰을 쓰지 않는다."""
    key = key or get_key(provider)
    if not key:
        raise RuntimeError("API 키가 없습니다")
    c = _client(provider, key, timeout=15.0)
    names = []
    for m in c.models.list():
        name = getattr(m, "name", "") or ""
        names.append(name.removeprefix("models/"))
    return sorted(n for n in names if n.startswith("gemini"))


# ====================================================================== 번역, 요약 (글)
class CloudLLM:
    """llm.LLM, gpu_llm.GpuLLM 과 같은 모양 (chat). 받는 대로 on_partial 로 흘려보낸다."""

    external = True  # 바깥 엔진: 실패하면 다시 시도하고, 계속 실패하면 이 PC 의 장치로 바꾼다

    def __init__(self, cfg, task: str, on_status: Callable[[str], None] = lambda m: None):
        self.task = task  # "mt" (번역) 또는 "summary"
        self.provider, self.model = model_for(cfg, task)
        key = get_key(self.provider)
        if not key:
            raise RuntimeError(f"{PROVIDERS[self.provider]} API 키가 없습니다. 설정 > 클라우드 API 에서 넣어 주세요")
        self.device = CLOUD
        self.label = f"{PROVIDERS[self.provider]} {self.model}"
        self.where = PROVIDERS[self.provider]
        self.fast = True
        # 말하는 도중의 미리 번역: 요청이 몇 배로 늘어 요금이 커지므로 켰을 때만
        self.previews = bool(getattr(cfg, "cloud_previews", False))
        self._client = _client(self.provider, key, timeout=30.0 if task == "mt" else 120.0)
        self.lock = threading.Lock()  # llm.release_llm 이 잡는다
        on_status(f"{self.label} 연결")

    def close(self) -> None:
        c, self._client = self._client, None
        try:
            if c is not None and hasattr(c, "close"):
                c.close()
        except Exception:  # noqa: BLE001
            pass

    def count_tokens(self, text: str) -> int:  # 대략 (요약이 길이를 가늠할 때)
        return max(1, len(text) // 3)

    def chat(self, system: str, user: str, max_new_tokens: int = 256, on_partial: Callable[[str], None] | None = None,
             should_stop: Callable[[], bool] | None = None, history: Sequence[tuple[str, str]] = ()) -> str:
        if self._client is None:
            raise RuntimeError(f"{self.label} 연결을 닫았습니다")
        acc: list[str] = []

        def emit(piece: str) -> bool:
            """조각을 모아 흘려보낸다. 그만두라면 False."""
            if piece:
                acc.append(piece)
                if on_partial:
                    on_partial("".join(acc))
            return not (should_stop and should_stop())

        self._gemini(system, user, history, emit)
        return "".join(acc).strip()

    def _gemini(self, system, user, history, emit) -> None:
        text = user
        if history:  # 앞 문장들은 맥락으로만 (다시 번역하지 않게)
            ctx = "\n".join(f"- {u} → {a}" for u, a in history)
            text = f"(앞에서 이미 번역한 문장, 참고만 하고 다시 번역하지 않음)\n{ctx}\n\n{user}"
        # 번역은 생각을 가장 적게(minimal), 요약은 낮게. 생각 정도를 받지 않는 모델이면 빼고 다시 (gemini_call)
        level = "minimal" if self.task == "mt" else "low"
        started = [False]

        def run(kw) -> None:
            for ev in self._client.interactions.create(**kw):
                if getattr(ev, "event_type", "") == "step.delta":
                    delta = getattr(ev, "delta", None)
                    if getattr(delta, "type", "") == "text":
                        started[0] = True
                        if not emit(getattr(delta, "text", "")):
                            return

        gemini_call(run, dict(model=self.model, system_instruction=system, input=text, stream=True), level, started)


def gemini_call(run: Callable[[dict], object], kw: dict, level: str, started: list | None = None):
    """thinking_level 을 넣어 부르고, 그 모델이 생각 정도를 받지 않는다는 오류(400)면 빼고 한 번 더.
    이미 글을 받기 시작했으면(started[0]) 다시 부르지 않는다 (같은 글이 두 번 나오지 않게)."""
    try:
        return run({**kw, "generation_config": {"thinking_level": level}})
    except Exception as e:  # noqa: BLE001
        if (started and started[0]) or "thinking" not in str(e).lower():
            raise
        return run(kw)


# ====================================================================== 받아 적기 (소리)
def wav_bytes(audio: np.ndarray, rate: int = 16000) -> bytes:
    """16 kHz mono float32 → WAV(16비트) 바이트."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


_LANG_NAMES = {"en": "English", "ko": "Korean", "ja": "Japanese", "zh": "Chinese", "es": "Spanish", "fr": "French",
               "de": "German", "vi": "Vietnamese", "ru": "Russian"}


class CloudSTT:
    """stt.SpeechRecognizer 의 엔진 (generate) 과 같은 모양: 한 마디(30초 이하)를 받아 글로."""

    def __init__(self, cfg):
        self.provider, self.model = model_for(cfg, "stt")
        key = get_key(self.provider)
        if not key:
            raise RuntimeError(f"{PROVIDERS[self.provider]} API 키가 없습니다. 설정 > 클라우드 API 에서 넣어 주세요")
        self.label = f"{PROVIDERS[self.provider]} {self.model}"
        self._client = _client(self.provider, key, timeout=30.0)

    def generate(self, audio: np.ndarray, language: str | None, prompt: str) -> str:
        data = wav_bytes(audio)
        lang = language if language and language not in ("auto", "latin") else None
        ask = ("Transcribe this audio verbatim in the language that is spoken"
               + (f" ({_LANG_NAMES.get(lang, lang)})" if lang else "")
               + ". Output only the transcript text. If there is no speech, output nothing.")
        if prompt:
            ask += f"\nTerms and the words said just before (for spelling only, do not repeat them): {prompt[-500:]}"
        kw = dict(model=self.model,
                  input=[{"type": "text", "text": ask},
                         {"type": "audio", "data": base64.b64encode(data).decode("ascii"), "mime_type": "audio/wav"}])
        res = gemini_call(lambda k: self._client.interactions.create(**k), kw, "minimal")
        return (getattr(res, "output_text", "") or "").strip()


def is_cloud(device: str) -> bool:
    return (device or "").strip().upper() == CLOUD
