"""클라우드 API: 이 PC 의 하드웨어가 모자랄 때 받아 적기, 번역, 요약을 API 로 (고를 때만).

제공 회사 (각 회사의 공식 Python SDK 로 부른다)
- Claude (Anthropic): 번역, 요약. 소리는 받지 않아 받아 적기는 할 수 없다. SDK: anthropic
- OpenAI (Codex 와 같은 API 키): 번역, 요약, 받아 적기 (gpt-transcribe). SDK: openai
- Google AI Studio (Gemini): 번역, 요약, 받아 적기 (소리를 그대로 넣는다). SDK: google-genai (Interactions API)

- 지연을 줄이려고 모두 스트리밍으로 받고(번역이 써지는 대로 자막에), 번역은 생각(추론)을 가장 낮게 둔다.
- API 키는 OS 의 비밀 보관함(Windows 자격 증명 관리자, macOS 키체인, Linux Secret Service)에 둔다 (keyring).
  보관함을 쓸 수 없으면 환경 변수(ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY)를 읽는다.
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

PROVIDERS = {"claude": "Claude", "openai": "OpenAI", "gemini": "Gemini"}
PROVIDER_NAMES = {"claude": "Claude (Anthropic)", "openai": "OpenAI (Codex 와 같은 키)", "gemini": "Google AI Studio (Gemini)"}
ENV_KEYS = {"claude": ("ANTHROPIC_API_KEY",), "openai": ("OPENAI_API_KEY",), "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
KEY_PAGES = {"claude": "https://platform.claude.com/settings/keys", "openai": "https://platform.openai.com/api-keys",
             "gemini": "https://aistudio.google.com/apikey"}
STT_PROVIDERS = ("openai", "gemini")  # Claude 는 소리를 받지 않는다

# 작업마다 기본 모델 (2026-12-10 각 회사 문서 기준). 설정 창에서 다른 모델을 고르거나 목록을 불러올 수 있다
DEFAULT_MODELS = {
    ("claude", "mt"): "claude-opus-5-5", ("claude", "summary"): "claude-opus-5-5",
    ("openai", "mt"): "gpt-6.1-terra", ("openai", "summary"): "gpt-6.2-astra", ("openai", "stt"): "gpt-transcribe",
    ("gemini", "mt"): "gemini-4-hydrogen", ("gemini", "summary"): "gemini-4-carbon", ("gemini", "stt"): "gemini-4-hydrogen",
}
MODEL_CHOICES = {
    "claude": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2"],
    "openai": ["gpt-6.1-terra", "gpt-6-luna", "gpt-6.2-astra", "gpt-6.2-sol"],
    "gemini": ["gemini-4-hydrogen", "gemini-4-carbon", "gemini-3.5-flash-lite"],
}
STT_MODEL_CHOICES = {"openai": ["gpt-transcribe", "gpt-live-transcribe"], "gemini": ["gemini-4-hydrogen"]}
# Claude 의 서버 쪽 대체(거절되면 같은 요청을 다른 모델로)가 되는 모델 (Haiku 는 없음)
_CLAUDE_FALLBACK = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5")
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
    if provider == "claude":
        import anthropic

        return anthropic.Anthropic(api_key=key, timeout=timeout, max_retries=1)
    if provider == "openai":
        import openai

        return openai.OpenAI(api_key=key, timeout=timeout, max_retries=1)
    if provider == "gemini":
        from google import genai

        # 주소를 바꿔야 할 때 (사내 프록시, 시험용 가짜 서버). Claude, OpenAI 는 SDK 가 ANTHROPIC_BASE_URL,
        # OPENAI_BASE_URL 을 스스로 읽는다
        base = os.environ.get("GOOGLE_GEMINI_BASE_URL")
        return genai.Client(api_key=key, http_options={"base_url": base}) if base else genai.Client(api_key=key)
    raise ValueError(f"알 수 없는 API: {provider}")


def model_for(cfg, task: str) -> tuple[str, str]:
    """(제공 회사, 모델): 설정에 고른 것, 모델을 비워 두었으면 그 회사의 기본 모델."""
    provider = getattr(cfg, f"cloud_{task}_provider", "") or ("openai" if task == "stt" else "claude")
    model = (getattr(cfg, f"cloud_{task}_model", "") or "").strip() or DEFAULT_MODELS.get((provider, task), "")
    return provider, model


def list_models(provider: str, key: str | None = None) -> list[str]:
    """그 회사에서 이 키로 쓸 수 있는 모델 이름들 (설정 창의 '목록 불러오기', 연결 확인). 토큰을 쓰지 않는다."""
    key = key or get_key(provider)
    if not key:
        raise RuntimeError("API 키가 없습니다")
    c = _client(provider, key, timeout=15.0)
    if provider == "claude":
        return sorted(m.id for m in c.models.list())
    if provider == "openai":
        ids = [m.id for m in c.models.list()]
        return sorted(i for i in ids if i.startswith(("gpt", "o")) and "embedding" not in i)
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

        if self.provider == "claude":
            self._claude(system, user, history, max_new_tokens, emit)
        elif self.provider == "openai":
            self._openai(system, user, history, max_new_tokens, emit)
        else:
            self._gemini(system, user, history, emit)
        return "".join(acc).strip()

    # ---------------------------------------------------------------- 회사마다
    def _claude(self, system, user, history, max_new_tokens, emit) -> None:
        messages = []
        for u, a in history:
            messages += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": user})
        # 최신 Claude 는 생각(thinking)을 끌 수 없어 노력(effort)으로 줄인다. 생각한 토큰도 max_tokens 에 들어가므로 넉넉히
        kw = dict(model=self.model, max_tokens=min(16000, max_new_tokens * 4 + 1024), system=system, messages=messages,
                  output_config={"effort": "low" if self.task == "mt" else "medium"})
        if self.model in _CLAUDE_FALLBACK:  # 거절되면 서버가 같은 요청을 알맞은 다른 모델로 이어 준다
            stream = self._client.beta.messages.stream(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
        else:
            stream = self._client.messages.stream(**kw)
        with stream as s:
            for text in s.text_stream:
                if not emit(text):
                    return
            final = s.get_final_message()
        if final.stop_reason == "refusal":
            raise RuntimeError(f"{self.label} 이 이 글을 처리하지 않았습니다 (거절)")

    def _openai(self, system, user, history, max_new_tokens, emit) -> None:
        items = []
        for u, a in history:
            items += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        items.append({"role": "user", "content": user})
        kw = dict(model=self.model, instructions=system, input=items, stream=True,
                  max_output_tokens=max(256, max_new_tokens * 2))
        effort = "none" if self.task == "mt" else "low"
        try:
            events = self._client.responses.create(reasoning={"effort": effort}, **kw)
        except Exception as e:  # noqa: BLE001  추론 정도를 받지 않는 모델이면 빼고 다시
            if "reasoning" not in str(e).lower() and "effort" not in str(e).lower():
                raise
            events = self._client.responses.create(**kw)
        try:
            for ev in events:
                kind = getattr(ev, "type", "")
                if kind == "response.output_text.delta":
                    if not emit(getattr(ev, "delta", "")):
                        return
                elif kind in ("response.failed", "error"):
                    raise RuntimeError(f"{self.label} 오류: {getattr(ev, 'error', None) or getattr(ev, 'message', '')}")
        finally:
            close = getattr(events, "close", None)
            if close:
                close()

    def _gemini(self, system, user, history, emit) -> None:
        text = user
        if history:  # 앞 문장들은 맥락으로만 (다시 번역하지 않게)
            ctx = "\n".join(f"- {u} → {a}" for u, a in history)
            text = f"(앞에서 이미 번역한 문장, 참고만 하고 다시 번역하지 않음)\n{ctx}\n\n{user}"
        level = "low" if self.task == "mt" else "medium"
        events = self._client.interactions.create(model=self.model, system_instruction=system, input=text, stream=True,
                                                  generation_config={"thinking_level": level})
        for ev in events:
            if getattr(ev, "event_type", "") == "step.delta":
                delta = getattr(ev, "delta", None)
                if getattr(delta, "type", "") == "text" and not emit(getattr(delta, "text", "")):
                    return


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
        if self.provider not in STT_PROVIDERS:
            raise RuntimeError(f"{PROVIDERS.get(self.provider, self.provider)} 는 소리를 받아 적지 못합니다 "
                               "(OpenAI 나 Gemini 를 고르세요)")
        key = get_key(self.provider)
        if not key:
            raise RuntimeError(f"{PROVIDERS[self.provider]} API 키가 없습니다. 설정 > 클라우드 API 에서 넣어 주세요")
        self.label = f"{PROVIDERS[self.provider]} {self.model}"
        self._client = _client(self.provider, key, timeout=30.0)

    def generate(self, audio: np.ndarray, language: str | None, prompt: str) -> str:
        data = wav_bytes(audio)
        lang = language if language and language not in ("auto", "latin") else None
        if self.provider == "openai":
            kw = {"model": self.model, "file": ("speech.wav", data, "audio/wav")}
            if lang:
                kw["language"] = lang
            if prompt:
                kw["prompt"] = prompt[-800:]
            res = self._client.audio.transcriptions.create(**kw)
            return (getattr(res, "text", "") or "").strip()
        ask = ("Transcribe this audio verbatim in the language that is spoken"
               + (f" ({_LANG_NAMES.get(lang, lang)})" if lang else "")
               + ". Output only the transcript text. If there is no speech, output nothing.")
        if prompt:
            ask += f"\nTerms and the words said just before (for spelling only, do not repeat them): {prompt[-500:]}"
        res = self._client.interactions.create(
            model=self.model,
            input=[{"type": "text", "text": ask},
                   {"type": "audio", "data": base64.b64encode(data).decode("ascii"), "mime_type": "audio/wav"}],
            generation_config={"thinking_level": "low"})
        return (getattr(res, "output_text", "") or "").strip()


def is_cloud(device: str) -> bool:
    return (device or "").strip().upper() == CLOUD
