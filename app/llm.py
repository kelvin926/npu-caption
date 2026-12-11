"""OpenVINO GenAI LLMPipeline 공용 래퍼.

같은 모델, 같은 장치를 번역과 요약이 함께 쓰면 한 번만 올리고 lock 으로 번갈아 쓴다.
"""
from __future__ import annotations

import re
import threading
from typing import Callable, Sequence

import openvino_genai as ov_genai

from .config import CACHE_DIR, model_dir

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_registry: dict[tuple, "LLM"] = {}
_registry_lock = threading.Lock()


def strip_think(text: str) -> str:
    text = _THINK_RE.sub("", text)
    if "<think>" in text:  # 아직 닫히지 않은 생각 블록 (스트리밍 중)
        text = text.split("<think>", 1)[0]
    # Gemma 4 의 생각 채널 ("<|channel>thought … <channel|>"): 생각을 꺼 두어도 혹시 나오면 지운다
    text = re.sub(r"<\|channel>.*?<channel\|>", "", text, flags=re.S)
    if "<|channel>" in text:
        text = text.split("<|channel>", 1)[0]
    return text.replace("</think>", "").strip()


class LLM:
    def __init__(self, model: str, device: str, max_prompt_len: int = 1024, extra_props: dict | None = None):
        path = model_dir(model)
        if not path.exists():
            from .osutil import SETUP_NAME

            raise FileNotFoundError(f"LLM 모델이 없습니다: {path}\n먼저 {SETUP_NAME} 을 실행하세요.")
        self.device = device
        is_npu = device.upper().startswith("NPU")
        tag = f"-p{max_prompt_len}" if is_npu and max_prompt_len != 1024 else ""
        cache = CACHE_DIR / f"{path.name}-{device.replace('.', '_')}{tag}"
        cache.mkdir(parents=True, exist_ok=True)
        props: dict = {"CACHE_DIR": str(cache)}
        if is_npu:
            props.update({"MAX_PROMPT_LEN": max_prompt_len, "MIN_RESPONSE_LEN": 256})
        if device.upper().startswith("GPU"):
            # 내장 GPU 기본값(KV 캐시 int8 압축)에서는 긴 요약을 다시 쓸 때 숫자, 시각이 깨지는 일이 있었다
            # (예: "30%" → "3,000m", "[00:23]" → "[00关心]"). f16 으로 두면 속도는 같고 깨짐이 사라진다.
            props["KV_CACHE_PRECISION"] = "f16"
        props.update(extra_props or {})
        self.pipe = ov_genai.LLMPipeline(str(path), device, **props)
        self.tok = self.pipe.get_tokenizer()
        self.lock = threading.Lock()
        # NPU 는 프롬프트 길이 한도를 넘으면 오류가 나므로, 넘칠 때는 오래된 맥락부터 뺀다
        self.max_prompt_len = max_prompt_len if is_npu else 0

    def _prompt(self, system: str, user: str, history: Sequence[tuple[str, str]]) -> str:
        messages = [{"role": "system", "content": system}]
        for u, a in history:
            messages += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": user})
        return self.tok.apply_chat_template(
            messages, add_generation_prompt=True, extra_context={"enable_thinking": False}
        )

    def count_tokens(self, text: str) -> int:
        return int(self.tok.encode(text, add_special_tokens=False).input_ids.data.shape[-1])

    def chat(
        self,
        system: str,
        user: str,
        max_new_tokens: int = 256,
        on_partial: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        history: Sequence[tuple[str, str]] = (),
    ) -> str:
        """history: 앞선 (사용자, 도우미) 대화 쌍. 번역에서는 (앞 원문, 그 번역) 을 넣어 맥락으로 쓴다."""
        history = list(history)
        prompt = self._prompt(system, user, history)
        if self.max_prompt_len:
            while history and self.count_tokens(prompt) > self.max_prompt_len - 8:
                history = history[1:]
                prompt = self._prompt(system, user, history)
            while len(user) > 40 and self.count_tokens(prompt) > self.max_prompt_len - 8:
                user = "…" + user[len(user) // 5:]  # 그래도 넘치면 요청의 앞부분부터 덜어 낸다
                prompt = self._prompt(system, user, history)
        gen = self.pipe.get_generation_config()
        gen.max_new_tokens = max_new_tokens
        gen.do_sample = False
        gen.apply_chat_template = False
        acc: list[str] = []

        def streamer(sub: str):
            acc.append(sub)
            if on_partial:
                partial = strip_think("".join(acc))
                if partial:
                    on_partial(partial)
            if should_stop and should_stop():
                return ov_genai.StreamingStatus.STOP
            return ov_genai.StreamingStatus.RUNNING

        use_streamer = on_partial is not None or should_stop is not None
        with self.lock:
            res = self.pipe.generate(prompt, gen, streamer=streamer if use_streamer else None)
        out = res.texts[0] if hasattr(res, "texts") else str(res)
        return strip_think(out)


def get_llm(model: str, device: str, max_prompt_len: int = 1024, extra_props: dict | None = None) -> LLM:
    is_npu = device.upper().startswith("NPU")
    key = (model, device.upper(), max_prompt_len if is_npu else 0, tuple(sorted((extra_props or {}).items())))
    with _registry_lock:
        if key in _registry:
            return _registry[key]
    # 올리는 데 몇 초~몇 분 걸리므로 잠금 밖에서 (그동안 화면 스레드가 다른 모델을 목록에서 빼도 멈추지 않게)
    llm = LLM(model, device, max_prompt_len, extra_props)
    with _registry_lock:
        return _registry.setdefault(key, llm)


def forget_llm(llm) -> None:
    """다음 get_llm 이 이 모델을 다시 주지 않게 목록에서만 뺀다 (곧 내릴 모델: 바로 다시 켜도 새로 올리게)."""
    with _registry_lock:
        for key in [k for k, v in _registry.items() if v is llm]:
            del _registry[key]


def release_llm(llm: LLM) -> None:
    """모델을 내린다 (메모리, 장치를 놓아 준다). 진행 중인 생성이 있으면 끝날 때까지 기다린다.
    다른 곳(예: 같은 모델, 장치를 함께 쓰는 번역과 요약)이 아직 붙잡고 있으면 그쪽이 놓을 때 사라진다."""
    if getattr(llm, "shared_engine", False):  # llama.cpp 엔진을 빌려 쓰던 것: 놓기만 (app/gpu_llm.py release)
        llm.close()
        return
    with _registry_lock:
        for key in [k for k, v in _registry.items() if v is llm]:
            del _registry[key]
    with llm.lock:
        llm.pipe = None
        llm.tok = None
    import gc

    gc.collect()
