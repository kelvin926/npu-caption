"""llama.cpp 로 번역 모델을 돌리는 엔진: 내장 GPU(Intel Arc, 기본) 또는 외장 NVIDIA(RTX 5070 등, 고를 때).

OpenVINO 는 NVIDIA 를 OpenCL 로만 써서 문장당 13초가 걸렸다. 그래서 llama.cpp 의 llama-server(Vulkan 빌드)를
따로 띄워 번역 모델(GGUF)을 올리고 HTTP(127.0.0.1)로 주고받는다.
llm.LLM 과 같은 chat()을 제공하므로 번역기는 엔진을 몰라도 된다.

- 엔진: DATA_DIR/llama/llama-server.exe (scripts/setup_dgpu.py 가 받는다)
- 모델: MODELS_DIR/<cfg.mt_gguf> (기본 Google Gemma 4 E4B QAT 4비트). 없으면 예전 A.X 4.0 Light GGUF.
  실제 회의 50문장 비교(2026-12-09): Gemma 4 E4B 가 A.X 보다 잘못 옮긴 문장이 15 → 6 개로 적고 말투가 통역처럼
  자연스러웠다. MTP(여러 토큰을 미리 맞혀 보는 작은 머리, 0.06GB)를 함께 올리면 문장당 0.34초로 A.X(0.39초)보다 빠르다.
- 대화 형식: A.X 는 예전처럼 직접 만들고, 다른 모델은 GGUF 안의 형식을 서버(/apply-template)로 만든다.
- 프로그램이 어떻게 끝나든 엔진도 같이 끝나도록 Windows 작업 개체(Job)에 넣는다 (외장 GPU 가 잠들 수 있게).
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

from .config import DATA_DIR, LOG_DIR, MODELS_DIR, Config, model_dir
from .llm import strip_think

LLAMA_DIR = DATA_DIR / "llama"
SERVER_EXE = LLAMA_DIR / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
NVIDIA = "NVIDIA"  # 설정의 장치 이름 (번역만): 외장 GPU (NVIDIA 뿐 아니라 AMD, Intel Arc 외장도. 예전 이름 그대로 둔다)
IGPU = "IGPU"  # 설정의 장치 이름 (번역만): 내장 GPU 에서 llama.cpp (OpenVINO 의 "GPU.0" 과 따로)
CPU_LLAMA = "CPU_LLAMA"  # 설정의 장치 이름 (번역만): GPU 가 없을 때 CPU 에서 llama.cpp (문장당 2.6초 안팎)
_CTX = 4096
_STOPS = ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]


def is_nvidia(device: str) -> bool:
    """외장 GPU 인가 (설정 값 NVIDIA: 이름은 예전 그대로지만 AMD, Intel Arc 외장 GPU 도 이것으로 쓴다)."""
    return (device or "").strip().upper() in ("NVIDIA", "CUDA", "DGPU")


def is_igpu(device: str) -> bool:
    return (device or "").strip().upper() == IGPU


def is_cpu_llama(device: str) -> bool:
    return (device or "").strip().upper() == CPU_LLAMA


def is_llama(device: str) -> bool:
    """llama.cpp 엔진(이 파일)으로 번역하는 장치인가 (외장 GPU, 내장 GPU, 또는 CPU)."""
    return is_nvidia(device) or is_igpu(device) or is_cpu_llama(device)


LEGACY_GGUF = "A.X-4.0-Light-Q4_K_M.gguf"  # 2026-12-09 까지의 외장 GPU 번역 모델


def gguf_path(cfg: Config) -> Path:
    """쓸 번역 모델 파일. 설정의 파일이 아직 없으면(새 모델을 안 받았으면) 예전 A.X 파일로."""
    p = MODELS_DIR / cfg.mt_gguf
    if not p.exists() and (MODELS_DIR / LEGACY_GGUF).exists():
        return MODELS_DIR / LEGACY_GGUF
    return p


def draft_path(cfg: Config, model: Path) -> Path | None:
    """함께 올릴 MTP 머리 파일 (모델과 짝이 맞을 때만: Gemma 4 E4B)."""
    name = (getattr(cfg, "mt_gguf_draft", "") or "").strip()
    if not name or "a.x" in model.name.lower():
        return None
    p = MODELS_DIR / name
    return p if p.exists() else None


def model_label(model: Path) -> str:
    """화면에 보일 짧은 이름."""
    n = model.name.lower()
    if "gemma-4" in n:
        return "Gemma 4" + (" 12B" if "12b" in n else "")
    if "a.x" in n:
        return "A.X"
    return model.stem.split("-Q")[0].split("_q")[0]


def missing(cfg: Config) -> str:
    """준비가 안 됐으면 이유, 다 있으면 ""."""
    if not SERVER_EXE.exists():
        return "번역 엔진(llama.cpp)이 설치되지 않았습니다 (scripts/setup_dgpu.py)"
    if not gguf_path(cfg).exists():
        return f"번역 모델이 없습니다: {gguf_path(cfg).name} (scripts/setup_dgpu.py)"
    return ""


def _no_window() -> int:
    return 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW


def find_nvidia_device() -> str | None:
    """llama.cpp 가 보는 외장 GPU 의 이름 (예: 'Vulkan1')."""
    return find_device(NVIDIA)


def find_device(device: str) -> str | None:
    """llama.cpp 가 보는 장치 이름 (예: 외장 → 'Vulkan1', IGPU → 'Vulkan0'). 어느 회사 GPU 든 (app/hardware.py)."""
    from .hardware import detect

    hw = detect()
    gpu = hw.igpu if is_igpu(device) else hw.dgpu if is_nvidia(device) else None
    return gpu.vulkan if gpu is not None else None


def device_name(device: str) -> str:
    """화면에 보일 장치 이름 (예: 'RTX 5070', 'RX 7800 XT', '내장 GPU', 'CPU')."""
    from .hardware import detect

    if is_cpu_llama(device):
        return "CPU"
    hw = detect()
    gpu = hw.dgpu if is_nvidia(device) else hw.igpu if is_igpu(device) else None
    if gpu is None:
        return "외장 GPU" if is_nvidia(device) else "내장 GPU"
    if gpu.vendor == "apple":
        return "Apple GPU"
    return gpu.short if gpu.discrete else "내장 GPU"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Job:
    """이 프로세스가 끝나면(강제 종료 포함) 안에 넣은 자식 프로세스도 함께 끝나게 하는 Windows 작업 개체."""

    def __init__(self):
        self.handle = None
        self.children: list[subprocess.Popen] = []
        if sys.platform != "win32":
            # macOS, Linux: 작업 개체가 없으니 프로그램이 끝날 때(hard_exit) 직접 끝낸다
            from .proc import on_hard_exit

            on_hard_exit(self.kill_all)
            return
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

        class _Basic(ctypes.Structure):
            _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                        ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD),
                        ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]

        class _Ext(ctypes.Structure):
            _fields_ = [("Basic", _Basic), ("Io", ctypes.c_uint64 * 6), ("p", ctypes.c_size_t),
                        ("q", ctypes.c_size_t), ("r", ctypes.c_size_t), ("s", ctypes.c_size_t)]

        h = k32.CreateJobObjectW(None, None)
        if not h:
            return
        info = _Ext()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if k32.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)):  # ExtendedLimitInformation
            self.handle = h
            self._k32 = k32

    def add(self, proc: subprocess.Popen) -> None:
        if self.handle is not None:
            self._k32.AssignProcessToJobObject(self.handle, int(proc._handle))  # noqa: SLF001
        else:
            self.children = [p for p in self.children if p.poll() is None] + [proc]

    def kill_all(self) -> None:
        for p in self.children:
            try:
                if p.poll() is None:
                    p.kill()
            except Exception:  # noqa: BLE001
                pass


_job: _Job | None = None


class GpuLLM:
    """llama-server 하나를 띄워 두고 번역 요청을 차례로 보낸다 (llm.LLM.chat 과 같은 모양)."""

    external = True  # 따로 띄운 엔진: 죽으면 다시 띄우고, 계속 실패하면 NPU 로 바꾼다

    def __init__(self, cfg: Config, on_status: Callable[[str], None] = lambda m: None, device: str = NVIDIA):
        global _job
        why = missing(cfg)
        if why:
            raise FileNotFoundError(why)
        dev = None if is_cpu_llama(device) else find_device(device)
        if dev is None and not is_cpu_llama(device):
            raise RuntimeError("번역에 쓸 외장 GPU 를 찾지 못했습니다 (드라이버, 전원 설정, 메모리 6GB 이상인지 확인하세요)"
                               if is_nvidia(device) else
                               "내장 GPU 를 llama.cpp(Vulkan)에서 찾지 못했습니다 (그래픽 드라이버를 확인하세요)")
        self.device = IGPU if is_igpu(device) else CPU_LLAMA if is_cpu_llama(device) else NVIDIA
        # 말하는 도중의 중간 결과도 매번 번역해 보여 준다 (내장 GPU 도). 실제 회의 3분으로 잰 결과(2026-12-09)
        # 내장 GPU 에서 '놀 때만' 미리 번역하면 번역이 처음 보이기까지 평균 0.69초(90% 0.87초), 매번 하면 0.04초였고
        # 확정 번역은 오히려 3.28 → 3.14초로 늦어지지 않았다. 인식이 밀리지 않게 하는 것은 파이프라인이 맡는다
        # (같은 칩이면 번역 중 중간 결과를 3초에 한 번까지로: 실제로는 1초 안팎마다 갱신됨).
        self.fast = not is_cpu_llama(device)  # CPU 는 느려서 미리 번역은 번역이 놀 때만
        self.where = (device_name(device) if is_igpu(device) else "CPU" if is_cpu_llama(device) else "외장 GPU")
        self.model = gguf_path(cfg)
        self.draft = draft_path(cfg, self.model)
        self.label = model_label(self.model)
        self.ax = "a.x" in self.model.name.lower()  # A.X 는 대화 형식을 직접 만든다 (예전과 똑같이)
        self.port = _free_port()
        self.lock = threading.Lock()
        self.tok = None
        try:  # A.X: 대화 형식은 NPU 쪽과 똑같이 (같은 모델의 OpenVINO 토크나이저가 있으면 그것으로)
            import openvino_genai as ov_genai

            if self.ax and model_dir(cfg.mt_model).exists():
                self.tok = ov_genai.Tokenizer(str(model_dir(cfg.mt_model)))
        except Exception:  # noqa: BLE001
            self.tok = None
        self._dev = dev
        self._closed = False
        self._restarts: list[float] = []
        self.proc = None
        self._log = None
        on_status(f"{self.where} 번역 엔진 시작 중… ({dev or 'CPU'})")
        self._spawn()
        try:  # 첫 생성은 그래픽 파이프라인을 만드느라 몇 초 걸린다: 첫 문장이 늦지 않게 미리 한 번
            self.chat("Translate into Korean.", "Hello, everyone.", 8)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ 프로세스
    def _spawn(self, timeout: float = 180.0) -> None:
        global _job
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        if self._log is not None:
            try:
                self._log.close()
            except Exception:  # noqa: BLE001
                pass
        # 장치를 바꾸는 동안 두 엔진이 잠깐 같이 떠 있을 수 있어 기록 파일을 나눈다
        name = {IGPU: "llama-server-igpu.log", CPU_LLAMA: "llama-server-cpu.log"}.get(self.device, "llama-server.log")
        self._log = open(LOG_DIR / name, "a" if self._restarts else "w", encoding="utf-8",
                         errors="replace")
        self.port = _free_port()
        on_gpu = self._dev is not None
        place = ["--device", self._dev, "-ngl", "999"] if on_gpu else ["--device", "none", "-ngl", "0"]
        args = [str(SERVER_EXE), "-m", str(self.model), *place, "-c", str(_CTX),
                "-np", "1", "--host", "127.0.0.1", "--port", str(self.port), "--no-webui", "--jinja"]
        if self.draft is not None:  # MTP 추측 디코딩: 같은 결과를 1.4배쯤 빨리
            args += ["--spec-type", "draft-mtp", "-md", str(self.draft)]
            args += ["-ngld", "999", "--device-draft", self._dev] if on_gpu else ["-ngld", "0"]
        self.proc = subprocess.Popen(args, cwd=str(LLAMA_DIR), stdin=subprocess.DEVNULL, stdout=self._log,
                                     stderr=subprocess.STDOUT, creationflags=_no_window())
        if _job is None:
            _job = _Job()
        _job.add(self.proc)
        self._wait_ready(timeout)

    def _revive(self) -> bool:
        """엔진이 죽었으면 (그래픽 드라이버 재시작, 메모리 부족 등) 한 번 다시 띄운다. 10분에 두 번까지만."""
        if self._closed or (self.proc is not None and self.proc.poll() is None):
            return False
        now = time.monotonic()
        self._restarts = [t for t in self._restarts if now - t < 600]
        if len(self._restarts) >= 2:
            return False
        self._restarts.append(now)
        self._spawn(timeout=30.0)  # 되살릴 때는 짧게 (그래픽 드라이버가 멈춰 있으면 오래 기다리지 말고 NPU 로)
        return True

    def _kill(self) -> None:
        p = self.proc
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()

    def _wait_ready(self, timeout: float) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.where} 번역 엔진이 시작하자마자 끝났습니다 (logs/llama-server.log, "
                                   f"코드 {self.proc.returncode})")
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
                c.request("GET", "/health")
                ok = c.getresponse().status == 200
                c.close()
                if ok:
                    return
            except OSError:
                pass
            time.sleep(0.3)
        self._kill()
        raise TimeoutError(f"{self.where} 번역 엔진이 제때 준비되지 않았습니다 (logs/llama-server.log)")

    def close(self) -> None:
        """엔진을 끝낸다 (외장 GPU 를 놓아 준다). 진행 중인 번역이 있으면 끝날 때까지 기다린다."""
        with self.lock:
            self._closed = True
            self._kill()
            try:
                if self._log is not None:
                    self._log.close()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ 생성
    def _prompt(self, system: str, user: str, history: Sequence[tuple[str, str]]) -> str:
        messages = [{"role": "system", "content": system}]
        for u, a in history:
            messages += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": user})
        if not self.ax:  # 모델에 들어 있는 대화 형식으로 (서버가 만든다, 1ms 안팎)
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                # 생각 모드는 끈다 (Gemma 4 대화 형식은 기본으로 <|think|> 를 넣어 번역 대신 생각을 늘어놓는다)
                conn.request("POST", "/apply-template",
                             json.dumps({"messages": messages, "chat_template_kwargs": {"enable_thinking": False}}),
                             {"Content-Type": "application/json"})
                resp = conn.getresponse()
                data = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"{self.where} 번역 엔진 오류 {resp.status}: {data[:200]!r}")
                return json.loads(data)["prompt"]
            finally:
                conn.close()
        if self.tok is not None:
            return self.tok.apply_chat_template(messages, add_generation_prompt=True,
                                                extra_context={"enable_thinking": False})
        # A.X 4.0 의 대화 형식
        role = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}
        out = "".join(f"<|im_start|>{role[m['role']]}{m['content']}<|im_end|>" for m in messages)
        return out + "<|im_start|><|assistant|>"

    def chat(
        self,
        system: str,
        user: str,
        max_new_tokens: int = 256,
        on_partial: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        history: Sequence[tuple[str, str]] = (),
    ) -> str:
        def body() -> str:
            return json.dumps({
                "prompt": self._prompt(system, user, history), "n_predict": max_new_tokens, "temperature": 0.0,
                "top_k": 1, "stream": True, "cache_prompt": True, "stop": _STOPS,
            })

        with self.lock:
            if self._closed:
                raise RuntimeError(f"{self.where} 번역 엔진을 내렸습니다")
            if self.proc.poll() is not None and not self._revive():
                raise RuntimeError(f"{self.where} 번역 엔진이 꺼졌습니다 (logs/llama-server.log)")
            try:
                return self._generate(body(), on_partial, should_stop)
            except (OSError, http.client.HTTPException):
                time.sleep(0.2)
                if self._revive():  # 엔진이 도중에 죽었으면 다시 띄워 한 번 더 (포트가 바뀌므로 요청도 새로)
                    return self._generate(body(), on_partial, should_stop)
                raise

    def _generate(self, body: str, on_partial, should_stop) -> str:
        acc: list[str] = []
        # GPU 에서 한 문장 번역은 1초도 안 걸린다: 엔진이 멈춰(죽지 않고) 있으면 오래 붙잡지 말고 실패로 보고 넘어가게.
        # CPU 는 코어가 적고 받아 적기와 나눠 쓰면 문장을 읽는 데만 10초 넘게 걸리기도 해서 넉넉히
        # (2026-12-09 GitHub 의 macOS 기계, 3코어: 141 토큰을 읽는 데 13.5초)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15 if self.fast else 90)
        try:
            conn.request("POST", "/completion", body, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise RuntimeError(f"{self.where} 번역 엔진 오류 {resp.status}: {resp.read()[:200]!r}")
            for raw in resp:  # 서버가 보내는 'data: {...}' 줄 (토큰마다)
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                data = json.loads(line[5:])
                acc.append(data.get("content", ""))
                if on_partial:
                    partial = strip_think("".join(acc))
                    if partial:
                        on_partial(partial)
                if data.get("stop"):
                    break
                if should_stop and should_stop():
                    break  # 연결을 끊으면 서버도 생성을 멈춘다
        finally:
            conn.close()
        return strip_think("".join(acc))


if __name__ == "__main__":  # 간단 확인: python -m app.gpu_llm
    c = Config.load()
    t0 = time.perf_counter()
    g = GpuLLM(c, on_status=print)
    print(f"준비 {time.perf_counter() - t0:.1f}s")
    for s in ("Okay, so let's get started with the weekly sync.", "Can you share your screen?"):
        t0 = time.perf_counter()
        print(g.chat("Translate to Korean.", s, 64), f"{time.perf_counter() - t0:.2f}s")
    g.close()
    sys.stdout.flush()
    os._exit(0)
