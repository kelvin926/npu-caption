"""설정과 경로.

모델, 가상환경, NPU 컴파일 캐시, 회의 기록은 용량이 커서 프로젝트 폴더가 아니라
사용자 폴더 아래 `~/.npu-caption` 에 둔다 (환경변수 NPU_CAPTION_HOME 으로 변경 가능).

설정은 `~/.npu-caption/config.json` 에 저장된다 (설정 창에서 바꾸면 자동 저장).
프로젝트 폴더에 `config.json` 이 있으면 그 값이 마지막으로 덮어쓴다 (개발, 테스트용).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("NPU_CAPTION_HOME", Path.home() / ".npu-caption"))
MODELS_DIR = DATA_DIR / "models"
CACHE_DIR = DATA_DIR / "cache"
SESSIONS_DIR = DATA_DIR / "sessions"
LIVE_DIR = DATA_DIR / "live-tmp"  # '자막만' 의 임시 폴더: 끝내면 지운다 (지난 기록 목록에 나오지 않게 따로)
CONFIG_PATH = DATA_DIR / "config.json"
GLOSSARY_PATH = DATA_DIR / "glossary.txt"
PROJECT_CONFIG = PROJECT_DIR / "config.json"
LOG_DIR = DATA_DIR / "logs"

# 작업 표시줄에서 이 프로그램의 창을 고정한 바로가기와 한 단추로 묶는 이름 (install.ps1 의 바로가기에도 같은 값)
# 프로그램 이름 (2026-12-09 사용자가 정함. 예전 'NPU 실시간 자막').
# 작업 표시줄 묶음 이름(APP_ID), 저장 위치, QSettings 이름은 예전 그대로 둔다 (고정해 둔 아이콘, 창 위치가 이어지게)
APP_NAME = "Live Translator"
APP_VERSION = "1.6.0"
APP_TAGLINE = "영어 회의 실시간 통역 자막"
APP_ID = "NpuCaption.RealtimeCaption"
# 이미 실행 중인 프로그램에 "노트 창 보여 줘" / "종료" 를 전하는 통로 이름
IPC_NAME = "NpuCaption-" + (os.environ.get("USERNAME") or os.environ.get("USER") or "user")

VAD_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
VAD_PATH = MODELS_DIR / "silero_vad.onnx"

# 사람(화자) 구분용 목소리 특징 모델: WeSpeaker ResNet34-LM (VoxCeleb, Apache-2.0, ONNX 26MB)
SPEAKER_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
SPEAKER_FILE = "voxceleb_resnet34_LM.onnx"
SPEAKER_PATH = MODELS_DIR / "wespeaker-voxceleb-resnet34-LM" / SPEAKER_FILE

# 메뉴에 보여 줄 원문 언어 (Whisper 언어 코드 → 표시 이름)
LANGUAGES = {  # 자주 쓰는 순서: 영어 회의가 대부분, 한국어 회의가 그다음
    "en": "영어",
    "ko": "한국어 (번역 안 함)",
    "ja": "일본어",
    "zh": "중국어",
    "de": "독일어",
    "fr": "프랑스어",
    "es": "스페인어",
    "vi": "베트남어",
    "auto": "자동 감지 (짧은 문장은 부정확)",
}


def fmt_hotkey(key: str) -> str:
    """단축키를 사람이 읽는 꼴로: 'ctrl+alt+s' → 'Ctrl+Alt+S' (메뉴, 자막 창, 노트 창 모두 같은 모양)."""
    return "+".join(k.strip().capitalize() for k in (key or "").split("+") if k.strip())


def model_dir(repo_id: str) -> Path:
    """'OpenVINO/whisper-large-v3-turbo-int8-ov' -> MODELS_DIR/whisper-large-v3-turbo-int8-ov"""
    return MODELS_DIR / repo_id.split("/")[-1]


# 외장 GPU(NVIDIA) 번역 모델: Google Gemma 4 E4B 공식 QAT 4비트 GGUF + MTP 머리 (scripts/setup_dgpu.py 가 받는다)
MT_GGUF = "gemma-4-E4B_q4_0-it.gguf"
MT_GGUF_DRAFT = "mtp-gemma-4-E4B-it-Q4_0.gguf"
MT_MODEL = "local/A.X-4.0-Light-int4-cw-ov"
OLD_MT_MODEL = "OpenVINO/Qwen3-8B-int4-cw-ov"  # 설정 버전 1 의 기본 번역 모델
CONFIG_VERSION = 11


# macOS(Apple Silicon): 받아 적기를 Apple GPU(Metal) 에서 whisper.cpp 로 (OpenVINO 는 Metal 을 쓰지 못한다).
# 같은 Whisper large-v3-turbo 의 whisper.cpp 공식 8비트 파일 (약 0.87GB)
STT_GGML = "ggml-large-v3-turbo-q8_0.bin"
STT_GGML_REPO = "ggerganov/whisper.cpp"
METAL = "METAL"  # 설정의 장치 이름 (받아 적기): Apple GPU


def _integrated_only(device: str) -> str:
    """외장 GPU(GPU.1 …)는 전력을 많이 써서 쓰지 않는다: 내장 GPU(GPU.0)로 바꾼다."""
    d = (device or "").strip()
    return "GPU.0" if d.upper().startswith("GPU.") and d.upper() != "GPU.0" else d


@dataclass
class Config:
    # --- 음성 인식 (Whisper) ---
    stt_model: str = "OpenVINO/whisper-large-v3-turbo-int8-ov"
    # 내장 GPU 가 NPU 보다 6배 빠르고(문장당 0.5초 vs 2.9초), NPU 를 번역에 온전히 넘겨 줄 수 있다.
    # NPU 에 두면 인식과 번역이 NPU 를 다퉈 말이 빠른 영상에서 번역이 1분 넘게 밀렸다.
    stt_device: str = "GPU.0"
    # 원문 언어. 짧은 문장에서 자동 감지가 자주 틀리므로(영어를 한국어로 받아 적는 등) 기본은 영어 고정.
    source_language: str = "en"

    # --- 번역 (LLM) ---
    mt_enabled: bool = True
    # SK텔레콤 A.X 4.0 Light (7B, 한국어 전용): 같은 문장들로 비교해 보니 Qwen3-8B 보다 번역이 훨씬
    # 자연스럽고("다섯 년" 같은 실수가 없다), 한국어 토큰 효율이 좋아 출력 토큰이 40% 적어 더 빠르다.
    # 미리 변환된 것이 없어 setup 때 원본을 받아 NPU 용 int4 로 직접 변환한다 (scripts/convert_model.py).
    mt_model: str = MT_MODEL
    # "IGPU" (기본: 내장 GPU 에서 llama.cpp 로 Gemma 4 E4B, 문장당 0.8초 안팎),
    # "NPU" (절전: A.X 4.0 Light, 1.3초), "NVIDIA" (빠름: 외장 RTX 에서 Gemma 4 E4B, 0.4초, 전력은 더 씀).
    # 메뉴 '번역 장치' 에서 기록 중에도 바꿀 수 있다 (app/gpu_llm.py). 엔진, 모델이 없으면 NPU 로 대신한다.
    mt_device: str = "IGPU"
    # 모드: 고성능 = 번역 NVIDIA (+ 요약 NPU), 절전 = 번역을 아래 장치로 (요약 끔). 메뉴 '모드' 가 이 둘을 오간다
    mt_device_saver: str = "IGPU"
    # NVIDIA 로 번역할 때 쓰는 GGUF (MODELS_DIR 안). Google Gemma 4 E4B 공식 QAT 4비트 (Apache 2.0).
    # 실제 회의 50문장 비교에서 A.X 4.0 Light 보다 잘못 옮긴 문장이 적고(15 → 6) 통역처럼 자연스러웠다.
    # 파일이 없으면 예전 A.X GGUF 를 쓴다 (app/gpu_llm.py). 받기: scripts/setup_dgpu.py
    mt_gguf: str = MT_GGUF
    mt_gguf_draft: str = MT_GGUF_DRAFT  # 함께 올리는 MTP 머리 (추측 디코딩, 문장당 0.49 → 0.34초). "" 이면 끔
    # 즉시 번역: 문장이 끝나기를 기다리지 않고 받아 적는 대로 바로 (임시) 번역을 띄우고, 문장이 끝나면 고친다.
    # 끄면 짧은 문장, 끊긴 말을 다음 말과 묶어 번역해 조금 더 정확하지만 한두 문장 늦게 뜬다.
    # --- 클라우드 API (고를 때만: 설정 > 클라우드 API). 장치 값 "CLOUD" 인 작업만 Gemini 로 보낸다 (app/cloud.py)
    cloud_stt_provider: str = "gemini"  # 제공 회사는 gemini 하나 (2026-12-11 Claude, OpenAI 를 뺐다)
    cloud_stt_model: str = ""  # 비우면 기본 모델
    cloud_mt_provider: str = "gemini"
    cloud_mt_model: str = ""
    cloud_summary_provider: str = "gemini"
    cloud_summary_model: str = ""
    cloud_previews: bool = False  # 말하는 도중의 미리 번역도 API 로 (요청이 몇 배로 늘어 요금이 커진다)
    # Gemini Live: 받아 적기와 번역을 함께 Google 의 실시간 통역 모델로 (app/cloud_live.py). 메뉴 '모드' 의 세 번째.
    # 켜면 이 PC 의 Whisper, 번역 모델을 올리지 않는다. 연결이 안 되면 이 PC 의 엔진으로 대신한다
    cloud_live: bool = False
    cloud_live_model: str = ""  # 비우면 기본 (gemini-4-live-translate)
    cloud_consent: bool = False  # 글, 소리가 그 회사로 나간다는 안내를 확인했는가
    # 처음 화면(app/welcome.py)에서 이 PC 또는 클라우드를 골랐는가. 설치 파일은 모델을 받지 않고, 처음 켤 때 고른다
    setup_done: bool = False
    # --- 새 판 (GitHub 릴리즈)
    update_check: bool = True  # 켤 때 하루 한 번 새 판이 있는지 본다 (app/updater.py)
    update_skip: str = ""  # '이 판은 건너뛰기' 한 판
    # 용어집을 받아 적기, 번역, 요약에 쓰는가. 용어 힌트에 끌려 엉뚱하게 받아 적거나 번역이 나빠지는 일이 있어
    # 기본으로 끈다 (2026-12-10 사용자 확인: 쓰지 않는 쪽이 더 좋았다). 꼭 맞춰야 하는 이름, 용어가 있을 때만 켠다
    glossary_enabled: bool = False
    mt_live: bool = True
    # 번역을 만들어지는 대로 글자마다 흘려 보일지. 끄면(기본) 다 만들어진 번역으로 한 번에 바꾼다:
    # 미리 번역이 갱신될 때마다 앞에서부터 다시 써 내려가 정신없다는 의견 (2026-12-09)
    mt_stream: bool = False
    target_language: str = "한국어"
    mt_context_segments: int = 3  # 번역 시 넘길 직전 문장 수 (지금 번역기는 앞 문장을 넘기지 않는다)
    # 번역 지시문 끝에 덧붙일 말 (예: "자율주행 연구실 회의입니다. 논문 이름은 영어 그대로 두세요.")
    mt_extra_prompt: str = ""

    # --- 실시간 요약 (LLM) ---
    summary_enabled: bool = False  # 기본은 절전 모드라 끔. 고성능 모드로 바꾸면 켜고(NPU), 절전으로 오면 끈다
    summary_model: str = "OpenVINO/Qwen3-8B-int4-cw-ov"
    # NPU 는 번역이 계속 쓰고 있으므로, 가끔 길게 도는 요약은 내장 GPU 에서 돌린다
    # (번역, 인식이 도는 동안에는 잠깐씩 멈춰 양보한다: SummaryWorker.yield_to).
    summary_device: str = "GPU.0"
    # 외장 GPU(RTX)로 번역할 때 요약 장치: NPU 가 놀고 있으므로 요약을 NPU 로 보내 내장 GPU 는 인식만 한다
    # (인식 = 내장 GPU, 번역 = RTX, 요약 = NPU: 세 장치가 서로 기다리지 않는다). 빈 값이면 summary_device 그대로
    summary_device_fast: str = "NPU"
    summary_interval_s: int = 60  # 이 간격마다 새 내용이 있으면 요약 갱신
    summary_min_new_chars: int = 250  # 새로 인식된 글자가 이보다 적으면 갱신을 미룬다

    # --- 음성 구간 감지 (VAD) ---
    vad_threshold: float = 0.5
    min_silence_ms: int = 500  # 이만큼 조용하면 문장이 끝난 것으로 본다
    min_speech_ms: int = 250  # 이보다 짧은 소리는 버린다 (기침, 클릭음)
    max_segment_s: float = 12.0  # 이보다 길게 말이 이어지면 강제로 자른다
    pre_roll_ms: int = 300  # 말 시작 직전 소리를 이만큼 붙인다
    partial_interval_s: float = 0.6  # 말하는 도중 중간 결과 간격 (0 이면 끔). 번역이 NPU 를 쓰는 동안은 3초로 늦춘다

    # --- 소리 입력 ---
    # "system" = PC 전체 소리(이 앱 제외), "app" = 특정 앱만,
    # "mic" = 마이크만 (대면 회의, 강의실: 노트북 마이크로 방 안의 여러 사람을 듣는다)
    capture_mode: str = "system"
    capture_app: str = ""  # capture_mode == "app" 일 때 실행 파일 이름 (예: zoom.exe)
    mic_enabled: bool = False  # 내 마이크도 기록 ('나' 로 표시)
    mic_translate: bool = True
    show_mic_in_overlay: bool = True
    record_audio: bool = True  # 타임스탬프 재생을 위해 녹음 저장
    # 소리 켬: 가상 오디오 장치(VB-CABLE)로 받은 회의 소리를 이어폰, 스피커로도 내보낸다 (app/speaker_relay.py).
    # Teams, Zoom 스피커를 'CABLE Input' 으로 정해 두면, 끔 = 소리 없이 자막만, 켬 = 들으면서 자막
    speaker_monitor: bool = False
    # 통역 소리 (동시통역처럼 이어폰으로): 번역을 소리로 들려준다 (app/speech.py). Gemini Live 는 통역 모델의 소리
    # (말한 사람의 목소리를 따름), 이 PC 는 Supertonic 3 (목소리 높이로 남녀, 사람마다 다른 목소리)
    speak_enabled: bool = False
    speak_device: str = ""  # 통역 소리를 낼 장치 이름 ("" = 기본 출력)
    speak_volume: float = 1.0
    # 통역 소리 빠르기: 상대 말 빠르기에 맞춘 뒤 '상대보다 몇 배' (1~3). 1.5 면 상대가 말한 시간의 3분의 2에 읽는다
    # (목소리 본래 빠르기보다 느리게는 읽지 않고, 4배를 넘지 않는다)
    speak_pace: float = 1.5
    # Gemini Live 에서 누구 목소리로: "gemini" = 통역 모델의 소리 (말투, 억양을 따르지만 남녀가 가끔 어긋남),
    # "local" = 이 PC 의 Supertonic 3 (말한 사람의 목소리 높이로 남녀를 확실히, 말투는 따르지 않음)
    speak_live_voice: str = "gemini"
    # 마이크만(대면) 모드: 지금 대화보다 이만큼(dB) 넘게 작은 문장은 주변 소리(옆자리 말소리, 음악)로 보고 버린다. 0 = 끔
    room_gate_db: float = 12.0
    # 마이크만(대면) 모드: Windows 소리 보정(잡음 제거, 목소리 집중, 자동 음량) 없이 마이크 원음으로 받는다.
    # 보정이 목소리 특징까지 깎아 사람 구분이 안 되던 것을 위해 (장치가 지원하지 않으면 보정된 소리로)
    mic_raw: bool = True

    # --- 사람 구분 (화자 분리) ---
    # PC 소리, 마이크만 입력의 문장마다 목소리로 '화자 1, 2 …' 를 붙인다 (두 사람 이상 나오면 자막, 기록에 표시)
    diarize: bool = True
    diarize_device: str = "GPU.0"  # 문장당 평균 30~40ms (CPU 는 몇 배 느리다)
    diarize_threshold: float = 0.45  # 같은 사람으로 볼 목소리 유사도 (높이면 더 잘게, 낮추면 더 뭉뚱그려 나눈다)
    diarize_max_people: int = 10  # 한꺼번에 기억하는 사람 수 (넘치면 오래 말이 없던 사람을 잊는다)

    # --- 자막 창 ---
    overlay_opacity: float = 0.78  # 배경 불투명도 (0~1)
    overlay_lines: int = 0  # 화면에 보일 최대 문장 수 (0 = 창 높이만큼). 지난 문장은 휠로 올려 본다
    overlay_mode: str = "both"  # both = 원문+번역, target = 번역만, source = 원문만
    overlay_target_first: bool = False  # 번역을 원문 위에
    overlay_text_color: str = "#FFFFFF"
    overlay_bg_color: str = "#0E1016"
    overlay_bold: str = "target"  # target = 번역만 굵게, both, none
    overlay_outline: int = 0  # 글자 테두리 두께 (배경을 투명하게 하고 영상 위에 띄울 때)
    overlay_fade: bool = True  # 지난 문장일수록 흐리게
    overlay_show_stats: bool = False  # 오른쪽 위에 인식, 번역 시간 늘 보이기 (끄면 번역이 밀릴 때만 주황, 빨강으로)
    overlay_show_partial: bool = True  # 말하는 중인(아직 확정 안 된) 문장과 그 미리 번역도 보이기
    overlay_on_top: bool = True
    font_family: str = "Malgun Gothic"
    font_size_source: int = 14
    font_size_target: int = 20
    overlay_width: int = 1100
    overlay_height: int = 230

    # --- 노트 창 ---
    panel_enabled: bool = True
    panel_always_on_top: bool = False
    auto_start: bool = False  # 실행하면 바로 기록 시작 (끄면 '기록 시작' 을 눌러야 녹음, 받아 적기를 시작)

    # --- 단축키 ---
    hotkey_click_through: str = "ctrl+alt+c"
    hotkey_pause: str = "ctrl+alt+s"
    hotkey_show: str = "ctrl+alt+h"
    hotkey_bookmark: str = "ctrl+alt+b"
    hotkey_panel: str = "ctrl+alt+n"
    hotkey_mt_pause: str = "ctrl+alt+m"  # 번역만 멈춤 / 다시 (받아 적기는 계속)

    config_version: int = CONFIG_VERSION

    @classmethod
    def load(cls) -> "Config":
        cfg = cls()
        known = {f.name for f in fields(cls)}
        for path in (CONFIG_PATH, PROJECT_CONFIG):
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                version = data.get("config_version", 1)
                if version < 2 and data.get("mt_model") == OLD_MT_MODEL:
                    # 예전 설정 파일은 모든 값을 저장해 두어서, 기본 번역 모델이 바뀐 것을 따라가지 못한다
                    data["mt_model"] = MT_MODEL
                if version < 3 and data.get("overlay_lines") == 3:
                    data["overlay_lines"] = 0  # 예전 기본값(3문장만) → 창 높이만큼
                if version < 4 and path == CONFIG_PATH:
                    data["auto_start"] = False  # 실행하자마자 녹음하지 않는다 (2026-12-09 요청)
                if version < 5 and path == CONFIG_PATH:
                    data["overlay_show_stats"] = False  # 지연 시간은 밀릴 때만 (늘 보이면 회의 중 눈을 끈다)
                if version < 6 and data.get("partial_interval_s") == 1.2:
                    data["partial_interval_s"] = 0.6  # 말하는 도중 자막, 미리 번역을 더 자주 (예전 기본값만)
                if version < 7 and data.get("mt_gguf") == "A.X-4.0-Light-Q4_K_M.gguf":
                    data["mt_gguf"] = MT_GGUF  # 외장 GPU 번역 모델을 Gemma 4 로 (파일이 없으면 A.X 를 그대로 씀)
                if version < 8 and data.get("mt_device") == "NPU":
                    data["mt_device"] = "IGPU"  # 기본 번역을 내장 GPU 의 Gemma 4 로 (예전 기본값 NPU 였던 설정만)
                if version < 9 and path == CONFIG_PATH and str(data.get("mt_device", "")).upper() != "NVIDIA":
                    data["summary_enabled"] = False  # 절전 모드는 요약을 돌리지 않는다 (2026-12-09 요청)
                if version < 10 and path == CONFIG_PATH:
                    data["setup_done"] = True  # 이미 쓰던 설치: 처음 화면을 띄우지 않는다 (모델은 설치 때 받았다)
                if version < 11:  # Claude, OpenAI 를 뺐다: 그쪽으로 맡기던 작업은 Gemini 의 기본 모델로
                    for task in ("stt", "mt", "summary"):
                        if data.get(f"cloud_{task}_provider", "gemini") != "gemini":
                            data[f"cloud_{task}_provider"] = "gemini"
                            data[f"cloud_{task}_model"] = ""
                if version < CONFIG_VERSION and path == CONFIG_PATH:
                    cfg.migrated = True  # 바뀐 설정을 파일에도 써 두게 (main.build_config)
                data["config_version"] = CONFIG_VERSION
                for key, value in data.items():
                    if key in known:
                        setattr(cfg, key, value)
        for key in ("stt_device", "mt_device", "summary_device", "diarize_device"):
            setattr(cfg, key, _integrated_only(getattr(cfg, key)))
        return cfg

    def save(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        # 명령줄로 이번에만 바꾼 값은 원래대로 저장 (그 뒤 화면에서 직접 바꿨으면 바꾼 값을 저장)
        for key, (original, cli_value) in (getattr(self, "keep_on_save", None) or {}).items():
            if data.get(key) == cli_value:
                data[key] = original
        CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def to_dict(self) -> dict:
        return asdict(self)
