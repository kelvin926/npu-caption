"""필요한 모델을 받는다.

- Whisper / 요약 LLM: Hugging Face 의 OpenVINO 공식 계정에서 미리 변환된 모델
- 번역 LLM ("local/…"): 한국어 전용 모델 원본을 받아 직접 변환 (scripts/convert_model.py)
- Silero VAD: GitHub (snakers4/silero-vad) 의 ONNX 파일
- 화자 구분: Hugging Face Wespeaker/wespeaker-voxceleb-resnet34-LM 의 ONNX 파일 (26MB)

이 PC 의 장치에 맞춰 받는다 (app/hardware.py):
- NPU 가 없으면 NPU 번역 모델(A.X, 원본 15GB 를 받아 변환, 메모리 20GB 필요)은 건너뛴다 (번역은 Gemma 4 로)
- NPU 도 Intel GPU 도 없으면 요약 모델(Qwen3-8B, 4.4GB)은 건너뛴다 (CPU 로는 한 번 요약에 몇 분)
  --all 을 붙이면 장치와 상관없이 모두 받는다
- 통역 소리 목소리(Supertonic 3, 약 400MB)는 고를 때만: --speech (프로그램에서 '통역 소리 듣기' 를 켜면 묻고 받는다)

사용법:  python scripts/download_models.py [--all] [--speech]
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from huggingface_hub import snapshot_download  # noqa: E402

from app.config import (  # noqa: E402
    MODELS_DIR, SPEAKER_FILE, SPEAKER_PATH, SPEAKER_REPO, VAD_PATH, VAD_URL, Config, model_dir,
)


def main() -> None:
    cfg = Config.load()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    every = "--all" in sys.argv
    try:
        from app.hardware import detect

        hw = detect()
        print(f"[장치] {hw.describe()}")
    except Exception as e:  # noqa: BLE001
        print(f"[장치] 찾지 못해 모두 받습니다: {e}")
        hw, every = None, True

    if not VAD_PATH.exists():
        print(f"[VAD] {VAD_URL}")
        urllib.request.urlretrieve(VAD_URL, VAD_PATH)
    print(f"[VAD] OK  {VAD_PATH}")

    if not SPEAKER_PATH.exists():  # 사람(화자) 구분용 목소리 특징 모델 (26MB)
        from huggingface_hub import hf_hub_download

        print(f"[화자 구분] {SPEAKER_REPO}")
        hf_hub_download(repo_id=SPEAKER_REPO, filename=SPEAKER_FILE, local_dir=str(SPEAKER_PATH.parent))
    print(f"[화자 구분] OK  {SPEAKER_PATH}")

    repos = [cfg.stt_model]
    for repo in (cfg.mt_model, cfg.summary_model):  # 번역(NPU 용), 요약
        if repo in repos:
            continue
        if not every and repo == cfg.mt_model and repo.startswith("local/") and not hw.npu:
            print(f"[모델] NPU 가 없어 NPU 번역 모델({repo})은 건너뜁니다 (번역은 Gemma 4 로)")
            continue
        if not every and repo == cfg.summary_model and not (hw.npu or hw.ov_gpu):
            print(f"[모델] NPU, Intel GPU 가 없어 요약 모델({repo})은 건너뜁니다 (--all 로 받을 수 있음)")
            continue
        repos.append(repo)
    for repo in repos:
        target = model_dir(repo)
        if repo.startswith("local/"):  # 미리 변환된 것이 없어서 원본을 받아 직접 변환하는 모델
            from convert_model import convert

            convert(target.name)
            continue
        print(f"[모델] {repo} -> {target}")
        snapshot_download(repo_id=repo, local_dir=str(target))
        print(f"[모델] OK  {repo}")

    if "--speech" in sys.argv:
        from app.speech import TTS_DIR, TTS_REPO, download_tts, tts_ready

        if not tts_ready():
            print(f"[통역 목소리] {TTS_REPO} -> {TTS_DIR}")
            download_tts()
        print(f"[통역 목소리] OK  {TTS_DIR}")

    print("모든 모델 준비 완료")


if __name__ == "__main__":
    main()
