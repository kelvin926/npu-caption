"""필요한 모델을 받는다.

- Whisper / 요약 LLM: Hugging Face 의 OpenVINO 공식 계정에서 미리 변환된 모델
- 번역 LLM ("local/…"): 한국어 전용 모델 원본을 받아 직접 변환 (scripts/convert_model.py)
- Silero VAD: GitHub (snakers4/silero-vad) 의 ONNX 파일
- 화자 구분: Hugging Face Wespeaker/wespeaker-voxceleb-resnet34-LM 의 ONNX 파일 (26MB)

사용법:  python scripts/download_models.py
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
    for repo in (cfg.mt_model, cfg.summary_model):  # 번역, 요약 (기본은 같은 모델 하나)
        if repo not in repos:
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

    print("모든 모델 준비 완료")


if __name__ == "__main__":
    main()
