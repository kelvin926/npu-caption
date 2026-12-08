"""외장 NVIDIA 그래픽카드(RTX 5070 등)로 번역하기 위한 준비 (선택 사항).

1) llama.cpp 의 Vulkan 빌드(약 36MB)를 GitHub 공식 릴리스에서 받아 %USERPROFILE%\\.npu-caption\\llama 에 푼다
   (SHA-256 을 릴리스 정보와 맞춰 본다). CUDA 런타임은 필요 없다.
2) 번역 모델 A.X 4.0 Light 원본(Hugging Face 캐시, 없으면 받음)을 GGUF 로 바꾸고 4비트(Q4_K_M, 약 4.2GB)로 줄여
   %USERPROFILE%\\.npu-caption\\models\\A.X-4.0-Light-Q4_K_M.gguf 에 둔다.
   변환에는 llama.cpp 소스(약 41MB)의 convert_hf_to_gguf.py 와 별도 가상환경(convert-venv: torch CPU 등 약 1GB)을
   쓴다. 다 끝나면 중간 파일(bf16 GGUF 약 15GB)과 소스는 지운다.

사용법:  python scripts/setup_dgpu.py          (setup.ps1 -DGpu 가 부른다)
         python scripts/setup_dgpu.py --keep-tools   변환 도구 가상환경을 남겨 둔다
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR, MODELS_DIR, Config  # noqa: E402
from app.gpu_llm import LLAMA_DIR, SERVER_EXE, find_nvidia_device, gguf_path  # noqa: E402

LLAMA_TAG = "b13077"  # 이 버전으로 확인함 (2026-12-09)
ASSET = f"llama-{LLAMA_TAG}-bin-win-vulkan-x64.zip"
HF_REPO = "skt/A.X-4.0-Light"
CONVERT_VENV = DATA_DIR / "convert-venv"
CONVERT_PKGS = ["transformers==4.57.6", "numpy~=2.2.6", "sentencepiece>=0.1.98,<0.3.0", "protobuf>=4.21.0,<5.0.0",
                "pyyaml", "tqdm", "requests", "safetensors", "huggingface_hub"]


def _get(url: str, dest: Path) -> None:
    print(f"  받는 중: {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "npu-caption-setup"})
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def install_engine() -> None:
    if SERVER_EXE.exists():
        print(f"[엔진] 이미 있음: {SERVER_EXE}")
        return
    print(f"[엔진] llama.cpp {LLAMA_TAG} Vulkan 빌드")
    api = f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{LLAMA_TAG}"
    with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "npu-caption-setup"})) as r:
        rel = json.load(r)
    asset = next(a for a in rel["assets"] if a["name"] == ASSET)
    with tempfile.TemporaryDirectory() as td:
        z = Path(td) / ASSET
        _get(asset["browser_download_url"], z)
        digest = "sha256:" + hashlib.sha256(z.read_bytes()).hexdigest()
        if asset.get("digest") and asset["digest"] != digest:
            raise SystemExit(f"내려받은 파일의 해시가 릴리스 정보와 다릅니다: {digest} != {asset['digest']}")
        LLAMA_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(LLAMA_DIR)
    print(f"[엔진] 설치 완료: {LLAMA_DIR}")


def _tools_python() -> Path:
    py = CONVERT_VENV / "Scripts" / "python.exe"
    if not py.exists():
        print(f"[변환 도구] 설치 중… ({CONVERT_VENV})", flush=True)
        subprocess.check_call([sys.executable, "-m", "venv", str(CONVERT_VENV)])
        subprocess.check_call([str(py), "-m", "pip", "install", "-q", "--upgrade", "pip"])
        subprocess.check_call([str(py), "-m", "pip", "install", "-q", "torch==2.11.0",
                               "--index-url", "https://download.pytorch.org/whl/cpu"])
        subprocess.check_call([str(py), "-m", "pip", "install", "-q", *CONVERT_PKGS])
    return py


def convert_model(cfg: Config, keep_tools: bool) -> None:
    out = gguf_path(cfg)
    if out.exists():
        print(f"[모델] 이미 있음: {out}")
        return
    py = _tools_python()
    print(f"[모델] 원본 {HF_REPO} 준비 (Hugging Face 캐시에 없으면 약 15GB 를 받습니다)", flush=True)
    snap = subprocess.check_output([str(py), "-c", "from huggingface_hub import snapshot_download as s; "
                                    f"print(s('{HF_REPO}'))"], text=True).strip().splitlines()[-1]
    work = Path(tempfile.mkdtemp(prefix="gguf-", dir=DATA_DIR))
    try:
        print(f"[모델] llama.cpp {LLAMA_TAG} 소스 (변환 스크립트)", flush=True)
        src_zip = work / "src.zip"
        _get(f"https://codeload.github.com/ggml-org/llama.cpp/zip/refs/tags/{LLAMA_TAG}", src_zip)
        with zipfile.ZipFile(src_zip) as zf:
            zf.extractall(work)
        conv = work / f"llama.cpp-{LLAMA_TAG}" / "convert_hf_to_gguf.py"
        bf16 = work / "model-bf16.gguf"
        print("[모델] GGUF 로 변환 (2분 안팎)", flush=True)
        subprocess.check_call([str(py), str(conv), snap, "--outfile", str(bf16), "--outtype", "bf16"], cwd=str(work))
        print("[모델] 4비트(Q4_K_M)로 줄이기 (1분 안팎)", flush=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part")
        subprocess.check_call([str(LLAMA_DIR / "llama-quantize.exe"), str(bf16), str(tmp), "Q4_K_M"])
        tmp.replace(out)
        print(f"[모델] 완료: {out} ({out.stat().st_size / 2**30:.1f}GB)")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if not keep_tools:
            shutil.rmtree(CONVERT_VENV, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-tools", action="store_true", help="변환 도구 가상환경(convert-venv)을 지우지 않는다")
    args = ap.parse_args()
    cfg = Config.load()
    install_engine()
    dev = find_nvidia_device()
    print(f"[엔진] NVIDIA 장치: {dev or '찾지 못함 (드라이버 확인)'}")
    convert_model(cfg, args.keep_tools)
    print("\n준비 완료. 자막 프로그램 메뉴 '번역 장치' → 'RTX 5070 외장 GPU' 를 고르면 됩니다.")


if __name__ == "__main__":
    main()
