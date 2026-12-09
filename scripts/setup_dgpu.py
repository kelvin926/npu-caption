"""llama.cpp 번역 엔진 준비: 기본 번역(내장 GPU)과 외장 NVIDIA(RTX 5070 등, 고를 때)가 함께 쓴다. setup.ps1 이 부른다.

1) llama.cpp 의 Vulkan 빌드(약 36MB)를 GitHub 공식 릴리스에서 받아 %USERPROFILE%\\.npu-caption\\llama 에 푼다
   (SHA-256 을 이 파일에 적어 둔 값과 맞춰 본다). CUDA 런타임은 필요 없다.
2) 번역 모델: Google Gemma 4 E4B 공식 QAT 4비트 GGUF(약 5.2GB, google/gemma-4-E4B-it-qat-q4_0-gguf)와
   MTP 머리(약 0.06GB, ggml-org/gemma-4-E4B-it-GGUF)를 Hugging Face 에서 받아 %USERPROFILE%\\.npu-caption\\models 에 둔다
   (받은 파일의 SHA-256 을 Hugging Face 가 알려 주는 값과 맞춰 본다).
3) --ax: 예전 번역 모델 A.X 4.0 Light 를 GGUF 로 직접 만든다 (원본 약 15GB 를 받아 변환, 4비트 약 4.2GB).
   변환에는 llama.cpp 소스(약 41MB, SHA-256 확인)의 convert_hf_to_gguf.py 와 별도 가상환경(gguf-venv: torch CPU 등
   약 1GB)을 쓴다. 다 끝나면 중간 파일(bf16 GGUF 약 15GB), 소스, 가상환경은 지운다.

사용법:  python scripts/setup_dgpu.py            (setup.ps1 -DGpu 가 부른다)
         python scripts/setup_dgpu.py --ax       예전 A.X 4.0 Light GGUF 도 만든다
         python scripts/setup_dgpu.py --keep-tools   (--ax) 변환 도구 가상환경을 남겨 둔다
         python scripts/setup_dgpu.py --force        NVIDIA 그래픽카드를 못 찾아도 계속
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR, MODELS_DIR, MT_GGUF, MT_GGUF_DRAFT, Config  # noqa: E402
from app.gpu_llm import IGPU, LEGACY_GGUF, LLAMA_DIR, SERVER_EXE, find_device, find_nvidia_device  # noqa: E402

LLAMA_TAG = "b13077"  # 이 버전으로 확인함 (2026-12-09)
ASSET = f"llama-{LLAMA_TAG}-bin-win-vulkan-x64.zip"
ASSET_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{ASSET}"
ASSET_SHA256 = "fa068c7ffe6c52a3f4b1ecc91e169078f4790a0b171666e8f9990bd6078386ee"
SRC_URL = f"https://codeload.github.com/ggml-org/llama.cpp/zip/refs/tags/{LLAMA_TAG}"
SRC_SHA256 = "13f13db5b118a6c82d5e5106f5c44fdaa870322802a0fada96f02a9a8da2b366"
HF_REPO = "skt/A.X-4.0-Light"
# 받는 번역 모델 (공식 저장소만): 파일 이름 -> 저장소
GGUF_REPOS = {
    MT_GGUF: "google/gemma-4-E4B-it-qat-q4_0-gguf",
    MT_GGUF_DRAFT: "ggml-org/gemma-4-E4B-it-GGUF",
}
TOOLS_VENV = DATA_DIR / "gguf-venv"  # scripts/convert_model.py 의 convert-venv 와 따로 (패키지 버전이 다르다)
TOOLS_PKGS = ["transformers==4.57.6", "numpy~=2.2.6", "sentencepiece>=0.1.98,<0.3.0", "protobuf>=4.21.0,<5.0.0",
              "pyyaml", "tqdm", "requests", "safetensors", "huggingface_hub"]
VERSION_FILE = LLAMA_DIR / "VERSION.txt"


class SetupError(Exception):
    pass


def _get(url: str, dest: Path, sha256: str) -> None:
    print(f"  받는 중: {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "npu-caption-setup"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise SetupError(f"내려받지 못했습니다 ({url}): {e}. 인터넷 연결을 확인하고 다시 실행하세요.") from e
    got = hashlib.sha256(dest.read_bytes()).hexdigest()
    if got != sha256:
        raise SetupError(f"내려받은 파일의 SHA-256 이 다릅니다 ({dest.name}): {got} (기대 {sha256}). "
                         "중간에 바뀐 파일일 수 있어 쓰지 않습니다.")


def install_engine() -> None:
    if SERVER_EXE.exists() and VERSION_FILE.exists() and VERSION_FILE.read_text().strip() == LLAMA_TAG:
        print(f"[엔진] 이미 있음: {LLAMA_DIR} ({LLAMA_TAG})")
        return
    print(f"[엔진] llama.cpp {LLAMA_TAG} Vulkan 빌드 (약 36MB)")
    LLAMA_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LLAMA_DIR.parent) as td:
        z = Path(td) / ASSET
        _get(ASSET_URL, z, ASSET_SHA256)
        unpacked = Path(td) / "llama"
        with zipfile.ZipFile(z) as zf:
            zf.extractall(unpacked)
        (unpacked / "VERSION.txt").write_text(LLAMA_TAG)
        if LLAMA_DIR.exists():  # 반쯤 풀린 것, 예전 버전은 통째로 바꾼다
            shutil.rmtree(LLAMA_DIR)
        unpacked.replace(LLAMA_DIR)
    print(f"[엔진] 설치 완료: {LLAMA_DIR}")


def _tools_python() -> Path:
    py = TOOLS_VENV / "Scripts" / "python.exe"
    if not py.exists():
        print(f"[변환 도구] 가상환경 만드는 중… ({TOOLS_VENV})", flush=True)
        subprocess.check_call([sys.executable, "-m", "venv", str(TOOLS_VENV)])
        subprocess.check_call([str(py), "-m", "pip", "install", "-q", "--upgrade", "pip"])
    print("[변환 도구] 패키지 확인, 설치 중… (torch CPU 약 110MB 등)", flush=True)
    subprocess.check_call([str(py), "-m", "pip", "install", "-q", "torch==2.11.0",
                           "--index-url", "https://download.pytorch.org/whl/cpu"])
    subprocess.check_call([str(py), "-m", "pip", "install", "-q", *TOOLS_PKGS])
    return py


def _free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 2 ** 30


def download_models() -> None:
    """Gemma 4 E4B QAT GGUF 와 MTP 머리를 공식 저장소에서 받는다 (이미 있으면 건너뜀)."""
    from huggingface_hub import HfApi, hf_hub_download

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    for name, repo in GGUF_REPOS.items():
        out = MODELS_DIR / name
        if out.exists():
            print(f"[모델] 이미 있음: {out}")
            continue
        info = api.model_info(repo, files_metadata=True)
        meta = next((s for s in info.siblings if s.rfilename == name), None)
        if meta is None:
            raise SetupError(f"{repo} 에 {name} 이 없습니다")
        size = (meta.size or 0) / 2 ** 30
        if _free_gb(MODELS_DIR) < size + 1:
            raise SetupError(f"디스크 여유 공간이 부족합니다: 약 {size + 1:.0f}GB 필요")
        print(f"[모델] {repo}/{name} 받는 중 (약 {size:.1f}GB)", flush=True)
        try:
            path = Path(hf_hub_download(repo, name, local_dir=str(MODELS_DIR)))
        except Exception as e:  # noqa: BLE001
            raise SetupError(f"내려받지 못했습니다 ({repo}/{name}): {e}. 인터넷 연결을 확인하고 다시 실행하세요.") from e
        want = getattr(getattr(meta, "lfs", None), "sha256", None)
        if want:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 24), b""):
                    h.update(chunk)
            if h.hexdigest() != want:
                path.unlink(missing_ok=True)
                raise SetupError(f"받은 파일의 SHA-256 이 다릅니다 ({name}). 지우고 쓰지 않습니다.")
        print(f"[모델] 완료: {path}")


def convert_model(cfg: Config, keep_tools: bool) -> None:
    out = MODELS_DIR / LEGACY_GGUF
    if out.exists():
        print(f"[모델] 이미 있음: {out}")
        return
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + HF_REPO.replace("/", "--"))
    need = 20 if hf_cache.exists() else 35
    if _free_gb(DATA_DIR) < need:
        raise SetupError(f"디스크 여유 공간이 부족합니다: 약 {need}GB 필요 (지금 {_free_gb(DATA_DIR):.0f}GB).")
    py = _tools_python()
    print(f"[모델] 원본 {HF_REPO} 준비 (Hugging Face 캐시에 없으면 약 15GB 를 받습니다)", flush=True)
    snap = subprocess.check_output([str(py), "-c", "from huggingface_hub import snapshot_download as s; "
                                    f"print(s('{HF_REPO}'))"], text=True).strip().splitlines()[-1]
    work = Path(tempfile.mkdtemp(prefix="gguf-", dir=DATA_DIR))
    tmp = out.with_suffix(".part")
    try:
        print(f"[모델] llama.cpp {LLAMA_TAG} 소스 (변환 스크립트, 약 41MB)", flush=True)
        src_zip = work / "src.zip"
        _get(SRC_URL, src_zip, SRC_SHA256)
        with zipfile.ZipFile(src_zip) as zf:
            zf.extractall(work)
        src = work / f"llama.cpp-{LLAMA_TAG}"
        bf16 = work / "model-bf16.gguf"
        print("[모델] GGUF 로 변환 (2분 안팎)", flush=True)
        # convert_hf_to_gguf.py 는 같은 폴더의 conversion 패키지와 gguf-py 를 쓰므로 그 폴더에서 실행한다
        subprocess.check_call([str(py), str(src / "convert_hf_to_gguf.py"), snap, "--outfile", str(bf16),
                               "--outtype", "bf16"], cwd=str(src))
        print("[모델] 4비트(Q4_K_M)로 줄이기 (1분 안팎)", flush=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.check_call([str(LLAMA_DIR / "llama-quantize.exe"), str(bf16), str(tmp), "Q4_K_M"])
        tmp.replace(out)
        print(f"[모델] 완료: {out} ({out.stat().st_size / 2**30:.1f}GB)")
    finally:
        tmp.unlink(missing_ok=True)  # 실패하면 반쯤 만든 파일을 남기지 않는다
        shutil.rmtree(work, ignore_errors=True)
        if not keep_tools:
            shutil.rmtree(TOOLS_VENV, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ax", action="store_true", help="예전 번역 모델 A.X 4.0 Light GGUF 도 만든다 (약 15GB 받음)")
    ap.add_argument("--keep-tools", action="store_true", help="변환 도구 가상환경(gguf-venv)을 지우지 않는다")
    ap.add_argument("--force", action="store_true", help="NVIDIA 그래픽카드를 못 찾아도 계속한다")
    args = ap.parse_args()
    cfg = Config.load()
    try:
        install_engine()
        nv, ig = find_nvidia_device(), find_device(IGPU)
        print(f"[엔진] 내장 GPU: {ig or '찾지 못함'}, NVIDIA: {nv or '없음'}")
        if nv is None and ig is None and not args.force:
            raise SetupError("llama.cpp 가 쓸 그래픽 장치를 찾지 못했습니다 (그래픽 드라이버 확인). 번역은 NPU 로 하므로 "
                             "번역 모델(약 5GB)은 받지 않습니다. 그래도 하려면 --force.")
        download_models()
        if args.ax:
            convert_model(cfg, args.keep_tools)
    except (SetupError, subprocess.CalledProcessError) as e:
        print(f"\n[실패] {e}", file=sys.stderr)
        return 1
    print("\n준비 완료. 번역은 기본으로 내장 GPU 에서 돌고, 메뉴 '번역 장치' 에서 NPU(절전), RTX 5070(빠름)으로 바꿀 수 있습니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
