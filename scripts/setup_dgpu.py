"""llama.cpp 번역 엔진 준비: 기본 번역(내장 GPU)과 외장 GPU(고를 때)가 함께 쓴다. setup.ps1, install.sh 가 부른다.

1) llama.cpp 빌드를 GitHub 공식 릴리스에서 받아 ~/.npu-caption/llama 에 푼다 (SHA-256 을 이 파일에 적어 둔 값과 맞춰 본다).
   Windows: Vulkan 빌드(약 36MB, CUDA 런타임 필요 없음), macOS(Apple Silicon): Metal 빌드(약 17MB),
   Linux x64: Vulkan 빌드(약 37MB, Vulkan 이 없으면 CPU 빌드 약 24MB).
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
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR, MODELS_DIR, MT_GGUF, MT_GGUF_DRAFT, Config  # noqa: E402
from app.gpu_llm import LEGACY_GGUF, LLAMA_DIR, SERVER_EXE  # noqa: E402

LLAMA_TAG = "b13077"  # 이 버전으로 확인함 (2026-12-09)
# OS 마다 받을 빌드와 SHA-256 (GitHub 릴리스의 digest 와 같다)
ASSETS = {
    "win-vulkan": (f"llama-{LLAMA_TAG}-bin-win-vulkan-x64.zip",
                   "fa068c7ffe6c52a3f4b1ecc91e169078f4790a0b171666e8f9990bd6078386ee"),
    "macos-arm64": (f"llama-{LLAMA_TAG}-bin-macos-arm64.tar.gz",
                    "c482ded2152632a99384d3e54e59fd961e4c70230b10ecad4bb4b2a5dc65d8a9"),
    "linux-vulkan": (f"llama-{LLAMA_TAG}-bin-ubuntu-vulkan-x64.tar.gz",
                     "d497baad093ff1ecffb89d0c31f4ac9d3620f8789fa3e7f9c9f8b7d7528e2f83"),
    "linux-cpu": (f"llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz",
                  "51ed6dd1371e96aaa678a8ed68cb182c30ff3ad26484110b75b21b1defe40033"),
}


def pick_asset() -> tuple[str, str, str]:
    """(종류, 파일 이름, SHA-256): 이 PC 에 맞는 llama.cpp 빌드."""
    import platform

    machine = platform.machine().lower()
    if sys.platform == "win32":
        kind = "win-vulkan"
    elif sys.platform == "darwin":
        if machine not in ("arm64", "aarch64"):
            raise SetupError("macOS 는 Apple Silicon(M1 이후) 만 지원합니다")
        kind = "macos-arm64"
    else:
        if machine not in ("x86_64", "amd64"):
            raise SetupError(f"Linux 는 x86_64 만 지원합니다 (이 PC: {machine})")
        import ctypes.util

        kind = "linux-vulkan" if ctypes.util.find_library("vulkan") else "linux-cpu"
    name, sha = ASSETS[kind]
    return kind, name, sha
SRC_URL = f"https://codeload.github.com/ggml-org/llama.cpp/zip/refs/tags/{LLAMA_TAG}"
SRC_SHA256 = "13f13db5b118a6c82d5e5106f5c44fdaa870322802a0fada96f02a9a8da2b366"
HF_REPO = "skt/A.X-4.0-Light"
# 받는 번역 모델 (공식 저장소만): 파일 이름 -> 저장소
GGUF_REPOS = {
    MT_GGUF: "google/gemma-4-E4B-it-qat-q4_0-gguf",
    MT_GGUF_DRAFT: "ggml-org/gemma-4-E4B-it-GGUF",
}
if sys.platform == "darwin":  # macOS: 받아 적기를 Apple GPU(Metal) 에서 하는 whisper.cpp 용 Whisper (약 0.87GB)
    from app.config import STT_GGML, STT_GGML_REPO  # noqa: E402

    GGUF_REPOS[STT_GGML] = STT_GGML_REPO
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
    kind, asset, sha = pick_asset()
    stamp = f"{LLAMA_TAG} {kind}"
    old = VERSION_FILE.read_text().strip() if VERSION_FILE.exists() else ""
    if SERVER_EXE.exists() and old in (stamp, LLAMA_TAG if kind == "win-vulkan" else stamp):
        print(f"[엔진] 이미 있음: {LLAMA_DIR} ({stamp})")
        return
    print(f"[엔진] llama.cpp {LLAMA_TAG} ({kind})")
    LLAMA_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LLAMA_DIR.parent) as td:
        z = Path(td) / asset
        _get(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{asset}", z, sha)
        unpacked = Path(td) / "unpacked"
        if asset.endswith(".zip"):
            with zipfile.ZipFile(z) as zf:
                zf.extractall(unpacked)
        else:
            with tarfile.open(z) as tf:
                tf.extractall(unpacked, filter="data")
        # 압축 안의 폴더 구조가 빌드마다 달라서 llama-server 가 있는 폴더를 통째로 쓴다
        found = next((p for p in unpacked.rglob(SERVER_EXE.name) if p.is_file()), None)
        if found is None:
            raise SetupError(f"받은 파일에 {SERVER_EXE.name} 이 없습니다 ({asset})")
        engine = found.parent
        if sys.platform != "win32":
            for p in engine.iterdir():
                if p.is_file() and p.name.startswith("llama-"):
                    p.chmod(p.stat().st_mode | 0o111)
        (engine / "VERSION.txt").write_text(stamp)
        if LLAMA_DIR.exists():  # 반쯤 풀린 것, 예전 버전은 통째로 바꾼다
            shutil.rmtree(LLAMA_DIR)
        shutil.move(str(engine), str(LLAMA_DIR))
    print(f"[엔진] 설치 완료: {LLAMA_DIR}")


def _tools_python() -> Path:
    py = TOOLS_VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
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
        quantize = LLAMA_DIR / ("llama-quantize.exe" if sys.platform == "win32" else "llama-quantize")
        subprocess.check_call([str(quantize), str(bf16), str(tmp), "Q4_K_M"])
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
        from app.hardware import detect

        hw = detect(refresh=True)
        print(f"[엔진] 이 PC: {hw.describe()}")
        if hw.igpu is None and hw.dgpu is None:
            # GPU 가 없어도 받는다: 번역은 CPU 에서 llama.cpp 로 (문장당 2~3초). NPU 가 있으면 NPU 의 A.X 가 먼저
            print("[엔진] 번역에 쓸 GPU(메모리 6GB 이상)가 없어 번역은 " + ("NPU 로" if hw.npu else "CPU 로") + " 합니다")
        download_models()
        if args.ax:
            convert_model(cfg, args.keep_tools)
    except (SetupError, subprocess.CalledProcessError) as e:
        print(f"\n[실패] {e}", file=sys.stderr)
        return 1
    print("\n준비 완료. 번역은 이 PC 에 맞는 장치(내장 GPU, 없으면 CPU)에서 돌고, 외장 GPU 가 있으면 고성능 모드에서 씁니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
