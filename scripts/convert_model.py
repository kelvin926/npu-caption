"""Intel 이 미리 변환해 두지 않은 모델을 Hugging Face 원본에서 받아 OpenVINO 형식으로 변환한다.

설정의 모델 이름이 "local/<폴더 이름>" 이면 download_models.py 가 이 스크립트를 부른다.
변환 도구(torch, transformers, optimum-intel, nncf, 약 1GB)는 앱 가상환경을 건드리지 않도록
%USERPROFILE%\\.npu-caption\\convert-venv 에 따로 설치한다. 한 번 변환하면 다시 하지 않는다.
원본은 Hugging Face 캐시(%USERPROFILE%\\.cache\\huggingface)에 받는다 (7B 는 약 15GB, 변환 뒤 지워도 됨).
7B 변환에는 메모리가 20GB 안팎 필요하다.

사용법:  python scripts/convert_model.py A.X-4.0-Light-int4-cw-ov
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR, MODELS_DIR  # noqa: E402

# 폴더 이름 -> (Hugging Face 원본, optimum-cli 변환 옵션)
# NPU 는 채널 단위 대칭 4비트(int4 --sym --group-size -1, "int4-cw")가 가장 빠르다.
# 함께 시험했다가 뺀 것: 카카오 Kanana-2 3B 는 int4-cw 로 줄이면 출력이 망가지고, 128 묶음 4비트는 NPU 에서
# 영어를 그대로 옮겨 적었다. Kanana 1.5 2.1B 는 빠르지만(문장당 1.7초) "번역을 시작하겠습니다" 같은 엉뚱한 출력과
# 지어낸 말이 잦았다.
RECIPES: dict[str, tuple[str, list[str]]] = {
    # SK텔레콤 A.X 4.0 Light 7B (Apache 2.0, Qwen2.5 기반 한국어 특화) — 기본 번역 모델
    "A.X-4.0-Light-int4-cw-ov": (
        "skt/A.X-4.0-Light", ["--weight-format", "int4", "--sym", "--group-size", "-1", "--ratio", "1.0"]),
    # 카카오 Kanana 1.5 2.1B (Apache 2.0) — 가벼운 대안 (품질은 위보다 떨어짐)
    "kanana-1.5-2.1b-instruct-2505-int4-cw-ov": (
        "kakaocorp/kanana-1.5-2.1b-instruct-2505", ["--weight-format", "int4", "--sym", "--group-size", "-1", "--ratio", "1.0"]),
}

CONVERT_VENV = DATA_DIR / "convert-venv"
TOOLS = ["optimum-intel[openvino]", "nncf", "openvino==2026.5.*", "openvino-tokenizers==2026.5.*", "accelerate"]

# Kanana 1.5 처럼 head_dim 을 따로 둔 Llama 설정은 transformers 5 의 새 구조 검사(은닉 크기가 헤드 수로
# 나누어떨어져야 함)에 걸린다. 실제 모델은 정상이므로 그 검사만 빼고 optimum-cli 를 부른다.
_RUNNER = textwrap.dedent("""
    import sys
    from transformers.models.llama import configuration_llama as L
    L.LlamaConfig.__class_validators__ = [
        v for v in L.LlamaConfig.__class_validators__ if v.__name__ != "validate_architecture"]
    from optimum.commands.optimum_cli import main
    sys.argv = ["optimum-cli", "export", "openvino"] + sys.argv[1:]
    main()
""")


def _tools_python() -> Path:
    py = CONVERT_VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not py.exists():
        print(f"[변환 도구] 설치 중… ({CONVERT_VENV})", flush=True)
        subprocess.check_call([sys.executable, "-m", "venv", str(CONVERT_VENV)])
        subprocess.check_call([str(py), "-m", "pip", "install", "-q", "--upgrade", "pip"])
        subprocess.check_call([str(py), "-m", "pip", "install", "-q", "torch",
                               "--index-url", "https://download.pytorch.org/whl/cpu"])
        subprocess.check_call([str(py), "-m", "pip", "install", "-q", *TOOLS])
    return py


def convert(name: str) -> Path:
    target = MODELS_DIR / name
    if (target / "openvino_model.xml").exists():
        print(f"[변환] 이미 있음  {target}")
        return target
    if name not in RECIPES:
        raise SystemExit(f"변환 방법을 모르는 모델입니다: {name}\n알려진 모델: {', '.join(RECIPES)}")
    repo, opts = RECIPES[name]
    py = _tools_python()
    runner = CONVERT_VENV / "optimum_export.py"
    runner.write_text(_RUNNER, encoding="utf-8")
    print(f"[변환] {repo} -> {target} (원본을 받아 변환합니다. 7B 는 받기, 변환에 20~40분 걸립니다)", flush=True)
    subprocess.check_call([str(py), str(runner), "--model", repo, "--task", "text-generation-with-past",
                           *opts, str(target)])
    if not (target / "openvino_model.xml").exists():
        raise SystemExit(f"변환 실패: {target}")
    print(f"[변환] OK  {target}")
    return target


if __name__ == "__main__":
    for n in sys.argv[1:] or ["A.X-4.0-Light-int4-cw-ov"]:
        convert(n.split("/")[-1])
