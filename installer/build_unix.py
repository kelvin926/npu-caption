"""macOS, Linux 배포 파일 만들기 (어느 OS 에서나): dist/ 에

  LiveTranslator-<판>-macOS-arm64.zip     (풀고 install.sh 실행, 또는 'Live Translator 설치.command')
  LiveTranslator-<판>-linux-x64.tar.gz    (풀고 install.sh 실행)

파일은 git 에 커밋된 내용(줄 끝 LF)으로 담고, 셸 스크립트에는 실행 권한을 준다 (Windows 에서 만들어도 그대로 돈다).
커밋하지 않은 변경은 들어가지 않으니 먼저 커밋한다.

  python installer/build_unix.py
"""
from __future__ import annotations

import io
import re
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ("app/", "scripts/", "install.sh", "run.sh", "requirements.txt", "README.md")
SKIP = re.compile(r"(^|/)__pycache__/|\.pyc$|\.ico$")
COMMAND = """#!/bin/bash
# 더블클릭하면 터미널에서 Live Translator 설치가 진행됩니다.
# (macOS 가 '열 수 없음' 이라고 하면: 시스템 설정 > 개인정보 보호 및 보안 아래쪽의 '그래도 열기' 를 누르거나,
#  터미널에서 bash install.sh 로 설치하세요)
cd "$(dirname "$0")" || exit 1
bash ./install.sh
echo
read -r -p "Enter 를 누르면 이 창을 닫을 수 있습니다. " _
"""


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def files() -> list[tuple[str, bytes, int]]:
    """(경로, 내용, 권한): 커밋된 파일 중 담을 것."""
    out = []
    for path in git("ls-files", "-z", "--", *INCLUDE).decode("utf-8").split("\0"):
        if not path or SKIP.search(path):
            continue
        data = git("cat-file", "blob", f"HEAD:{path}")  # 저장소 안의 내용 (LF)
        mode = 0o755 if path.endswith((".sh", ".command")) else 0o644
        out.append((path, data, mode))
    return out


def version() -> str:
    m = re.search(r'^APP_VERSION = "([^"]+)"', git("cat-file", "blob", "HEAD:app/config.py").decode("utf-8"), re.M)
    return m.group(1)


def write_zip(path: Path, top: str, items) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data, mode in items:
            info = zipfile.ZipInfo(f"{top}/{name}", time.localtime()[:6])
            info.create_system = 3  # Unix: 압축을 풀 때 실행 권한이 남게
            info.external_attr = (0o100000 | mode) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)


def write_tgz(path: Path, top: str, items) -> None:
    with tarfile.open(path, "w:gz") as t:
        for name, data, mode in items:
            info = tarfile.TarInfo(f"{top}/{name}")
            info.size, info.mode, info.mtime = len(data), mode, int(time.time())
            info.uname = info.gname = "user"
            t.addfile(info, io.BytesIO(data))


def main() -> int:
    if git("status", "--porcelain", "--", *INCLUDE).strip():
        print("담을 파일에 커밋하지 않은 변경이 있습니다. 먼저 커밋하세요 (git 에 커밋된 내용으로 만든다).", file=sys.stderr)
        return 1
    ver = version()
    items = files()
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    mac_top = f"LiveTranslator-{ver}-macOS-arm64"
    mac = dist / f"{mac_top}.zip"
    write_zip(mac, mac_top, items + [("Live Translator 설치.command", COMMAND.encode("utf-8"), 0o755)])
    lin_top = f"LiveTranslator-{ver}-linux-x64"
    lin = dist / f"{lin_top}.tar.gz"
    write_tgz(lin, lin_top, items)
    for p in (mac, lin):
        print(f"{p} ({p.stat().st_size / 1024:.0f} KB, 파일 {len(items)}개)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
