"""새 판 확인과 업데이트 (GitHub 릴리즈).

- 켤 때 하루 한 번 (설정에서 끌 수 있음) GitHub 의 최신 릴리즈를 보고, 지금 판보다 새로우면 알린다.
- 설치를 고르면 이 OS 의 배포 파일을 받아 GitHub 가 알려 주는 SHA-256 과 맞춰 본 뒤 설치한다.
  Windows: 설치 파일(LiveTranslator-<판>-Setup.exe)을 실행하고 프로그램은 끝낸다 (설치 파일이 끝나기를 기다린다).
  macOS, Linux: 압축을 풀어 install.sh 를 터미널 창에서 실행한다 (프로그램이 끝나기를 기다린 뒤).
- 받은 모델은 그대로 두고 프로그램만 바뀐다 (새 판에 새 모델이 필요하면 그것만 더 받는다).
- 보내는 것은 GitHub 에 최신 릴리즈를 묻는 요청뿐이다 (기록, 설정은 보내지 않는다).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import APP_VERSION, DATA_DIR

REPO = "kelvin926/npu-caption"
LATEST_API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"
UPDATE_DIR = DATA_DIR / "update"
_STAMP = DATA_DIR / "update_check.json"
CHECK_EVERY_S = 20 * 3600


@dataclass
class Release:
    version: str  # "1.2.0"
    tag: str  # "v1.2.0"
    page: str  # 릴리즈 페이지
    notes: str  # 릴리즈 안내 (Markdown)
    asset_name: str = ""
    asset_url: str = ""
    asset_sha256: str = ""
    asset_size: int = 0


def parse_version(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", text or "")[:4])


def is_newer(latest: str, current: str = APP_VERSION) -> bool:
    return parse_version(latest) > parse_version(current)


def asset_suffix(platform: str = sys.platform) -> str:
    if platform == "win32":
        return "-Setup.exe"
    if platform == "darwin":
        return "-macOS-arm64.zip"
    return "-linux-x64.tar.gz"


def _get_json(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": f"LiveTranslator/{APP_VERSION}",
                                               "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310  (GitHub API, https 고정)
        return json.loads(r.read().decode("utf-8"))


def parse_release(data: dict, platform: str = sys.platform) -> Release:
    tag = data.get("tag_name", "")
    rel = Release(version=tag.lstrip("vV"), tag=tag, page=data.get("html_url") or RELEASES_PAGE,
                  notes=data.get("body") or "")
    suffix = asset_suffix(platform)
    for a in data.get("assets") or []:
        name = a.get("name", "")
        if name.endswith(suffix):
            digest = a.get("digest") or ""
            rel.asset_name, rel.asset_url = name, a.get("browser_download_url", "")
            rel.asset_sha256 = digest.split(":", 1)[1] if digest.startswith("sha256:") else ""
            rel.asset_size = int(a.get("size") or 0)
            break
    return rel


def due() -> bool:
    """하루에 한 번만 (마지막으로 본 때로부터 20시간)."""
    try:
        last = json.loads(_STAMP.read_text(encoding="utf-8")).get("checked", 0)
    except (OSError, ValueError):
        last = 0
    return time.time() - float(last) > CHECK_EVERY_S


def _mark_checked() -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        _STAMP.write_text(json.dumps({"checked": time.time()}), encoding="utf-8")
    except OSError:
        pass


def check(current: str = APP_VERSION, timeout: float = 10.0) -> Release | None:
    """GitHub 의 최신 릴리즈가 지금 판보다 새로우면 그 릴리즈, 아니면 None. 연결이 안 되면 예외."""
    rel = parse_release(_get_json(LATEST_API, timeout))
    _mark_checked()
    return rel if rel.version and is_newer(rel.version, current) else None


def download(rel: Release, progress: Callable[[float], None] | None = None) -> Path:
    """이 OS 의 배포 파일을 받아 크기, SHA-256 을 맞춰 본다. 맞지 않으면 지우고 예외."""
    if not rel.asset_url:
        raise RuntimeError(f"{rel.tag} 에 이 운영체제용 파일({asset_suffix()})이 없습니다. 릴리즈 페이지에서 받아 주세요")
    UPDATE_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPDATE_DIR / rel.asset_name
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(rel.asset_url, headers={"User-Agent": f"LiveTranslator/{APP_VERSION}"})
    h = hashlib.sha256()
    got = 0
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:  # noqa: S310
        total = rel.asset_size or int(r.headers.get("Content-Length") or 0)
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            h.update(chunk)
            got += len(chunk)
            if progress and total:
                progress(min(1.0, got / total))
    if rel.asset_size and got != rel.asset_size:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"받은 파일 크기가 다릅니다 ({got} / {rel.asset_size} 바이트)")
    if rel.asset_sha256 and h.hexdigest() != rel.asset_sha256.lower():
        part.unlink(missing_ok=True)
        raise RuntimeError("받은 파일의 SHA-256 이 GitHub 가 알려 준 값과 다릅니다. 쓰지 않습니다")
    part.replace(dest)
    return dest


def _unpack(archive: Path) -> Path:
    """macOS zip, Linux tar.gz 를 풀어 install.sh 가 있는 폴더를 돌려준다."""
    out = archive.with_suffix("").with_suffix("") if archive.name.endswith(".tar.gz") else archive.with_suffix("")
    out = out.with_name(out.name + "-unpacked")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                target = (out / info.filename).resolve()
                if not str(target).startswith(str(out.resolve())):
                    raise RuntimeError("압축 파일 안의 경로가 올바르지 않습니다")
                z.extract(info, out)
                mode = (info.external_attr >> 16) & 0o777
                if mode:
                    os.chmod(target, mode)
    else:
        with tarfile.open(archive) as t:
            t.extractall(out, filter="data")
    script = next(out.rglob("install.sh"), None)
    if script is None:
        raise RuntimeError("받은 파일에 install.sh 가 없습니다")
    return script.parent


def install(path: Path, pid: int | None = None) -> str:
    """받은 파일로 설치를 시작한다 (이 프로그램은 곧바로 끝내야 한다). 무엇을 했는지 한 줄로 돌려준다."""
    pid = pid or os.getpid()
    if sys.platform == "win32":
        # 설치 파일(IExpress)은 압축을 풀고 bootstrap 을 실행한다. bootstrap 은 이 프로그램이 끝나기를 기다린다
        subprocess.Popen([str(path)], creationflags=0x00000008 | 0x00000200,  # DETACHED_PROCESS | NEW_PROCESS_GROUP
                         close_fds=True)
        return "설치 파일을 실행했습니다"
    folder = _unpack(path)
    wait = f'while kill -0 {pid} 2>/dev/null; do sleep 1; done\n'
    body = (f'#!/bin/bash\n# Live Translator 업데이트\n{wait}cd "{folder}" || exit 1\n'
            'bash ./install.sh\necho\nread -r -p "Enter 를 누르면 이 창을 닫을 수 있습니다. " _\n')
    if sys.platform == "darwin":
        script = folder / "update.command"
        script.write_text(body, encoding="utf-8")
        script.chmod(0o755)
        subprocess.Popen(["open", str(script)])  # .command 는 터미널 앱에서 열린다
        return "터미널에서 설치를 이어 갑니다"
    script = folder / "update.sh"
    script.write_text(body, encoding="utf-8")
    script.chmod(0o755)
    for term, args in (("x-terminal-emulator", ["-e"]), ("gnome-terminal", ["--"]), ("konsole", ["-e"]),
                       ("xfce4-terminal", ["-x"]), ("xterm", ["-e"])):
        if shutil.which(term):
            subprocess.Popen([term, *args, "bash", str(script)], start_new_session=True)
            return "터미널에서 설치를 이어 갑니다"
    # 터미널을 찾지 못하면 묻지 않는 설치를 뒤에서 (기록은 logs/update.log)
    from .config import LOG_DIR

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = open(LOG_DIR / "update.log", "w", encoding="utf-8")  # noqa: SIM115
    quiet = f'#!/bin/bash\n{wait}cd "{folder}" && bash ./install.sh --yes\n'
    script.write_text(quiet, encoding="utf-8")
    subprocess.Popen(["bash", str(script)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return f"뒤에서 설치합니다 (기록: {LOG_DIR / 'update.log'})"


def notes_excerpt(notes: str, limit: int = 600) -> str:
    """릴리즈 안내의 앞부분을 알림 창용 글로 (Markdown 기호를 조금 덜어 냄)."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", notes or "")  # 그림
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # 링크
    text = re.sub(r"[*`#]", "", text).replace("\\~", "~")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text if len(text) <= limit else text[:limit].rsplit("\n", 1)[0] + "\n…"
