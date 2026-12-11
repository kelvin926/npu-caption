#!/usr/bin/env bash
# Live Translator 설치 (macOS Apple Silicon, Ubuntu 등 Linux x86_64)
#
#   bash install.sh            묻는 것에 답하며 설치
#   bash install.sh --yes      묻지 않고 설치 (시스템 패키지 설치에 sudo 암호는 물을 수 있다)
#   bash install.sh --no-launcher   응용 프로그램(바로가기)을 만들지 않는다 (자동 시험용)
#
# 하는 일
# 1) Linux: 필요한 시스템 패키지 확인 (parec, PortAudio, Qt 화면, Vulkan, 한글 글꼴)
# 2) Python 3.12 가상환경 (Astral 의 uv 로: 시스템 Python 을 건드리지 않는다) 과 패키지
# 3) 프로그램을 ~/.npu-caption/program 에 복사
# 4) 모델은 받지 않는다: 처음 켜면 이 PC 또는 클라우드(Gemini Live)를 고르고, 이 PC 를 고를 때 받는다
#    (NPU_CAPTION_MODELS=1 이면 지금 받는다)
# 5) 실행 아이콘: macOS 는 ~/Applications/Live Translator.app, Linux 는 프로그램 메뉴의 Live Translator
set -euo pipefail

YES=0
LAUNCHER=1
for arg in "$@"; do
  case "$arg" in
    --yes|-y) YES=1 ;;
    --no-launcher) LAUNCHER=0 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
  esac
done

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOME_DIR="${NPU_CAPTION_HOME:-$HOME/.npu-caption}"
VENV="$HOME_DIR/venv"
PY="$VENV/bin/python"
DEST="$HOME_DIR/program"
OS="$(uname -s)"
ARCH="$(uname -m)"
VERSION="$(sed -n 's/^APP_VERSION = "\(.*\)"/\1/p' "$SRC/app/config.py")"

say() { printf '%s\n' "$*"; }
fail() { printf '\n설치하지 못했습니다: %s\n인터넷 연결을 확인하고 다시 실행하세요. 이미 받은 것은 건너뜁니다.\n' "$*" >&2; exit 1; }
ask() {
  if [ "$YES" = 1 ]; then return 0; fi
  local answer
  read -r -p "$1 (Y/N) " answer || return 1
  case "$answer" in [Yy]*) return 0 ;; *) return 1 ;; esac
}

case "$OS/$ARCH" in
  Darwin/arm64) PLATFORM=mac ;;
  Linux/x86_64) PLATFORM=linux ;;
  *) fail "지원하지 않는 환경입니다 ($OS $ARCH). macOS(Apple Silicon) 와 Linux(x86_64) 를 지원합니다." ;;
esac

say ""
say "  Live Translator $VERSION 설치 ($([ "$PLATFORM" = mac ] && echo macOS || echo Linux))"
say "  영어 회의를 한국어 자막으로 실시간 통역합니다."
say "  처음 켜면 이 컴퓨터에서 할지(모델 약 6GB 받기), 클라우드(Gemini Live)로 할지 고릅니다."
say ""

if [ "$PLATFORM" = mac ]; then
  major="$(sw_vers -productVersion | cut -d. -f1)"
  [ "$major" -ge 13 ] || fail "macOS 13 (Ventura) 이상이 필요합니다 (지금 $(sw_vers -productVersion))"
fi

# ------------------------------------------------------------------ 1) Linux 시스템 패키지
has_lib() { { /sbin/ldconfig -p 2>/dev/null || ldconfig -p 2>/dev/null || true; } | grep -q "$1"; }
if [ "$PLATFORM" = linux ]; then
  need=()
  command -v parec >/dev/null 2>&1 && command -v pactl >/dev/null 2>&1 || need+=(pulseaudio-utils)
  has_lib libportaudio.so.2 || need+=(libportaudio2)
  has_lib libxcb-cursor.so.0 || need+=(libxcb-cursor0)
  has_lib libxkbcommon-x11.so.0 || need+=(libxkbcommon-x11-0)
  has_lib libEGL.so.1 || need+=(libegl1)
  has_lib libvulkan.so.1 || need+=(libvulkan1 mesa-vulkan-drivers)
  { command -v fc-list >/dev/null 2>&1 && fc-list | grep -qi "Noto Sans CJK"; } || need+=(fonts-noto-cjk)
  if [ "${#need[@]}" -gt 0 ]; then
    say "[설치] 필요한 시스템 패키지: ${need[*]}"
    if command -v apt-get >/dev/null 2>&1; then
      if ask "sudo apt-get install 로 지금 설치할까요?"; then
        sudo apt-get update -qq && sudo apt-get install -y "${need[@]}" || fail "시스템 패키지를 설치하지 못했습니다"
      else
        say "[설치] 건너뜁니다 (PC 소리 받기나 화면이 안 될 수 있습니다)"
      fi
    else
      say "[설치] apt-get 이 없습니다. 배포판의 패키지 관리자로 위 패키지를 설치하세요 (이름이 조금 다를 수 있음)"
    fi
  fi
fi

# ------------------------------------------------------------------ 2) Python 3.12 가상환경과 패키지 (uv)
UV="$(command -v uv 2>/dev/null || true)"
[ -z "$UV" ] && [ -x "$HOME/.local/bin/uv" ] && UV="$HOME/.local/bin/uv"
if [ -z "$UV" ]; then
  say "[설치] Python 과 패키지를 설치할 도구 uv (Astral, astral.sh) 를 받습니다"
  command -v curl >/dev/null 2>&1 || fail "curl 이 필요합니다 (Ubuntu: sudo apt install curl)"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh >/dev/null || fail "uv 를 받지 못했습니다"
  UV="$HOME/.local/bin/uv"
  [ -x "$UV" ] || fail "uv 를 찾지 못했습니다 ($UV)"
fi
mkdir -p "$HOME_DIR"
if [ ! -x "$PY" ]; then
  say "[설치] Python 3.12 가상환경 만드는 중 ($VENV)"
  "$UV" venv --python 3.12 --seed "$VENV" >/dev/null || fail "Python 3.12 가상환경을 만들지 못했습니다"
fi
say "[설치] 패키지 설치 중 (약 0.6GB)"
"$UV" pip install --python "$PY" -q -r "$SRC/requirements.txt" || fail "패키지를 설치하지 못했습니다"

# ------------------------------------------------------------------ 3) 프로그램 복사
if [ "$SRC" != "$DEST" ]; then
  mkdir -p "$DEST"
  rm -rf "$DEST/app" "$DEST/scripts"
  cp -R "$SRC/app" "$SRC/scripts" "$DEST/"
  for f in run.sh install.sh requirements.txt README.md; do
    [ -f "$SRC/$f" ] && cp "$SRC/$f" "$DEST/"
  done
  find "$DEST" -name __pycache__ -type d -prune -exec rm -rf {} +
  say "[설치] 프로그램 복사: $DEST"
fi
chmod +x "$DEST/run.sh" "$DEST/install.sh" 2>/dev/null || true

# ------------------------------------------------------------------ 4) 번역 엔진과 모델 (처음 화면에서 받음)
export PYTHONIOENCODING=utf-8
if [ "${NPU_CAPTION_MODELS:-0}" = 1 ]; then
  "$PY" "$DEST/scripts/setup_dgpu.py" || fail "번역 엔진, 번역 모델을 준비하지 못했습니다"
  "$PY" "$DEST/scripts/download_models.py" || fail "모델을 받지 못했습니다"
else
  say "[설치] 모델은 지금 받지 않습니다. 처음 켜면 나오는 화면에서 고릅니다."
fi

# ------------------------------------------------------------------ 5) 실행 아이콘
APP_PATH=""
if [ "$LAUNCHER" = 1 ]; then
  if [ "$PLATFORM" = mac ]; then
    APP_PATH="$HOME/Applications/Live Translator.app"
    rm -rf "$APP_PATH"
    mkdir -p "$APP_PATH/Contents/MacOS" "$APP_PATH/Contents/Resources"
    cat > "$APP_PATH/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Live Translator</string>
  <key>CFBundleDisplayName</key><string>Live Translator</string>
  <key>CFBundleIdentifier</key><string>app.livetranslator.LiveTranslator</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleExecutable</key><string>LiveTranslator</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>회의에서 내 목소리나 방 안의 대화를 받아 적으려면 마이크가 필요합니다.</string>
</dict>
</plist>
PLIST
    cat > "$APP_PATH/Contents/MacOS/LiveTranslator" <<LAUNCH
#!/bin/bash
exec "$DEST/run.sh" --gui "\$@"
LAUNCH
    chmod +x "$APP_PATH/Contents/MacOS/LiveTranslator"
    iconset="$(mktemp -d)/icon.iconset"
    if "$PY" "$DEST/scripts/make_icon.py" --iconset "$iconset" >/dev/null 2>&1; then
      iconutil -c icns "$iconset" -o "$APP_PATH/Contents/Resources/icon.icns" 2>/dev/null || true
    fi
    rm -rf "$(dirname "$iconset")"
    codesign --force --deep -s - "$APP_PATH" >/dev/null 2>&1 || true   # 이 컴퓨터용 서명 (권한 기억에 필요)
    say "[설치] 응용 프로그램: $APP_PATH"
  else
    icon="$DEST/app/icon.png"
    "$PY" "$DEST/scripts/make_icon.py" --png "$icon" >/dev/null 2>&1 || true
    apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
    mkdir -p "$apps"
    APP_PATH="$apps/live-translator.desktop"
    cat > "$APP_PATH" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Live Translator
Comment=영어 회의를 한국어 자막으로 실시간 통역
Exec="$DEST/run.sh" --gui
Icon=$icon
Terminal=false
Categories=AudioVideo;Utility;
DESKTOP
    chmod +x "$APP_PATH"
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$apps" >/dev/null 2>&1 || true
    say "[설치] 프로그램 메뉴에 Live Translator 를 만들었습니다"
  fi
fi

say ""
say "  설치를 마쳤습니다."
if [ "$PLATFORM" = mac ]; then
  say "  응용 프로그램 폴더(~/Applications) 의 Live Translator 를 여세요. Dock 에 두면 편합니다."
  say "  처음 기록할 때 macOS 가 마이크, '화면 및 시스템 오디오 녹음' 권한을 묻습니다. 허용한 뒤 프로그램을 다시 켜세요."
else
  say "  프로그램 메뉴에서 Live Translator 를 찾거나, 터미널에서 $DEST/run.sh 로 실행하세요."
fi
if [ "$YES" = 0 ] && [ "$LAUNCHER" = 1 ]; then
  msg="Live Translator $VERSION 설치를 마쳤습니다. 지금 실행할까요?"
  if [ "$PLATFORM" = mac ]; then
    if osascript -e "button returned of (display dialog \"$msg\" buttons {\"아니요\", \"예\"} default button \"예\" with title \"Live Translator 설치\" with icon note)" 2>/dev/null | grep -q "예"; then
      open "$APP_PATH"
    fi
  elif command -v zenity >/dev/null 2>&1 && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
    if zenity --question --title="Live Translator 설치" --text="$msg" --ok-label="예" --cancel-label="아니요" 2>/dev/null; then
      (nohup "$DEST/run.sh" --gui >/dev/null 2>&1 &)
    fi
  fi
fi
