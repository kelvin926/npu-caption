#!/usr/bin/env bash
# Live Translator 실행 (macOS, Linux). 추가 옵션은 그대로 넘어간다: ./run.sh --file lecture.wav
#   --gui : 응용 프로그램 아이콘에서 실행 (출력은 ~/.npu-caption/logs/app.log, 시작 실패는 알림 창)
HOME_DIR="${NPU_CAPTION_HOME:-$HOME/.npu-caption}"
PY="$HOME_DIR/venv/bin/python"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -x "$PY" ]; then
  echo "먼저 install.sh 로 설치하세요 ($PY 없음)"
  exit 1
fi
if [ "${1:-}" = "--gui" ]; then
  shift
  export LIVE_TRANSLATOR_GUI=1
fi
export PYTHONIOENCODING=utf-8
# Linux 의 Wayland 화면에서는 앱이 창 위치, '항상 위' 를 정할 수 없어 자막 창이 제자리에 있지 않는다:
# XWayland(X11) 로 띄운다 (QT_QPA_PLATFORM 을 직접 정했으면 그대로)
if [ "$(uname -s)" = Linux ] && [ -n "${WAYLAND_DISPLAY:-}" ] && [ -n "${DISPLAY:-}" ] && [ -z "${QT_QPA_PLATFORM:-}" ]; then
  export QT_QPA_PLATFORM=xcb
fi
cd "$DIR"
exec "$PY" -m app.main "$@"
