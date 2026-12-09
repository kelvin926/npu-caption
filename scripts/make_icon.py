"""아이콘 파일 만들기.

  python scripts/make_icon.py [저장할 경로.ico] [미리보기.png]   Windows 바로가기 아이콘 (.ico)
  python scripts/make_icon.py --png 경로.png                     Linux 바로가기 아이콘 (256 크기 PNG)
  python scripts/make_icon.py --iconset 폴더.iconset              macOS 아이콘 재료 (iconutil -c icns 로 .icns 를 만든다)
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # 화면 없이 (설치 중, 원격 접속)

from PySide6.QtGui import QGuiApplication  # noqa: E402

from app.icon import draw, save_ico  # noqa: E402

app = QGuiApplication(sys.argv[:1])
args = sys.argv[1:]
if args[:1] == ["--png"]:
    out = Path(args[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    draw(256).save(str(out))
    print(out)
elif args[:1] == ["--iconset"]:
    folder = Path(args[1])
    folder.mkdir(parents=True, exist_ok=True)
    for base in (16, 32, 128, 256, 512):
        draw(base).save(str(folder / f"icon_{base}x{base}.png"))
        draw(base * 2).save(str(folder / f"icon_{base}x{base}@2x.png"))
    print(folder)
else:
    out = Path(args[0]) if args else Path(__file__).resolve().parent.parent / "app" / "icon.ico"
    print(save_ico(out))
    if len(args) > 1:  # 미리보기: 256 크기 한 장
        draw(256).save(args[1])
