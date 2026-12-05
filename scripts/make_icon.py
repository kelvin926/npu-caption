"""바로가기용 아이콘 파일 만들기: python scripts/make_icon.py [저장할 경로.ico] [미리보기.png]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtGui import QGuiApplication  # noqa: E402

from app.icon import draw, save_ico  # noqa: E402

app = QGuiApplication(sys.argv[:1])
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "app" / "icon.ico"
print(save_ico(out))
if len(sys.argv) > 2:  # 미리보기: 256 크기 한 장
    draw(256).save(sys.argv[2])
