"""선택창(QComboBox), 숫자 칸(QSpinBox), 콘솔 칸의 펼침 화살표 그림을 만든다 (app/assets/).

스타일시트를 입히면 Qt 기본 화살표가 어두운 바탕에서 거의 보이지 않아, 밝은 선 화살표를 그림으로 넣는다.
보통 화면용(1x)과 고해상도 화면용(@2x)을 함께 만든다. 다시 만들려면:
  python scripts/make_ui_arrows.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPainterPath, QPen

OUT = Path(__file__).resolve().parent.parent / "app" / "assets"
NORMAL, DISABLED = "#d4d4d8", "#5c5c61"
# 이름: (한 변 길이, 위쪽인가)
SHAPES = {"chevron-down": (12, False), "chevron-up": (12, True), "spin-down": (10, False), "spin-up": (10, True)}


def draw(size: int, up: bool, color: str, scale: int) -> QImage:
    img = QImage(size * scale, size * scale, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(scale, scale)
    pen = QPen(QColor(color), 1.8 if size >= 12 else 1.6)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    s = float(size)
    half = s * 0.28  # 화살표 반 폭
    h = s * 0.16  # 화살표 높이의 반
    cx, cy = s / 2, s / 2
    path = QPainterPath()
    if up:
        path.moveTo(QPointF(cx - half, cy + h))
        path.lineTo(QPointF(cx, cy - h))
        path.lineTo(QPointF(cx + half, cy + h))
    else:
        path.moveTo(QPointF(cx - half, cy - h))
        path.lineTo(QPointF(cx, cy + h))
        path.lineTo(QPointF(cx + half, cy - h))
    p.drawPath(path)
    p.end()
    return img


def main() -> int:
    QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (size, up) in SHAPES.items():
        for suffix, color in (("", NORMAL), ("-disabled", DISABLED)):
            for scale, tag in ((1, ""), (2, "@2x")):
                path = OUT / f"{name}{suffix}{tag}.png"
                if not draw(size, up, color, scale).save(str(path)):
                    print(f"저장 실패: {path}", file=sys.stderr)
                    return 1
    print(f"그림 {len(SHAPES) * 4}개를 {OUT} 에 만들었습니다")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
