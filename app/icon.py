"""앱 아이콘 (Live Translator): 흑연색 둥근 사각형 위의 귀, 그 귀에 속삭이는 파란 말풍선.
영어 회의에서 오가는 말을 옆에서 한국어로 속삭여 준다는 뜻. 트레이, 창, 작업 표시줄, 바로가기(.ico)가 모두 이 그림을 쓴다.
색은 노트 창과 같은 흑연, 파랑 (app/panel.py). 16, 20, 24 처럼 작은 크기에서는 선을 굵게, 말풍선의 점은 뺀다."""
from __future__ import annotations

import struct
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap

TILE = QColor("#1c1c1f")
EDGE = QColor(237, 237, 237, 34)  # 어두운 작업 표시줄에서도 테두리가 보이게
INK = QColor("#ededed")
BLUE = QColor("#3b82f6")
ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def draw(size: int, font_family: str = "Malgun Gothic", badge: QColor | None = None) -> QImage:
    """size×size 아이콘 그림. font_family 는 예전 글자 아이콘과 같은 모양으로 부르기 위해 남겨 둔다."""
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size / 64
    small = size <= 24
    m = max(0.5, 3 * s)
    p.setPen(QPen(EDGE, max(1.0, 1.2 * s)))
    p.setBrush(TILE)
    p.drawRoundedRect(QRectF(m, m, size - 2 * m, size - 2 * m), 14 * s, 14 * s)

    # 귀: 바깥 테 (위에서 왼쪽으로 돌아 귓불까지) + 안쪽 갈고리
    w = 1.3 if small else 1.0
    x0 = 2.0
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(INK, 5.2 * s * w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    helix = QPainterPath(QPointF((x0 + 34) * s, 22 * s))
    helix.cubicTo((x0 + 33) * s, 12 * s, (x0 + 14) * s, 11 * s, (x0 + 14) * s, 27 * s)
    helix.cubicTo((x0 + 14) * s, 36 * s, (x0 + 21) * s, 38 * s, (x0 + 21) * s, 45 * s)
    helix.cubicTo((x0 + 21) * s, 51 * s, (x0 + 28) * s, 53 * s, (x0 + 31) * s, 48 * s)
    p.drawPath(helix)
    hook = QPainterPath(QPointF((x0 + 21) * s, 28 * s))
    hook.cubicTo((x0 + 21) * s, 20 * s, (x0 + 30) * s, 20 * s, (x0 + 29) * s, 28 * s)
    p.setPen(QPen(INK, 4.2 * s * w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawPath(hook)

    # 귀에 대고 속삭이는 말풍선 (파랑): 꼬리가 귀 쪽을 향한다
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(BLUE)
    grow = 1.5 if small else 0.0
    bubble = QPainterPath()
    bubble.addRoundedRect(QRectF((39 - grow) * s, (14 - grow) * s, (17 + 2 * grow) * s, (13 + 2 * grow) * s),
                          5 * s, 5 * s)
    tail = QPainterPath(QPointF(41 * s, 24 * s))
    tail.lineTo(37 * s, 31 * s)
    tail.lineTo(47 * s, 26 * s)
    tail.closeSubpath()
    p.drawPath(bubble.united(tail))
    if not small:  # 속삭이는 말 (점 셋)
        p.setBrush(TILE)
        for i in range(3):
            p.drawEllipse(QPointF((43 + i * 4.3) * s, 20.5 * s), 1.5 * s, 1.5 * s)

    if badge is not None:  # 오른쪽 아래 점 (기록 중 = 빨강, 일시정지 = 노랑)
        r = size * 0.42
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(TILE)
        p.drawEllipse(QRectF(size - r - 0.5, size - r - 0.5, r, r))
        inner = r * 0.72
        p.setBrush(badge)
        p.drawEllipse(QRectF(size - r - 0.5 + (r - inner) / 2, size - r - 0.5 + (r - inner) / 2, inner, inner))
    p.end()
    return img


REC = QColor("#e5484d")  # 노트 창, 자막 창 REC 와 같은 빨강
PAUSED = QColor(245, 180, 40)


def make_qicon(font_family: str = "Malgun Gothic", badge: QColor | None = None) -> QIcon:
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(QPixmap.fromImage(draw(size, font_family, badge)))
    return icon


def _png(img: QImage) -> bytes:
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return bytes(data)


def save_ico(path: Path, font_family: str = "Malgun Gothic") -> Path:
    """여러 크기를 담은 .ico 파일 (각 크기를 PNG 로 넣는다: Windows Vista 이후 지원)."""
    pngs = [(size, _png(draw(size, font_family))) for size in ICO_SIZES]
    header = struct.pack("<HHH", 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries, blobs = b"", b""
    for size, png in pngs:
        dim = 0 if size >= 256 else size  # 256 은 0 으로 적는다
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset)
        blobs += png
        offset += len(png)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + entries + blobs)
    return path
