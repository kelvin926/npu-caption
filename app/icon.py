"""앱 아이콘: 파란 둥근 사각형에 흰 '자'. 트레이·창·작업 표시줄·바로가기(.ico)가 모두 이 그림을 쓴다."""
from __future__ import annotations

import struct
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPixmap

BLUE = QColor(37, 99, 235)
ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def draw(size: int, font_family: str = "Malgun Gothic", badge: QColor | None = None) -> QImage:
    """size×size 아이콘 그림 (QGuiApplication 이 떠 있어야 글꼴을 쓸 수 있다)."""
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    s = size / 64
    m = max(0.5, 4 * s)  # 작은 크기에서는 여백을 줄여 글자를 키운다
    p.setBrush(BLUE)
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(QRectF(m, m, size - 2 * m, size - 2 * m), 14 * s, 14 * s)
    f = QFont(font_family)
    f.setPixelSize(max(9, round(36 * s if size >= 32 else 40 * s)))
    f.setBold(True)
    p.setFont(f)
    p.setPen(QColor("white"))
    p.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, "자")
    if badge is not None:  # 오른쪽 아래 점 (기록 중 = 빨강, 일시정지 = 노랑)
        r = size * 0.42
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255))
        p.drawEllipse(QRectF(size - r - 0.5, size - r - 0.5, r, r))
        inner = r * 0.72
        p.setBrush(badge)
        p.drawEllipse(QRectF(size - r - 0.5 + (r - inner) / 2, size - r - 0.5 + (r - inner) / 2, inner, inner))
    p.end()
    return img


REC = QColor(239, 68, 68)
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
