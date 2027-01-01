"""Writes the app icon in the formats that Windows, macOS and Linux want.

    python packaging/make_icons.py build/icons
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(out: Path) -> None:
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QGuiApplication

    from splicewell.ui.appicon import icon_image

    app = QGuiApplication.instance() or QGuiApplication([])
    out.mkdir(parents=True, exist_ok=True)

    def png(size: int) -> bytes:
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        icon_image(size).save(buf, "PNG")
        return bytes(buf.data())

    (out / "splicewell.png").write_bytes(png(256))
    # Both formats are short tables of PNG files.
    sizes = (16, 24, 32, 48, 64, 128, 256)
    pictures = [png(s) for s in sizes]
    at = 6 + 16 * len(sizes)
    head = struct.pack("<HHH", 0, 1, len(sizes))
    for s, data in zip(sizes, pictures, strict=True):
        head += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), at)
        at += len(data)
    (out / "splicewell.ico").write_bytes(head + b"".join(pictures))
    mac = ((b"icp4", 16), (b"icp5", 32), (b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024), (b"ic11", 32), (b"ic12", 64))
    body = b"".join(kind + struct.pack(">I", len(data) + 8) + data for kind, data in ((k, png(s)) for k, s in mac))
    (out / "splicewell.icns").write_bytes(b"icns" + struct.pack(">I", len(body) + 8) + body)
    del app


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "build/icons"))
