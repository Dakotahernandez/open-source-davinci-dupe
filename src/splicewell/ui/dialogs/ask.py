"""One question with named answers."""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox, QWidget


def ask(parent: QWidget | None, title: str, text: str, buttons: list[tuple[str, str]], detail: str = "") -> str:
    """Show ``title`` large and ``text`` under it. ``buttons`` are (id, label), the first is the default.

    Returns the id pressed. Closing the box counts as the last button, which must be the harmless one.
    """
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setStyleSheet("QLabel { min-width: 340px; }")
    box.setText(f"<b>{title}</b>")
    box.setInformativeText(text)
    if detail:
        box.setDetailedText(detail)
    ids = {}
    n = len(buttons)
    for i, (bid, label) in enumerate(buttons):
        role = (QMessageBox.AcceptRole if i == 0 else QMessageBox.RejectRole if i == n - 1 else QMessageBox.DestructiveRole)
        b = box.addButton(label, role)
        ids[b] = bid
        if i == 0:
            box.setDefaultButton(b)
            b.setProperty("role", "primary")
            b.style().unpolish(b)  # the box dressed it before the property was there
            b.style().polish(b)
        if i == n - 1:
            box.setEscapeButton(b)
    box.exec()
    return ids.get(box.clickedButton(), buttons[-1][0])


def tell(parent: QWidget | None, title: str, text: str, detail: str = "") -> None:
    ask(parent, title, text, [("ok", "OK")], detail)
