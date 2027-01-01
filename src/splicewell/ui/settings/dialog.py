"""App settings. Every change counts at once, so there is no OK and Cancel."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ...config import DEFAULTS, LIMITS, cache_dir, data_dir
from ..dialogs.base import Dialog, Form
from ..services import Services
from ..widgets import BoolField, ChoiceField, NumberField
from .keyboard import KeyboardPage

log = logging.getLogger(__name__)


def folder_size(path: Path, job=None) -> int:
    total = 0
    for f in path.rglob("*"):
        if job is not None:
            job.check()
        try:
            total += f.stat().st_size if f.is_file() else 0
        except OSError:
            continue
    return total


def size_text(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("bytes", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return ""


class SettingsDialog(Dialog):
    def __init__(self, services: Services, parent: QWidget | None = None, page: str = ""):
        super().__init__(parent, "Settings", 820)
        self.services, self.settings = services, services.settings
        self.resize(860, 600)
        row = QHBoxLayout()
        row.setSpacing(20)
        self.list = QListWidget()
        self.list.setObjectName("sections")
        self.list.setFixedWidth(150)
        self.list.setAccessibleName("Settings sections")
        self.stack = QStackedWidget()
        row.addWidget(self.list)
        row.addWidget(self.stack, 1)
        self.body.addLayout(row, 1)
        self._sync = []  # called after a reset, to show the values again
        for title, make in (("General", self._general), ("Playback", self._playback), ("Autosave", self._autosave),
                            ("Sound", self._sound), ("Appearance", self._appearance)):
            self._add(title, make())
        self.keyboard = KeyboardPage(services)
        self._add("Keyboard", self.keyboard, scroll=False)
        self.list.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.list.setCurrentRow(next((i for i in range(self.list.count()) if self.list.item(i).text() == page), 0))
        self.button("Close", self.accept, primary=True)
        self.finished.connect(lambda _r: self._stop())
        self._size_job = None

    def _add(self, title: str, page: QWidget, scroll: bool = True) -> None:
        self.list.addItem(title)
        if scroll:
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setFrameShape(QFrame.NoFrame)
            area.setWidget(page)
            page = area
        self.stack.addWidget(page)

    def _stop(self) -> None:
        if self._size_job:
            self._size_job.cancel()

    # ---- rows bound to a setting
    def _page(self, prefix: str) -> tuple[QWidget, Form, QVBoxLayout]:
        w = QWidget()
        col = QVBoxLayout(w)
        col.setContentsMargins(0, 2, 8, 0)
        col.setSpacing(14)
        form = Form(160, 260)
        col.addWidget(form)
        col.addStretch(1)
        reset = QPushButton("Reset this section")
        reset.setAutoDefault(False)

        def go():
            for p in prefix.split():
                self.settings.reset(p)
            for fn in self._sync:
                fn()

        reset.clicked.connect(go)
        col.addWidget(reset, 0, Qt.AlignLeft)
        return w, form, col

    def _bind(self, form: Form, key: str, label: str, field, hint: str = ""):
        field.set_value(self.settings[key])
        field.edited.connect(lambda v, done=True: self.settings.set(key, type(DEFAULTS[key])(v)) if done else None)
        self._sync.append(lambda: field.set_value(self.settings[key]))
        form.row(label, field, hint)
        return field

    def _number(self, key: str, unit: str, step: float = 1) -> NumberField:
        lo, hi = LIMITS[key]
        f = NumberField(self.settings[key], lo, hi, step, unit, integer=True)
        f.setFixedWidth(110)
        return f

    # ---- pages
    def _general(self) -> QWidget:
        w, form, col = self._page("general.")
        self._bind(form, "general.show_welcome", "Welcome screen at start", BoolField())
        self.cache_label = QLabel("Counting")
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.cache_label)
        clear = QPushButton("Clear")
        clear.setAutoDefault(False)
        clear.clicked.connect(self._clear_cache)
        row.addWidget(clear)
        row.addStretch(1)
        form.row("Cache", box, "Thumbnails, waveforms and other files the app can make again.")
        self._count_cache()
        folders = QWidget()
        row = QHBoxLayout(folders)
        row.setContentsMargins(0, 0, 0, 0)
        for text, path in (("Backups and log", data_dir()), ("Cache", cache_dir())):
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, p=path: self._show_folder(p))
            row.addWidget(b)
        row.addStretch(1)
        form.row("Open folder", folders)
        return w

    @staticmethod
    def _show_folder(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _count_cache(self) -> None:
        self._size_job = self.services.jobs.run("Counting the cache", lambda job: folder_size(cache_dir(), job),
                                                lambda n: self.cache_label.setText(size_text(n)),
                                                lambda _m: self.cache_label.setText("Unknown"), quiet=True, own_thread=True)

    def _clear_cache(self) -> None:
        self.cache_label.setText("Clearing")

        def work(job):
            for f in cache_dir().iterdir():
                if f.name != "proxies":  # those take long to make and have their own button
                    shutil.rmtree(f, ignore_errors=True) if f.is_dir() else f.unlink(missing_ok=True)
            return folder_size(cache_dir(), job)

        self.services.jobs.run("Clearing the cache", work, lambda n: self.cache_label.setText(size_text(n)), own_thread=True)

    def _playback(self) -> QWidget:
        w, form, _col = self._page("playback.")
        self._bind(form, "playback.quality", "Preview quality", ChoiceField(
            (("auto", "Automatic"), ("full", "Full"), ("half", "Half"), ("quarter", "Quarter"))),
            "Automatic lowers the preview when your computer falls behind, and shows full quality when paused. Exports are always full quality.")
        self._bind(form, "playback.gpu_adapter", "Graphics card", ChoiceField(self._adapters()),
                   "Used from the next start of the app.")
        self._bind(form, "playback.cache_mb", "Memory for pictures", self._number("playback.cache_mb", "MB", 64),
                   "More memory keeps more decoded pictures at hand.")
        self._bind(form, "playback.hardware_decoding", "Hardware decoding", BoolField(),
                   "Lets the graphics card decode video where it can. Try it with 4K and H.265 files. Counts for files opened from now on.")
        return w

    def _adapters(self) -> list[tuple[str, str]]:
        out = [("", "Choose automatically")]
        try:
            from ...engine.select import list_adapters

            out += [(a["id"], f"{a['name']} ({a['backend']})") for a in list_adapters() if not a["software"]]
        except Exception:
            log.info("no list of graphics cards", exc_info=True)
        return out + [("cpu", "None, draw on the processor")]

    def _autosave(self) -> QWidget:
        w, form, _col = self._page("autosave.")
        self._bind(form, "autosave.on", "Keep unsaved work safe", BoolField(),
                   "Changes go to a recovery file in the background. Your project file changes only when you save.")
        self._bind(form, "autosave.seconds", "After a change", self._number("autosave.seconds", "s", 1))
        self._bind(form, "autosave.backups", "Earlier versions", self._number("autosave.backups", "", 1),
                   "How many earlier versions of each project to keep. Open them with File, Earlier versions.")
        return w

    def _sound(self) -> QWidget:
        w, form, _col = self._page("audio.")
        from ...audio.device import output_devices

        names = list(dict.fromkeys(d.name for d in output_devices()))
        self._bind(form, "audio.device", "Play through", ChoiceField([("", "System default"), *((n, n) for n in names)]),
                   "" if names else "No sound device was found on this computer.")
        return w

    def _appearance(self) -> QWidget:
        w, form, _col = self._page("appearance.")
        scale = ChoiceField([(n, f"{n}%") for n in (80, 90, 100, 110, 125, 150, 175, 200)])
        self._bind(form, "appearance.ui_scale", "Size of the interface", scale,
                   "On top of the scaling your system already uses. Used from the next start of the app.")
        return w


