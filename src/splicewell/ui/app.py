"""The QApplication: look, start-up arguments, and files the system asks us to open."""

from __future__ import annotations

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from .. import APP_NAME, PROJECT_SUFFIX, __version__
from . import theme
from .appicon import app_icon
from .crash import CrashGuard
from .main_window import MainWindow


class SplicewellApp(QApplication):
    def __init__(self, argv: list[str]):
        super().__init__(argv)
        self.setApplicationName(APP_NAME)
        self.setApplicationDisplayName(APP_NAME)
        self.setOrganizationName(APP_NAME)
        self.setApplicationVersion(__version__)
        self.window: MainWindow | None = None
        self._ask_open = ""
        theme.install(self)
        self.setWindowIcon(app_icon())

    def event(self, e: QEvent) -> bool:
        if e.type() == QEvent.FileOpen:  # a double click on a project on a Mac
            if self.window is None:
                self._ask_open = e.file()
            else:
                self.window.documents.open(e.file())
            return True
        return super().event(e)

    def run(self) -> int:
        self.window = MainWindow()
        self.guard = CrashGuard(self.window)
        self.window.show()
        args = [a for a in self.arguments()[1:] if a.lower().endswith(PROJECT_SUFFIX)]
        path = self._ask_open or (args[0] if args else "")
        if path:
            self.window.documents.open(path)
        return self.exec()


