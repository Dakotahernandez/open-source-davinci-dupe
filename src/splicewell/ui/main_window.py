"""The application window: pages, menus and the panels in them."""

from __future__ import annotations

import importlib
import importlib.util
import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import APP_NAME
from .pages import PAGES, PANELS, PageSpec
from .services import Services
from .session import EditorSession

log = logging.getLogger(__name__)


def _available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


class MainWindow(QMainWindow):
    """Each panel exists once. Showing a page moves its panels into that page's slots."""

    def __init__(self, session: EditorSession | None = None, services: Services | None = None):
        super().__init__()
        self.session = session or EditorSession()
        self.services = services or Services()
        self.services.attach(self.session)
        self.panels: dict[str, QWidget] = {}
        self._slots: dict[tuple[str, str], tuple[QTabWidget | QVBoxLayout, int]] = {}
        self.resize(1600, 950)
        self.stack = QStackedWidget()
        self._bar = QWidget()
        bar = QHBoxLayout(self._bar)
        bar.setContentsMargins(8, 4, 8, 4)
        bar.addStretch(1)
        self._group = QButtonGroup(self)
        self.page_buttons: dict[str, QPushButton] = {}
        self._pages: dict[str, QWidget] = {}
        for page in PAGES:
            w = self._build(page)
            if w is None:
                continue
            self._pages[page.id] = w
            self.stack.addWidget(w)
            b = QPushButton(page.title, checkable=True)
            b.clicked.connect(lambda _=False, pid=page.id: self.show_page(pid))
            self._group.addButton(b)
            self.page_buttons[page.id] = b
            bar.addWidget(b)
        bar.addStretch(1)
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.stack, 1)
        lay.addWidget(self._bar)
        self.setCentralWidget(root)
        self.session.status.connect(lambda t: self.statusBar().showMessage(t, 6000))
        self.session.page_requested.connect(self.show_page)
        self.session.dirty_changed.connect(lambda _d: self._title())
        self.session.project_opened.connect(self._title)
        self._title()
        if self._pages:
            self.show_page(next(iter(self._pages)))

    def _title(self) -> None:
        self.setWindowTitle(f"{self.session.project.name}[*] - {APP_NAME}")
        self.setWindowModified(self.session.dirty)

    def panel(self, pid: str) -> QWidget | None:
        if pid not in self.panels:
            try:
                self.panels[pid] = importlib.import_module(PANELS[pid].module).create(self.session, self.services)
            except Exception:
                log.exception("panel %s did not start", pid)
                self.panels[pid] = None
        return self.panels[pid]

    def _build(self, page: PageSpec) -> QWidget | None:
        have = {p for row in page.rows for cell, _ in row for p in cell if _available(PANELS[p].module)}
        if not have:
            return None
        outer = QSplitter(Qt.Vertical)
        sizes = []
        for row, height in zip(page.rows, page.heights, strict=True):
            cells = [([p for p in ids if p in have], width) for ids, width in row]
            cells = [c for c in cells if c[0]]
            if not cells:
                continue
            inner = QSplitter(Qt.Horizontal)
            for ids, _w in cells:
                tabs = QTabWidget()
                tabs.setDocumentMode(True)
                tabs.tabBar().setVisible(len(ids) > 1)
                for i, pid in enumerate(ids):
                    holder = QWidget()
                    QVBoxLayout(holder).setContentsMargins(0, 0, 0, 0)
                    tabs.addTab(holder, PANELS[pid].title)
                    self._slots[page.id, pid] = (holder.layout(), i)
                if "viewer" in ids:
                    tabs.setCurrentIndex(ids.index("viewer"))
                inner.addWidget(tabs)
            inner.setSizes([w * 16 for _, w in cells])
            outer.addWidget(inner)
            sizes.append(height * 9)
        outer.setSizes(sizes)
        return outer

    @property
    def page(self) -> str:
        return next((k for k, w in self._pages.items() if w is self.stack.currentWidget()), "")

    def show_page(self, page_id: str) -> None:
        if page_id not in self._pages:
            return
        for (pg, pid), (layout, _i) in self._slots.items():
            if pg == page_id:
                w = self.panel(pid)
                if w is not None and w.parentWidget() is not layout.parentWidget():
                    layout.addWidget(w)
                    w.show()
        self.stack.setCurrentWidget(self._pages[page_id])
        self.page_buttons[page_id].setChecked(True)

    def closeEvent(self, e) -> None:
        self.services.close()
        super().closeEvent(e)
