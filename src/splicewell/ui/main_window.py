"""The application window: pages, menus and the panels in them."""

from __future__ import annotations

import base64
import importlib
import importlib.util
import logging
import sys
from pathlib import Path

from PySide6.QtCore import QByteArray, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMenuBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import APP_NAME, PROJECT_SUFFIX
from . import interchange
from .documents import Documents
from .icons import icon
from .jobs_view import JobsButton
from .menus import MenuBuilder
from .notices import Notices
from .pages import PAGES, PANELS, PageSpec
from .palette import Palette
from .services import Services
from .session import EditorSession
from .welcome.screen import Welcome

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
        self.settings = self.services.settings
        self.panels: dict[str, QWidget | None] = {}
        self._slots: dict[tuple[str, str], tuple[QVBoxLayout, QTabWidget]] = {}
        self._outer: dict[str, QSplitter] = {}
        self._closing = False
        self._page = ""
        self.setAcceptDrops(True)
        self.resize(1600, 950)

        self.notices = Notices(self)
        self.services.notify = self.notices.show_notice
        self.services.edit_title = self._edit_title
        self.services.jobs.job_failed.connect(lambda j: self.services.notify(f"{j.title} failed: {j.error}", "error"))
        self.documents = self.services.documents = Documents(self.session, self.services, self)
        self.services.actions.overrides = self.settings["keys"]

        self._refresh = QTimer(self, singleShot=True, interval=40)
        self._refresh.timeout.connect(self.services.actions.refresh)
        self._build_header()
        self.stack = QStackedWidget()
        for page in PAGES:
            w = self._build(page)
            if w is not None:
                self._pages[page.id] = w
                self.stack.addWidget(w)
                self._add_page_button(page)
        self.welcome = Welcome(self.documents)
        self.stack.addWidget(self.welcome)
        self.setCentralWidget(self.stack)
        self._build_status()
        self.palette = Palette(self, self.services.actions, self.settings)
        self._default_layout = {pid: self._layout_of(pid) for pid in self._pages}
        self._commands()

        s = self.session
        for sig in (s.selection_changed, s.media_selection_changed, s.project_changed, s.timeline_changed,
                    s.playhead_changed, s.project_opened, s.node_changed, s.tool_changed, s.dirty_changed):
            sig.connect(self._refresh_soon)
        s.status.connect(self.show_status)
        s.page_requested.connect(self.show_page)
        s.preview_media_requested.connect(self._preview)
        s.playhead_changed.connect(lambda _f: self._show_result())
        self.services.player.state_changed.connect(lambda on: on and self._show_result(True))
        s.dirty_changed.connect(lambda _d: self._title())
        s.project_opened.connect(self._title)
        s.project_opened.connect(self._report_missing)
        s.timeline_changed.connect(lambda _t: self._timeline_info())
        s.project_changed.connect(lambda _a, _b: self._timeline_info())
        self.documents.recent_changed.connect(self._title)
        self.documents.opened.connect(self.leave_welcome)
        self.documents.closed.connect(self.show_welcome)
        self.welcome.dismissed.connect(self.leave_welcome)
        self._title()
        self._timeline_info()
        if self._pages:
            first = self.settings["window.page"]
            if any(pid == "timeline" for _pg, pid in self._slots):
                self.panel("timeline")  # its editing commands are used on every page
            self.show_page(first if first in self._pages else next(iter(self._pages)))
        self._restore()
        self.menus.build()

    # ---- parts
    def _build_header(self) -> None:
        native = sys.platform == "darwin"
        self.menu_bar = QMenuBar(None if native else self)
        self.menus = MenuBuilder(self.menu_bar, self.services.actions, self)
        header = QWidget()
        header.setObjectName("header")
        lay = QGridLayout(header)  # equal sides keep the pages in the middle whatever the menus need
        lay.setContentsMargins(4, 0, 6, 0)
        lay.setColumnStretch(0, 1)
        lay.setColumnStretch(2, 1)
        if native:
            self.setMenuBar(self.menu_bar)
        else:
            lay.addWidget(self.menu_bar, 0, 0, Qt.AlignLeft | Qt.AlignVCenter)
        self._page_bar = QWidget()
        self._page_box = QHBoxLayout(self._page_bar)
        self._page_box.setContentsMargins(0, 0, 0, 0)
        self._page_box.setSpacing(2)
        lay.addWidget(self._page_bar, 0, 1)
        self.find_button = QToolButton()
        self.find_button.setIcon(icon("search"))
        self.find_button.setAccessibleName("Search commands")
        self.find_button.setFocusPolicy(Qt.NoFocus)
        self.find_button.clicked.connect(lambda: self.palette.open())
        lay.addWidget(self.find_button, 0, 2, Qt.AlignRight | Qt.AlignVCenter)
        self._group = QButtonGroup(self)
        self.page_buttons: dict[str, QPushButton] = {}
        self._pages: dict[str, QWidget] = {}
        self.header = header
        if native:
            bar = self.addToolBar("Pages")
            bar.setMovable(False)
            bar.toggleViewAction().setVisible(False)
            header.setMinimumWidth(400)
            bar.addWidget(header)
        else:
            self.setMenuWidget(header)
        self.setContextMenuPolicy(Qt.NoContextMenu)

    def _add_page_button(self, page: PageSpec) -> None:
        b = QPushButton(page.title, checkable=True)
        b.setProperty("role", "page")
        b.setFocusPolicy(Qt.NoFocus)
        b.clicked.connect(lambda _=False, pid=page.id: self.show_page(pid))
        self._group.addButton(b)
        self.page_buttons[page.id] = b
        self._page_box.addWidget(b)

    def _build_status(self) -> None:
        bar = self.statusBar()
        bar.setSizeGripEnabled(False)
        self.info = QLabel()
        self.info.setProperty("role", "dim")
        self.jobs_button = JobsButton(self.services.jobs)
        bar.addPermanentWidget(self.jobs_button)
        bar.addPermanentWidget(self.info)

    def _build(self, page: PageSpec) -> QWidget | None:
        have = {p for row in page.rows for cell, _ in row for p in cell if _available(PANELS[p].module)}
        if not have:
            return None
        outer = QSplitter(Qt.Vertical)
        outer.setChildrenCollapsible(False)
        sizes = []
        for row, height in zip(page.rows, page.heights, strict=True):
            cells = [([p for p in ids if p in have], width) for ids, width in row]
            cells = [c for c in cells if c[0]]
            if not cells:
                continue
            inner = QSplitter(Qt.Horizontal)
            inner.setChildrenCollapsible(False)
            for ids, _w in cells:
                tabs = QTabWidget()
                tabs.setDocumentMode(True)
                tabs.tabBar().setDrawBase(False)
                tabs.tabBar().setObjectName("cell")  # looks unlike the tabs inside panels
                tabs.tabBar().setVisible(len(ids) > 1)
                for pid in ids:
                    holder = QWidget()
                    QVBoxLayout(holder).setContentsMargins(0, 0, 0, 0)
                    tabs.addTab(holder, PANELS[pid].title)
                    self._slots[page.id, pid] = (holder.layout(), tabs)
                if "viewer" in ids:
                    tabs.setCurrentIndex(ids.index("viewer"))
                inner.addWidget(tabs)
            inner.setSizes([w * 16 for _, w in cells])
            outer.addWidget(inner)
            sizes.append(height * 9)
        outer.setSizes(sizes)
        self._outer[page.id] = outer
        return outer

    # ---- commands
    def _commands(self) -> None:
        a, d, s = self.services.actions, self.documents, self.session
        a.add("file.new", "New project...", self.new_project, "Ctrl+N", "File", "new")
        a.add("file.open", "Open project...", d.open_dialog, "Ctrl+O", "File", "open")
        self.menus.add_submenu("File", "file.open", "Open recent", self._fill_recent)
        a.add("file.save", "Save", lambda: d.save(), "Ctrl+S", "File", "save")
        a.add("file.save_as", "Save as...", lambda: d.save_as(), "Ctrl+Shift+S", "File", "save")
        a.add("file.save_copy", "Save a copy...", d.save_copy, "", "File", "save")
        have = lambda: bool(s.project.media)  # noqa: E731
        a.add("file.versions", "Earlier versions...", lambda: self._dialog("versions", "VersionsDialog", d), "", "File", "project",
              enabled=lambda: bool(s.path))
        a.add("file.relink", "Find missing media...", lambda: self._dialog("relink", "RelinkDialog", s, self.services),
              "", "File", "project", enabled=have)
        a.add("file.archive", "Collect project and media...", self._archive, "", "File", "project", enabled=have)
        a.add("file.project_settings", "Project settings...",
              lambda: self._dialog("project_settings", "ProjectSettingsDialog", s, self.services), "", "File", "project")
        interchange.install(s, self.services, self)
        a.add("file.welcome", "Welcome screen", self.show_welcome, "", "File", "close")
        a.add("file.close", "Close project", d.close_project, "Ctrl+Shift+W", "File", "close")
        a.add("file.quit", "Quit", self.close, "Ctrl+Q", "File", "quit")
        a.add("edit.undo", "Undo", s.undo, "Ctrl+Z", "Edit", "undo", enabled=self._undo_state)
        a.add("edit.redo", "Redo", s.redo, "Ctrl+Shift+Z", "Edit", "undo", enabled=self._redo_state)
        a.add("edit.search_commands", "Search commands...", self.palette.open, "Ctrl+K", "Edit", "find")
        self.find_button.setToolTip("Search commands (Ctrl+K)" if sys.platform != "darwin" else "Search commands (\u2318K)")
        a.add("edit.settings", "Settings...", self.show_settings, "Ctrl+,", "Edit", "settings")
        for i, pid in enumerate(self._pages, 1):
            title = next(p.title for p in PAGES if p.id == pid)
            a.add(f"view.page_{pid}", f"{title} page", lambda pid=pid: self.show_page(pid), f"Shift+{i}", "View", "pages",
                  checked=lambda pid=pid: self.page == pid)
        a.add("view.fullscreen", "Full screen window", self.toggle_fullscreen, "F11", "View", "layout",
              checked=self.isFullScreen)
        a.add("view.reset_layout", "Reset layout of this page", lambda: self.reset_layout(self.page), "", "View", "layout")
        a.add("view.reset_layouts", "Reset layout of every page", self.reset_layout, "", "View", "layout")
        a.add("help.shortcuts", "Keyboard shortcuts...", lambda: self.show_settings("Keyboard"), "", "Help", "learn")
        a.add("help.copy_info", "Copy diagnostic info", self._copy_info, "", "Help", "diagnostics")
        a.add("help.show_log", "Show the log", self._show_log, "", "Help", "diagnostics")
        a.add("help.about", f"About {APP_NAME}", lambda: self._dialog("about", "AboutDialog"), "", "Help", "about")
        a.changed.connect(self._adopt)
        self._adopt()

    def _dialog(self, module: str, cls: str, *args, **kw) -> None:
        """Dialogs load when first used, which keeps the start quick."""
        getattr(importlib.import_module(f"splicewell.ui.dialogs.{module}"), cls)(*args, parent=self, **kw).exec()

    def new_project(self) -> None:
        from .dialogs.new_project import NewProjectDialog

        dlg = NewProjectDialog(self)
        if dlg.exec():
            name, kw = dlg.form.values()
            self.documents.new(name, **kw)

    def show_settings(self, page: str = "") -> None:
        from .settings.dialog import SettingsDialog

        SettingsDialog(self.services, self, page).exec()

    def _archive(self) -> None:
        self._dialog("archive", "ArchiveDialog", self.session, self.services, name=self.documents.title)

    def _copy_info(self) -> None:
        from .crash import diagnostics

        QGuiApplication.clipboard().setText(diagnostics(self.services))
        self.services.notify("Copied. Paste it into your bug report. Have a look at it first, since the log can name files.", "info")

    def _show_log(self) -> None:
        from .crash import log_path

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_path().parent)))

    def _undo_state(self) -> bool:
        t = self.session.undo_label()
        self.services.actions["edit.undo"].setText(f"Undo {t[:1].lower()}{t[1:]}" if t else "Undo")
        return bool(t)

    def _redo_state(self) -> bool:
        t = self.session.redo_label()
        self.services.actions["edit.redo"].setText(f"Redo {t[:1].lower()}{t[1:]}" if t else "Redo")
        return bool(t)

    def _adopt(self) -> None:
        """Commands work from the window itself too, so those outside the menus keep their shortcuts."""
        have = set(self.actions())
        for c in self.services.actions.commands.values():
            if c.action not in have:
                self.addAction(c.action)
        self._refresh_soon()

    def _refresh_soon(self, *_a) -> None:
        if not self._refresh.isActive():
            self._refresh.start()

    def _fill_recent(self, menu: QMenu) -> None:
        menu.clear()
        for p in self.documents.recent():
            path = Path(p)
            act = menu.addAction(f"{path.stem}   ({path.parent.name})".replace("&", "&&"))
            act.setToolTip(p)
            act.triggered.connect(lambda _=False, p=p: self.documents.open(p))
        if menu.isEmpty():
            menu.addAction("No recent projects").setEnabled(False)
        else:
            menu.addSeparator()
            act = QAction("Clear this list", menu)
            act.triggered.connect(lambda _=False: self.documents.forget_recent())
            menu.addAction(act)

    # ---- state shown in the frame
    def _title(self) -> None:
        self.setWindowFilePath(self.session.path)
        self.setWindowTitle(f"{self.documents.title}[*] - {APP_NAME}")
        self.setWindowModified(self.session.dirty)

    def _timeline_info(self) -> None:
        tl = self.session.timeline
        self.info.setText(f"{tl.name}   {tl.width} x {tl.height}   {round(float(tl.fps), 3):g} fps" if tl else "")

    def show_status(self, text: str) -> None:
        self.statusBar().showMessage(text, 6000)

    def _report_missing(self) -> None:
        """Look for lost media off the UI thread, since a sleeping drive can take seconds."""
        from ..projectio.store import media_exists

        project = self.session.project
        if not project.media:
            return

        def done(n: int) -> None:
            if n and project.id == self.session.project.id:
                self.services.notify(f"{n} media file{'s are' if n > 1 else ' is'} missing. Clips that use "
                                     f"{'them' if n > 1 else 'it'} show nothing until {'they are' if n > 1 else 'it is'} found.",
                                     "warn", "Find...", lambda: self.services.actions.trigger("file.relink"))

        self.services.jobs.run("Looking for media", lambda _j: sum(not media_exists(m.path) for m in project.media),
                               done, lambda _m: None, quiet=True, own_thread=True)

    # ---- panels and pages
    def panel(self, pid: str) -> QWidget | None:
        if pid not in self.panels:
            try:
                self.panels[pid] = importlib.import_module(PANELS[pid].module).create(self.session, self.services)
            except Exception as e:
                log.exception("panel %s did not start", pid)
                self.panels[pid] = None
                self.services.notify(f"The {PANELS[pid].title.lower()} panel could not start ({type(e).__name__}). "
                                     "The rest of the app works. The log has the details.", "error")
        return self.panels[pid]

    @property
    def page(self) -> str:
        """The page on screen, or the one behind the welcome screen."""
        return self._page

    def show_welcome(self) -> None:
        if self.services.player is not None:
            self.services.player.pause()
        self.stack.setCurrentWidget(self.welcome)
        self._page_bar.hide()
        self.info.hide()

    def leave_welcome(self) -> None:
        if self.stack.currentWidget() is self.welcome:
            self.show_page(self._page)

    def show_page(self, page_id: str) -> None:
        if page_id not in self._pages:
            return
        for (pg, pid), (layout, tabs) in self._slots.items():
            if pg == page_id:
                w = self.panel(pid)
                if w is None:
                    i = tabs.indexOf(layout.parentWidget())
                    if i >= 0:
                        tabs.setTabVisible(i, False)
                elif w.parentWidget() is not layout.parentWidget():
                    layout.addWidget(w)
                    w.show()
        self._page = page_id
        self.stack.setCurrentWidget(self._pages[page_id])
        self._page_bar.show()
        self.info.show()
        ov = self.services.overlays
        if ov is not None:  # no handles over the picture where nothing is placed or graded
            ov.enabled = page_id in ("edit", "grade")
            ov.update()
        self.page_buttons[page_id].setChecked(True)
        self._refresh_soon()

    def show_panel(self, pid: str) -> None:
        """Bring a panel to the front, on this page if it is there, else on the first page that has it."""
        page = self.page if (self.page, pid) in self._slots else next((pg for pg, p in self._slots if p == pid), "")
        if page:
            self.show_page(page)
            layout, tabs = self._slots[page, pid]
            tabs.setCurrentWidget(layout.parentWidget())

    def _preview(self, media_id: str) -> None:
        fresh = "source" not in self.panels
        self.show_panel("source")
        if fresh and self.panels.get("source") is not None:
            self.panels["source"].open(media_id)  # it was not there to hear the request

    def _edit_title(self, clip_id: str) -> None:
        self.session.set_selection({clip_id})
        self.show_panel("inspector")
        panel = self.panels.get("inspector")
        if panel is not None:
            panel.edit_text()

    def _show_result(self, playing: bool = False) -> None:
        """Bring the viewer in front of the source viewer when the person plays or scrubs the timeline."""
        if (self.page, "source") not in self._slots or (self.page, "viewer") not in self._slots:
            return
        layout, tabs = self._slots[self.page, "source"]
        if tabs.currentWidget() is not layout.parentWidget() or self.services.source_focused:
            return
        timeline, now = self.panels.get("timeline"), QApplication.focusWidget()
        if playing or (timeline is not None and now is not None and timeline.isAncestorOf(now)):
            tabs.setCurrentWidget(self._slots[self.page, "viewer"][0].parentWidget())

    # ---- layout
    def _layout_of(self, page_id: str) -> dict:
        outer = self._outer[page_id]
        rows = [outer.widget(i) for i in range(outer.count())]
        return {"heights": outer.sizes(), "widths": [r.sizes() for r in rows],
                "front": [pid for (pg, pid), (layout, tabs) in self._slots.items()
                          if pg == page_id and pid != "source" and tabs.currentWidget() is layout.parentWidget()]}  # the source viewer starts empty

    def _set_layout(self, page_id: str, d: dict) -> None:
        outer = self._outer[page_id]
        rows = [outer.widget(i) for i in range(outer.count())]
        try:
            if [len(x) for x in d["widths"]] != [r.count() for r in rows] or len(d["heights"]) != len(rows):
                return  # saved by a version with other panels
            outer.setSizes(d["heights"])
            for r, widths in zip(rows, d["widths"], strict=True):
                r.setSizes(widths)
            for pid in d.get("front", ()):  # by name, so that a new panel does not bring the wrong one forward
                if (page_id, pid) in self._slots:
                    layout, tabs = self._slots[page_id, pid]
                    tabs.setCurrentWidget(layout.parentWidget())
        except (KeyError, TypeError, ValueError):
            log.info("saved layout of %s not used", page_id)

    def reset_layout(self, page_id: str = "") -> None:
        for pid in [page_id] if page_id else list(self._pages):
            self._set_layout(pid, self._default_layout[pid])
        saved = self.settings["window.layout"]
        self.settings.set("window.layout", {k: v for k, v in saved.items() if page_id and k != page_id})

    def _restore(self) -> None:
        geo = self.settings["window.geometry"]
        if geo:
            self.restoreGeometry(QByteArray(base64.b64decode(geo)))
        for pid, d in self.settings["window.layout"].items():
            if pid in self._outer and isinstance(d, dict):
                self._set_layout(pid, d)

    def _remember(self) -> None:
        self.settings.set("window.geometry", base64.b64encode(self.saveGeometry().data()).decode())
        self.settings.set("window.layout", {pid: self._layout_of(pid) for pid in self._pages})
        self.settings.set("window.page", self.page)

    def toggle_fullscreen(self) -> None:
        self.setWindowState(self.windowState() ^ Qt.WindowFullScreen)

    # ---- start
    def begin(self, path: str = "") -> None:
        """Show the window: with the project the person asked for, else the welcome screen."""
        lost = self.documents.lost()
        if not path and (lost or self.settings["general.show_welcome"]):
            self.show_welcome()
        self.show()
        if path:
            self.documents.open(path)
            if any(x.path != path for x in lost):
                self.services.notify("There is unsaved work from an earlier session.", "warn", "Show it", self.show_welcome)
        QTimer.singleShot(300, self._warm)

    def _warm(self) -> None:
        """Start the panels of the other pages one by one while nothing else goes on, so that their commands
        are in the menus and the first visit to a page is quick."""
        if self._closing:
            return
        for (_page, pid), (layout, _tabs) in self._slots.items():
            if pid not in self.panels:
                w = self.panel(pid)
                if w is not None:
                    layout.addWidget(w)
                QTimer.singleShot(30, self._warm)
                return

    # ---- files dropped on the window
    def dragEnterEvent(self, e) -> None:
        if _project_in(e.mimeData()):
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        path = _project_in(e.mimeData())
        if path:
            e.acceptProposedAction()
            QTimer.singleShot(0, lambda: self.documents.open(path))

    # ---- the end
    def _may_stop_jobs(self) -> bool:
        from .dialogs import ask as asking

        exports = list(self.services.exports._jobs.values())  # the render queue asks about its own
        busy = [j for j in self.services.jobs.visible() if j not in exports]
        if not busy:
            return True
        what = busy[0].title if len(busy) == 1 else f"{len(busy)} jobs"
        return asking.ask(self, "Stop the work in the background?", f"{what} is not finished." if len(busy) == 1 else
                          f"{what} are not finished.", [("stop", "Stop and close"), ("no", "Keep working")]) == "stop"

    def closeEvent(self, e) -> None:
        if not self._closing:
            if not self.services.exports.may_quit(self) or not self._may_stop_jobs() or not self.documents.may_discard():
                e.ignore()
                return
            self._closing = True
            self._remember()
            self.documents.close()
            self.hide()  # a frame that is still being drawn can take a while to end, and nobody needs to watch that
            self.services.close()
        super().closeEvent(e)


def _project_in(mime) -> str:
    urls = mime.urls() if mime.hasUrls() else []
    paths = [u.toLocalFile() for u in urls if u.isLocalFile()]
    return next((p for p in paths if p.lower().endswith(PROJECT_SUFFIX)), "")
