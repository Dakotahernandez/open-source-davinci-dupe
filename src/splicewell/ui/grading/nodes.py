"""The node graph of the clip's grade, or of the whole timeline's."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QFont, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...model.types import GRADE_INPUT, Grade, GradeNode
from ..icons import icon, pixmap
from ..theme import color
from . import glyphs, graph  # noqa: F401  (glyphs adds the icons)
from .bits import tool_button
from .target import GradeTarget, target_for

W, H, TITLE = 128.0, 92.0, 20.0
MIX_W, MIX_H = 44.0, 52.0
OUT = "output"
MIN_ZOOM, MAX_ZOOM = 0.35, 2.0
TOOL_GLYPHS = {"color.primaries": "wheels", "color.log_wheels": "wheels", "color.curves": "curve", "color.hue_curves": "hue_wave",
               "color.lut": "cube", "matte.qualifier": "matte", "matte.shape": "shapes"}


def to_image(a: np.ndarray) -> QImage:
    """An opaque picture from float RGBA, over black."""
    rgb = np.clip(a[..., :3] * a[..., 3:4] * 255 + 0.5, 0, 255).astype(np.uint8)
    h, w = rgb.shape[:2]
    return QImage(rgb.tobytes(), w, h, 3 * w, QImage.Format_RGB888).copy()


class NodeCanvas(QWidget):
    """Draws the graph and turns mouse and keys into graph edits."""

    zoom_changed = Signal(float)

    def __init__(self, target: GradeTarget, parent: QWidget | None = None):
        super().__init__(parent)
        self.target = target
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(200, 110)
        self.setAccessibleName("Node graph")
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.zoom = 1.0
        self.origin = QPointF(0, 0)  # graph position at the middle of the widget
        self._fitted = True  # follows the graph until the user pans or zooms
        self._extra: set[str] = set()  # nodes selected besides the current one
        self._pictures: dict[str, QImage] = {}
        self._drag: tuple | None = None
        self._pan_key = False
        self._wire: tuple[str, str, QPointF, str] | None = None  # source, old destination, loose end, hovered destination
        self._hover = ""
        self._editor: QLineEdit | None = None
        self._seen: tuple | None = None
        target.watch(self)
        target.changed.connect(self.refresh)
        target.base_changed.connect(lambda: self._pictures_for(self.target.shown, True))

    def sizeHint(self) -> QSize:
        return QSize(420, 300)

    # ---- state
    def refresh(self) -> None:
        g = self.target.shown
        clip = self.target.clip
        where = (self.target.level, clip.id if clip else "")
        moved = self._seen is None or self._seen[0] != where
        if moved:
            self._fitted = True
            self._extra.clear()
        if moved or self._seen[1] is not self.target.grade:
            self._extra &= {n.id for n in g.nodes}
            self._pictures_for(g, moved)
        self._seen = (where, self.target.grade)
        if self._fitted:
            self.fit()
        self.update()

    def _pictures_for(self, g: Grade, clear: bool) -> None:
        if not self.isVisible():
            return
        job = self.target.node_pictures(g)
        if job is None:
            self._pictures = {}
            self.update()
            return
        self.target.worker.run("nodes", lambda: {k: to_image(v) for k, v in job().items()}, self._got_pictures)

    def _got_pictures(self, pics: dict[str, QImage]) -> None:
        self._pictures = pics
        self.update()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.target.wake()
        self._seen = None
        self.refresh()

    def selected_ids(self) -> list[str]:
        """The current node and any others picked with Ctrl, the current one first."""
        return [self.target.node.id, *sorted(self._extra - {self.target.node.id})]

    # ---- geometry, in graph units
    @staticmethod
    def rect(n: GradeNode) -> QRectF:
        if graph.is_mixer(n):
            return QRectF(n.x + (W - MIX_W) / 2, n.y + (H - MIX_H) / 2, MIX_W, MIX_H)
        return QRectF(n.x, n.y, W, H)

    def _ends(self, g: Grade) -> tuple[QPointF, QPointF]:
        """Where the clip's picture enters and the finished picture leaves."""
        out = g.nodes[-1]
        first = next((n for n in g.nodes if GRADE_INPUT in n.inputs), g.nodes[0])
        left = min(n.x for n in g.nodes)
        right = max(n.x for n in g.nodes) + W
        return QPointF(left - 48, self.rect(first).center().y()), QPointF(right + 48, self.rect(out).center().y())

    def _in_ports(self, n: GradeNode) -> list[tuple[str, QPointF]]:
        r = self.rect(n)
        k = len(n.inputs)
        return [(i, QPointF(r.left(), r.top() + r.height() * (j + 1) / (k + 1))) for j, i in enumerate(n.inputs)]

    def _out_port(self, g: Grade, node_id: str) -> QPointF:
        if node_id == GRADE_INPUT:
            return self._ends(g)[0]
        r = self.rect(graph.node(g, node_id))
        return QPointF(r.right(), r.center().y())

    def to_view(self, p: QPointF) -> QPointF:
        return (p - self.origin) * self.zoom + QPointF(self.width() / 2, self.height() / 2)

    def to_graph(self, p: QPointF) -> QPointF:
        return (p - QPointF(self.width() / 2, self.height() / 2)) / self.zoom + self.origin

    def _bounds(self, g: Grade) -> QRectF:
        rects = [self.rect(n) for n in g.nodes]
        a, b = self._ends(g)
        top, bottom = min(r.top() for r in rects), max(r.bottom() for r in rects)
        return QRectF(a.x() - 26, top - 16, b.x() - a.x() + 52, bottom - top + 32)

    def fit(self) -> None:
        """Show the whole graph, no larger than life size."""
        r = self._bounds(self.target.shown)
        self._fitted = True
        self.zoom = max(MIN_ZOOM, min(1.0, self.width() / r.width(), self.height() / r.height()))
        self.origin = r.center()
        self.zoom_changed.emit(self.zoom)
        self.update()

    def zoom_at(self, factor: float, at: QPointF | None = None) -> None:
        at = at or QPointF(self.width() / 2, self.height() / 2)
        before = self.to_graph(at)
        self.zoom = max(MIN_ZOOM, min(MAX_ZOOM, self.zoom * factor))
        self.origin += before - self.to_graph(at)
        self._fitted = False
        self.zoom_changed.emit(self.zoom)
        self.update()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self._fitted:
            self.fit()

    # ---- hit testing, in widget pixels
    def node_at(self, pos: QPointF) -> str:
        p = self.to_graph(pos)
        for n in reversed(self.target.shown.nodes):
            if self.rect(n).contains(p):
                return n.id
        return ""

    def _near(self, a: QPointF, pos: QPointF) -> bool:
        d = self.to_view(a) - pos
        return d.x() ** 2 + d.y() ** 2 <= max(9.0, 9 * self.zoom) ** 2

    def _port_at(self, pos: QPointF) -> tuple[str, str] | None:
        """(source, "") on an output port, (source, destination) on a wired input port."""
        g = self.target.shown
        for n in g.nodes:
            if self._near(self._out_port(g, n.id), pos):
                return n.id, ""
            for i, p in self._in_ports(n):
                if self._near(p, pos):
                    return i, n.id
        a, b = self._ends(g)
        if self._near(a, pos):
            return GRADE_INPUT, ""
        if self._near(b, pos):
            return graph.output_id(g), OUT
        return None

    def _drop_at(self, pos: QPointF) -> str:
        if self._near(self._ends(self.target.shown)[1], pos):
            return OUT
        return self.node_at(pos)

    def _can_drop(self, src: str, dst: str) -> bool:
        g = self.target.shown
        if dst == OUT:
            return src not in (GRADE_INPUT, graph.output_id(g))
        return bool(dst) and graph.can_connect(g, src, dst)

    # ---- edits
    def edit(self, label: str, fn, merge: str | None = None) -> bool:
        """Run a graph edit on the grade as shown, so that the stand-in node becomes real."""
        shown = self.target.shown
        return self.target.edit(label, lambda g: _keep(g, fn(shown), shown), merge)

    def add(self, kind: str) -> None:
        made = [""]
        at = self.target.node.id

        def go(g: Grade) -> Grade:
            if kind == "serial":
                g, made[0] = graph.add_serial(g, at)
            elif kind == "before":
                g, made[0] = graph.add_serial(g, at, before=True)
            else:
                g, made[0] = graph.add_branch(g, at, kind)
            return g

        if self.edit("Add node", go):
            self._extra.clear()
            self.target.session.set_node(made[0])

    def delete_selected(self) -> None:
        ids = self.selected_ids()
        if not self.target.grade.nodes:
            return
        g = self.target.shown
        here = graph.node(g, ids[0])
        after = here.inputs[0] if here.inputs[0] != GRADE_INPUT else next((c.id for c in graph.consumers(g, ids[0])), "")
        if self.edit("Delete node" if len(ids) == 1 else "Delete nodes", lambda g: graph.remove(g, ids)):
            self._extra.clear()
            self.target.session.set_node(after)

    def toggle_selected(self) -> None:
        ids = self.selected_ids()
        on = not self.target.node.enabled

        def go(g: Grade) -> Grade:
            for i in ids:
                g = graph.update_node(g, i, enabled=on)
            return g

        self.edit("Turn node on" if on else "Turn node off", go)

    def tidy_up(self) -> None:
        self.edit("Tidy up nodes", graph.auto_layout)
        self.fit()

    def rename(self, node_id: str = "") -> None:
        """Type a label in place."""
        n = graph.node(self.target.shown, node_id) or self.target.node
        if not self.target.editable:
            return
        self._close_editor()
        r = self.rect(n)
        ed = self._editor = QLineEdit(n.label, self)
        ed.setPlaceholderText("Name")
        p = self.to_view(r.topLeft())
        ed.setGeometry(int(p.x()), int(p.y()) - 3, max(96, int(r.width() * self.zoom)), 24)
        ed.selectAll()
        ed.returnPressed.connect(lambda: self._renamed(n.id, ed.text()))
        ed.installEventFilter(self)
        ed.show()
        ed.setFocus()

    def _renamed(self, node_id: str, text: str) -> None:
        self._close_editor()
        self.edit("Rename node", lambda g: graph.update_node(g, node_id, label=text.strip()[:40]))

    def _close_editor(self) -> None:
        ed, self._editor = self._editor, None
        if ed is not None:
            ed.removeEventFilter(self)
            ed.hide()
            ed.deleteLater()
            self.setFocus()

    def eventFilter(self, obj, e) -> bool:
        if obj is self._editor:
            if e.type() == QEvent.FocusOut:
                self._renamed_from_editor()
            elif e.type() == QEvent.KeyPress and e.key() == Qt.Key_Escape:
                self._close_editor()
                return True
        return super().eventFilter(obj, e)

    def _renamed_from_editor(self) -> None:
        if self._editor is not None:
            self._editor.returnPressed.emit()

    # ---- mouse
    def mousePressEvent(self, e) -> None:
        self.setFocus()
        pos = e.position()
        if not self.target.active:
            return
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and self._pan_key):
            self._drag = ("pan", pos, QPointF(self.origin))
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() != Qt.LeftButton:
            return
        port = self._port_at(pos)
        if port and self.target.editable:
            src, old = port
            self._wire = (src, old, self.to_graph(pos), "")
            self._drag = ("wire", pos)
            self.update()
            return
        nid = self.node_at(pos)
        if not nid:
            self._extra.clear()
            self._drag = ("pan", pos, QPointF(self.origin))
            self.setCursor(Qt.ClosedHandCursor)
            self.update()
            return
        if e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier):
            if nid in self._extra:
                self._extra.discard(nid)
            elif nid != self.target.node.id:
                self._extra |= {nid}
        elif nid not in self._extra:
            self._extra.clear()
            self.target.session.set_node(nid)
        self._drag = ("node", pos, {n.id: (n.x, n.y) for n in self.target.shown.nodes if n.id == nid or n.id in self.selected_ids()}, False)
        self.update()

    def mouseMoveEvent(self, e) -> None:
        pos = e.position()
        if self._drag is None:
            port = self._port_at(pos) if self.target.editable else None
            over = self.node_at(pos)
            self.setCursor(Qt.CrossCursor if port else Qt.ArrowCursor)
            if over != self._hover:
                self._hover = over
                self.setToolTip(self._tip(over))
                self.update()
            return
        kind = self._drag[0]
        if kind == "pan":
            self.origin = self._drag[2] - (pos - self._drag[1]) / self.zoom
            self._fitted = False
            self.update()
        elif kind == "wire":
            src, old, _p, _d = self._wire
            dst = self._drop_at(pos)
            self._wire = (src, old, self.to_graph(pos), dst if self._can_drop(src, dst) else "")
            self.update()
        elif kind == "node":
            _k, start, spots, moving = self._drag
            d = pos - start
            if not moving and d.manhattanLength() < 5:
                return
            if not self.target.editable:
                return
            self._drag = (_k, start, spots, True)
            self._fitted = False

            def go(g: Grade) -> Grade:
                for i, (x, y) in spots.items():
                    g = graph.update_node(g, i, x=round(x + d.x() / self.zoom), y=round(y + d.y() / self.zoom))
                return g

            self.edit("Move node", go, merge="grade.move_node")

    def mouseReleaseEvent(self, _e) -> None:
        drag, self._drag = self._drag, None
        self.setCursor(Qt.ArrowCursor)
        if drag and drag[0] == "node" and drag[3]:
            self.target.session.end_merge()
        if drag and drag[0] == "wire":
            self._finish_wire()
        self.update()

    def _finish_wire(self) -> None:
        (src, old, end, dst), self._wire = self._wire, None
        if dst == OUT:
            self.edit("Set output node", lambda g: graph.set_output(g, src))
        elif dst:
            swap = old and old != OUT and old != dst

            def go(g: Grade) -> Grade:
                if swap and graph.is_mixer(graph.node(g, old)):
                    g = graph.disconnect(g, src, old)
                return graph.connect(g, src, dst)

            self.edit("Connect nodes", go)
        else:
            over = self._drop_at(self.to_view(end))
            if old and old != OUT and not over and graph.is_mixer(graph.node(self.target.shown, old)):
                self.edit("Disconnect nodes", lambda g: graph.disconnect(g, src, old))
            elif over and over not in (src, old, OUT) and graph.node(self.target.shown, over) is not None:
                if src not in graph.node(self.target.shown, over).inputs:
                    self.target.session.status.emit("Those nodes can't be joined: the picture would go round in a circle.")

    def mouseDoubleClickEvent(self, e) -> None:
        nid = self.node_at(e.position())
        if nid:
            self.rename(nid)
        else:
            self.fit()

    def wheelEvent(self, e) -> None:
        d = e.angleDelta()
        if e.modifiers() & Qt.ShiftModifier:
            self.origin -= QPointF(d.y() or d.x(), 0) / 2 / self.zoom
            self._fitted = False
            self.update()
        elif d.y():
            self.zoom_at(1.0015 ** d.y(), e.position())
        e.accept()

    def leaveEvent(self, _e) -> None:
        self._hover = ""
        self.update()

    def contextMenuEvent(self, e) -> None:
        nid = self.node_at(QPointF(e.pos()))
        if nid and nid not in self.selected_ids():
            self._extra.clear()
            self.target.session.set_node(nid)
        self.menu(bool(nid)).exec(e.globalPos())

    def menu(self, on_node: bool = True) -> QMenu:
        m = QMenu(self)
        ok = self.target.editable
        for text, kind in (("Add node after", "serial"), ("Add node before", "before"), ("Add parallel node", "parallel"), ("Add layer node", "layer")):
            m.addAction(text, lambda k=kind: self.add(k)).setEnabled(ok)
        if on_node:
            n = self.target.node
            m.addSeparator()
            m.addAction("Rename", lambda: self.rename(n.id)).setEnabled(ok)
            m.addAction("Turn off" if n.enabled else "Turn on", self.toggle_selected).setEnabled(ok)
            m.addAction("Reset", self.reset_selected).setEnabled(ok and bool(n.effects or n.matte))
            m.addAction("Make this the output", lambda: self.edit("Set output node", lambda g: graph.set_output(g, n.id))).setEnabled(
                ok and n.id != graph.output_id(self.target.shown))
            m.addAction("Delete", self.delete_selected).setEnabled(ok and bool(self.target.grade.nodes))
        m.addSeparator()
        m.addAction("Tidy up", self.tidy_up).setEnabled(ok)
        m.addAction("Show all", self.fit)
        return m

    def reset_selected(self) -> None:
        ids = self.selected_ids()

        def go(g: Grade) -> Grade:
            for i in ids:
                g = graph.update_node(g, i, effects=(), matte=(), invert_matte=False, opacity=1.0)
            return g

        self.edit("Reset node", go)

    # ---- keys
    def event(self, e) -> bool:
        # Take these keys before the window's shortcuts do, while the graph has the focus.
        if e.type() == QEvent.ShortcutOverride and (
            e.key() in (Qt.Key_Delete, Qt.Key_Backspace, Qt.Key_F2, Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down, Qt.Key_Space)
            and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier)
        ) and (e.key() != Qt.Key_Space or self.underMouse()):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        k = e.key()
        step = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}.get(k)
        if step and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
            self._step(*step)
        elif k in (Qt.Key_Delete, Qt.Key_Backspace):
            self.delete_selected()
        elif k in (Qt.Key_F2, Qt.Key_Return, Qt.Key_Enter):
            self.rename()
        elif k == Qt.Key_Space and not e.isAutoRepeat():
            self._pan_key = True
            self.setCursor(Qt.OpenHandCursor)
        elif k in (Qt.Key_Plus, Qt.Key_Equal):
            self.zoom_at(1.2)
        elif k == Qt.Key_Minus:
            self.zoom_at(1 / 1.2)
        elif k == Qt.Key_Home:
            self.fit()
        elif k == Qt.Key_Escape and self._wire:
            self._wire = self._drag = None
            self.update()
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e) -> None:
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self._pan_key = False
            self.setCursor(Qt.ArrowCursor)
        else:
            super().keyReleaseEvent(e)

    def _step(self, dx: int, dy: int) -> None:
        g, here = self.target.shown, self.rect(self.target.node).center()
        best, cost = "", 1e9
        for n in g.nodes:
            d = self.rect(n).center() - here
            along, across = d.x() * dx + d.y() * dy, abs(d.x() * dy) + abs(d.y() * dx)
            if along > 4 and along + across * 2 < cost:
                best, cost = n.id, along + across * 2
        if best:
            self._extra.clear()
            self.target.session.set_node(best)

    def _tip(self, nid: str) -> str:
        n = graph.node(self.target.shown, nid) if nid else None
        if n is None:
            return ""
        if graph.is_mixer(n):
            return "Parallel mixer: adds up the changes of its inputs" if n.mix == "parallel" else "Layer mixer: lower inputs cover the ones above"
        return n.label

    # ---- painting
    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        q.setRenderHint(QPainter.SmoothPixmapTransform)
        q.fillRect(self.rect_(), color("bg"))
        if not self.target.active:
            q.setPen(color("text_dim"))
            q.drawText(self.rect_(), Qt.AlignCenter | Qt.TextWordWrap, "There is no picture here to grade.\nMove the playhead to a clip, or grade the whole timeline.")
            return
        g = self.target.shown
        q.translate(self.width() / 2, self.height() / 2)
        q.scale(self.zoom, self.zoom)
        q.translate(-self.origin.x(), -self.origin.y())
        if not self.target.grade.enabled:
            q.setOpacity(0.45)
        loose = graph.loose(g)
        a, b = self._ends(g)
        for n in g.nodes:
            for i, p in self._in_ports(n):
                if self._wire and self._wire[:2] == (i, n.id):
                    continue
                self._draw_wire(q, self._out_port(g, i), p, "text_faint" if n.id not in loose else "line")
        if not (self._wire and self._wire[1] == OUT):
            self._draw_wire(q, self._out_port(g, g.nodes[-1].id), b, "text_faint")
        chosen = set(self.selected_ids())
        for k, n in enumerate(g.nodes):
            self._draw_node(q, n, k + 1, n.id in chosen, n.id == self.target.node.id, n.id in loose)
        self._terminal(q, a, "In", True)
        self._terminal(q, b, "Out", False)
        if self._wire:
            src, _old, end, dst = self._wire
            self._draw_wire(q, self._out_port(g, src), end, "accent", 2)
            if dst and dst != OUT:
                q.setPen(QPen(color("accent"), 2))
                q.setBrush(Qt.NoBrush)
                q.drawRoundedRect(self.rect(graph.node(g, dst)).adjusted(-4, -4, 4, 4), 8, 8)
        q.end()
        if self.hasFocus():
            q = QPainter(self)
            q.setPen(QPen(color("accent_dim"), 1))
            q.drawRect(self.rect_().adjusted(0, 0, -1, -1))

    def rect_(self):
        return QWidget.rect(self)

    @staticmethod
    def _draw_wire(q: QPainter, a: QPointF, b: QPointF, c: str, width: float = 1.6) -> None:
        d = max(18.0, abs(b.x() - a.x()) * 0.45)
        path = QPainterPath(a)
        path.cubicTo(a + QPointF(d, 0), b - QPointF(d, 0), b)
        q.setBrush(Qt.NoBrush)
        q.setPen(QPen(color(c), width))
        q.drawPath(path)

    def _port(self, q: QPainter, p: QPointF) -> None:
        q.setPen(QPen(color("bg"), 1.5))
        q.setBrush(color("text_dim"))
        q.drawEllipse(p, 4.5, 4.5)

    def _terminal(self, q: QPainter, p: QPointF, text: str, left: bool) -> None:
        self._port(q, p)
        q.setPen(color("text_dim"))
        f = QFont(self.font())
        f.setPixelSize(11)
        q.setFont(f)
        q.drawText(QRectF(p.x() - 30, p.y() + 7, 60, 16), Qt.AlignHCenter | Qt.AlignTop, text)

    def _draw_node(self, q: QPainter, n: GradeNode, number: int, chosen: bool, current: bool, loose: bool) -> None:
        r = self.rect(n)
        q.save()
        if loose or not n.enabled:
            q.setOpacity(q.opacity() * 0.55)
        edge = QPen(color("accent" if chosen else "text_faint" if n.id == self._hover else "line"), 2 if current else 1.2)
        q.setPen(edge)
        q.setBrush(color("raised"))
        q.drawRoundedRect(r, 5, 5)
        f = QFont(self.font())
        f.setPixelSize(11)
        q.setFont(f)
        if graph.is_mixer(n):
            pm = pixmap("node_parallel" if n.mix == "parallel" else "node_layer", 22, color("text").name(), 3.0)
            q.drawPixmap(QRectF(r.center().x() - 11, r.center().y() - 11, 22, 22), pm, QRectF(pm.rect()))
            if n.effects or n.matte:
                q.setPen(Qt.NoPen)
                q.setBrush(color("accent"))
                q.drawEllipse(QPointF(r.right() - 7, r.top() + 7), 2.5, 2.5)
        else:
            self._draw_body(q, r, n, number)
        q.restore()
        for _i, p in self._in_ports(n):
            self._port(q, p)
        self._port(q, QPointF(r.right(), r.center().y()))

    def _draw_body(self, q: QPainter, r: QRectF, n: GradeNode, number: int) -> None:
        pic = QRectF(r.left() + 1, r.top() + TITLE, r.width() - 2, r.height() - TITLE - 1)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(pic.left(), pic.top() - 6, pic.width(), pic.height() + 6), 4, 4)
        q.save()
        q.setClipPath(clip, Qt.IntersectClip)
        q.fillRect(pic, color("field"))
        img = self._pictures.get(n.id) or self._pictures.get(GRADE_INPUT)
        if img is not None and not img.isNull():
            k = min(pic.width() / img.width(), pic.height() / img.height())
            s = QRectF(0, 0, img.width() * k, img.height() * k)
            s.moveCenter(pic.center())
            q.drawImage(s, img)
        q.restore()
        used = [TOOL_GLYPHS.get(e.type, "wheels") for e in (*n.effects, *n.matte)]
        used = list(dict.fromkeys(used))[:3]
        x = r.right() - 6
        for name in reversed(used):
            x -= 13
            pm = pixmap(name, 13, color("text_dim").name(), 4.0)
            q.drawPixmap(QRectF(x, r.top() + 4, 13, 13), pm, QRectF(pm.rect()))
            x -= 2
        q.setPen(color("text"))
        q.drawText(QRectF(r.left() + 8, r.top(), 18, TITLE), Qt.AlignVCenter | Qt.AlignLeft, f"{number}")
        name = n.label or ("Off" if not n.enabled else "")
        if name:
            q.setPen(color("text_dim"))
            box = QRectF(r.left() + 22, r.top(), x - r.left() - 24, TITLE)
            q.drawText(box, Qt.AlignVCenter | Qt.AlignLeft, q.fontMetrics().elidedText(name, Qt.ElideRight, int(box.width())))
        if not n.enabled:
            q.setPen(QPen(color("danger"), 1.5))
            q.drawPolyline(QPolygonF([r.bottomLeft() + QPointF(6, -6), r.topRight() + QPointF(-6, TITLE + 6)]))


def _keep(stored: Grade, new: Grade, shown: Grade) -> Grade:
    """The stored grade when an edit changed nothing, so that undo gets no empty step."""
    return stored if new is shown else replace(new, enabled=stored.enabled)


class NodesPanel(QWidget):
    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        self.target = target_for(session, services)
        self.canvas = NodeCanvas(self.target)
        self.canvas.setObjectName("node_canvas")
        bar = QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 4)
        bar.setSpacing(2)
        self.level_buttons: dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        for level, text, tip in (("clip", "Clip", "Grade the clip under the playhead or the selected one"),
                                 ("timeline", "Timeline", "Grade the whole timeline, on top of every clip")):
            b = QPushButton(text, checkable=True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, v=level: self.target.set_level(v))
            group.addButton(b)
            self.level_buttons[level] = b
            bar.addWidget(b)
        self.level_buttons[self.target.level].setChecked(True)
        self.name = QLabel()
        self.name.setProperty("role", "dim")
        self.name.setMinimumWidth(0)
        self.steps = []
        for glyph, tip, way in (("chevron_left", "Go to the clip before", -1), ("chevron_right", "Go to the next clip", 1)):
            b = tool_button(glyph, tip, lambda way=way: self.step_clip(way))
            b.setFixedWidth(20)
            self.steps.append(b)
        bar.addSpacing(4)
        bar.addWidget(self.steps[0])
        bar.addWidget(self.name, 1)
        bar.addWidget(self.steps[1])
        self._commands(bar)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addLayout(bar)
        lay.addWidget(self.canvas, 1)
        self.target.changed.connect(self.refresh)
        self.target.level_changed.connect(lambda v: self.level_buttons[v].setChecked(True))
        self.refresh()

    def _commands(self, bar: QHBoxLayout) -> None:
        add, c, ok = self.services.actions.add, self.canvas, lambda: self.target.editable
        items = (
            ("grade.add_serial", "Add node", lambda: c.add("serial"), "Alt+S", "node_serial", "nodes", True),
            ("grade.add_before", "Add node before", lambda: c.add("before"), "Alt+Shift+S", None, "nodes", False),
            ("grade.add_parallel", "Add parallel node", lambda: c.add("parallel"), "Alt+P", "node_parallel", "nodes", True),
            ("grade.add_layer", "Add layer node", lambda: c.add("layer"), "Alt+L", "node_layer", "nodes", True),
            ("grade.toggle_node", "Turn node on or off", c.toggle_selected, "Ctrl+D", "power", "nodes", True),
            ("grade.rename_node", "Rename node", c.rename, "", None, "nodes", False),
            ("grade.delete_node", "Delete node", c.delete_selected, "", None, "nodes", False),
            ("grade.tidy_nodes", "Tidy up nodes", c.tidy_up, "", "node_tidy", "node view", False),
            ("grade.fit_nodes", "Show all nodes", c.fit, "", "node_fit", "node view", True),
        )
        for cid, label, fn, key, glyph, group, shown in items:
            a = add(cid, label, fn, key, "Grade", group, enabled=ok, icon=icon(glyph, 18) if glyph else None)
            tip = label + (f" ({QKeySequence(key).toString(QKeySequence.NativeText)})" if key else "")
            a.setToolTip(tip)
            if shown:
                b = QToolButton()
                b.setDefaultAction(a)
                b.setIconSize(QSize(18, 18))
                bar.addWidget(b)

        add("grade.previous_clip", "Grade the clip before", lambda: self.step_clip(-1), "Alt+Up", "Grade", "clips", enabled=lambda: self.neighbour(-1) is not None)
        add("grade.next_clip", "Grade the next clip", lambda: self.step_clip(1), "Alt+Down", "Grade", "clips", enabled=lambda: self.neighbour(1) is not None)

    # ---- moving between clips
    def neighbour(self, way: int):
        """The next clip with a picture on this clip's track, or on any track when nothing is being graded."""
        tl, here = self.session.timeline, self.target.clip
        if tl is None:
            return None
        tracks = [t for t in tl.video_tracks() if here is None or any(c.id == here.id for c in t.clips)]
        at = here.start if here else self.session.playhead
        clips = sorted((c for t in tracks for c in t.clips), key=lambda c: c.start)
        near = [c for c in clips if (c.start > at if way > 0 else c.start < at)]
        return (near[0] if way > 0 else near[-1]) if near else None

    def step_clip(self, way: int) -> None:
        c = self.neighbour(way)
        if c is not None:
            if self.session.selection:
                self.session.set_selection({c.id})
            self.session.set_playhead(c.start)

    def refresh(self) -> None:
        t = self.target
        clip = t.clip
        for b, way in zip(self.steps, (-1, 1), strict=True):
            b.setVisible(t.level == "clip")
            b.setEnabled(self.neighbour(way) is not None)
        text = "" if t.level == "timeline" or clip is None else clip.name
        if t.active and not t.grade.enabled:
            text = "Bypassed" + (f": {text}" if text else "")
        w = max(20, self.name.width())
        self.name.setText(self.name.fontMetrics().elidedText(text, Qt.ElideMiddle, w))
        self.name.setToolTip(text)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.refresh()


def create(session, services) -> QWidget:
    return NodesPanel(session, services)
