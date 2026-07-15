"""Indicator panel for the detail chart — instance-based.

You add indicators from a catalog (built-in + custom); each becomes an *instance*
row with its own params and color, so several EMAs/SMAs of different periods can
coexist. The panel emits the ordered list of active {"key","params"} instances —
the chart turns each into an overlay or its own pane via the registry, with no
knowledge of built-in vs user-defined. Saved layouts and the last-session set are
just such lists (see app/ui/chart_presets.py).
"""

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.charts import registry as reg
from app.ui import chart_presets
from app.ui import theme


class _InstanceRow(QWidget):
    """One active indicator instance: color swatch + label + inline params + ✕."""

    changed = Signal()
    removeRequested = Signal(object)

    def __init__(self, spec: reg.IndicatorSpec, params: dict, parent=None):
        super().__init__(parent)
        self.spec = spec
        self._color = params.get("color") or theme.INDICATOR_COLORS.get(spec.key, theme.TEXT)
        self._param_edits: dict[str, QLineEdit] = {}

        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)

        head = QHBoxLayout()
        head.setSpacing(6)
        self.swatch = QLabel("●")
        self.swatch.setStyleSheet(f"color: {self._color}; background: transparent; font-size: 13px;")
        head.addWidget(self.swatch)
        self.name = QLabel(spec.label)
        self.name.setStyleSheet("font-weight: 600; background: transparent;")
        head.addWidget(self.name)
        head.addStretch()
        for pdef in spec.params:
            lbl = QLabel(pdef.label)
            lbl.setStyleSheet(f"color: {theme.MUTED}; font-size: 11px; background: transparent;")
            head.addWidget(lbl)
            edit = QLineEdit()
            edit.setFixedWidth(52)
            v = QDoubleValidator(pdef.minimum, pdef.maximum, 0 if pdef.is_int else 3, edit)
            v.setLocale(QLocale.c())
            v.setNotation(QDoubleValidator.StandardNotation)
            edit.setValidator(v)
            val = params.get(pdef.name, pdef.default)
            edit.setText(f"{int(val)}" if pdef.is_int else f"{val:g}")
            edit.editingFinished.connect(self.changed.emit)
            self._param_edits[pdef.name] = edit
            head.addWidget(edit)
        remove = QPushButton("✕")
        remove.setProperty("subtle", True)
        remove.setFixedWidth(26)
        remove.setToolTip("Remove")
        remove.clicked.connect(lambda: self.removeRequested.emit(self))
        head.addWidget(remove)
        col.addLayout(head)

    def to_instance(self) -> dict:
        params = {"color": self._color}
        for pdef in self.spec.params:
            text = self._param_edits[pdef.name].text().strip()
            try:
                val = float(text)
            except ValueError:
                val = pdef.default
            val = max(pdef.minimum, min(pdef.maximum, val))
            params[pdef.name] = int(round(val)) if pdef.is_int else val
        return {"key": self.spec.key, "params": params}


class IndicatorPanel(QWidget):
    changed = Signal(list)              # [{"key","params"}, ...] in display order
    newCustomRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows: list[_InstanceRow] = []
        self.setMinimumWidth(230)
        self.setMaximumWidth(320)

        col = QVBoxLayout(self)
        col.setContentsMargins(6, 0, 0, 0)
        col.setSpacing(8)

        head = QHBoxLayout()
        title = QLabel("Indicators")
        title.setStyleSheet(theme.title_label_style())
        head.addWidget(title)
        head.addStretch()
        clear = QPushButton("Clear")
        clear.setProperty("subtle", True)
        clear.clicked.connect(self._clear_all)
        head.addWidget(clear)
        col.addLayout(head)

        # Saved layouts (built-in + user), à la the Screener's preset combo.
        layout_row = QHBoxLayout()
        layout_row.setSpacing(4)
        self.layout_combo = QComboBox()
        self.layout_combo.setToolTip("Apply a saved indicator layout")
        self._reload_layouts()
        self.layout_combo.currentIndexChanged.connect(self._on_layout_picked)
        layout_row.addWidget(self.layout_combo, stretch=1)
        self.save_layout_btn = QPushButton("Save…")
        self.save_layout_btn.setProperty("subtle", True)
        self.save_layout_btn.clicked.connect(self._save_layout)
        layout_row.addWidget(self.save_layout_btn)
        self.delete_layout_btn = QPushButton("✕")
        self.delete_layout_btn.setProperty("subtle", True)
        self.delete_layout_btn.setFixedWidth(26)
        self.delete_layout_btn.clicked.connect(self._delete_layout)
        layout_row.addWidget(self.delete_layout_btn)
        col.addLayout(layout_row)

        # Add-from-catalog row.
        add_row = QHBoxLayout()
        add_row.setSpacing(4)
        self.catalog = QComboBox()
        self._reload_catalog()
        add_row.addWidget(self.catalog, stretch=1)
        add_btn = QPushButton("＋ Add")
        add_btn.clicked.connect(self._add_from_catalog)
        add_row.addWidget(add_btn)
        col.addLayout(add_row)

        self.new_custom_btn = QPushButton("＋ New custom indicator…")
        self.new_custom_btn.setToolTip("Build your own indicator from a pipeline of steps")
        self.new_custom_btn.clicked.connect(self.newCustomRequested.emit)
        col.addWidget(self.new_custom_btn)

        self._active_host = QWidget()
        self._active_col = QVBoxLayout(self._active_host)
        self._active_col.setContentsMargins(0, 0, 6, 0)
        self._active_col.setSpacing(6)
        self._active_col.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        scroll.setWidget(self._active_host)
        col.addWidget(scroll, stretch=1)

        self._empty = QLabel("No indicators yet — add one above.")
        self._empty.setStyleSheet(theme.hint_label_style())
        col.addWidget(self._empty)

    # ---- catalog --------------------------------------------------------------

    def _reload_catalog(self):
        current = self.catalog.currentData() if self.catalog.count() else None
        self.catalog.blockSignals(True)
        self.catalog.clear()
        by_cat: dict[str, list[reg.IndicatorSpec]] = {}
        for spec in reg.all_indicators().values():
            by_cat.setdefault(spec.category, []).append(spec)
        for category in reg.CATEGORY_ORDER:
            for spec in by_cat.get(category, []):
                self.catalog.addItem(f"{category}: {spec.label}", spec.key)
        idx = self.catalog.findData(current)
        if idx >= 0:
            self.catalog.setCurrentIndex(idx)
        self.catalog.blockSignals(False)

    def _add_from_catalog(self):
        key = self.catalog.currentData()
        spec = reg.get_indicator(key)
        if spec is not None:
            self._add_row(spec, spec.default_params())
            self._emit_changed()

    def _next_color(self) -> str:
        return theme.INDICATOR_CYCLE[len(self._rows) % len(theme.INDICATOR_CYCLE)]

    def _add_row(self, spec, params) -> _InstanceRow:
        params = dict(params)
        params.setdefault("color", self._next_color())
        row = _InstanceRow(spec, params)
        row.changed.connect(self._emit_changed)
        row.removeRequested.connect(self._remove_row)
        self._rows.append(row)
        self._active_col.insertWidget(self._active_col.count() - 1, row)
        self._empty.setVisible(False)
        return row

    def _remove_row(self, row):
        self._rows.remove(row)
        row.setParent(None)
        row.deleteLater()
        self._empty.setVisible(not self._rows)
        self._emit_changed()

    def _clear_all(self):
        for row in list(self._rows):
            self._rows.remove(row)
            row.setParent(None)
            row.deleteLater()
        self._empty.setVisible(True)
        self._emit_changed()

    # ---- active set -----------------------------------------------------------

    def active_instances(self) -> list[dict]:
        return [row.to_instance() for row in self._rows]

    def set_state(self, instances: list[dict]):
        """Replace the active set (used by layouts / last-session restore)."""
        for row in list(self._rows):
            row.setParent(None)
            row.deleteLater()
        self._rows = []
        for inst in instances or []:
            spec = reg.get_indicator(inst["key"])
            if spec is None:
                continue
            self._add_row(spec, inst.get("params") or {})
        self._empty.setVisible(not self._rows)
        self._emit_changed()

    def reload(self):
        """After the custom-indicator set changes, refresh the catalog and drop
        any active instances whose (now-deleted) indicator no longer exists."""
        self._reload_catalog()
        surviving = [row.to_instance() for row in self._rows
                     if reg.get_indicator(row.spec.key) is not None]
        if len(surviving) != len(self._rows):
            self.set_state(surviving)

    def _emit_changed(self):
        self.changed.emit(self.active_instances())

    # ---- layouts --------------------------------------------------------------

    def _reload_layouts(self):
        self.layout_combo.blockSignals(True)
        self.layout_combo.clear()
        self.layout_combo.addItem("— layout —")
        for name in chart_presets.all_layouts():
            self.layout_combo.addItem(name)
        self.layout_combo.blockSignals(False)

    def _on_layout_picked(self, index):
        if index <= 0:
            return
        name = self.layout_combo.currentText()
        instances = chart_presets.all_layouts().get(name)
        if instances is not None:
            self.set_state([dict(i) for i in instances])

    def _save_layout(self):
        active = self.active_instances()
        if not active:
            QMessageBox.information(self, "Nothing to save", "Add some indicators first.")
            return
        name, ok = QInputDialog.getText(self, "Save layout", "Layout name:")
        name = (name or "").strip()
        if not ok or not name:
            return
        chart_presets.save_layout(name, active)
        self._reload_layouts()
        self.layout_combo.setCurrentText(name)

    def _delete_layout(self):
        if self.layout_combo.currentIndex() <= 0:
            return
        name = self.layout_combo.currentText()
        if chart_presets.is_builtin_layout(name):
            QMessageBox.information(self, "Built-in layout", "Built-in layouts can't be deleted.")
            return
        if chart_presets.delete_layout(name):
            self._reload_layouts()
