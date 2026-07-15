"""Visual builder for custom indicators — a no-code linear pipeline editor.

The user names an indicator, chooses whether it overlays the price pane or gets
its own pane, and assembles an ordered list of steps from a fixed block palette
(app/charts/custom_eval.BLOCKS). Each step picks an input (the previous step, a
base series, an earlier step, or a built-in indicator), fills numeric params, and
— for combine/crossover blocks — a second operand. A live pyqtgraph preview
re-runs the exact evaluate_pipeline() the chart uses, so what you see is what you
get. Saving returns a {"name","pane","steps"} definition; the registry compiles
it into a spec indistinguishable from a built-in.
"""

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import QLocale, Qt, QTimer, Signal
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.charts import custom_eval as ce
from app.charts import registry as reg
from app.ui import theme

_BASE_LABELS = [
    ("Close", "close"), ("Open", "open"), ("High", "high"), ("Low", "low"),
    ("Volume", "volume"), ("(H+L)/2", "hl2"), ("(H+L+C)/3", "hlc3"), ("OHLC/4", "ohlc4"),
]


def _builtin_input_options():
    # Built-in indicators usable as a step input (primary series).
    return [(f"Indicator: {s.label}", f"builtin:{s.key}")
            for s in reg.builtin_indicators().values()]


def _num_edit(pdef) -> QLineEdit:
    edit = QLineEdit(f"{int(pdef.default)}" if pdef.is_int else f"{pdef.default:g}")
    edit.setFixedWidth(64)
    v = QDoubleValidator(pdef.minimum, pdef.maximum, 0 if pdef.is_int else 3, edit)
    v.setLocale(QLocale.c())
    v.setNotation(QDoubleValidator.StandardNotation)
    edit.setValidator(v)
    return edit


class _StepRow(QFrame):
    """One pipeline step: input source + params + (op/operand) + reorder/remove."""

    changed = Signal()
    removeRequested = Signal(object)
    moveRequested = Signal(object, int)     # (self, direction: -1|+1)

    def __init__(self, block: ce.BlockDef, index: int, parent=None):
        super().__init__(parent)
        self.block = block
        self.setObjectName("stepCard")
        self.setStyleSheet(
            f"QFrame#stepCard {{ background-color: {theme.SURFACE}; "
            f"border: 1px solid {theme.BORDER}; border-radius: 8px; }}")
        self._param_edits = {}

        col = QVBoxLayout(self)
        col.setContentsMargins(8, 6, 8, 8)
        col.setSpacing(4)

        head = QHBoxLayout()
        title = QLabel(block.label)
        title.setStyleSheet("font-weight: 700; background: transparent;")
        head.addWidget(title)
        head.addStretch()
        for text, direction, tip in (("▲", -1, "Move up"), ("▼", +1, "Move down")):
            b = QPushButton(text)
            b.setProperty("subtle", True)
            b.setFixedWidth(28)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, d=direction: self.moveRequested.emit(self, d))
            head.addWidget(b)
        rm = QPushButton("✕")
        rm.setProperty("subtle", True)
        rm.setFixedWidth(28)
        rm.setToolTip("Remove step")
        rm.clicked.connect(lambda: self.removeRequested.emit(self))
        head.addWidget(rm)
        col.addLayout(head)

        form = QHBoxLayout()
        form.setSpacing(6)
        form.addWidget(self._muted("Input"))
        self.input_combo = QComboBox()
        self.input_combo.currentIndexChanged.connect(self._emit)
        form.addWidget(self.input_combo)

        if block.has_op:
            self.op_combo = QComboBox()
            self.op_combo.addItems(list(block.has_op))
            self.op_combo.currentIndexChanged.connect(self._emit)
            form.addWidget(self.op_combo)
        else:
            self.op_combo = None

        for pdef in block.params:
            form.addWidget(self._muted(pdef.label))
            edit = _num_edit(pdef)
            edit.editingFinished.connect(self._emit)
            self._param_edits[pdef.name] = edit
            form.addWidget(edit)
        form.addStretch()
        col.addLayout(form)

        if block.has_operand:
            orow = QHBoxLayout()
            orow.setSpacing(6)
            orow.addWidget(self._muted("vs"))
            self.operand_combo = QComboBox()
            self.operand_combo.currentIndexChanged.connect(self._on_operand_kind)
            orow.addWidget(self.operand_combo)
            self.operand_const = QLineEdit("0")
            self.operand_const.setFixedWidth(80)
            cv = QDoubleValidator(-1e12, 1e12, 4, self.operand_const)
            cv.setLocale(QLocale.c())
            self.operand_const.setValidator(cv)
            self.operand_const.editingFinished.connect(self._emit)
            orow.addWidget(self.operand_const)
            orow.addStretch()
            col.addLayout(orow)
        else:
            self.operand_combo = None
            self.operand_const = None

        self.set_index(index)

    def _muted(self, text):
        lbl = QLabel(text)
        lbl.setStyleSheet(f"color: {theme.MUTED}; font-size: 11px; background: transparent;")
        return lbl

    def set_index(self, index: int):
        """Rebuild input/operand ref options given this step's position (only
        earlier steps can be referenced)."""
        self.index = index
        prior_steps = [(f"Step {j + 1}", f"step:{j}") for j in range(index)]
        input_opts = ([("Previous step", "__prev__")] if index > 0 else []) \
            + _BASE_LABELS + prior_steps + _builtin_input_options()
        self._repopulate(self.input_combo, input_opts)
        if self.operand_combo is not None:
            operand_opts = [("Constant", "__const__")] + _BASE_LABELS + prior_steps \
                + _builtin_input_options()
            self._repopulate(self.operand_combo, operand_opts)
            self._on_operand_kind()

    @staticmethod
    def _repopulate(combo, options):
        prev = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        for label, value in options:
            combo.addItem(label, value)
        idx = combo.findData(prev)
        combo.setCurrentIndex(idx if idx >= 0 else 0)
        combo.blockSignals(False)

    def _on_operand_kind(self):
        if self.operand_combo is not None:
            self.operand_const.setVisible(self.operand_combo.currentData() == "__const__")
        self._emit()

    def _emit(self):
        self.changed.emit()

    def to_step(self) -> dict:
        step = {"type": self.block.type, "params": {}}
        in_ref = self.input_combo.currentData()
        if in_ref and in_ref != "__prev__":
            step["input"] = in_ref
        for pdef in self.block.params:
            text = self._param_edits[pdef.name].text().strip()
            try:
                val = float(text)
            except ValueError:
                val = pdef.default
            step["params"][pdef.name] = int(round(val)) if pdef.is_int else val
        if self.op_combo is not None:
            step["params"]["op"] = self.op_combo.currentText()
        if self.operand_combo is not None:
            kind = self.operand_combo.currentData()
            if kind == "__const__":
                try:
                    cval = float(self.operand_const.text().strip())
                except ValueError:
                    cval = 0.0
                step["params"]["operand"] = {"kind": "const", "value": cval}
            else:
                step["params"]["operand"] = {"kind": "ref", "value": kind}
        return step

    def load_step(self, step: dict):
        if step.get("input"):
            i = self.input_combo.findData(step["input"])
            self.input_combo.setCurrentIndex(i if i >= 0 else 0)
        params = step.get("params") or {}
        for name, edit in self._param_edits.items():
            if name in params:
                pdef = next(p for p in self.block.params if p.name == name)
                v = params[name]
                edit.setText(f"{int(v)}" if pdef.is_int else f"{v:g}")
        if self.op_combo is not None and "op" in params:
            j = self.op_combo.findText(str(params["op"]))
            if j >= 0:
                self.op_combo.setCurrentIndex(j)
        if self.operand_combo is not None and isinstance(params.get("operand"), dict):
            operand = params["operand"]
            if operand.get("kind") == "const":
                k = self.operand_combo.findData("__const__")
                self.operand_combo.setCurrentIndex(k if k >= 0 else 0)
                self.operand_const.setText(f"{operand.get('value', 0):g}")
            else:
                k = self.operand_combo.findData(operand.get("value"))
                self.operand_combo.setCurrentIndex(k if k >= 0 else 0)
            self._on_operand_kind()


class CustomIndicatorDialog(QDialog):
    def __init__(self, sample_bars: pd.DataFrame | None = None,
                 definition: dict | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Custom indicator")
        self.setMinimumSize(720, 640)
        self._bars = sample_bars if sample_bars is not None and not sample_bars.empty \
            else _synthetic_bars()
        self._rows: list[_StepRow] = []

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(150)
        self._preview_timer.timeout.connect(self._update_preview)

        self._build_ui()
        if definition:
            self._load(definition)
        self._refresh_preview()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)

        top = QHBoxLayout()
        top.addWidget(QLabel("Name"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. EMA spread")
        top.addWidget(self.name_edit, stretch=1)
        top.addWidget(QLabel("Draw on"))
        self.pane_combo = QComboBox()
        self.pane_combo.addItem("Its own pane", "own")
        self.pane_combo.addItem("Price (overlay)", "price")
        self.pane_combo.currentIndexChanged.connect(self._refresh_preview)
        top.addWidget(self.pane_combo)
        root.addLayout(top)

        add_row = QHBoxLayout()
        add_row.addWidget(QLabel("Add step"))
        self.block_combo = QComboBox()
        for block in ce.BLOCKS:
            self.block_combo.addItem(f"{block.category}: {block.label}", block.type)
        add_row.addWidget(self.block_combo, stretch=1)
        add_btn = QPushButton("＋ Add")
        add_btn.clicked.connect(self._add_selected_block)
        add_row.addWidget(add_btn)
        root.addLayout(add_row)

        self._steps_host = QWidget()
        self._steps_col = QVBoxLayout(self._steps_host)
        self._steps_col.setContentsMargins(0, 0, 0, 0)
        self._steps_col.setSpacing(6)
        self._steps_col.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(self._steps_host)
        root.addWidget(scroll, stretch=2)

        self._empty_hint = QLabel("No steps yet — add one above to start building.")
        self._empty_hint.setStyleSheet(theme.hint_label_style())
        root.addWidget(self._empty_hint)

        preview_label = QLabel("Live preview")
        preview_label.setStyleSheet(theme.hint_label_style())
        root.addWidget(preview_label)
        self.preview = pg.PlotWidget()
        self.preview.setBackground(theme.BG)
        self.preview.setMinimumHeight(150)
        self.preview.showGrid(x=False, y=True, alpha=0.12)
        root.addWidget(self.preview, stretch=1)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    # ---- step management ------------------------------------------------------

    def _add_selected_block(self):
        block = ce.BLOCKS_BY_TYPE[self.block_combo.currentData()]
        self._add_row(block)
        self._refresh_preview()

    def _add_row(self, block, step=None) -> _StepRow:
        row = _StepRow(block, len(self._rows))
        row.changed.connect(self._refresh_preview)
        row.removeRequested.connect(self._remove_row)
        row.moveRequested.connect(self._move_row)
        self._rows.append(row)
        self._steps_col.insertWidget(self._steps_col.count() - 1, row)
        if step:
            row.load_step(step)
        self._sync_indices()
        return row

    def _remove_row(self, row):
        self._rows.remove(row)
        row.setParent(None)
        row.deleteLater()
        self._sync_indices()
        self._refresh_preview()

    def _move_row(self, row, direction):
        i = self._rows.index(row)
        j = i + direction
        if not (0 <= j < len(self._rows)):
            return
        self._rows[i], self._rows[j] = self._rows[j], self._rows[i]
        # Re-insert in new order.
        for r in self._rows:
            self._steps_col.removeWidget(r)
        for k, r in enumerate(self._rows):
            self._steps_col.insertWidget(k, r)
        self._sync_indices()
        self._refresh_preview()

    def _sync_indices(self):
        for i, row in enumerate(self._rows):
            row.set_index(i)
        self._empty_hint.setVisible(not self._rows)

    def steps(self) -> list[dict]:
        return [row.to_step() for row in self._rows]

    # ---- preview --------------------------------------------------------------

    def _refresh_preview(self):
        self._preview_timer.start()

    def _update_preview(self):
        self.preview.clear()
        steps = self.steps()
        if not steps:
            return
        try:
            render = ce.evaluate_pipeline(steps, self._bars, pane=self.pane_combo.currentData(),
                                          name=self.name_edit.text() or "Custom")
        except Exception as exc:
            self.preview.addItem(pg.TextItem(f"Invalid pipeline: {exc}", color=theme.RED))
            return
        series = render.series[0]
        x = np.arange(len(self._bars))
        if series.style == "marker":
            # Show the source line + trigger markers for context.
            close = self._bars["Close"].to_numpy(dtype=float)
            self.preview.addItem(pg.PlotDataItem(x, close, pen=pg.mkPen(theme.MUTED, width=1)))
            vals = np.asarray(series.values, dtype=float)
            mask = np.isfinite(vals)
            if mask.any():
                self.preview.addItem(pg.ScatterPlotItem(
                    x[mask], vals[mask], size=8, symbol="t", brush=pg.mkBrush(series.color)))
        else:
            self.preview.addItem(pg.PlotDataItem(
                x, series.values, pen=pg.mkPen(series.color, width=1.5), connect="finite"))

    # ---- load / save ----------------------------------------------------------

    def _load(self, definition):
        self.name_edit.setText(definition.get("name", ""))
        i = self.pane_combo.findData(definition.get("pane", "own"))
        self.pane_combo.setCurrentIndex(i if i >= 0 else 0)
        for step in definition.get("steps") or []:
            block = ce.BLOCKS_BY_TYPE.get(step.get("type"))
            if block:
                self._add_row(block, step)

    def _on_save(self):
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "Name required", "Give your indicator a name.")
            return
        if not self._rows:
            QMessageBox.warning(self, "No steps", "Add at least one step.")
            return
        steps = self.steps()
        try:
            ce.evaluate_pipeline(steps, self._bars, pane=self.pane_combo.currentData(), name=name)
        except Exception as exc:
            QMessageBox.warning(self, "Invalid pipeline", f"This pipeline can't run:\n{exc}")
            return
        self._definition = {"name": name, "pane": self.pane_combo.currentData(), "steps": steps}
        self.accept()

    def definition(self) -> dict:
        return getattr(self, "_definition", None)


def _synthetic_bars(n=260) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    # Deterministic sample so the preview is stable across opens.
    t = np.arange(n)
    close = 100 + 10 * np.sin(t / 15.0) + t * 0.05
    high = close + 1.5
    low = close - 1.5
    openp = close - 0.5
    vol = 1e6 + 5e5 * (1 + np.sin(t / 7.0))
    return pd.DataFrame({"Open": openp, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)
