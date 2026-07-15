"""Bar-index → timestamp axis for pyqtgraph.

The x-axis carries integer bar indices (gap-free spacing); this axis turns each
tick index back into a human timestamp whose granularity tracks the *visible*
span — so zooming into a long daily chart reveals day- then time-level labels
instead of staying stuck at the month label.
"""

import datetime

import pyqtgraph as pg


def fmt_axis_ts(ts, span: datetime.timedelta) -> str:
    try:
        if span < datetime.timedelta(days=1):
            return ts.strftime("%-I:%M %p")
        if span < datetime.timedelta(days=300):
            return ts.strftime("%b %-d")
        return ts.strftime("%b '%y")
    except Exception:
        return str(ts)


class BarTimeAxis(pg.AxisItem):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._timestamps = []

    def set_timestamps(self, timestamps):
        """timestamps: sequence of pandas Timestamps/datetimes, one per bar."""
        self._timestamps = list(timestamps)
        self.picture = None
        self.update()

    def tickStrings(self, values, scale, spacing):
        n = len(self._timestamps)
        if n == 0:
            return ["" for _ in values]
        # Granularity from the currently visible span (first→last requested tick).
        idxs = [int(round(v)) for v in values if 0 <= int(round(v)) < n]
        if len(idxs) >= 2:
            span = abs(self._timestamps[max(idxs)] - self._timestamps[min(idxs)])
        else:
            span = (self._timestamps[-1] - self._timestamps[0]) if n > 1 else datetime.timedelta(0)

        out = []
        for v in values:
            i = int(round(v))
            out.append(fmt_axis_ts(self._timestamps[i], span) if 0 <= i < n else "")
        return out
