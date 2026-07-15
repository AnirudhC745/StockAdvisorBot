"""Global test fixtures.

Two guards apply to EVERY in-process test automatically:

* `isolate_state` — `app.storage.STATE_FILE` is monkeypatched to a temp dir.
  A test once corrupted the real state.json in this project; this fixture is
  the institutional memory of that incident. Subprocess-based legacy smoke
  tests get equivalent isolation via a HOME override (see tests/legacy/).

* `block_network` — outbound socket connects raise. Tests run on fixtures and
  synthetic data; a test that genuinely needs the network must say so with
  `@pytest.mark.allow_network`.
"""

from __future__ import annotations

import socket
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import app.storage as storage

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def isolate_state(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "STATE_FILE", tmp_path / "state.json")
    yield


@pytest.fixture(autouse=True)
def block_network(request, monkeypatch):
    if request.node.get_closest_marker("allow_network"):
        yield
        return

    def _blocked(*_args, **_kwargs):
        raise RuntimeError(
            "network access is blocked in tests "
            "(use @pytest.mark.allow_network to opt out)")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    yield


@pytest.fixture
def synthetic_bars():
    """Factory for deterministic OHLCV frames: a sine trend plus seeded noise,
    business-day DatetimeIndex — the standard platform test series."""

    def make(n: int = 300, seed: int = 0, start: float = 100.0,
             start_date: str = "2023-01-02") -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        t = np.arange(n)
        close = start + 8 * np.sin(t / 12) + t * 0.04 + rng.normal(0, 0.4, n).cumsum() * 0.1
        idx = pd.date_range(start_date, periods=n, freq="B")
        return pd.DataFrame(
            {
                "Open": close - 0.3,
                "High": close + np.abs(rng.normal(0.6, 0.2, n)),
                "Low": close - np.abs(rng.normal(0.6, 0.2, n)),
                "Close": close,
                "Volume": 1e6 + rng.integers(0, 5e5, n).astype(float),
            },
            index=idx,
        )

    return make
