"""Wrapper for the pre-platform smoke suites (Charts, Screener, poller sweep).

These were standalone offscreen-Qt scripts that previously lived OUTSIDE the
repo in a session scratchpad — the app's only regression coverage, one `rm`
away from oblivion. They now live in tests/legacy/scripts/ and run here as
subprocesses (each needs its own QApplication, so they cannot share the
pytest process).

Isolation: each subprocess gets HOME pointed at a temp dir, so anything that
resolves ~/Library/Application Support — app.storage.STATE_FILE, screener
caches — lands in a sandbox even where a script forgets to isolate itself.
Scripts exit 0 on all-pass; stdout carries the per-check PASS/FAIL log.

Rewriting these as native pytest suites is planned alongside the subsystem
that owns each (see ROADMAP.md); until then this wrapper keeps their full
check coverage enforceable via `pytest`.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).parent / "scripts"
SCRIPTS = sorted(SCRIPTS_DIR.glob("smoke_*.py"))


@pytest.mark.legacy
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_smoke_script(script: Path, tmp_path: Path):
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["HOME"] = str(tmp_path)          # sandbox all app-support paths
    env["PYTHONPATH"] = str(REPO_ROOT)

    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, timeout=600,
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-40:])
        pytest.fail(
            f"{script.name} exited {proc.returncode}\n"
            f"--- stdout tail ---\n{tail}\n--- stderr tail ---\n{proc.stderr[-2000:]}",
            pytrace=False,
        )


def test_all_expected_scripts_present():
    """The migration itself is an invariant — losing a script silently would
    silently lose its ~dozen checks."""
    names = {p.stem for p in SCRIPTS}
    expected = {
        "smoke_detail_chart", "smoke_custom_indicator", "smoke_persistence",
        "smoke_filter_panel", "smoke_realtime", "smoke_screener_live",
        "smoke_universe_crossover",
    }
    assert expected <= names, f"missing legacy suites: {sorted(expected - names)}"
