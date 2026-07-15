"""The layer gate (ARCHITECTURE.md D2): app.intel must import headless.

Runs in a fresh subprocess because sys.modules in the pytest process is
already polluted by whatever ran first — only a clean interpreter can prove
the platform's import graph pulls in no GUI code.
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

PURITY_SCRIPT = """
import importlib, pkgutil, sys

import app.intel

modules = [m.name for m in pkgutil.walk_packages(app.intel.__path__, prefix="app.intel.")]
assert modules, "no app.intel submodules found — package layout broken"
for name in modules:
    importlib.import_module(name)

banned_roots = {"PySide6", "pyqtgraph", "shiboken6"}
leaked_gui = sorted(n for n in sys.modules if n.split(".")[0] in banned_roots)
assert not leaked_gui, f"GUI modules leaked into the intel import graph: {leaked_gui}"

leaked_ui = sorted(n for n in sys.modules if n.startswith("app.ui"))
assert not leaked_ui, f"app.ui leaked into the intel import graph: {leaked_ui}"

print(f"PURE ({len(modules)} modules)")
"""


def test_intel_imports_headless_without_qt():
    proc = subprocess.run(
        [sys.executable, "-c", PURITY_SCRIPT],
        capture_output=True, text=True, timeout=120,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 0, f"purity gate failed:\n{proc.stdout}\n{proc.stderr}"
    assert "PURE" in proc.stdout
