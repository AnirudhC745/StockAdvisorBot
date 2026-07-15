# ADR 0001 — Milestone 1: Core architecture scaffolding

**Date:** 2026-07-15 · **Status:** Accepted

## Context

Milestone 1 of [ROADMAP.md](../ROADMAP.md): establish `app/intel/core`, a real
test tree, packaging, and the two platform-wide gates (layer purity,
no-look-ahead) — purely additively, with zero changes to the running app.

## What was built

- `app/intel/core/`: `types` (Pillar/Timeframe/Capability), `errors`
  (IntelError hierarchy + FailureRecord), `config` (frozen dataclass tree,
  TOML overlay, all-violations-at-once validation, first-run template with a
  drift-guard test), `logging` (ContextVar run/engine binding, JSON formatter,
  `log_timed` timing-as-data), `registry` (generic keyed registry, decorator
  forms), `clock` (Clock protocol, SystemClock/FrozenClock).
- `tests/`: conftest with **autouse state isolation** (`app.storage.STATE_FILE`
  → tmp) and an **autouse network block** (opt out via
  `@pytest.mark.allow_network`); core unit tests; layer-purity gate;
  `tests/harness/lookahead.py` (`assert_no_lookahead`) with self-tests.
- `tests/legacy/`: the seven scratchpad smoke suites migrated into the repo,
  wrapped as subprocess tests with HOME sandboxing.
- `pyproject.toml` (name `stonks`, extras `ml`/`macro`/`dev`, pytest config
  with `perf`/`legacy`/`allow_network` markers), `.gitignore`.

## Decisions & deviations from the plan

1. **Layer-purity test runs in a subprocess**, not in-process: the pytest
   process's `sys.modules` is polluted by whichever test imported Qt first;
   only a fresh interpreter proves intel's import graph is clean.
2. **Legacy smoke suites are wrapped, not rewritten.** Each needs its own
   QApplication (impossible to share one pytest process) and each will be
   natively rewritten alongside the milestone that owns its subsystem.
   Wrapping preserves ~120 existing checks now at near-zero distortion risk.
3. **Harness lives at `tests/harness/`** (roadmap file list) rather than
   `tests/intel/harness/` (architecture sketch) — it will also gate legacy
   and backtest code, so it belongs above the `intel` subtree.
4. **`FailureRecord.as_of` is an ISO string**, not a Timestamp, keeping
   `errors.py` stdlib-only so every layer can import it freely.
5. **Config path helper reuses `app.storage.APP_SUPPORT_DIR`** via a lazy
   import — reuse over duplication; `app.storage` is Qt-free so the purity
   gate still passes (and would loudly fail if that ever changed).
6. **Found & fixed while migrating:** `smoke_screener_live.py` aborted at
   exit (134) because row-selection checks launched a real `PreviewWorker`
   QThread (network fetch) still running at teardown — masked for months by
   `| tail` swallowing the exit code. The preview path is now neutralized in
   that script; the wrapper checks exit codes strictly.

## Consequences

- Every future test is state-isolated and network-blocked *by default* — the
  class of accident that once corrupted the real `state.json` is now
  structurally impossible in-process, and sandboxed for subprocess suites.
- `pip install -e .` works; distribution name is `stonks`, but the import
  package remains legacy `app` — renaming is recorded debt, deliberately not
  paid during the strangler migration.
- Suite baseline: 50 tests, ~11 s (legacy Qt subprocesses dominate).
