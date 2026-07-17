# Operations guide (Milestone 18)

How to run the Stonks market-intelligence platform headless, schedule it,
and set it up on a fresh machine.

## Fresh-machine setup

```bash
git clone <repo> StockAdvisorBot && cd StockAdvisorBot
python3.12 -m venv venv                # 3.12+ required
./venv/bin/pip install -e .            # core app
./venv/bin/pip install -e ".[ml]"      # + scikit-learn (meta-model, optional)
./venv/bin/python -m pytest            # everything should be green
./venv/bin/python -m app.main          # launch the desktop app
```

First run: open the Screener tab and **Scan Universe** once — that caches
bars for ~5.6k US symbols under
`~/Library/Application Support/StockAdvisorBot/screener/bars/`, which is
what every headless command reads. Add a Finnhub API key in Settings if
you want the news + insider pillars.

## Headless CLI

```bash
./venv/bin/python -m app.intel sweep            # score universe -> PIT store
./venv/bin/python -m app.intel sweep --offline  # cached payloads only
./venv/bin/python -m app.intel score            # top-20 latest scores
./venv/bin/python -m app.intel score NVDA AAPL  # specific symbols w/ pillars
./venv/bin/python -m app.intel report --notify  # digest + paper proposals
```

ML tooling (offline research):

```bash
./venv/bin/python -m app.intel.scoring.ml.dataset --out /tmp/ds \
    --reconstruct-days 250            # build a training dataset + data card
./venv/bin/python -m app.intel.scoring.ml.model --dataset /tmp/ds
                                      # train, version, champion/challenger
```

## Scheduled morning sweep (launchd)

**Installed on this machine** (2026-07-16) as
`~/Library/LaunchAgents/com.stonks.intel-sweep.plist` — weekdays 8:30,
`sweep --notify` then `report --notify`. For a fresh machine, save the
template below (replace `YOURUSER` and the repo path), then
`launchctl load ~/Library/LaunchAgents/com.stonks.intel-sweep.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.stonks.intel-sweep</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/zsh</string>
    <string>-c</string>
    <string>cd /Users/YOURUSER/AniTrades/StockAdvisorBot &amp;&amp; \
./venv/bin/python -m app.intel sweep --notify &amp;&amp; \
./venv/bin/python -m app.intel report --notify</string>
  </array>
  <key>StartCalendarInterval</key>
  <array>
    <!-- weekdays only: weekend sweeps would stamp non-trading-day
         partitions for no benefit -->
    <dict><key>Weekday</key><integer>1</integer>
          <key>Hour</key><integer>8</integer>
          <key>Minute</key><integer>30</integer></dict>
    <dict><key>Weekday</key><integer>2</integer>
          <key>Hour</key><integer>8</integer>
          <key>Minute</key><integer>30</integer></dict>
    <dict><key>Weekday</key><integer>3</integer>
          <key>Hour</key><integer>8</integer>
          <key>Minute</key><integer>30</integer></dict>
    <dict><key>Weekday</key><integer>4</integer>
          <key>Hour</key><integer>8</integer>
          <key>Minute</key><integer>30</integer></dict>
    <dict><key>Weekday</key><integer>5</integer>
          <key>Hour</key><integer>8</integer>
          <key>Minute</key><integer>30</integer></dict>
  </array>
  <key>StandardOutPath</key>
  <string>/tmp/stonks-intel-sweep.log</string>
  <key>StandardErrorPath</key>
  <string>/tmp/stonks-intel-sweep.err</string>
</dict>
</plist>
```

Pause with `launchctl unload …`, resume with `launchctl load …`; run
immediately with `launchctl start com.stonks.intel-sweep`. Notifications
arrive via macOS Notification Center (`osascript`); logs land in `/tmp`.

## Data layout (all under Application Support/StockAdvisorBot/)

| path | contents | write discipline |
|---|---|---|
| `state.json` | app state (holdings, watchlist, settings) | atomic tmp+replace |
| `screener/bars/bars_NN.parquet` | 32-shard OHLCV cache | atomic |
| `screener/…` | profiles, snapshot caches | atomic |
| `intel/intel.toml` | platform config overlay | user-edited |
| `intel/features/as_of=DATE/` | PIT feature partitions (append-only) | atomic |
| `intel/scores/as_of=DATE/` | composite + ml_shadow scores | atomic |
| `intel/models/{id}/` | versioned meta-model artifacts | atomic |
| `intel/raw-cache/` | TTL payload cache (earnings/options/…) | atomic |
| `intel/paper_portfolio.json` | M16 paper book (never real holdings) | atomic |

Every store writes tmp-then-rename (audited in M18); a crash mid-write
leaves the previous version intact, never a torn file.

## Troubleshooting

- **"No cached bars"** — run a Screener universe scan in the app first,
  or pass `--bars-root` at an alternate store.
- **Sweep skips pillars** (`no data payload/coverage`) — expected without
  network payloads (`--offline`) or before watchlist fetches accrue; the
  skip is visible in the report by design.
- **Meta-model warnings** — artifacts require the `ml` extra; without it
  the sweep runs rules-only, silently.
- **Perf** — `./venv/bin/python -m tools.profile_sweep --symbols 1000`
  prints per-engine timings; `-m pytest -m perf` runs the budget gates.
