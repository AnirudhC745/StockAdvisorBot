"""Provider contract tests — recorded/fake data only, never live network
(the conftest network guard enforces that)."""

import numpy as np
import pandas as pd
import pytest

from app.intel.core.errors import DataUnavailable
from app.intel.core.types import Capability, Timeframe
from app.intel.data.providers.base import (
    PROFILE_FIELDS,
    MarketDataProvider,
    ProviderSet,
    create_provider,
    num,
    pct,
    provider_classes,
)
from app.intel.data.providers.finnhub_provider import FinnhubProvider
from app.intel.data.providers.yfinance_provider import YFinanceProvider


# ---- base gating -----------------------------------------------------------------

def test_base_provider_raises_typed_unavailable():
    base = MarketDataProvider()
    assert base.capabilities() == Capability.NONE
    with pytest.raises(DataUnavailable, match="price bars"):
        base.fetch_bars(["AAPL"])
    with pytest.raises(DataUnavailable, match="company profiles"):
        base.fetch_profile("AAPL")
    with pytest.raises(DataUnavailable, match="company news"):
        base.fetch_news("AAPL")


def test_fetch_history_is_daily_bars_alias():
    calls = {}

    class Probe(MarketDataProvider):
        def fetch_bars(self, symbols, timeframe=Timeframe.DAILY, period="2y"):
            calls["args"] = (tuple(symbols), timeframe, period)
            return {}

    Probe().fetch_history(["AAPL"], period="1mo")
    assert calls["args"] == (("AAPL",), Timeframe.DAILY, "1mo")


# ---- coercion helpers ---------------------------------------------------------------

def test_num_never_invents():
    assert num(None) is None
    assert num(True) is None            # bools are not prices
    assert num("junk") is None
    assert num(float("nan")) is None
    assert num(float("inf")) is None
    assert num("3.5") == 3.5
    assert pct(0.25) == 25.0
    assert pct(None) is None


# ---- yfinance adapter (monkeypatched download, no network) ---------------------------

def _fake_download_frame(symbols, n=30):
    idx = pd.date_range("2026-06-01", periods=n, freq="B")
    frames = {}
    for i, symbol in enumerate(symbols):
        close = 100.0 + i + np.arange(n) * 0.1
        frames[symbol] = pd.DataFrame(
            {"Open": close, "High": close + 1, "Low": close - 1,
             "Close": close, "Volume": 1e6},
            index=idx)
    return pd.concat(frames, axis=1)          # MultiIndex columns, like yf group_by=ticker


def test_yfinance_bars_contract(monkeypatch):
    provider = YFinanceProvider()
    import app.intel.data.providers.yfinance_provider as mod

    captured = {}

    def fake_download(tickers, period, interval, **kwargs):
        captured.update(period=period, interval=interval)
        return _fake_download_frame(["AAPL", "MSFT"])       # GHOST absent -> not fabricated

    monkeypatch.setattr(mod.yf, "download", fake_download)
    out = provider.fetch_bars(["AAPL", "MSFT", "GHOST"], Timeframe.DAILY, period="1mo")

    assert captured == {"period": "1mo", "interval": "1d"}
    assert set(out) == {"AAPL", "MSFT"}                     # missing symbol ABSENT
    frame = out["AAPL"]
    assert {"Open", "High", "Low", "Close", "Volume"} <= set(frame.columns)
    assert isinstance(frame.index, pd.DatetimeIndex)


def test_yfinance_single_ticker_flat_columns(monkeypatch):
    """Some yfinance versions return single-ticker downloads without the
    column MultiIndex — the adapter must detect by shape, not assume."""
    import app.intel.data.providers.yfinance_provider as mod

    idx = pd.date_range("2026-06-01", periods=10, freq="B")
    flat = pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5,
                         "Close": 1.5, "Volume": 1e5}, index=idx)
    monkeypatch.setattr(mod.yf, "download", lambda *a, **k: flat)
    out = YFinanceProvider().fetch_bars(["SOLO"])
    assert list(out) == ["SOLO"]
    assert len(out["SOLO"]) == 10


def test_yfinance_download_failure_returns_empty(monkeypatch):
    import app.intel.data.providers.yfinance_provider as mod
    monkeypatch.setattr(mod.yf, "download",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert YFinanceProvider().fetch_bars(["AAPL"]) == {}


def test_yfinance_profile_fields_and_dividend_disambiguation(monkeypatch):
    import app.intel.data.providers.yfinance_provider as mod

    class FakeTicker:
        def __init__(self, symbol): ...
        def get_info(self):
            return {"sector": "Technology", "marketCap": 3e12,
                    "dividendRate": 1.0, "currentPrice": 200.0,   # -> 0.5%, unambiguous
                    "dividendYield": 47.0,                        # ambiguous junk, must lose
                    "grossMargins": 0.45, "recommendationKey": "buy"}

    monkeypatch.setattr(mod.yf, "Ticker", FakeTicker)
    profile = YFinanceProvider().fetch_profile("AAPL")
    assert set(profile) == set(PROFILE_FIELDS)               # full schema, missing = None
    assert profile["dividend_yield_pct"] == pytest.approx(0.5)
    assert profile["gross_margin_pct"] == pytest.approx(45.0)
    assert profile["pe"] is None                             # absent stays None


def test_yfinance_capabilities():
    caps = YFinanceProvider().capabilities()
    assert Capability.DAILY_BARS in caps and Capability.PROFILES in caps
    assert Capability.NEWS not in caps                       # honesty: not implemented


# ---- finnhub adapter --------------------------------------------------------------

def test_finnhub_capability_gated_on_key():
    assert FinnhubProvider(api_key="").capabilities() == Capability.NONE
    assert Capability.NEWS in FinnhubProvider(api_key="k").capabilities()


def test_finnhub_news_delegates_to_legacy_fetch(monkeypatch):
    import app.news_data as news_data
    seen = {}

    def fake_fetch(symbol, api_key, lookback_days=7):
        seen.update(symbol=symbol, api_key=api_key, lookback_days=lookback_days)
        return ["article"]

    monkeypatch.setattr(news_data, "fetch_company_news", fake_fetch)
    out = FinnhubProvider(api_key="k123").fetch_news("NVDA", lookback_days=3)
    assert out == ["article"]
    assert seen == {"symbol": "NVDA", "api_key": "k123", "lookback_days": 3}


# ---- ProviderSet + registry -----------------------------------------------------------

def test_provider_set_routes_by_capability():
    yahoo, finn = YFinanceProvider(), FinnhubProvider(api_key="k")
    bundle = ProviderSet([yahoo, finn])
    assert Capability.NEWS in bundle.capabilities()
    assert bundle.for_capability(Capability.DAILY_BARS) is yahoo
    assert bundle.for_capability(Capability.NEWS) is finn
    with pytest.raises(DataUnavailable, match="MACRO_SERIES"):
        bundle.for_capability(Capability.MACRO_SERIES)


def test_provider_registry_and_factory():
    assert "yfinance" in provider_classes and "finnhub" in provider_classes
    assert isinstance(create_provider("yfinance"), YFinanceProvider)
    assert isinstance(create_provider("finnhub", api_key="k"), FinnhubProvider)


# ---- legacy shim ------------------------------------------------------------------

def test_legacy_screener_shim_surface():
    from app.screener import providers as legacy

    assert legacy.PROFILE_FIELDS is PROFILE_FIELDS
    assert legacy.YFinanceProvider is YFinanceProvider
    provider = legacy.get_provider()
    assert isinstance(provider, YFinanceProvider)
    assert legacy.get_provider() is provider                 # cached default, like before
    assert isinstance(provider, legacy.DataProvider)         # isinstance checks keep working
    with pytest.raises(ValueError, match="Unknown data provider"):
        legacy.get_provider("polygon")


# ---- M10 additions: growth fields + earnings fetcher ---------------------------------

def test_yfinance_profile_growth_fields(monkeypatch):
    import app.intel.data.providers.yfinance_provider as mod

    class FakeTicker:
        def __init__(self, symbol): ...
        def get_info(self):
            return {"revenueGrowth": 0.18, "earningsGrowth": -0.05}

    monkeypatch.setattr(mod.yf, "Ticker", FakeTicker)
    profile = YFinanceProvider().fetch_profile("X")
    assert profile["revenue_growth_pct"] == pytest.approx(18.0)
    assert profile["earnings_growth_pct"] == pytest.approx(-5.0)


def test_yfinance_earnings_contract(monkeypatch):
    import app.intel.data.providers.yfinance_provider as mod

    # Offsets from NOW, never hardcoded dates — the upcoming/reported split is
    # decided against the wall clock, so a fixed date silently expires.
    def at_16(offset_days):
        return ((pd.Timestamp.now() + pd.Timedelta(days=offset_days)).normalize()
                + pd.Timedelta(hours=16))

    upcoming, beat, miss = at_16(30), at_16(-30), at_16(-120)
    idx = pd.DatetimeIndex([upcoming, beat, miss])
    frame = pd.DataFrame({"EPS Estimate": [1.0, 1.0, 1.0],
                          "Reported EPS": [np.nan, 1.05, 0.9],
                          "Surprise(%)": [np.nan, 5.0, -10.0]}, index=idx)

    class FakeTicker:
        def __init__(self, symbol): ...
        def get_earnings_dates(self, limit=12):
            return frame

    monkeypatch.setattr(mod.yf, "Ticker", FakeTicker)
    record = YFinanceProvider().fetch_earnings("X")
    assert record["next_report"] == upcoming.isoformat()
    assert [r["date"] for r in record["surprises"]] == \
        [beat.isoformat(), miss.isoformat()]                                # newest first
    assert [r["surprise_pct"] for r in record["surprises"]] == [5.0, -10.0]


def test_yfinance_earnings_failure_is_none(monkeypatch):
    import app.intel.data.providers.yfinance_provider as mod

    class FakeTicker:
        def __init__(self, symbol): ...
        def get_earnings_dates(self, limit=12):
            raise RuntimeError("boom")

    monkeypatch.setattr(mod.yf, "Ticker", FakeTicker)
    assert YFinanceProvider().fetch_earnings("X") is None


def test_earnings_capability_advertised_and_base_gated():
    assert Capability.EARNINGS in YFinanceProvider().capabilities()
    with pytest.raises(DataUnavailable, match="earnings"):
        MarketDataProvider().fetch_earnings("X")


# ---- M11 additions: insider filings + options chains ----------------------------------

def test_m11_capabilities_advertised_and_base_gated():
    assert Capability.OPTIONS_CHAIN in YFinanceProvider().capabilities()
    assert Capability.INSIDER in FinnhubProvider(api_key="k").capabilities()
    assert Capability.INSIDER not in FinnhubProvider(api_key="").capabilities()
    with pytest.raises(DataUnavailable, match="insider"):
        MarketDataProvider().fetch_insider("X")
    with pytest.raises(DataUnavailable, match="options"):
        MarketDataProvider().fetch_options_chain("X")


def test_finnhub_insider_normalizes_and_sorts(monkeypatch):
    import app.news_data as news_data

    raw = {"symbol": "X", "data": [
        {"transactionDate": "2026-06-01", "change": 1000, "transactionPrice": 10.0,
         "transactionCode": "P", "name": "CEO Jane"},
        {"transactionDate": "2026-07-01", "change": -500, "transactionPrice": 12.0,
         "transactionCode": "S", "name": "CFO Bob"},
        {"transactionDate": "2026-05-01", "change": None,                # junk row dropped
         "transactionCode": "P", "name": "Ghost"},
        {"transactionDate": "2026-05-02", "change": 200, "transactionPrice": None,
         "transactionCode": "A", "name": "Grant Guy"},                   # kept; engine filters codes
    ]}
    monkeypatch.setattr(news_data, "_get", lambda path, params: raw)

    record = FinnhubProvider(api_key="k").fetch_insider("X")
    dates = [t["date"] for t in record["transactions"]]
    assert dates == sorted(dates, reverse=True), "newest first"
    assert len(record["transactions"]) == 3                              # junk row dropped
    first = record["transactions"][0]
    assert first == {"date": "2026-07-01", "change": -500.0, "price": 12.0,
                     "code": "S", "name": "CFO Bob"}


def test_finnhub_insider_failure_is_none_quiet_is_empty(monkeypatch):
    import app.news_data as news_data

    monkeypatch.setattr(news_data, "_get", lambda path, params: None)
    assert FinnhubProvider(api_key="k").fetch_insider("X") is None       # retryable

    monkeypatch.setattr(news_data, "_get", lambda path, params: {"data": []})
    assert FinnhubProvider(api_key="k").fetch_insider("X") == \
        {"transactions": []}                                             # quiet IS data


def _fake_chain_ticker(expiries, calls_frame, puts_frame):
    class Chain:
        calls = calls_frame
        puts = puts_frame

    class FakeTicker:
        options = tuple(expiries)

        def __init__(self, symbol): ...

        def option_chain(self, expiry):
            FakeTicker.chosen = expiry
            return Chain()

    return FakeTicker


def test_yfinance_options_picks_first_expiry_past_min_dte(monkeypatch):
    import app.intel.data.providers.yfinance_provider as mod

    near = (pd.Timestamp.now() + pd.Timedelta(days=2)).date().isoformat()
    good = (pd.Timestamp.now() + pd.Timedelta(days=10)).date().isoformat()
    rows = pd.DataFrame({"strike": [100.0], "impliedVolatility": [0.3],
                         "openInterest": [50], "bid": [1.0], "ask": [1.2],
                         "volume": [10]})
    fake = _fake_chain_ticker([near, good], rows, rows)
    monkeypatch.setattr(mod.yf, "Ticker", fake)

    record = YFinanceProvider().fetch_options_chain("X")
    assert fake.chosen == good, "sub-week expiry must be skipped"
    assert record["expiry"] == good
    assert record["days_to_expiry"] >= YFinanceProvider.MIN_CHAIN_DTE_DAYS - 1
    assert record["calls"][0] == {"strike": 100.0, "iv": 0.3, "oi": 50.0,
                                  "bid": 1.0, "ask": 1.2, "volume": 10.0}


def test_yfinance_options_no_listings_or_failure_is_none(monkeypatch):
    import app.intel.data.providers.yfinance_provider as mod

    class NoOptions:
        options = ()
        def __init__(self, symbol): ...

    monkeypatch.setattr(mod.yf, "Ticker", NoOptions)
    assert YFinanceProvider().fetch_options_chain("X") is None

    class Exploding:
        options = ("2099-01-01",)
        def __init__(self, symbol): ...
        def option_chain(self, expiry):
            raise RuntimeError("boom")

    monkeypatch.setattr(mod.yf, "Ticker", Exploding)
    assert YFinanceProvider().fetch_options_chain("X") is None
