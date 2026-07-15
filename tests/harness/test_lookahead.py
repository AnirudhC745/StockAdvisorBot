"""Self-test: the gate must catch deliberate leaks and pass causal math.
If this file fails, no other engine test can be trusted."""

import pandas as pd
import pytest

from tests.harness.lookahead import assert_no_lookahead


def test_causal_rolling_mean_passes(synthetic_bars):
    bars = synthetic_bars(200)
    assert_no_lookahead(lambda b: b["Close"].rolling(20).mean(), bars)


def test_causal_multi_column_frame_passes(synthetic_bars):
    bars = synthetic_bars(200)

    def compute(b: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "sma20": b["Close"].rolling(20).mean(),
            "ret5": b["Close"].pct_change(5),
        })

    assert_no_lookahead(compute, bars)


def test_causal_ewm_passes(synthetic_bars):
    # EWM(adjust=False) is recursive from the series START, which is exactly
    # why the harness only right-truncates: this must pass.
    bars = synthetic_bars(200)
    assert_no_lookahead(lambda b: b["Close"].ewm(span=21, adjust=False).mean(), bars)


def test_full_sample_statistic_is_caught(synthetic_bars):
    bars = synthetic_bars(200)
    with pytest.raises(AssertionError, match="LOOK-AHEAD"):
        # Classic leak: normalizing by the full-sample mean.
        assert_no_lookahead(lambda b: b["Close"] - b["Close"].mean(), bars)


def test_negative_shift_is_caught(synthetic_bars):
    bars = synthetic_bars(200)
    with pytest.raises(AssertionError, match="LOOK-AHEAD"):
        assert_no_lookahead(lambda b: b["Close"].shift(-1), bars)


def test_misaligned_output_is_rejected(synthetic_bars):
    bars = synthetic_bars(200)
    with pytest.raises(AssertionError, match="align 1:1"):
        assert_no_lookahead(lambda b: b["Close"].rolling(20).mean().dropna(), bars)
