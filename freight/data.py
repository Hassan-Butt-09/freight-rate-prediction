"""Loading and cleaning. Every rule here is applied identically to train and validation."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

# A week-over-week move in the daily market index larger than this is a level shift.
# Ordinary moves stay below about 0.03; the three shifts in 2025 are all above 0.10.
SHIFT_THRESHOLD = 0.05


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"])


def daily_market(*frames: pd.DataFrame) -> pd.Series:
    """Median market index per calendar day. Uses features only, never the target."""
    return pd.concat([f[["date", "market_index"]] for f in frames]).groupby("date").market_index.median()


def market_regimes(daily: pd.Series) -> pd.Series:
    """Number the periods between level shifts of the market index: 0, 1, 2, ...

    The index has a strong weekly cycle, so each day is compared with the same weekday
    one week earlier. A shift stays visible for seven days; only its first day counts.
    """
    jump = daily.diff(7).abs() > SHIFT_THRESHOLD
    recently = jump.shift(1, fill_value=False).rolling(7, min_periods=1).max().astype(bool)
    return (jump & ~recently).cumsum()


def clean(frame: pd.DataFrame, daily: pd.Series, weight_fill: float) -> pd.DataFrame:
    out = frame.copy()
    # Negative weights are sign errors: |weight| has the normal range and the normal price effect.
    out["weight"] = out.weight.abs().fillna(weight_fill)
    out["market_index"] = out.market_index.fillna(out.date.map(daily))
    out["regime"] = out.date.map(market_regimes(daily)).astype(int)
    return out


def corrupted_label(frame: pd.DataFrame) -> pd.Series:
    """Flag impossible rates, for *reporting* only (training handles them by robust weighting).

    Rate per mile is compared with the median of similar loads. The ratio distribution has
    an empty gap on both sides (0.5-0.7 and 1.3-2.0), so the cut-offs are not sensitive.
    """
    rpm = frame.posted_rate / frame.distance
    peers = [frame.equipment, pd.qcut(frame.distance, 20)]
    ratio = rpm / rpm.groupby(peers, observed=True).transform("median")
    return ~ratio.between(0.6, 1.7)
