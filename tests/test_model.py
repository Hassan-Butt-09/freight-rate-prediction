import numpy as np
import pandas as pd
import pytest

from freight.data import clean, corrupted_label, daily_market, load, market_regimes
from freight.model import RateModel


@pytest.fixture(scope="module")
def raw():
    return load("train_test.csv")


@pytest.fixture(scope="module")
def fitted(raw):
    d = clean(raw, daily_market(raw), 31_000)
    return d, RateModel().fit(d)


def test_cleaning(raw):
    d = clean(raw, daily_market(raw), 31_000)
    assert (d.weight > 0).all() and d.market_index.notna().all() and len(d) == len(raw)


def test_regimes_start_where_the_market_jumps(raw):
    r = market_regimes(daily_market(raw, load("validation.csv")))
    assert [str(x.date()) for x in r.index[r.diff() == 1]] == ["2025-04-16", "2025-07-25", "2025-10-03"]


def test_quote_signal_is_ignored(fitted):
    d, m = fitted
    assert np.array_equal(m.predict(d), m.predict(d.assign(quote_signal=0.0)))


def test_corrupted_labels_get_no_weight(raw, fitted):
    assert (fitted[1].train_weight[corrupted_label(raw)] == 0).all()


def test_new_city_at_a_known_location_gets_a_similar_price(fitted):
    d = fitted[0]
    m = RateModel(lanes=False).fit(d)
    rows = d[d.pickup == "Dallas"].head(50)
    assert np.allclose(m.predict(rows.assign(pickup="Nowhere")), m.predict(rows), rtol=0.01)
