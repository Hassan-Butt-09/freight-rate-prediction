"""Forward-in-time backtest of the chosen model against simpler and more complex options.

Writes report/backtest.csv and report/unseen_cities.csv. Takes well under a minute.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from freight.data import clean, corrupted_label, daily_market, load
from freight.model import RateModel

# Each fold trains on everything before `start` and predicts the next two months, which is
# the same horizon as the real task. The last fold is the latest data.
FOLDS = {
    "May-Jun": ("2025-05-01", "2025-07-01"),
    "Jul-Aug": ("2025-07-01", "2025-09-01"),
    "Sep-Oct": ("2025-09-01", "2025-11-01"),
}
LGB = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_data_in_leaf=60, feature_fraction=0.8,
           bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=6, seed=1)


def score(actual, predicted, corrupted) -> dict:
    err = np.asarray(predicted) - np.asarray(actual)
    ape = np.abs(err) / np.asarray(actual)
    ok = ~np.asarray(corrupted)
    return {"mape": 100 * ape[ok].mean(), "mae": np.abs(err[ok]).mean(), "rmse": np.sqrt((err[ok] ** 2).mean()),
            "bias_pct": 100 * np.median(err[ok] / np.asarray(actual)[ok]),
            "mape_all": 100 * ape.mean(), "mae_all": np.abs(err).mean(), "rmse_all": np.sqrt((err**2).mean())}


def tree_features(d, quote=False, time=True):
    x = pd.DataFrame({
        "distance": d.distance, "weight": d.weight, "market": d.market_index, "regime": d.regime,
        "equipment": d.equipment.map({"Dry Van": 0, "Flatbed": 1, "Reefer": 2}),
        "plat": d.pickup_lat, "plon": d.pickup_lon, "dlat": d.delivery_lat, "dlon": d.delivery_lon,
        "quarter_end": (d.date.dt.month % 3 == 0) * 1, "weekday": d.date.dt.dayofweek})
    if time:
        x["day"], x["dom"] = (d.date - d.date.min()).dt.days + d.date.min().dayofyear, d.date.dt.day
    if quote:
        x["quote_signal"] = d.quote_signal
    return x


def lightgbm(train, test, quote=False):
    y = np.log(train.posted_rate / train.distance)
    m = lgb.train(LGB, lgb.Dataset(tree_features(train, quote), y), 500)
    return np.exp(m.predict(tree_features(test, quote))) * test.distance


def lookup(train, test):
    bins = np.r_[0, np.quantile(train.distance, np.arange(0.05, 1, 0.05)), np.inf]
    rpm = (train.posted_rate / train.distance).groupby([train.equipment, pd.cut(train.distance, bins, labels=False)]).median()
    key = pd.MultiIndex.from_arrays([test.equipment, pd.cut(test.distance, bins, labels=False)])
    return rpm.reindex(key).to_numpy() * test.distance


def additive(**options):
    return lambda train, test: RateModel(**options).fit(train).predict(test)


def additive_plus_trees(train, test):
    m = RateModel().fit(train)
    r = np.log(train.posted_rate / train.distance) - m.predict_log_rpm(train)
    g = lgb.train(LGB, lgb.Dataset(tree_features(train, time=False), r), 150)
    return m.predict(test) * np.exp(g.predict(tree_features(test, time=False)))


CANDIDATES = {
    "Lookup: median $/mile by equipment and distance": lookup,
    "LightGBM with quote_signal": lambda a, b: lightgbm(a, b, True),
    "LightGBM without quote_signal": lightgbm,
    "Additive, no trend / quarter-end / regimes": additive(trend=False, quarter_end=False, regimes=False),
    "Additive, no quarter-end": additive(quarter_end=False),
    "Additive, no regimes": additive(regimes=False),
    "Additive, no lane effect": additive(lanes=False),
    "Additive, full (chosen)": additive(),
    "Additive, full + LightGBM on residuals": additive_plus_trees,
}


def prepare(raw, train_mask):
    """The weight fill value comes from the training rows only."""
    return clean(raw, daily_market(raw), raw.weight[train_mask].abs().median())


def main():
    raw = load("train_test.csv")
    corrupted = corrupted_label(raw)
    rows = []

    random_test = pd.Series(np.random.default_rng(0).random(len(raw)) < 0.2, raw.index)
    splits = {"Random 20%": (~random_test, random_test)}
    for name, (start, end) in FOLDS.items():
        splits[name] = (raw.date < start, (raw.date >= start) & (raw.date < end))

    for split, (tr, te) in splits.items():
        d = prepare(raw, tr)
        for model, predict in CANDIDATES.items():
            rows.append({"model": model, "split": split, **score(d.posted_rate[te], predict(d[tr], d[te]), corrupted[te])})
    result = pd.DataFrame(rows)
    result.to_csv("report/backtest.csv", index=False, float_format="%.3f")
    print("MAPE %, valid labels")
    print(result.pivot(index="model", columns="split", values="mape").loc[list(CANDIDATES), list(splits)].round(2).to_string())
    print("\nChosen model, all metrics")
    print(result[result.model.str.contains("chosen")].drop(columns="model").round(2).to_string(index=False))

    # Eight cities appear only in validation.csv. Hide groups of eight training cities and price their loads.
    tr, te = splits["Sep-Oct"]
    d, rng, rows = prepare(raw, tr), np.random.default_rng(1), []
    groups = np.array_split(rng.permutation(d.pickup.unique()), 8)
    for hidden in groups:
        touch = d.pickup.isin(hidden) | d.delivery.isin(hidden)
        m, test = RateModel().fit(d[tr & ~touch]), d[te & touch & ~corrupted]
        full = RateModel().fit(d[tr])
        for label, p in {"City known": full.predict(test), "Hidden, inferred from neighbours": m.predict(test),
                         "Hidden, no city effect": m.predict(test, unseen=False)}.items():
            rows.append({"case": label, "ape": np.abs(p / test.posted_rate - 1).mean() * 100})
    cities = pd.DataFrame(rows).groupby("case", sort=False).ape.mean().rename("mape")
    cities.to_csv("report/unseen_cities.csv", float_format="%.3f")
    print("\nLoads touching a hidden city, MAPE %"), print(cities.round(2).to_string())


if __name__ == "__main__":
    main()
