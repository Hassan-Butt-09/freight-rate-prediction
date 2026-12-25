"""Robust additive model for log(rate per mile).

log(rate / mile) = distance curve + weight curve + equipment + market index (x distance) + time trend
                   + quarter-end ramp + market regime + pickup city + delivery city + lane

`quote_signal` is deliberately not used: see the report.
"""
import numpy as np
import pandas as pd

START = pd.Timestamp("2025-01-01")
CITY_PENALTY = 3.0      # ridge strength on city effects
REGIME_PENALTY = 3.0    # ridge strength on regime effects
LANE_SHRINKAGE = 2.0    # noise variance / lane variance, about 0.0146^2 / 0.0099^2
WEIGHT_KNOTS = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5)  # in 10,000 lb
TUKEY_C = 6.0           # rows further than 6 robust sigmas get zero weight
CITY_RANGE_MILES = 500  # length scale used to infer the effect of a city never seen in training
CITY_NOISE = 0.05


def base_features(d: pd.DataFrame, regimes: bool = True, quarter_end: bool = True, trend: bool = True) -> pd.DataFrame:
    log_dist = np.log(d.distance) - 7
    weight = d.weight / 10_000
    flatbed = (d.equipment == "Flatbed").astype(float)
    reefer = (d.equipment == "Reefer").astype(float)
    x = {
        "const": pd.Series(1.0, d.index),
        "dist": log_dist, "dist2": log_dist**2, "dist3": log_dist**3, "inv_dist": 100 / d.distance,
        "weight": weight, **{f"weight_{k}": (weight - k).clip(lower=0) for k in WEIGHT_KNOTS},
        "flatbed": flatbed, "reefer": reefer,
        "market": d.market_index - 1, "market_x_dist": (d.market_index - 1) * log_dist,
    }
    if trend:
        x["trend"] = (d.date - START).dt.days / 365
    if quarter_end:
        # Rates climb through Mar/Jun/Sep and reset on the 1st. December is also a quarter-end month.
        q = (d.date.dt.month % 3 == 0).astype(float)
        x["qe"] = q
        x["qe_ramp"] = q * (d.date.dt.day - 1) / (d.date.dt.days_in_month - 1)
        x["qe_flatbed"] = q * flatbed
        x["qe_reefer"] = q * reefer
    if regimes:
        for k in range(1, 4):
            x[f"regime_{k}"] = (d.regime == k).astype(float)
    return pd.DataFrame(x)


class RateModel:
    def __init__(self, lanes: bool = True, **options):
        self.lanes = lanes
        self.options = options

    def _design(self, d: pd.DataFrame) -> np.ndarray:
        one_hot = [(d[c].to_numpy()[:, None] == self.cities[None, :]).astype(float) for c in ("pickup", "delivery")]
        return np.hstack([base_features(d, **self.options).to_numpy(), *one_hot])

    def fit(self, d: pd.DataFrame) -> "RateModel":
        ends = pd.concat([
            d[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
            d[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        ]).drop_duplicates("city").sort_values("city")
        self.cities = ends.city.to_numpy(dtype=object)
        self.xy = _miles(ends.lat, ends.lon)

        names = list(base_features(d.head(1), **self.options).columns)
        penalty = [REGIME_PENALTY if n.startswith("regime_") else 1e-4 for n in names]
        penalty = np.diag(penalty + [CITY_PENALTY] * (2 * len(self.cities)))
        X, y = self._design(d), np.log(d.posted_rate / d.distance).to_numpy()

        # Iteratively reweighted ridge with Tukey's biweight: corrupted labels end at weight 0.
        w = np.ones(len(y))
        for _ in range(12):
            Xw = X * w[:, None]
            beta = np.linalg.solve(Xw.T @ X + penalty, Xw.T @ y)
            residual = y - X @ beta
            self.sigma = 1.4826 * np.median(np.abs(residual))
            w = (1 - np.clip(np.abs(residual) / (TUKEY_C * self.sigma), 0, 1) ** 2) ** 2
        self.train_weight = w
        self.beta = beta
        self.coef = pd.Series(beta[: len(names)], names)
        effects = beta[len(names):].reshape(2, -1)
        self.city_effect = dict(zip(("pickup", "delivery"), effects))

        # What is left within a lane, shrunk towards zero when the lane has few loads.
        g = pd.DataFrame({"wr": w * residual, "w": w}, d.index).groupby([d.pickup, d.delivery]).sum()
        self.lane_effect = (g.wr / (g.w + LANE_SHRINKAGE)).to_dict() if self.lanes else {}
        return self

    def _unseen_city(self, side: str, lat, lon) -> np.ndarray:
        """Kriging: infer a new city's effect from the effects of cities around it."""
        effect = self.city_effect[side]
        K = np.exp(-_dist(self.xy, self.xy) / CITY_RANGE_MILES) + CITY_NOISE * np.eye(len(effect))
        k = np.exp(-_dist(_miles(lat, lon), self.xy) / CITY_RANGE_MILES)
        return effect.mean() + k @ np.linalg.solve(K, effect - effect.mean())

    def predict_log_rpm(self, d: pd.DataFrame, unseen: bool = True) -> np.ndarray:
        out = self._design(d) @ self.beta
        for side in ("pickup", "delivery"):
            new = ~d[side].isin(self.cities).to_numpy()
            if unseen and new.any():
                out[new] += self._unseen_city(side, d.loc[new, f"{side}_lat"], d.loc[new, f"{side}_lon"])
        return out + np.array([self.lane_effect.get(lane, 0.0) for lane in zip(d.pickup, d.delivery)])

    def predict(self, d: pd.DataFrame, **kw) -> np.ndarray:
        return np.exp(self.predict_log_rpm(d, **kw)) * d.distance.to_numpy()


def _miles(lat, lon) -> np.ndarray:
    return np.c_[np.asarray(lat) * 69.0, np.asarray(lon) * 69.0 * np.cos(np.radians(35))]


def _dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[:, None] - b[None], axis=2)
