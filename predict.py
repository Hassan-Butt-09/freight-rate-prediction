"""Train on all labelled loads, then write both prediction files."""
import pandas as pd

from freight.data import DATA, clean, daily_market, load
from freight.model import RateModel


def main():
    train_raw, valid_raw = load("train_test.csv"), load("validation.csv")
    december = pd.read_csv(DATA / "december_chart_inputs.csv")

    # validation.csv supplies the market index for Nov-Dec. Only its features are used.
    daily = daily_market(train_raw, valid_raw)
    fill = train_raw.weight.abs().median()
    train, valid = clean(train_raw, daily, fill), clean(valid_raw, daily, fill)
    model = RateModel().fit(train)
    print(f"Fitted on {len(train):,} loads; noise {100 * model.sigma:.2f}%; "
          f"{(model.train_weight == 0).sum()} corrupted labels got zero weight")
    print(model.coef.round(4).to_string())

    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    rates = pd.Series(model.predict(valid).round(2), valid.load_id)
    template["predicted_rate"] = template.load_id.map(rates)
    template.to_csv("validation_predictions.csv", index=False)

    # The chart file has no market index, so each day uses that day's median from validation.csv.
    chart = december.assign(date=pd.to_datetime(december.date), market_index=float("nan"))
    chart = clean(chart, daily, fill)
    december["predicted_rate"] = model.predict(chart).round(2)
    december.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print(f"December chart: ${december.predicted_rate.min():.2f} to ${december.predicted_rate.max():.2f}")


if __name__ == "__main__":
    main()
