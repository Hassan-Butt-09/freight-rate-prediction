# Freight rate prediction

Predicts `posted_rate` for 12,000 November–December 2025 loads from January–October 2025 history.

| Forward test | Train on | MAPE, valid labels |
|---|---|---|
| May–Jun | Jan–Apr | 1.27% |
| Jul–Aug | Jan–Jun | 1.23% |
| Sep–Oct | Jan–Aug | 1.33% |

About 1.4% of the labels are corrupted. Including them, MAPE is 3.5–3.9%. See `report/report.pdf`.

## Run

Python 3.10 or newer. Every step takes under a minute.

```bash
python -m pip install -r requirements.txt
python validate.py      # backtest: report/backtest.csv, report/unseen_cities.csv
python predict.py       # writes validation_predictions.csv and fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python make_report.py   # figures and report/report.pdf
python -m pytest -q
```

## Files

- `freight/data.py`: cleaning and market level-shift detection
- `freight/model.py`: robust additive model with city and lane effects
- `validate.py`: forward-in-time comparison with LightGBM and ablations
- `predict.py`: final fit and both prediction files
- `score.py`: Spotter's scorer, unchanged

`quote_signal` is intentionally unused because it leaks the target in training and is noise in the prediction months.
