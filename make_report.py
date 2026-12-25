"""Draw the data figures and assemble report/report.pdf. Run after validate.py, predict.py and score.py."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from freight.data import clean, corrupted_label, daily_market, load
from freight.model import RateModel, base_features

BLUE, INK, MUTED, GRID = "#257de0", "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": GRID, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def figure_quote(train, valid):
    fig, ax = plt.subplots(1, 4, figsize=(9.6, 2.7), gridspec_kw={"width_ratios": [1, 1, 1, 1.7]})
    ok = train[~corrupted_label(train)]
    for a, (month, name) in zip(ax, {1: "January: copy", 4: "April: mirrored", 8: "August: noise"}.items()):
        s = ok[ok.date.dt.month == month].sample(700, random_state=0)
        a.scatter(s.posted_rate / s.distance, s.quote_signal, s=5, color=BLUE, alpha=0.35, linewidths=0)
        a.set(title=name, xlabel="Actual rate per mile ($)", xlim=(1.4, 3.3), ylim=(0.9, 3.3))
        a.title.set_fontsize(9.5)
    ax[0].set_ylabel("quote_signal")
    both = pd.concat([train, valid])
    corr = both.groupby(both.date.dt.month)[["quote_signal", "distance"]].apply(
        lambda g: g.quote_signal.corr(g.distance, method="spearman"))
    ax[3].bar(range(12), corr, width=0.65, color=BLUE)
    ax[3].axhline(0, color=MUTED, lw=0.8)
    ax[3].axvspan(9.5, 11.5, color="#f0efec", zorder=0)
    ax[3].text(10.5, -0.6, "to predict", ha="center", color=MUTED, fontsize=8)
    ax[3].set_xticks(range(12), list("JFMAMJJASOND"))
    ax[3].set_title("Rank correlation with distance", fontsize=9.5)
    fig.tight_layout()
    fig.savefig("report/quote_signal.png", dpi=200)
    plt.close(fig)


def figure_time(train):
    """Daily price level after removing distance, weight, equipment, city and lane."""
    m = RateModel().fit(train)
    time_terms = ["market", "market_x_dist", "trend", "qe", "qe_ramp", "qe_flatbed", "qe_reefer",
                  "regime_1", "regime_2", "regime_3"]
    x = base_features(train)[time_terms]
    residual = np.log(train.posted_rate / train.distance) - m.predict_log_rpm(train) + x @ m.coef[time_terms]
    level = 100 * (np.exp(residual.groupby(train.date).median()) - 1)
    fig, a = plt.subplots(figsize=(9.6, 2.7))
    for q in (3, 6, 9):
        start = pd.Timestamp(2025, q, 1)
        a.axvspan(start, start + pd.offsets.MonthEnd(0), color="#f0efec", zorder=0)
        a.text(start + pd.DateOffset(days=15), level.max() + 0.7, "quarter-end", ha="center", color=MUTED, fontsize=8)
    a.plot(level.index, level, color=BLUE, lw=1.8)
    a.set_ylabel("Price level vs. base (%)")
    a.set_ylim(level.min() - 0.7, level.max() + 1.8)
    a.grid(axis="y", color=GRID, lw=0.7)
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout()
    fig.savefig("report/time_effect.png", dpi=200)
    plt.close(fig)


BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.5, leading=13, spaceAfter=6)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=4)
HEAD = ParagraphStyle("head", parent=BODY, fontName="Helvetica-Bold", fontSize=12.5, leading=16, spaceBefore=8, keepWithNext=1)
TITLE = ParagraphStyle("title", parent=HEAD, fontSize=17, leading=22, spaceAfter=8)
WIDTH = 6.9 * inch


def picture(path):
    w, h = ImageReader(path).getSize()
    return Image(path, WIDTH, WIDTH * h / w)


def table(frame, highlight):
    rows = [list(frame.columns)] + [[f"{v:.2f}" if isinstance(v, float) else v for v in row]
                                    for row in frame.itertuples(index=False)]
    line = 1 + [i for i, v in enumerate(frame.iloc[:, 0]) if highlight in v][0]
    return Table(rows, colWidths=[3.3 * inch] + [0.9 * inch] * 4, spaceAfter=8, style=TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8.5), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
        ("FONT", (0, line), (-1, line), "Helvetica-Bold", 8.5), ("BACKGROUND", (0, line), (-1, line), colors.HexColor("#e8f1fc")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))


def main():
    raw, valid = load("train_test.csv"), load("validation.csv")
    train = clean(raw, daily_market(raw, valid), raw.weight.abs().median())
    figure_quote(raw, valid)
    figure_time(train)

    bt = pd.read_csv("report/backtest.csv")
    cities = pd.read_csv("report/unseen_cities.csv").set_index("case").mape
    december = pd.read_csv("data/december_chart_inputs.csv").predicted_rate
    folds = ["May-Jun", "Jul-Aug", "Sep-Oct"]
    mape = bt.pivot(index="model", columns="split", values="mape").loc[bt.model.unique(), ["Random 20%", *folds]]
    chosen = bt[bt.model.str.contains("chosen")].set_index("split").loc[folds]
    leak = mape.loc["LightGBM with quote_signal"]
    best = mape.loc["Additive, full (chosen)"]

    story = []
    text = lambda t: story.append(Paragraph(t, BODY))
    bullet = lambda t: story.append(Paragraph(t, BULLET, bulletText="\u2022"))
    heading = lambda t: story.append(Paragraph(t, HEAD))

    story.append(Paragraph("Freight rate prediction: validation report", TITLE))
    text(f"The final model is a robust additive regression on log rate per mile. When trained on the past and tested on "
         f"the following two months, its mean absolute percentage error (MAPE) is {best[folds].min():.2f}% to "
         f"{best[folds].max():.2f}% on loads with a valid label, or about ${chosen.mae.min():.0f} to ${chosen.mae.max():.0f} per load. "
         f"About 1.4% of labels are corrupted and cannot be predicted; including them, MAPE is "
         f"{chosen.mape_all.min():.1f}% to {chosen.mape_all.max():.1f}%.")

    heading("Split and validation approach")
    text("The labelled data covers January to October 2025 and the loads to predict fall in November and December. "
         "The backtest copies that situation: train on everything before a cut-off, then predict the next two months. "
         "The cut-offs are 1 May, 1 July and 1 September. The first is 1 May so that every training set "
         "contains a quarter-end month.")
    text(f"A random split is misleading here. With quote_signal included, LightGBM scores {leak['Random 20%']:.2f}% on a random "
         f"20% but {leak[folds].min():.2f}% to {leak[folds].max():.2f}% on future months.")
    shown = mape.reset_index().rename(columns={"model": "MAPE %, valid labels"})
    story.append(table(shown, "chosen"))
    text("Fill values and model parameters are learned from the training side of each split. The model form and its few constants were chosen "
         "while looking at all three folds, so none is a fully untouched test set and the scores may be slightly optimistic.")
    text("The daily market index is used up to the date being priced, because validation.csv also provides it.")

    heading("Key findings and data-quality issues")
    bullet("quote_signal leaks the target. It nearly equals the actual rate per mile in January to March, June and September, is a "
           "mirror image of it in April, May, July and October, and is noise in August. In November and December it has no "
           "correlation with distance, just like August, so it carries no usable information. It was dropped.")
    story.append(picture("report/quote_signal.png"))
    bullet("Corrupted rates. 677 training labels (1.4%) are roughly 0.2 to 0.45 or 2.2 to 5.3 times the price of similar loads, "
           "with nothing in between. In the months where quote_signal copies the price, it agrees with the model on "
           "these rows, not with the label, so they are errors and not expensive loads. Robust fitting gives them zero weight.")
    bullet("Negative weights. About 0.6% of training rows and 1.2% of validation rows. Their absolute values have the normal range "
           "and price effect, so the sign was removed.")
    bullet("Missing values. Missing weights (300 training, 165 validation) take the training median. Missing market index "
           "(374 and 249) takes that day's median.")
    bullet(f"New cities. Eight cities, including Chicago and Charlotte, appear only in validation and touch 1,447 loads (12%). Their "
           f"effect is inferred from surrounding cities. Hiding training cities to test this gives {cities.iloc[1]:.2f}% error, "
           f"against {cities.iloc[2]:.2f}% with no city effect and {cities.iloc[0]:.2f}% when the city is known.")
    bullet("Time structure. Rates rise about 0.55% a month, follow the weekly market cycle, and climb about 4% through each "
           "quarter-end month before resetting on the 1st. Small level shifts on 16 April, 25 July and 3 October coincide with jumps in the market "
           "index, so they are detected from that feature without using labels.")
    story.append(picture("report/time_effect.png"))

    heading("Chosen model")
    text("The model predicts log rate per mile from distance, weight, equipment, market index, time trend, quarter-end "
         "ramp, market regime, city and lane. Lane effects are shrunk towards zero when a lane has few loads.")
    bullet("It extrapolates. December lies outside the training dates, and tree models cannot extend a trend.")
    bullet("It is close to the noise. LightGBM fitted on its residuals no longer improves the forward folds.")
    bullet("It is easy to check. Each term has a readable coefficient, and the table shows what removing it costs.")

    heading("December 2025 prediction")
    story.append(picture("scorer_results/candidate_december.png"))
    text(f"The Lexington to Fort Wayne rate goes from ${december.iloc[0]:.0f} on 1 December to ${december.iloc[-1]:.0f} on 31 December. "
         "The weekly wave comes from the market index, which peaks on Thursdays. The rise comes mostly from the quarter-end "
         "ramp seen in March, June and September. The chart file has no market index, so each day uses the median "
         "index of that day's loads in validation.csv.")

    heading("Limitations")
    bullet("There is no earlier December in the data, so any holiday effect is unknown and not modelled.")
    bullet("The model assumes the level seen since 3 October continues. In the backtest, median bias stayed within 0.4%.")
    bullet("If the validation labels contain similar corrupted rates, RMSE will be dominated by them "
           f"(about ${chosen.rmse_all.mean():.0f} against ${chosen.rmse.mean():.0f} on valid labels).")
    SimpleDocTemplate("report/report.pdf", pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                      topMargin=0.5 * inch, bottomMargin=0.5 * inch, title="Freight rate prediction").build(story)


if __name__ == "__main__":
    main()
