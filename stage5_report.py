"""Build the course report from the measured preprocessing and test results."""

from pathlib import Path
from xml.sax.saxutils import escape

from matplotlib import get_data_path
import pandas as pd
from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
W, H = A4
M = 46
WIDTH = W - 2 * M

NAVY = HexColor("#142B3A")
TEAL = HexColor("#176C67")
MUTED = HexColor("#4E6570")
LINE = HexColor("#D8E2E3")
PALE = HexColor("#F1F7F6")
WHITE = white

for kind, suffix in (("Sans", ""), ("Bold", "-Bold")):
    font = Path(get_data_path()) / "fonts" / "ttf" / f"DejaVuSans{suffix}.ttf"
    pdfmetrics.registerFont(TTFont(kind, str(font)))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Bold")

STYLES = {
    "body": ParagraphStyle("body", fontName="Sans", fontSize=9.5, leading=14.5, textColor=NAVY),
    "small": ParagraphStyle("small", fontName="Sans", fontSize=8.2, leading=12, textColor=MUTED),
    "subtitle": ParagraphStyle("subtitle", fontName="Sans", fontSize=12.2, leading=19, textColor=NAVY),
    "title": ParagraphStyle("title", fontName="Bold", fontSize=29, leading=36, textColor=NAVY),
    "cover": ParagraphStyle("cover", fontName="Bold", fontSize=37, leading=45, textColor=NAVY),
    "section": ParagraphStyle("section", fontName="Bold", fontSize=12, leading=17, textColor=TEAL),
    "cell": ParagraphStyle("cell", fontName="Sans", fontSize=8.15, leading=11.1, textColor=NAVY, alignment=TA_LEFT),
    "th": ParagraphStyle("th", fontName="Bold", fontSize=7.95, leading=10.5, textColor=WHITE, alignment=TA_LEFT),
}

CHECKPOINTS = ("T25", "T50", "Final-10", "Final")
CHECKPOINT_NAMES = {"T25": "Cycle 25", "T50": "Cycle 50", "Final-10": "Final − 10", "Final": "Final"}
FAMILIES = ("Ridge regression", "Histogram gradient boosting")
HORIZONS = (20, 30)


class Report:
    def __init__(self):
        self.pdf = Canvas(str(ROOT / "report.pdf"), pagesize=A4)
        self.pdf.setTitle("Regime-aware Predictive Maintenance for Aircraft Engines")
        self.pdf.setAuthor("BITS F464 aircraft predictive-maintenance project")
        self.pdf.setSubject("BITS F464 Machine Learning course project on NASA C-MAPSS")
        self.y = H - 64
        self.page = 0

    def start(self, label, title=None):
        self.page += 1
        self.pdf.setFillColor(TEAL)
        self.pdf.rect(M, H - 45, 25, 3, fill=True, stroke=False)
        self.pdf.setFont("Bold", 8.3)
        self.pdf.drawString(M + 34, H - 47, label.upper())
        self.pdf.setStrokeColor(LINE)
        self.pdf.line(M, 43, W - M, 43)
        self.pdf.setFillColor(MUTED)
        self.pdf.setFont("Sans", 7.4)
        self.pdf.drawString(M, 28, "BITS F464  /  NASA C-MAPSS")
        self.pdf.drawRightString(W - M, 28, f"{self.page:02d}")
        self.y = H - 68
        if title:
            self.p(title, "title", after=12)

    def p(self, content, style="body", after=8):
        item = Paragraph(content, STYLES[style])
        _, height = item.wrap(WIDTH, H)
        item.drawOn(self.pdf, M, self.y - height)
        self.y -= height + after

    def heading(self, content):
        self.y -= 3
        self.p(content, "section", after=6)

    def table(self, headers, rows, widths, pad=5):
        cells = [[Paragraph(escape(str(value)), STYLES["th"]) for value in headers]]
        cells += [[Paragraph(escape(str(value)), STYLES["cell"]) for value in row] for row in rows]
        widths = [WIDTH * value / sum(widths) for value in widths]
        table = Table(cells, colWidths=widths, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), TEAL),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, WHITE]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), pad),
            ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("LINEBELOW", (0, -1), (-1, -1), 0.5, LINE),
        ]))
        _, height = table.wrap(WIDTH, H)
        table.drawOn(self.pdf, M, self.y - height)
        self.y -= height + 8

    def image(self, path, max_height, caption):
        fig = path if isinstance(path, ImageReader) else ImageReader(str(path))
        wide, tall = fig.getSize()
        factor = min(WIDTH / wide, max_height / tall)
        dw, dh = wide * factor, tall * factor
        self.pdf.drawImage(fig, M + (WIDTH - dw) / 2, self.y - dh, dw, dh, mask="auto")
        self.y -= dh + 4
        self.p(caption, "small", after=8)

    def cards(self, items):
        gap = 9
        height = 65
        wide = (WIDTH - gap * (len(items) - 1)) / len(items)
        self.pdf.setFillColor(PALE)
        for index, (number, label) in enumerate(items):
            x = M + index * (wide + gap)
            self.pdf.setFillColor(PALE)
            self.pdf.roundRect(x, self.y - height, wide, height, 6, fill=True, stroke=False)
            self.pdf.setFillColor(TEAL)
            self.pdf.setFont("Bold", 20)
            self.pdf.drawString(x + 11, self.y - 29, number)
            item = Paragraph(label, STYLES["small"])
            _, h = item.wrap(wide - 21, 50)
            item.drawOn(self.pdf, x + 11, self.y - 35 - h)
        self.y -= height + 16

    def close_page(self):
        if self.y < 52:
            raise ValueError(f"Page {self.page} overflows the content area by {52 - self.y:.1f} points")
        self.pdf.showPage()

    def save(self):
        self.pdf.save()


def read(folder, name):
    return pd.read_csv(RESULTS / folder / f"{name}.csv")


def n(value):
    return f"{int(value):,}"


def num(value, digits=1):
    return f"{value:.{digits}f}" if pd.notna(value) else "—"


def pct(value):
    return f"{value:.1%}" if pd.notna(value) else "—"


def chosen(frame, field="selected"):
    return frame.loc[frame[field].astype(str).str.lower().isin(("true", "1"))]


def regression_errors(prediction):
    delta = prediction["predicted_rul"] - prediction["actual_rul"]
    return (delta.abs().mean(), (delta.pow(2).mean()) ** 0.5, delta.mean())


def warning_counts(actual, predicted):
    actual, predicted = actual.astype(bool), predicted.astype(bool)
    tp = (actual & predicted).sum()
    fn = (actual & ~predicted).sum()
    fp = (~actual & predicted).sum()
    tn = (~actual & ~predicted).sum()
    return tn, fp, fn, tp


def previous_vs_new(forecasts):
    old = pd.read_csv(ROOT / "data/previous_endpoint_predictions.csv")
    new = forecasts.loc[forecasts.checkpoint.eq("Final")].merge(
        old, on=["subset", "engine_id", "cycle"], validate="one_to_one", suffixes=("_new", "_old")
    )
    if len(new) != len(old) or len(new) != forecasts.checkpoint.eq("Final").sum():
        raise ValueError("The previous and current forecasts must refer to identical final checkpoints.")
    return new


def warning_matrix(row):
    return f"[[{int(row.cost_tn)}, {int(row.cost_fp)}], [{int(row.cost_fn)}, {int(row.cost_tp)}]]"


def method_cover(report, forecast, matched):
    final = forecast.loc[forecast.checkpoint.eq("Final")]
    mae, _, _ = regression_errors(final)
    _, fp, fn, tp = warning_counts(final.actual_risk_30, final.predicted_risk_30)
    report.start("BITS F464  /  Machine Learning")
    report.y -= 21
    report.p("Regime-aware<br/>Predictive Maintenance", "cover", after=10)
    report.p("Aircraft engine remaining useful life and near-failure warnings on NASA C-MAPSS.", "subtitle", after=20)
    report.cards([
        (n(len(final)), "Official test engines"),
        (num(mae), "Final RUL mean absolute error, cycles"),
        (pct(tp / (tp + fn)), "Final recall for the under-30 warning"),
    ])
    report.heading("Results at a glance")
    critical = matched.loc[matched.actual_rul.le(30)]
    old_error = (matched.predicted_rul_old - matched.actual_rul).abs().mean()
    new_critical = (critical.predicted_rul_new - critical.actual_rul).abs().mean()
    old_critical = (critical.predicted_rul_old - critical.actual_rul).abs().mean()
    report.p(
        f"Across the same test engines, average RUL error went from <b>{old_error:.1f} to {mae:.1f} cycles</b>. "
        f"For engines with 30 cycles or fewer left, it went from {old_critical:.1f} to {new_critical:.1f} cycles. "
        f"The under-30 classifier caught <b>{tp} of {tp + fn}</b> at-risk engines and raised {fp} false alarms."
    )
    report.heading("Where to find the experiment")
    report.table(
        ["Part of the workflow", "What the report shows"],
        [("Operating regimes and PCA", "Three operating settings, sensor scaling, and ranked sensor inputs"),
         ("Causal prediction", "Input windows and four observable test checkpoints"),
         ("RUL comparison", "Ridge versus gradient boosting in each regime"),
         ("Warning comparison", "Decision tree, AdaBoost, logistic regression, and the two selected cost matrices"),
         ("Evaluation", "Test trajectory examples and comparison with the previous run")],
        [33, 67],
        pad=7,
    )
    report.close_page()


def regime_page(report, prep, sensors):
    report.start("Data and feature preparation", "Operating regimes and sensors")
    report.p(
        "Each row is one simulated engine cycle. We fit k-means with six centers using the three standardized "
        "operating settings. K-means assigns each row to its closest center. We named the centers C1 to C6 "
        "in order of increasing Setting 1. We fitted the centers on training engines within each fold and "
        "assigned each validation or test cycle using those centers."
    )
    report.heading("Which sensors enter the model?")
    report.p(
        "Within each regime, we removed near-constant sensors for PCA and z-scaled each remaining sensor "
        "by subtracting its regime’s training mean and dividing by its regime’s standard deviation. PCA "
        "finds weighted combinations of sensors. We retained the smallest number of components whose "
        "cumulative explained variance reached 95% within that regime."
    )
    report.p(
        "To rank physical sensors, we squared each sensor’s coefficient in each retained component, "
        "multiplied it by that component’s explained variance share, and added across retained components. "
        "We normalized these scores to sum to 100% and took the ranked sensors up to 95% cumulative share. "
        "This percentage describes how the retained variance is attributed across sensors."
    )
    eligible = sensors.loc[sensors.pca_eligible].groupby("regime").size()
    first = sensors.loc[sensors["rank"].eq(1)].set_index("regime")["sensor"]
    report.table(
        ["Regime", "Setting 1 center", "Training cycles", "Eligible sensors", "PCs for 95%", "Selected sensors", "Top sensor"],
        [(r.regime, num(r.center_op_1, 2), n(r.fit_cycles), n(eligible[r.regime]), n(r.retained_pc_count),
          n(r.selected_sensor_count), first[r.regime].replace("_", "") ) for r in prep.itertuples()],
        [12, 16, 16, 15, 12, 16, 13],
        pad=4,
    )
    report.p(
        "On the full training fit, reaching 95% of attributed importance took every varying sensor in each "
        "regime. The sensor inputs therefore retained 16–17 of 21 channels. The 9–10 PCs explain and rank "
        "the sensor variation. The predictors receive windowed physical sensor readings."
    )
    report.image(
        RESULTS / "analysis/pca_sensor_importance.png", 187,
        "Figure 1. Columns are sensors and rows are regimes. Each cell shows a sensor’s share of the "
        "attributed variance. Outlines indicate selected sensors. The CSV gives the full coefficients and ranks.",
    )
    report.close_page()


def time_page(report, forecast):
    report.start("Time series and validation", "Predicting at multiple cycles")
    report.p(
        "<b>W is the maximum number of previous operating cycles.</b> At cycle 100 with W = 5, the input "
        "contains the readings at cycles 95 to 100. At cycle T, the input uses min(T − 1, W) actual past cycles "
        "plus the current cycle. An unavailable slot is filled with zero in standardized units."
    )
    report.p(
        "The current operating regime supplies the sensor list for the entire window. For example, if the "
        "engine is in C4 at cycle 100, we keep the C4 sensor list for every cycle in that window. If cycle 98 "
        "was in C2, we scale those readings using the C2 mean and standard deviation. This keeps the same "
        "physical sensors across the window and accounts for the setting under which each reading was taken."
    )
    report.heading("How we evaluated new engines")
    report.p(
        "In three-fold cross-validation, each training engine belongs to one validation fold. We fit regime "
        "centers, scaling, and PCA using the other engines. We sampled cycles 1, 6, 11 and so on plus the last "
        "cycle of each training trajectory. Every input window can use all recorded earlier cycles, including "
        "those between sampled rows. The chosen settings were refitted on the official training partition."
    )
    checkpoint_rows = []
    for checkpoint in CHECKPOINTS:
        z = forecast.loc[forecast.checkpoint.eq(checkpoint)]
        checkpoint_rows.append((CHECKPOINT_NAMES[checkpoint], n(len(z)), n(z.actual_risk_20.sum()), n(z.actual_risk_30.sum())))
    report.table(
        ["Test checkpoint", "Available engines", "True RUL < 20", "True RUL < 30"],
        checkpoint_rows, [32, 25, 22, 21],
    )
    report.p(
        "An earlier test RUL equals NASA’s official final-checkpoint RUL plus the number of cycles between "
        "the two observations. Final − 10 is a retrospective checkpoint ten cycles before each engine’s "
        "own last observed cycle. The predictors used only readings available by that prediction cycle."
    )
    report.p(
        "All available rows contribute to the checkpoint tables. The archive also includes a common-cohort "
        "comparison restricted to engines present at all four checkpoints. Cycle 25 and cycle 50 have zero "
        "true at-risk examples, so warning recall is undefined at those two times."
    )
    report.close_page()


def rul_page(report, rul_cv, predictions):
    report.start("Remaining useful life", "Ridge versus boosted trees")
    report.p(
        "We fitted a separate RUL model for each current regime. Ridge regression uses a weighted sum of "
        "the sensor readings and penalizes large squared coefficients. Its L2 penalty α controls the amount "
        "of shrinkage. Histogram gradient boosting combines small regression trees that successively reduce "
        "the errors left by earlier trees."
    )
    report.p(
        "Both families tried W = 5, 10, 15, and 20. Ridge tried nine penalties from 0.1 to 25,000. Boosting "
        "tried trees with at most 7 or 15 leaves and used 60 rounds. For each regime, the smallest grouped "
        "validation RMSE selected the window, settings, and family. RMSE is the square root of the average "
        "squared error and gives larger misses more influence."
    )
    best = chosen(rul_cv)
    family_best = chosen(rul_cv, "family_selected")
    table = []
    for r in best.itertuples():
        ridge = family_best.loc[family_best.regime.eq(r.regime) & family_best.model.eq(FAMILIES[0])].iloc[0]
        boost = family_best.loc[family_best.regime.eq(r.regime) & family_best.model.eq(FAMILIES[1])].iloc[0]
        table.append((r.regime, r.window, "Ridge" if r.model == FAMILIES[0] else "Boosting",
                      n(boost.max_leaf_nodes), f"{ridge.alpha:g}", num(ridge.cv_rmse, 2), num(boost.cv_rmse, 2)))
    report.table(["Regime", "Winning W", "CV winner", "Boosting leaves", "Ridge α", "Ridge CV RMSE", "Boosting CV RMSE"],
                 table, [11, 12, 14, 14, 13, 17, 19], pad=4)
    report.heading("Official test error at each checkpoint")
    tests = []
    for checkpoint in CHECKPOINTS:
        current = predictions.loc[predictions.checkpoint.eq(checkpoint)]
        a = regression_errors(current.loc[current.model.eq(FAMILIES[0])])
        b = regression_errors(current.loc[current.model.eq(FAMILIES[1])])
        tests.append((CHECKPOINT_NAMES[checkpoint], n(len(current) // 2), num(a[0]), num(b[0]), num(a[1]), num(b[1])))
    report.table(["Checkpoint", "Engines", "Ridge MAE", "Boosting MAE", "Ridge RMSE", "Boosting RMSE"],
                 tests, [18, 12, 17, 18, 17, 18], pad=4)
    report.p(
        "MAE is the average absolute difference between predicted and true RUL. All errors above use cycles. "
        "The full tables include signed error, R², health stage, and scores by subset and operating regime.",
        "small",
    )
    report.image(
        RESULTS / "rul/checkpoint_errors.png", 152,
        "Figure 2. The x-axis is the test checkpoint and the y-axis is mean absolute RUL error in cycles. "
        "Each series uses the settings selected for its family in each regime.",
    )
    report.close_page()


def warning_methods_page(report, candidates):
    report.start("Binary warning models", "How the cost matrix is used")
    report.p(
        "We trained decision trees, AdaBoost, and logistic regression for both <b>RUL &lt; 20</b> and "
        "<b>RUL &lt; 30</b>. A tree splits examples into small groups. AdaBoost combines small trees and "
        "focuses later rounds on harder examples. Logistic regression estimates risk from a weighted sum "
        "of the features. Each candidate fits a classifier for each current regime. The six classifiers "
        "share one candidate setting, window, and decision matrix per horizon. We tested four lag widths, "
        "tree depths of 5 or 8, AdaBoost with 12 or 24 stumps, and logistic C of 0.1 or 1. "
        "A stump is a one-split tree. Smaller C penalizes logistic coefficients more strongly."
    )
    report.heading("Rows are actual status. Columns are the warning decision.")
    report.table(
        ["Actual status", "Predict clear", "Predict warning"],
        [("Outside horizon", "TN cost = 0", "FP cost = 1"),
         ("Inside horizon", "FN cost = 1, 3, 5, or 10", "TP cost = 0, −1, or −3")],
        [28, 36, 36],
        pad=5,
    )
    report.p(
        "TN is a correct clear, FP a false alarm, FN a missed at-risk engine, and TP a correct warning. "
        "A negative TP cost gives a reward for a correct warning. Every combination of FN cost and TP "
        "reward defines a candidate matrix. The base classifiers fit without class weighting."
    )
    report.p(
        "For an estimated risk p, the matrix gives an expected cost for each action. A warning is issued "
        "when it has the lower expected cost. With the entries above, the cutoff is "
        "<b>1 / [1 + FN cost + TP reward]</b>. For example, FN cost 5 and TP reward 3 give a cutoff of "
        "1/9, about 11.1%. The probability estimates come from the fitted classifier."
    )
    report.p(
        "We fit each family and window on the training side of every fold and applied every candidate "
        "matrix to its validation scores. We compared all candidates under one common evaluation cost "
        "of 5 per miss and 1 per false alarm, divided by the number of rows. Recall broke cost ties. "
        "This kept the selection score comparable as the candidate decision matrix changed."
    )
    winners = chosen(candidates).sort_values("horizon")
    report.table(
        ["Horizon", "CV-selected family", "W", "Chosen matrix", "Risk cutoff", "CV cost"],
        [(n(r.horizon), r.model, n(r.window), warning_matrix(r), pct(r.threshold), num(r.cv_loss, 3))
         for r in winners.itertuples()],
        [13, 28, 8, 27, 12, 12],
        pad=5,
    )
    report.p(
        "The reported matrices use the same orientation as the table above. One common cutoff can result "
        "from different matrices if their total penalty for missing a correct alert is the same.",
        "small",
    )
    report.close_page()


def warning_results_page(report, metrics):
    report.start("Warning performance", "Accuracy and recall trade-offs")
    report.p(
        "Accuracy is the share of all decisions that were correct. Recall is the share of at-risk engines "
        "that received a warning. Recall answers the question about missed warnings directly. Precision is "
        "the share of warnings that were correct, so it helps describe the cost of generating extra alerts."
    )
    report.image(
        RESULTS / "warnings/reward_tradeoff.png", 230,
        "Figure 3. The x-axis is the reward for a correct warning divided by the cost of a missed warning. "
        "The upper panels show grouped validation accuracy and the lower panels show recall. Each point is one "
        "matrix. Each line fixes the missed-warning cost, and rings mark the selected matrices. Model settings and W "
        "are fixed within each horizon. The CSV gives the exact scores and costs.",
    )
    report.p(
        "For the under-20 model with FN cost 1 fixed, raising the TP reward from 0 to 3 moved the "
        "cutoff from 50% to 20%. Validation recall rose from 85.6% to 94.0% and accuracy fell from 97.3% to 96.8%. "
        "The chart separates FN costs because the same reward-to-cost ratio can produce different cutoffs.",
        "small",
    )
    report.heading("Each model family on the final test checkpoints")
    final = metrics.loc[metrics.checkpoint.eq("Final")].sort_values(["horizon", "model"])
    report.table(
        ["Horizon", "Family", "Winner", "Accuracy", "Recall", "Precision", "False alarms", "Misses"],
        [(r.horizon, r.model, "Yes" if int(r.selected) else "", pct(r.test_accuracy), pct(r.test_recall),
          pct(r.test_precision), n(r.test_fp), n(r.test_fn)) for r in final.itertuples()],
        [11, 22, 10, 13, 11, 12, 14, 10],
        pad=4,
    )
    report.p(
        "Each family uses its own validation-selected window, settings, and matrix. The Winner column "
        "identifies the overall validation winner for each horizon. Final test results are a separate check.",
        "small",
    )
    report.close_page()


def trajectory_page(report, forecast):
    report.start("Test trajectories", "What the model says over time")
    report.image(
        RESULTS / "analysis/example_trajectories.png", 320,
        "Figure 4. Two examples from the official test data. The x-axis is observed cycle and the "
        "y-axis is remaining life in cycles. Points show the model’s predictions at the chosen checkpoints. "
        "The panels on the right show the yes/no warnings at those same cycles.",
    )
    report.heading("Warnings before and at the final observation")
    rows = []
    for checkpoint in ("Final-10", "Final"):
        z = forecast.loc[forecast.checkpoint.eq(checkpoint)]
        for horizon in HORIZONS:
            tn, fp, fn, tp = warning_counts(z[f"actual_risk_{horizon}"], z[f"predicted_risk_{horizon}"])
            rows.append((CHECKPOINT_NAMES[checkpoint], horizon, n(tp + fn), n(tp), n(fp), pct(tp / (tp + fn))))
    report.table(
        ["Checkpoint", "Horizon", "At risk", "Caught", "False alarms", "Recall"], rows,
        [22, 15, 14, 14, 19, 16],
    )
    same_engines = forecast.groupby("engine_key").checkpoint.nunique()
    common = forecast.loc[forecast.engine_key.isin(same_engines.index[same_engines.eq(len(CHECKPOINTS))])]
    common_mae = [regression_errors(common.loc[common.checkpoint.eq(c)])[0] for c in CHECKPOINTS]
    report.p(
        f"Among the same {same_engines.eq(len(CHECKPOINTS)).sum()} engines available at all four checkpoints, "
        f"RUL MAE was {common_mae[0]:.1f}, {common_mae[1]:.1f}, {common_mae[2]:.1f}, and {common_mae[3]:.1f} cycles, "
        "in checkpoint order. Early estimates had substantially more error even on this common cohort."
    )
    report.p(
        "These are four snapshots per engine where available. The earlier warnings indicate what the "
        "model would have decided at those cycles. Measuring when a warning first appears requires "
        "scoring all observed cycles along each trajectory."
    )
    report.close_page()


def comparison_page(report, matched):
    report.start("Comparison with the previous experiment", "What actually improved?")
    report.p(
        "The following comparisons use the same 707 official final test checkpoints for both runs. "
        "For the warning comparison, both sets of predictions are scored against strict true RUL "
        "cutoffs below 20 and below 30. The earlier models had been trained with inclusive cutoffs."
    )
    reg_rows = []
    for label, z in (("All official final rows", matched), ("True RUL ≤ 30 cycles", matched.loc[matched.actual_rul.le(30)])):
        row = [label, n(len(z))]
        for version in ("old", "new"):
            delta = z[f"predicted_rul_{version}"] - z.actual_rul
            row.extend((num(delta.abs().mean()), num((delta.pow(2).mean()) ** 0.5)))
        reg_rows.append(row)
    report.table(["Engines", "Rows", "Prior MAE", "Prior RMSE", "New MAE", "New RMSE"],
                 reg_rows, [30, 10, 15, 15, 15, 15])
    warning_rows = []
    for horizon in HORIZONS:
        for version, title in (("old", "Previous"), ("new", "Regime-aware")):
            tn, fp, fn, tp = warning_counts(matched.actual_rul.lt(horizon), matched[f"predicted_risk_{horizon}_{version}"])
            warning_rows.append((horizon, title, f"{tp} of {tp + fn}", n(fp), pct(tp / (tp + fn)),
                                 num((5 * fn + fp) / len(matched), 3)))
    report.table(["Horizon", "Models", "At-risk caught", "False alarms", "Recall", "Decision cost"],
                 warning_rows, [13, 24, 19, 15, 12, 17])
    report.p(
        "This is a comparison of full pipelines. The new run uses regime-specific sensor scaling, "
        "regime-specific models, and a different model search. The comparison measures their combined "
        "effect. A controlled comparison with the same model and windows would isolate the effect of scaling."
    )
    report.p(
        "The test data are simulated engine trajectories. The warning results measure classification "
        "at the observed checkpoints. The tabular outputs make it possible to check behavior by operating "
        "regime, subset, and stage of degradation."
    )
    report.heading("Sources")
    report.p(
        'NASA Open Data Portal, <link href="https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data" '
        'color="#176C67">CMAPSS Jet Engine Simulated Data</link>.'
        '<br/>A. Saxena, K. Goebel, D. Simon, and N. Eklund. Damage Propagation Modeling for Aircraft '
        'Engine Run-to-Failure Simulation, PHM08.'
        '<br/>BITS F464 Machine Learning course handout, 2026–2027.',
        "small",
    )
    report.close_page()


def main():
    prep = read("preprocessing", "regime_summary")
    sensors = read("preprocessing", "selected_sensors")
    rul_cv = read("rul", "cv_metrics")
    rul = read("rul", "predictions")
    warnings = read("warnings", "metrics")
    forecast = read("analysis", "checkpoint_forecasts")
    matched = previous_vs_new(forecast)
    report = Report()
    method_cover(report, forecast, matched)
    regime_page(report, prep, sensors)
    time_page(report, forecast)
    rul_page(report, rul_cv, rul)
    warning_methods_page(report, read("warnings", "cv_candidates"))
    warning_results_page(report, warnings)
    trajectory_page(report, forecast)
    comparison_page(report, matched)
    report.save()


if __name__ == "__main__":
    main()
