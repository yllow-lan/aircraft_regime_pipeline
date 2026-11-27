"""Stage 2. Compare Ridge and tree-based RUL models within each operating regime."""

from dataclasses import asdict, dataclass
from itertools import product

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from stage1_prepare import CHECKPOINTS, REGIMES, RESULTS, WINDOWS, build_experiment


OUTPUT = RESULTS / "rul"
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 2500.0, 5000.0, 10000.0, 25000.0)
TREE_SIZES = (7, 15)
MIN_SAMPLES_LEAF = 20
BOOSTING_ITERATIONS = 60
RIDGE = "Ridge regression"
BOOSTING = "Histogram gradient boosting"
MODEL_FAMILIES = (RIDGE, BOOSTING)
MODEL_COLORS = ("#266984", "#bf672e")


@dataclass(frozen=True)
class Candidate:
    model: str
    window: int
    alpha: float | None = None
    max_leaf_nodes: int | None = None
    min_samples_leaf: int | None = None
    max_iter: int | None = None


def candidates_for_window(window):
    return [
        *(Candidate(RIDGE, window, alpha=alpha) for alpha in ALPHAS),
        *(
            Candidate(
                BOOSTING,
                window,
                max_leaf_nodes=leaves,
                min_samples_leaf=MIN_SAMPLES_LEAF,
                max_iter=BOOSTING_ITERATIONS,
            )
            for leaves in TREE_SIZES
        ),
    ]


def boosting_model(candidate):
    return HistGradientBoostingRegressor(
        max_leaf_nodes=candidate.max_leaf_nodes,
        min_samples_leaf=candidate.min_samples_leaf,
        max_iter=candidate.max_iter,
        max_bins=64,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )


def regression_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {
        "mae": mean_absolute_error(actual, predicted),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "r2": r2_score(actual, predicted) if np.ptp(actual) > 0 else np.nan,
        "mean_error": np.mean(predicted - actual),
    }


def add_fold_predictions(collection, regime, fit, validation):
    fit_rul = fit.meta["rul"].to_numpy(dtype=float)
    actual = validation.meta["rul"].to_numpy(dtype=float)
    # Ridge can solve for all penalties together by sharing X-transpose-X.
    targets = np.repeat(fit_rul[:, None], len(ALPHAS), axis=1)
    for window in WINDOWS:
        fit_features = fit.for_window(window)
        val_features = validation.for_window(window)
        ridge = Ridge(alpha=np.asarray(ALPHAS), solver="cholesky")
        ridge.fit(fit_features.astype("float64"), targets)
        ridge_predictions = ridge.predict(val_features.astype("float64")).clip(0)

        for index, candidate in enumerate(candidates_for_window(window)):
            if candidate.model == RIDGE:
                predicted = ridge_predictions[:, index]
            else:
                model = boosting_model(candidate).fit(fit_features, fit_rul)
                predicted = model.predict(val_features).clip(0)
            collection.setdefault((regime, candidate), []).append((actual, predicted))


def run_validation(folds):
    fold_predictions = {}
    for fold_number, fit_by_regime, validation_by_regime in folds:
        for regime in REGIMES:
            add_fold_predictions(
                fold_predictions, regime, fit_by_regime[regime], validation_by_regime[regime]
            )
        print(f"RUL validation fold {fold_number} finished.", flush=True)

    scores = {}
    for key, blocks in fold_predictions.items():
        actual = np.concatenate([block[0] for block in blocks])
        predicted = np.concatenate([block[1] for block in blocks])
        metrics = regression_metrics(actual, predicted)
        scores[key] = {
            "n_validation": len(actual),
            **{f"cv_{name}": value for name, value in metrics.items() if name != "mean_error"},
        }
    return scores


def select_models(scores):
    family_choices = {}
    regime_choices = {}
    for regime, family in product(REGIMES, MODEL_FAMILIES):
        family_candidates = [
            candidate for scored_regime, candidate in scores
            if scored_regime == regime and candidate.model == family
        ]
        family_choices[regime, family] = min(
            family_candidates,
            key=lambda candidate: (
                scores[regime, candidate]["cv_rmse"],
                candidate.window,
                candidate.alpha if family == RIDGE else candidate.max_leaf_nodes,
            ),
        )

    for regime in REGIMES:
        finalists = [family_choices[regime, family] for family in MODEL_FAMILIES]
        regime_choices[regime] = min(
            finalists,
            key=lambda candidate: (
                scores[regime, candidate]["cv_rmse"],
                MODEL_FAMILIES.index(candidate.model),
            ),
        )
    return family_choices, regime_choices


def score_test(fit_by_regime, test_by_regime, family_choices, regime_choices):
    all_predictions = []
    for (regime, family), candidate in family_choices.items():
        fit = fit_by_regime[regime]
        test = test_by_regime[regime]
        fit_features = fit.for_window(candidate.window)
        test_features = test.for_window(candidate.window)
        if family == RIDGE:
            model = Ridge(alpha=candidate.alpha, solver="cholesky")
            fit_features = fit_features.astype("float64")
            test_features = test_features.astype("float64")
        else:
            model = boosting_model(candidate)
        model.fit(fit_features, fit.meta["rul"].to_numpy(dtype=float))
        predicted = model.predict(test_features).clip(0)
        rows = test.meta[
            ["subset", "engine_id", "engine_key", "cycle", "regime", "checkpoint", "rul"]
        ].rename(columns={"rul": "actual_rul"})
        rows["predicted_rul"] = predicted
        for key, value in asdict(candidate).items():
            rows[key] = np.nan if value is None else value
        rows["selected"] = candidate == regime_choices[regime]
        rows["health_state"] = np.select(
            [rows["actual_rul"] <= 30, rows["actual_rul"] <= 75],
            ["Critical", "Degrading"],
            default="Healthy",
        )
        all_predictions.append(rows)
    return pd.concat(all_predictions, ignore_index=True)


def summarize_predictions(predictions, keys):
    rows = []
    for key, group in predictions.groupby(keys, observed=True):
        rows.append(
            {
                **dict(zip(keys, key)),
                "n_test": len(group),
                **regression_metrics(group["actual_rul"], group["predicted_rul"]),
            }
        )
    return pd.DataFrame(rows)


def plot_checkpoint_errors(metrics):
    values = (
        metrics.pivot(index="checkpoint", columns="model", values="mae")
        .reindex(index=CHECKPOINTS, columns=MODEL_FAMILIES)
    )
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    values.plot.bar(ax=ax, rot=0, color=MODEL_COLORS)
    ax.set(xlabel="Test checkpoint", ylabel="Mean absolute error (cycles)", ylim=(0, None))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.savefig(OUTPUT / "checkpoint_errors.png", dpi=175)
    plt.close(fig)


def plot_regime_errors(metrics):
    final = metrics[metrics["checkpoint"] == "Final"]
    values = (
        final.pivot(index="regime", columns="model", values="mae")
        .reindex(index=REGIMES, columns=MODEL_FAMILIES)
    )
    fig, ax = plt.subplots(figsize=(7.4, 3.6), layout="constrained")
    values.plot.bar(ax=ax, rot=0, color=MODEL_COLORS)
    ax.set(xlabel="Regime at the final observed cycle", ylabel="Mean absolute error (cycles)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.savefig(OUTPUT / "final_regime_errors.png", dpi=175)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        folds, (fit_by_regime, test_by_regime) = build_experiment()
        validation = run_validation(folds)
        family_choices, regime_choices = select_models(validation)
        predictions = score_test(fit_by_regime, test_by_regime, family_choices, regime_choices)

    cv_rows = []
    for (regime, candidate), metrics in validation.items():
        cv_rows.append(
            {
                "regime": regime,
                **asdict(candidate),
                **metrics,
                "family_selected": candidate == family_choices[regime, candidate.model],
                "selected": candidate == regime_choices[regime],
            }
        )
    pd.DataFrame(cv_rows).to_csv(OUTPUT / "cv_metrics.csv", index=False)
    predictions.to_csv(OUTPUT / "predictions.csv", index=False)

    groups = {
        "test_metrics": ["checkpoint", "model"],
        "subset_metrics": ["subset", "checkpoint", "model"],
        "regime_metrics": ["regime", "checkpoint", "model", "selected"],
        "stage_metrics": ["health_state", "checkpoint", "model"],
    }
    for name, keys in groups.items():
        summary = summarize_predictions(predictions, keys)
        summary.to_csv(OUTPUT / f"{name}.csv", index=False)
        if name == "test_metrics":
            plot_checkpoint_errors(summary)
        if name == "regime_metrics":
            plot_regime_errors(summary)

    selected_predictions = predictions[predictions["selected"]].assign(model="CV-selected by regime")
    summarize_predictions(selected_predictions, ["checkpoint", "model"]).to_csv(
        OUTPUT / "selected_metrics.csv", index=False
    )
    print("RUL comparison finished.", flush=True)


if __name__ == "__main__":
    main()
