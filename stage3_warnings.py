"""Yashvardhan Suri's script compares cost-sensitive near-term warnings."""

from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from stage1_prepare import build_experiment


OUTPUT = Path(__file__).resolve().parent / "results" / "warnings"
SEED = 42
HORIZONS = (20, 30)
WINDOWS = (5, 10, 15, 20)
CHECKPOINTS = ("T25", "T50", "Final-10", "Final")
FN_COSTS = (1, 3, 5, 10)
TP_REWARDS = (0, 1, 3)
SELECTION_FN_COST = 5

# Stumps use a seeded feature subsample at each split. Across many stumps,
# AdaBoost still considers features from across the whole sensor window.
MODELS = {
    ("Decision tree", "depth 5"): DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=20, random_state=SEED
    ),
    ("Decision tree", "depth 8"): DecisionTreeClassifier(
        max_depth=8, min_samples_leaf=20, random_state=SEED
    ),
    ("AdaBoost", "12 stumps"): AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, min_samples_leaf=10, max_features="sqrt"),
        n_estimators=12, random_state=SEED,
    ),
    ("AdaBoost", "24 stumps"): AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, min_samples_leaf=10, max_features="sqrt"),
        n_estimators=24, random_state=SEED,
    ),
    ("Logistic regression", "C=0.1"): LogisticRegression(
        C=0.1, solver="lbfgs", max_iter=1000
    ),
    ("Logistic regression", "C=1.0"): LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=1000
    ),
}
MODEL_KEYS = ["horizon", "model", "setting", "window"]
MATRIX_KEYS = [
    "cost_tn", "cost_fp", "cost_fn", "cost_tp", "tp_reward",
    "effective_cost_ratio", "threshold",
]
COUNTS = ["tn", "fp", "fn", "tp"]
VARIANTS = [(horizon, family, setting) for horizon in HORIZONS for family, setting in MODELS]


def decision_matrix(fn_cost, tp_reward):
    """The rows are actual clear/risk, and the columns are predicted clear/warn."""
    tn, fp, fn, tp = 0, 1, fn_cost, -tp_reward
    clear_delta = fp - tn
    risk_delta = fn - tp
    return {
        "cost_tn": tn,
        "cost_fp": fp,
        "cost_fn": fn,
        "cost_tp": tp,
        "tp_reward": tp_reward,
        "effective_cost_ratio": risk_delta / clear_delta,
        "threshold": clear_delta / (clear_delta + risk_delta),
    }


MATRICES = [decision_matrix(fn, reward) for fn, reward in product(FN_COSTS, TP_REWARDS)]


def prediction_counts(actual, warning):
    """Return TN, FP, FN and TP as integer counts."""
    tp = np.count_nonzero(actual & warning)
    fp = np.count_nonzero(~actual & warning)
    return {
        "tn": np.count_nonzero(~actual) - fp,
        "fp": fp,
        "fn": np.count_nonzero(actual) - tp,
        "tp": tp,
    }


def metrics_from_counts(counts, brier_sum, matrix):
    tn, fp, fn, tp = (counts[key] for key in COUNTS)
    n = tn + fp + fn + tp
    matrix_cost = sum(counts[key] * matrix[f"cost_{key}"] for key in COUNTS)
    return {
        **counts,
        "n": n,
        "positive": tp + fn,
        "prevalence": (tp + fn) / n,
        "accuracy": (tp + tn) / n,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
        "loss": (SELECTION_FN_COST * fn + fp) / n,
        "matrix_cost": matrix_cost / n,
        "brier": brier_sum / n,
    }


def risk_labels(meta, horizon):
    return meta["rul"].to_numpy() < horizon


def score_regimes(fit_by_regime, evaluation_by_regime, window, variants, include_train=False):
    """Fit in each current regime and return scores in sorted-regime order."""
    fit_scores = {variant: [] for variant in variants}
    evaluation_scores = {variant: [] for variant in variants}
    evaluation_meta = []
    fit_meta = []
    needs_logistic = any(family == "Logistic regression" for _, family, _ in variants)

    for regime in sorted(fit_by_regime):
        fit = fit_by_regime[regime]
        evaluation = evaluation_by_regime[regime]
        fit_meta.append(fit.meta)
        evaluation_meta.append(evaluation.meta)
        fit_X = np.ascontiguousarray(fit.for_window(window))
        evaluation_X = np.ascontiguousarray(evaluation.for_window(window))
        if needs_logistic:
            fit_logistic = np.ascontiguousarray(fit_X, dtype=np.float64)
            evaluation_logistic = np.ascontiguousarray(evaluation_X, dtype=np.float64)
        for variant in variants:
            horizon, family, setting = variant
            labels = risk_labels(fit.meta, horizon)
            X = fit_logistic if family == "Logistic regression" else fit_X
            other_X = evaluation_logistic if family == "Logistic regression" else evaluation_X
            estimator = clone(MODELS[(family, setting)])
            estimator.fit(X, labels)
            probabilities = estimator.predict_proba(other_X)[:, 1]
            evaluation_scores[variant].append(probabilities)
            if include_train:
                fit_scores[variant].append(estimator.predict_proba(X)[:, 1])

    fit_all = pd.concat(fit_meta, ignore_index=True)
    evaluation_all = pd.concat(evaluation_meta, ignore_index=True)
    evaluation_probs = {key: np.concatenate(values) for key, values in evaluation_scores.items()}
    train_probs = {key: np.concatenate(values) for key, values in fit_scores.items()} if include_train else {}
    return fit_all, evaluation_all, train_probs, evaluation_probs


def prefix_metrics(prefix, metrics):
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def cross_validate(folds):
    rows = []
    for fold, fit_by_regime, validation_by_regime in folds:
        for window in WINDOWS:
            fit_meta, validation_meta, fit_scores, validation_scores = score_regimes(
                fit_by_regime, validation_by_regime, window, VARIANTS, include_train=True
            )
            for variant in VARIANTS:
                horizon, family, setting = variant
                actual = risk_labels(validation_meta, horizon)
                fit_actual = risk_labels(fit_meta, horizon)
                cv_brier_sum = np.square(validation_scores[variant] - actual).sum()
                train_brier_sum = np.square(fit_scores[variant] - fit_actual).sum()
                for matrix in MATRICES:
                    # Applying the same probability threshold policy to each split
                    # changes the decision even though the fitted estimator is reused.
                    cv_warning = validation_scores[variant] >= matrix["threshold"]
                    fit_warning = fit_scores[variant] >= matrix["threshold"]
                    rows.append({
                        "fold": fold,
                        "horizon": horizon,
                        "model": family,
                        "setting": setting,
                        "window": window,
                        **matrix,
                        "cv_brier_sum": cv_brier_sum,
                        "train_brier_sum": train_brier_sum,
                        **prefix_metrics(
                            "cv", metrics_from_counts(prediction_counts(actual, cv_warning), cv_brier_sum, matrix)
                        ),
                        **prefix_metrics(
                            "train", metrics_from_counts(
                                prediction_counts(fit_actual, fit_warning), train_brier_sum, matrix
                            )
                        ),
                    })
        print(f"Finished warning validation fold {fold}.", flush=True)

    fold_metrics = pd.DataFrame(rows)
    keys = MODEL_KEYS + MATRIX_KEYS
    totals_columns = [
        f"{prefix}_{metric}" for prefix in ("cv", "train") for metric in COUNTS + ["brier_sum"]
    ]
    totals = fold_metrics.groupby(keys, as_index=False)[totals_columns].sum()
    pooled = []
    for row in totals.to_dict("records"):
        matrix = {key: row[key] for key in MATRIX_KEYS}
        scores = {key: row[key] for key in keys}
        for prefix in ("cv", "train"):
            counts = {key: row[f"{prefix}_{key}"] for key in COUNTS}
            scores.update(prefix_metrics(
                prefix, metrics_from_counts(counts, row[f"{prefix}_brier_sum"], matrix)
            ))
        pooled.append(scores)

    # Compare every policy using the same fixed loss, with recall breaking ties.
    # The selected model, window and matrix are fixed before test scoring.
    candidates = pd.DataFrame(pooled)
    ranked = candidates.sort_values(
        ["cv_loss", "cv_recall", "window", "model", "setting", "cost_fn", "tp_reward"],
        ascending=[True, False, True, True, True, True, True],
    )
    candidates["family_selected"] = candidates.index.isin(
        ranked.drop_duplicates(["horizon", "model"]).index
    ).astype(int)
    candidates["selected"] = candidates.index.isin(ranked.drop_duplicates("horizon").index).astype(int)
    return candidates, fold_metrics.drop(columns=["cv_brier_sum", "train_brier_sum"])


def test_predictions(fit_by_regime, test_by_regime, candidates):
    forecasts = []
    winners = candidates.loc[candidates["family_selected"] == 1]
    for window, best in winners.groupby("window"):
        variants = list(best[["horizon", "model", "setting"]].itertuples(index=False, name=None))
        _, test_meta, _, test_scores = score_regimes(fit_by_regime, test_by_regime, window, variants)
        for choice in best.to_dict("records"):
            horizon, model, setting = (choice[key] for key in ("horizon", "model", "setting"))
            scores = test_scores[(horizon, model, setting)]
            table = test_meta[["subset", "engine_id", "engine_key", "cycle", "regime", "checkpoint"]].copy()
            table["horizon"] = horizon
            table["actual_risk"] = risk_labels(test_meta, horizon).astype(int)
            table["predicted_risk"] = (scores >= choice["threshold"]).astype(int)
            table["model"] = model
            table["selected"] = choice["selected"]
            table["actual_rul"] = test_meta["rul"]
            table["window"] = window
            table["setting"] = setting
            table["positive_score"] = scores
            for key in MATRIX_KEYS:
                table[key] = choice[key]
            forecasts.append(table)
    return pd.concat(forecasts, ignore_index=True)


def summarize_test(forecasts, candidates, group_column=None):
    meta_keys = MODEL_KEYS + MATRIX_KEYS + ["family_selected", "selected"]
    choices = candidates.loc[candidates["family_selected"] == 1, meta_keys].set_index(["horizon", "model"])
    rows = []
    for key, forecast in forecasts.groupby(["horizon", "model"]):
        choice = choices.loc[key]
        matrix = choice[MATRIX_KEYS].to_dict()
        for checkpoint in ("All", *CHECKPOINTS):
            relevant = forecast if checkpoint == "All" else forecast.loc[forecast["checkpoint"] == checkpoint]
            groups = [(None, relevant)] if group_column is None else relevant.groupby(group_column)
            for group, records in groups:
                actual = records["actual_risk"].to_numpy(dtype=bool)
                warning = records["predicted_risk"].to_numpy(dtype=bool)
                brier_sum = np.square(records["positive_score"].to_numpy() - actual).sum()
                row = {"horizon": key[0], "model": key[1], "checkpoint": checkpoint}
                if group_column is not None:
                    row[group_column] = group
                rows.append({
                    **row,
                    **choice.to_dict(),
                    **prefix_metrics(
                        "test", metrics_from_counts(prediction_counts(actual, warning), brier_sum, matrix)
                    ),
                })
    return pd.DataFrame(rows)


def reward_tradeoff(candidates):
    # Keep the winning estimator and lag window fixed while changing its matrix.
    fixed = candidates.loc[candidates["selected"] == 1, MODEL_KEYS]
    tradeoff = candidates.merge(fixed, on=MODEL_KEYS, how="inner")
    tradeoff["tp_reward_to_fn_cost"] = tradeoff["tp_reward"] / tradeoff["cost_fn"]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.4), sharex=True)
    colors = ("#365b80", "#ad541f", "#23816e", "#855b9c")
    markers = ("o", "s", "^", "D")
    for column, horizon in enumerate(HORIZONS):
        scores = tradeoff.loc[tradeoff["horizon"] == horizon].sort_values("tp_reward")
        axes[0, column].set_title(f"RUL < {horizon} cycles")
        for row, (metric, ylabel) in enumerate((("cv_accuracy", "Accuracy"), ("cv_recall", "Recall"))):
            ax = axes[row, column]
            for (fn, values), color, marker in zip(scores.groupby("cost_fn"), colors, markers):
                ax.plot(
                    values["tp_reward_to_fn_cost"], values[metric], color=color, marker=marker,
                    label=f"FN cost {fn}", lw=1.6, markersize=5,
                )
            winner = scores.loc[scores["selected"] == 1]
            ax.scatter(
                winner["tp_reward_to_fn_cost"], winner[metric], s=150, facecolors="none",
                edgecolors="#272727", linewidths=1.0, zorder=10, label="Selected policy",
            )
            ax.set_xticks([0, 0.5, 1, 2, 3])
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if column == 0:
                ax.set_ylabel(ylabel)
        axes[1, column].set_xlabel("True-warning reward ÷ missed-warning cost")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=5, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(OUTPUT / "reward_tradeoff.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return tradeoff


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        folds, final = build_experiment()
        candidates, fold_metrics = cross_validate(folds)
        forecasts = test_predictions(*final, candidates)

    selected = forecasts.loc[forecasts["selected"] == 1]
    candidates.to_csv(OUTPUT / "cv_candidates.csv", index=False)
    fold_metrics.to_csv(OUTPUT / "cv_folds.csv", index=False)
    summarize_test(forecasts, candidates).to_csv(OUTPUT / "metrics.csv", index=False)
    summarize_test(forecasts, candidates, "subset").to_csv(OUTPUT / "subset_metrics.csv", index=False)
    summarize_test(forecasts, candidates, "regime").to_csv(OUTPUT / "regime_metrics.csv", index=False)
    forecasts.to_csv(OUTPUT / "family_predictions.csv", index=False)
    reward_tradeoff(candidates).to_csv(OUTPUT / "reward_tradeoff.csv", index=False)
    selected.to_csv(OUTPUT / "predictions.csv", index=False)
    print(f"Warning results written to {OUTPUT}")


if __name__ == "__main__":
    main()
