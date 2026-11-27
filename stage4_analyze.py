"""Join official checkpoint forecasts and summarize their errors and warnings."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "analysis"
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
CHECKPOINTS = ("T25", "T50", "Final-10", "Final")
HORIZONS = (20, 30)
ENGINE = ["subset", "engine_id"]
KEYS = [*ENGINE, "engine_key", "cycle", "regime", "checkpoint"]
OFFICIAL_KEYS = [*ENGINE, "cycle", "checkpoint"]


def official_truth():
    """Independently recover checkpoint cycles and RUL from NASA's text files."""
    records = []
    for subset in SUBSETS:
        observations = pd.read_csv(
            DATA / f"test_{subset}.txt",
            sep=r"\s+",
            header=None,
            usecols=[0, 1],
            names=["engine_id", "cycle"],
        )
        final = observations.groupby("engine_id", sort=True)["cycle"].max()
        final_rul = np.loadtxt(DATA / f"RUL_{subset}.txt", dtype=int, ndmin=1)
        if not np.array_equal(final.index, np.arange(1, len(final_rul) + 1)):
            raise ValueError(f"Cannot match test engines and RUL labels for {subset}.")
        endpoints = final.rename("final_cycle").reset_index().assign(
            subset=subset, final_rul=final_rul
        )
        cycles = {
            "T25": 25,
            "T50": 50,
            "Final-10": endpoints["final_cycle"] - 10,
            "Final": endpoints["final_cycle"],
        }
        for checkpoint, cycle in cycles.items():
            rows = endpoints.assign(checkpoint=checkpoint, cycle=cycle)
            rows = rows.loc[rows["cycle"].between(1, rows["final_cycle"])].copy()
            rows["nasa_rul"] = rows["final_rul"] + rows["final_cycle"] - rows["cycle"]
            records.append(rows[OFFICIAL_KEYS + ["nasa_rul"]])
    return pd.concat(records, ignore_index=True)


def read_selected(folder):
    """Read the predictions made by models chosen on the validation data."""
    path = RESULTS / folder / "predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run stages 1–3 before this analysis.")
    predictions = pd.read_csv(path)
    chosen = predictions.loc[predictions["selected"].eq(1)].copy()
    if chosen.empty or chosen[KEYS].isna().any().any():
        raise ValueError(f"Selected predictions are empty or contain missing keys in {path}.")
    return chosen


def join_exact(left, right, keys, label):
    """Check for one forecast per required key and reject missing or extra rows."""
    joined = left.merge(right, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        counts = joined["_merge"].value_counts().to_dict()
        raise ValueError(f"{label} has unmatched rows with counts {counts}.")
    return joined.drop(columns="_merge")


def combine_forecasts():
    selected_rul = read_selected("rul")[KEYS + ["actual_rul", "predicted_rul"]]
    warnings = read_selected("warnings")
    if set(warnings["horizon"]) != set(HORIZONS):
        raise ValueError("Selected warnings must cover the 20- and 30-cycle horizons.")
    combined = join_exact(selected_rul, official_truth(), OFFICIAL_KEYS, "RUL versus NASA")
    if not np.array_equal(combined["actual_rul"], combined["nasa_rul"]):
        raise ValueError("The RUL predictions contain reference labels that differ from NASA.")
    combined = combined.drop(columns="nasa_rul")
    if not np.isfinite(combined["predicted_rul"]).all():
        raise ValueError("RUL predictions must contain finite values.")
    recorded_keys = combined["subset"] + ":" + combined["engine_id"].astype(str)
    if not combined["engine_key"].eq(recorded_keys).all():
        raise ValueError("Engine keys must match subset and engine ID across checkpoints.")

    for horizon in HORIZONS:
        columns = ["actual_rul", "actual_risk", "predicted_risk"]
        forecast = warnings.loc[warnings["horizon"].eq(horizon), KEYS + columns]
        combined = join_exact(
            combined,
            forecast.rename(columns={
                "actual_rul": "warning_rul",
                "actual_risk": f"actual_risk_{horizon}",
                "predicted_risk": f"predicted_risk_{horizon}",
            }),
            KEYS,
            f"{horizon}-cycle warnings versus RUL",
        )
        if not np.array_equal(combined["warning_rul"], combined["actual_rul"]):
            raise ValueError(f"The {horizon}-cycle warning rows differ from the NASA RUL labels.")
        combined = combined.drop(columns="warning_rul")
        reference_warning = combined[f"actual_risk_{horizon}"]
        predicted_warning = combined[f"predicted_risk_{horizon}"]
        if not np.array_equal(reference_warning, combined["actual_rul"].lt(horizon)):
            raise ValueError(f"The actual warning must use strict RUL < {horizon}.")
        if not predicted_warning.isin([0, 1]).all():
            raise ValueError(f"Predicted {horizon}-cycle warnings must be binary.")
        combined[f"actual_risk_{horizon}"] = reference_warning.astype(int)
        combined[f"predicted_risk_{horizon}"] = predicted_warning.astype(int)
    return combined.sort_values(ENGINE + ["cycle", "checkpoint"], ignore_index=True)


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def summarize_checkpoints(forecasts):
    """Compare all available engines to the identical-engine cohort."""
    coverage = forecasts.groupby("engine_key")["checkpoint"].transform("nunique")
    complete = forecasts.loc[coverage.eq(len(CHECKPOINTS))]
    rul_metrics, warning_metrics = [], []
    for cohort, frame in (("all_available", forecasts), ("all_checkpoints", complete)):
        for subset in ("ALL", *SUBSETS):
            subset_frame = frame if subset == "ALL" else frame.loc[frame["subset"].eq(subset)]
            for checkpoint in CHECKPOINTS:
                group = subset_frame.loc[subset_frame["checkpoint"].eq(checkpoint)]
                identity = {"cohort": cohort, "subset": subset, "checkpoint": checkpoint}
                actual = group["actual_rul"].to_numpy()
                error = group["predicted_rul"].to_numpy() - actual
                n = len(group)
                mean_rul = actual.mean() if n else np.nan
                squared_error = np.square(error).sum()
                total_variation = np.square(actual - mean_rul).sum()
                rul_metrics.append({
                    **identity,
                    "n": n,
                    "mean_actual_rul": mean_rul,
                    "mae": safe_ratio(np.abs(error).sum(), n),
                    "rmse": np.sqrt(safe_ratio(squared_error, n)),
                    "r2": 1 - safe_ratio(squared_error, total_variation),
                })
                for horizon in HORIZONS:
                    truth = group[f"actual_risk_{horizon}"].eq(1)
                    prediction = group[f"predicted_risk_{horizon}"].eq(1)
                    tp = int((truth & prediction).sum())
                    fp = int((~truth & prediction).sum())
                    fn = int((truth & ~prediction).sum())
                    tn = int((~truth & ~prediction).sum())
                    warning_metrics.append({
                        **identity,
                        "horizon": horizon,
                        "n": n,
                        "actual_positive": tp + fn,
                        "predicted_positive": tp + fp,
                        "tn": tn,
                        "fp": fp,
                        "fn": fn,
                        "tp": tp,
                        "precision": safe_ratio(tp, tp + fp),
                        "recall": safe_ratio(tp, tp + fn),
                        "f1": safe_ratio(2 * tp, 2 * tp + fp + fn),
                        "accuracy": safe_ratio(tp + tn, n),
                    })
    return pd.DataFrame(rul_metrics), pd.DataFrame(warning_metrics)


def example_trajectories(forecasts):
    """Select representative engine IDs by a fixed rule independent of errors."""
    examples = []
    for subset in ("FD001", "FD002"):
        rows = forecasts.loc[forecasts["subset"].eq(subset)]
        coverage = rows.groupby("engine_id")["checkpoint"].nunique()
        complete_ids = coverage.index[coverage.eq(len(CHECKPOINTS))]
        if complete_ids.empty:
            raise ValueError(f"No {subset} engine has all four checkpoints.")
        engine_id = complete_ids.min()
        rule = "Lowest engine ID with all four checkpoints"
        if subset == "FD001" and 20 in complete_ids:
            engine_id = 20
            rule = "Preselected engine 20 with all four checkpoints"
        if subset == "FD002":
            complete_rows = rows.loc[rows["engine_id"].isin(complete_ids)]
            regimes = complete_rows.groupby("engine_id")["regime"].nunique()
            changing = regimes.index[regimes.gt(1)]
            if not changing.empty:
                engine_id = changing.min()
                rule = "Lowest engine ID with all four checkpoints and multiple regimes"
        examples.append(rows.loc[rows["engine_id"].eq(engine_id)].assign(selection_rule=rule))
    return pd.concat(examples, ignore_index=True).sort_values(ENGINE + ["cycle", "checkpoint"])


def plot_trajectories(examples):
    fig, axes = plt.subplots(
        2, 2, figsize=(12.5, 6.6), width_ratios=(1.1, 1), layout="constrained"
    )
    fields = ["actual_risk_20", "predicted_risk_20", "actual_risk_30", "predicted_risk_30"]
    warning_rows = ["20-cycle actual", "20-cycle forecast", "30-cycle actual", "30-cycle forecast"]
    for row, (subset, sample) in enumerate(examples.groupby("subset", sort=True)):
        engine = sample["engine_id"].iloc[0]
        rul_ax, warning_ax = axes[row]
        rul_ax.plot(sample["cycle"], sample["actual_rul"], "o-", color="#233e56", label="Actual RUL")
        rul_ax.plot(
            sample["cycle"], sample["predicted_rul"], "s--", color="#b14c31", label="Predicted RUL"
        )
        rul_ax.set(
            title=f"{subset} engine {engine} · Remaining useful life",
            xlabel="Observed cycle",
            ylabel="Remaining cycles",
        )
        rul_ax.grid(alpha=0.2)
        rul_ax.legend(frameon=False, loc="best")
        values = sample[fields].to_numpy().T.astype(int)
        warning_ax.imshow(values, vmin=0, vmax=1, cmap=ListedColormap(["#e8eef3", "#ffdb9e"]), aspect="auto")
        warning_ax.set_yticks(np.arange(len(warning_rows)), warning_rows)
        warning_ax.set_xticks(np.arange(len(sample)), [
            f"{point.checkpoint}\nCycle {point.cycle}\nRegime {point.regime}"
            for point in sample.itertuples()
        ])
        warning_ax.set_title(f"{subset} engine {engine} · Failure warnings")
        for horizon_row, checkpoints in enumerate(values):
            for column, warning in enumerate(checkpoints):
                warning_ax.text(column, horizon_row, "Yes" if warning else "No", ha="center", va="center")
        warning_ax.axhline(1.5, color="white", lw=2)
        warning_ax.tick_params(length=0)
        for spine in warning_ax.spines.values():
            spine.set_visible(False)
    fig.savefig(OUTPUT / "example_trajectories.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot_pca_importance():
    """Show variance attribution to each sensor and mark the final selected set."""
    directory = RESULTS / "preprocessing"
    rankings = pd.read_csv(directory / "sensor_rankings.csv")
    selected = pd.read_csv(directory / "selected_sensors.csv")
    grouped = rankings.pivot(index="regime", columns="sensor", values="attributed_importance")
    sensors = sorted(grouped.columns, key=lambda label: int(label.split("_")[-1]))
    matrix = grouped[sensors].to_numpy() * 100
    selected_pairs = set(zip(selected["regime"], selected["sensor"]))

    fig, ax = plt.subplots(figsize=(12.0, 3.9), layout="constrained")
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0, aspect="auto")
    ax.set_xticks(np.arange(len(sensors)), [label.replace("s_", "") for label in sensors])
    ax.set_yticks(np.arange(len(grouped)), grouped.index)
    ax.set(
        title="Variance attributed to each sensor across retained principal components",
        xlabel="Sensor number",
        ylabel="Operating regime",
    )
    dark_background = 0.70 * matrix.max()
    selected_border = "#77e3e5"
    for row, regime in enumerate(grouped.index):
        for col, sensor in enumerate(sensors):
            value = matrix[row, col]
            if (regime, sensor) in selected_pairs:
                ax.add_patch(Rectangle(
                    (col - 0.46, row - 0.46), 0.92, 0.92,
                    fill=False, lw=0.8, ec=selected_border,
                ))
            label = f"{value:.1f}" if value else "–"
            ax.text(col, row, label, ha="center", va="center", fontsize=7.5,
                    color="white" if value > dark_background else "#1a2633")
    ax.legend(
        handles=[Patch(
            facecolor="#233e56", edgecolor=selected_border, linewidth=1.3,
            label="Sensor selected for this regime",
        )],
        loc="upper center", bbox_to_anchor=(0.5, -0.26), frameon=False,
    )
    fig.colorbar(image, ax=ax, label="Attributed variance share (%)")
    fig.savefig(OUTPUT / "pca_sensor_importance.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    forecasts = combine_forecasts()
    rul_metrics, warning_metrics = summarize_checkpoints(forecasts)
    examples = example_trajectories(forecasts)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(OUTPUT / "checkpoint_forecasts.csv", index=False)
    rul_metrics.to_csv(OUTPUT / "checkpoint_rul_metrics.csv", index=False)
    warning_metrics.to_csv(OUTPUT / "checkpoint_warning_metrics.csv", index=False)
    examples.to_csv(OUTPUT / "example_trajectories.csv", index=False)
    plot_trajectories(examples)
    plot_pca_importance()
    counts = forecasts.groupby("checkpoint").size().reindex(CHECKPOINTS)
    summary = ", ".join(f"{checkpoint} {n}" for checkpoint, n in counts.items())
    print(f"Verified {len(forecasts)} official checkpoint forecasts ({summary}).")
    print(f"Saved checkpoint comparisons and example trajectories to {OUTPUT}.")


if __name__ == "__main__":
    main()
