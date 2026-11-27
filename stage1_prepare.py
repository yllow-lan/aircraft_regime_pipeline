"""Stage 1. Prepare operating regimes, sensor features, and grouped engine splits."""

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"
OUTPUT = RESULTS / "preprocessing"
SEED = 42
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
REGIMES = tuple(f"C{index}" for index in range(1, 7))
WINDOWS = (5, 10, 15, 20)
CHECKPOINTS = ("T25", "T50", "Final-10", "Final")
SETTINGS = ["op_1", "op_2", "op_3"]
SENSORS = [f"s_{index}" for index in range(1, 22)]
META_COLUMNS = ["subset", "engine_id", "engine_key", "cycle", "regime", "rul", "checkpoint"]
RAW_COLUMNS = ["engine_id", "cycle", *SETTINGS, *SENSORS]
VARIANCE_FLOOR = 1e-10
VARIANCE_TARGET = 0.95
IMPORTANCE_TARGET = 0.95
AUDIT_SENSOR_COUNT = 10


@dataclass
class RegimeRows:
    """Features and labels for prediction rows in one current operating regime."""

    X: np.ndarray
    meta: pd.DataFrame
    selected_sensors: tuple[str, ...]

    def for_window(self, window):
        """Return current sensor values followed by the requested number of lag blocks."""
        if not isinstance(window, Integral) or not 0 <= window <= max(WINDOWS):
            raise ValueError(f"Window must be an integer from 0 to {max(WINDOWS)}.")
        return self.X[:, :(window + 1) * len(self.selected_sensors)]


@dataclass
class SensorProfile:
    scaler: StandardScaler
    eligible: np.ndarray
    pca: PCA
    retained: int
    importance: np.ndarray
    ranking: np.ndarray
    selected: np.ndarray


def read_history(subset, split):
    """Read the official table and verify consecutive cycles and engine IDs."""
    path = DATA / f"{split}_{subset}.txt"
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.empty or frame.shape[1] != len(RAW_COLUMNS):
        raise ValueError(f"Expected {len(RAW_COLUMNS)} data columns and at least one row in {path.name}.")
    frame.columns = RAW_COLUMNS
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(f"{path.name} contains non-finite readings.")
    frame = frame.sort_values(["engine_id", "cycle"], ignore_index=True)
    engine_ids = frame["engine_id"].unique()
    cycle_numbers = frame.groupby("engine_id", sort=False).cumcount() + 1
    if not np.array_equal(engine_ids, np.arange(1, len(engine_ids) + 1)):
        raise ValueError(f"Expected consecutive engine IDs starting with 1 in {path.name}.")
    if not np.array_equal(cycle_numbers, frame["cycle"]):
        raise ValueError(f"Expected consecutive cycles starting with 1 in {path.name}.")
    frame = frame.astype({"engine_id": int, "cycle": int})
    frame["subset"] = subset
    frame["engine_key"] = subset + ":" + frame["engine_id"].astype(str)
    frame["rul"] = frame.groupby("engine_id")["cycle"].transform("max") - frame["cycle"]
    if split == "test":
        labels = pd.read_csv(DATA / f"RUL_{subset}.txt", sep=r"\s+", header=None)
        if labels.shape != (len(engine_ids), 1):
            raise ValueError(f"Expected one official endpoint RUL for each {subset} test engine.")
        endpoint_rul = labels.iloc[:, 0].to_numpy(dtype=float)
        if not np.isfinite(endpoint_rul).all() or (endpoint_rul < 0).any() or (endpoint_rul % 1 != 0).any():
            raise ValueError(f"Expected nonnegative integer endpoint RUL values for {subset}.")
        frame["rul"] += endpoint_rul[frame["engine_id"].to_numpy() - 1].astype(int)
    return frame


def assign_regimes(fit, evaluation):
    """Fit six operating regimes on fit-side operating settings alone."""
    scaler = StandardScaler().fit(fit[SETTINGS])
    fit_settings = scaler.transform(fit[SETTINGS])
    kmeans = KMeans(n_clusters=len(REGIMES), n_init=5, random_state=SEED).fit(fit_settings)
    raw_centers = scaler.inverse_transform(kmeans.cluster_centers_)
    order = np.argsort(raw_centers[:, 0])
    codes = np.argsort(order)
    fit_codes = codes[kmeans.labels_]
    evaluation_codes = codes[kmeans.predict(scaler.transform(evaluation[SETTINGS]))]
    return fit_codes, evaluation_codes, raw_centers[order]


def fit_sensor_profile(readings):
    """Attribute retained PCA variance to each sensor and take the 95% shortlist."""
    scaler = StandardScaler().fit(readings)
    eligible = scaler.var_ > VARIANCE_FLOOR
    pca = PCA(svd_solver="full").fit(scaler.transform(readings)[:, eligible])
    fractions = pca.explained_variance_ratio_
    retained = np.searchsorted(np.cumsum(fractions), VARIANCE_TARGET) + 1

    # Each squared coefficient is the sensor's share of its component's variance.
    weighted = fractions[:retained] @ np.square(pca.components_[:retained])
    importance = np.zeros(len(SENSORS))
    importance[eligible] = weighted / weighted.sum()
    ranking = np.argsort(-importance, kind="stable")
    n_selected = np.searchsorted(np.cumsum(importance[ranking]), IMPORTANCE_TARGET) + 1
    return SensorProfile(scaler, eligible, pca, retained, importance, ranking, ranking[:n_selected])


def normalize_readings(fit, evaluation, fit_codes, evaluation_codes):
    """Scale a sensor reading using the fit-side statistics of that row's regime."""
    fit_raw = fit[SENSORS].to_numpy()
    evaluation_raw = evaluation[SENSORS].to_numpy()
    fit_scaled = np.empty(fit_raw.shape, dtype=np.float32)
    evaluation_scaled = np.empty(evaluation_raw.shape, dtype=np.float32)
    profiles = []
    for code in range(len(REGIMES)):
        fit_mask = fit_codes == code
        evaluation_mask = evaluation_codes == code
        profile = fit_sensor_profile(fit_raw[fit_mask])
        fit_scaled[fit_mask] = profile.scaler.transform(fit_raw[fit_mask])
        if evaluation_mask.any():
            evaluation_scaled[evaluation_mask] = profile.scaler.transform(evaluation_raw[evaluation_mask])
        profiles.append(profile)
    return fit_scaled, evaluation_scaled, profiles


def choose_snapshots(history, official_test):
    cycles = history["cycle"].to_numpy()
    final = ~history["engine_key"].duplicated(keep="last").to_numpy()
    if not official_test:
        positions = np.flatnonzero(((cycles - 1) % 5 == 0) | final)
        return positions, np.full(len(positions), "Sampled")

    last_positions = np.flatnonzero(final)
    earlier_positions = last_positions[cycles[last_positions] > 10] - 10
    snapshots = [np.flatnonzero(cycles == 25), np.flatnonzero(cycles == 50), earlier_positions, last_positions]
    positions = np.concatenate(snapshots)
    checkpoints = np.repeat(CHECKPOINTS, [len(rows) for rows in snapshots])
    order = np.argsort(positions, kind="stable")
    return positions[order], checkpoints[order]


def collect_rows(history, scaled, codes, profiles, official_test):
    """Use current-regime shortlisted sensors at all lags in the same engine."""
    positions, checkpoints = choose_snapshots(history, official_test)
    current_regimes = codes[positions]
    cycles = history["cycle"].to_numpy()
    result = {}
    for code, regime in enumerate(REGIMES):
        mask = current_regimes == code
        current = positions[mask]
        sensors = profiles[code].selected
        n_sensors = len(sensors)
        matrix = np.zeros((len(current), n_sensors * (max(WINDOWS) + 1)), dtype=np.float32)
        for lag in range(max(WINDOWS) + 1):
            available = cycles[current] > lag
            start = lag * n_sensors
            # Complete histories are ordered by engine and cycle, so stepping back
            # at most T-1 rows cannot cross engine boundaries.
            matrix[available, start : start + n_sensors] = scaled[np.ix_(current[available] - lag, sensors)]

        metadata = history.iloc[current][["subset", "engine_id", "engine_key", "cycle", "rul"]].copy()
        metadata["regime"] = regime
        metadata["checkpoint"] = checkpoints[mask]
        result[regime] = RegimeRows(
            matrix, metadata[META_COLUMNS].reset_index(drop=True), tuple(SENSORS[index] for index in sensors)
        )
    return result


def prepare_split(fit, evaluation, official_test=False):
    fit_codes, evaluation_codes, centers = assign_regimes(fit, evaluation)
    fit_scaled, evaluation_scaled, profiles = normalize_readings(fit, evaluation, fit_codes, evaluation_codes)
    fit_rows = collect_rows(fit, fit_scaled, fit_codes, profiles, official_test=False)
    evaluation_rows = collect_rows(evaluation, evaluation_scaled, evaluation_codes, profiles, official_test)
    return fit_rows, evaluation_rows, fit_codes, evaluation_codes, centers, profiles


def audit_split(fold, fit, evaluation, fit_rows, evaluation_rows, fit_codes, evaluation_codes, profiles):
    return [
        {
            "fold": fold,
            "regime": regime,
            "fit_engines": fit.loc[fit_codes == code, "engine_key"].nunique(),
            "evaluation_engines": evaluation.loc[evaluation_codes == code, "engine_key"].nunique(),
            "fit_cycles": int((fit_codes == code).sum()),
            "evaluation_cycles": int((evaluation_codes == code).sum()),
            "fit_prediction_rows": len(fit_rows[regime].meta),
            "evaluation_prediction_rows": len(evaluation_rows[regime].meta),
            "selected_sensor_count": len(profiles[code].selected),
            "retained_pc_count": profiles[code].retained,
        }
        for code, regime in enumerate(REGIMES)
    ]


def audit_sensor_shortlist(fold, fit, validation, fit_codes, validation_codes, profiles):
    """Check how well a smaller sensor set recovers omitted readings on held-out engines."""
    fit_raw = fit[SENSORS].to_numpy()
    validation_raw = validation[SENSORS].to_numpy()
    scores = []
    for code, (regime, profile) in enumerate(zip(REGIMES, profiles)):
        eligible = np.flatnonzero(profile.eligible)
        audited = profile.selected[:AUDIT_SENSOR_COUNT]
        omitted = np.setdiff1d(eligible, audited)
        validation_mask = validation_codes == code
        if not omitted.size or not validation_mask.any():
            continue

        fit_scaled = profile.scaler.transform(fit_raw[fit_codes == code])
        validation_scaled = profile.scaler.transform(validation_raw[validation_mask])
        model = Ridge(alpha=1.0).fit(fit_scaled[:, audited], fit_scaled[:, omitted])
        predicted = model.predict(validation_scaled[:, audited])
        actual = validation_scaled[:, omitted]

        # A zero prediction in standardized units uses the fold's training means.
        baseline_mse = np.mean(actual ** 2)
        reconstruction_mse = np.mean((actual - predicted) ** 2)
        scores.append({
            "fold": fold,
            "regime": regime,
            "validation_cycles": len(actual),
            "eligible_sensor_count": len(eligible),
            "selected_sensor_count": len(profile.selected),
            "audited_sensor_count": len(audited),
            "omitted_sensors": " ".join(SENSORS[index] for index in omitted),
            "mean_baseline_rmse": np.sqrt(baseline_mse),
            "reconstruction_rmse": np.sqrt(reconstruction_mse),
            "fraction_squared_error_reduced": 1 - reconstruction_mse / baseline_mse if baseline_mse else np.nan,
        })
    return scores


def write_audit(fold_audit, final, centers, profiles):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_audit).to_csv(OUTPUT / "fold_audit.csv", index=False)
    final_table = pd.DataFrame(fold_audit[-len(REGIMES):]).drop(columns="fold")
    for setting, center_values in zip(SETTINGS, centers.T):
        final_table[f"center_{setting}"] = center_values
    for checkpoint in CHECKPOINTS:
        label = checkpoint.lower().replace("-", "_minus_")
        final_table[f"test_{label}_rows"] = [
            int(final[1][regime].meta["checkpoint"].eq(checkpoint).sum()) for regime in REGIMES
        ]
    final_table.to_csv(OUTPUT / "regime_summary.csv", index=False)

    ranks, variances, loadings = [], [], []
    for regime, profile in zip(REGIMES, profiles):
        cumulative = np.cumsum(profile.importance[profile.ranking])
        for rank, (index, share) in enumerate(zip(profile.ranking, cumulative), start=1):
            ranks.append({
                "regime": regime,
                "sensor": SENSORS[index],
                "rank": rank,
                "fit_mean": profile.scaler.mean_[index],
                "fit_scale": profile.scaler.scale_[index],
                "fit_variance": profile.scaler.var_[index],
                "pca_eligible": profile.eligible[index],
                "attributed_importance": profile.importance[index],
                "cumulative_importance": share,
                "selected": rank <= len(profile.selected),
            })
        fractions = profile.pca.explained_variance_ratio_
        for pc, (fraction, explained) in enumerate(zip(fractions, np.cumsum(fractions)), start=1):
            variances.append({
                "regime": regime,
                "component": pc,
                "explained_variance_ratio": fraction,
                "cumulative_variance_ratio": explained,
                "retained": pc <= profile.retained,
            })
            for index, coefficient in zip(np.flatnonzero(profile.eligible), profile.pca.components_[pc - 1]):
                loadings.append({
                    "regime": regime,
                    "component": pc,
                    "sensor": SENSORS[index],
                    "coefficient": coefficient,
                    "squared_coefficient": coefficient ** 2,
                    "retained": pc <= profile.retained,
                })
    rank_frame = pd.DataFrame(ranks)
    rank_frame.to_csv(OUTPUT / "sensor_rankings.csv", index=False)
    rank_frame.loc[rank_frame["selected"]].to_csv(OUTPUT / "selected_sensors.csv", index=False)
    pd.DataFrame(variances).to_csv(OUTPUT / "pca_variance.csv", index=False)
    pd.DataFrame(loadings).to_csv(OUTPUT / "pca_loadings.csv", index=False)


def build_experiment(write_preprocessing=False):
    """Return three grouped train/validation folds, then the full train/test split.

    Every fold fits its operating clusters, sensor scales, PCA, and sensor
    shortlist on fit engines before transforming that fold's validation engines.
    The final split does the same using all official training engines.
    """
    train = pd.concat([read_history(subset, "train") for subset in SUBSETS], ignore_index=True)
    test = pd.concat([read_history(subset, "test") for subset in SUBSETS], ignore_index=True)
    folds, fold_audit, shortlist_audit = [], [], []
    splitter = GroupKFold(n_splits=3)
    with threadpool_limits(limits=1):
        for number, (fit_indices, validation_indices) in enumerate(
            splitter.split(train, groups=train["engine_key"]), start=1
        ):
            fit = train.iloc[fit_indices]
            validation = train.iloc[validation_indices]
            fit_rows, validation_rows, fit_codes, validation_codes, _, profiles = prepare_split(fit, validation)
            folds.append((number, fit_rows, validation_rows))
            if write_preprocessing:
                fold_audit.extend(audit_split(
                    number, fit, validation, fit_rows, validation_rows, fit_codes, validation_codes, profiles
                ))
                shortlist_audit.extend(audit_sensor_shortlist(
                    number, fit, validation, fit_codes, validation_codes, profiles
                ))

        fit_rows, test_rows, fit_codes, test_codes, centers, profiles = prepare_split(train, test, official_test=True)

    final = fit_rows, test_rows
    if write_preprocessing:
        fold_audit.extend(audit_split("Final", train, test, fit_rows, test_rows, fit_codes, test_codes, profiles))
        write_audit(fold_audit, final, centers, profiles)
        pd.DataFrame(shortlist_audit).to_csv(OUTPUT / "sensor_reconstruction.csv", index=False)
    return folds, final


def main():
    _, (fit, test) = build_experiment(write_preprocessing=True)
    print(f"Prepared {sum(len(rows.meta) for rows in fit.values()):,} training snapshots "
          f"and {sum(len(rows.meta) for rows in test.values()):,} official test checkpoints.")
    print(f"Saved operating regime, PCA, split, and sensor reconstruction summaries to {OUTPUT}.")


if __name__ == "__main__":
    main()
