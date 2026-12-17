"""Train FitAI's baseline training-risk classifier and recovery regressor."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "whoop_fitness_dataset_100k.csv"
RISK_MODEL_PATH = ROOT / "risk_model.pkl"
RECOVERY_MODEL_PATH = ROOT / "recovery_model.pkl"
PREPROCESSOR_PATH = ROOT / "preprocessor.pkl"
METRICS_PATH = ROOT / "model_metrics.json"
IMPORTANCE_PATH = ROOT / "model_feature_importance.csv"
RANDOM_STATE = 42

ACTIVITY_TYPES = [
    "Running",
    "Cycling",
    "Weight Training",
    "HIIT",
    "Yoga",
    "Swimming",
    "Walking",
    "CrossFit",
    "Rest Day",
]

# These are the analysis columns from the supplied Whoop dataset. The loader
# retains other source columns for analytics, while models use this stable set.
MODEL_FEATURES = [
    "activity_type",
    "day_strain",
    "sleep_hours",
    "sleep_efficiency",
    "sleep_performance",
    "deep_sleep_hours",
    "rem_sleep_hours",
    "hrv",
    "resting_heart_rate",
    "activity_duration_min",
    "activity_strain",
    "avg_heart_rate",
    "max_heart_rate",
    "calories_burned",
]
RECOVERY_FEATURES = MODEL_FEATURES.copy()
RISK_FEATURES = ["recovery_score", *MODEL_FEATURES]
NUMERIC_FEATURES = [column for column in MODEL_FEATURES if column != "activity_type"]
RISK_NUMERIC_FEATURES = ["recovery_score", *NUMERIC_FEATURES]
TARGET_LABELS = [
    "Optimal",
    "Moderate",
    "High Training Load Warning",
]

# Complete column order from whoop_fitness_dataset_100k.csv.
DATASET_COLUMNS = [
    "user_id",
    "date",
    "day_of_week",
    "age",
    "gender",
    "weight_kg",
    "height_cm",
    "fitness_level",
    "primary_sport",
    "recovery_score",
    "day_strain",
    "sleep_hours",
    "sleep_efficiency",
    "sleep_performance",
    "light_sleep_hours",
    "rem_sleep_hours",
    "deep_sleep_hours",
    "wake_ups",
    "time_to_fall_asleep_min",
    "hrv",
    "resting_heart_rate",
    "hrv_baseline",
    "rhr_baseline",
    "respiratory_rate",
    "skin_temp_deviation",
    "calories_burned",
    "workout_completed",
    "activity_type",
    "activity_duration_min",
    "activity_strain",
    "avg_heart_rate",
    "max_heart_rate",
    "activity_calories",
    "hr_zone_1_min",
    "hr_zone_2_min",
    "hr_zone_3_min",
    "hr_zone_4_min",
    "hr_zone_5_min",
    "workout_time_of_day",
]


def generate_synthetic_data(rows: int = 10_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a deterministic, plausible fallback with the source CSV schema."""
    rng = np.random.default_rng(seed)
    if rows < 500:
        raise ValueError("Synthetic fallback data must contain at least 500 rows.")

    users = max(100, min(5_000, rows // 10))
    user_ids = rng.integers(1, users + 1, size=rows)
    ages_by_user = rng.integers(18, 66, size=users + 1)
    gender_by_user = rng.choice(["Female", "Male"], size=users + 1)
    weight_by_user = np.round(rng.normal(72, 13, users + 1).clip(45, 120), 1)
    height_by_user = np.round(rng.normal(170, 10, users + 1).clip(145, 200), 1)
    fitness_by_user = rng.choice(
        ["Beginner", "Intermediate", "Advanced"], size=users + 1, p=[0.28, 0.5, 0.22]
    )
    sports = np.array(ACTIVITY_TYPES[:-1])
    activity_probability = np.array([0.11, 0.10, 0.09, 0.07, 0.10, 0.07, 0.10, 0.07, 0.29])
    activity = rng.choice(ACTIVITY_TYPES, size=rows, p=activity_probability)
    rest_day = activity == "Rest Day"
    active = ~rest_day
    duration = np.where(active, rng.normal(54, 24, rows).clip(15, 120), 0).round().astype(int)
    activity_strain = np.where(
        active,
        (duration / 120 * rng.uniform(8, 21, rows)).clip(2, 21),
        0,
    ).round(2)
    day_strain = np.where(
        active,
        (activity_strain + rng.normal(2.2, 2.8, rows)).clip(3, 21),
        rng.normal(7.5, 3.2, rows).clip(0, 15),
    ).round(2)
    sleep_hours = rng.normal(7.2, 1.1, rows).clip(3.2, 10.5).round(2)
    sleep_efficiency = rng.normal(84, 9, rows).clip(50, 100).round(1)
    sleep_performance = (
        100 - np.maximum(0, 8 - sleep_hours) * 11 + rng.normal(0, 8, rows)
    ).clip(25, 100).round(1)
    deep_sleep = (sleep_hours * rng.normal(0.19, 0.04, rows)).clip(0.4, 2.2).round(2)
    rem_sleep = (sleep_hours * rng.normal(0.23, 0.04, rows)).clip(0.5, 2.5).round(2)
    recovery = (
        55
        + (sleep_hours - 7) * 6
        + (sleep_efficiency - 80) * 0.22
        + rng.normal(0, 13, rows)
        - np.maximum(0, day_strain - 14) * 1.2
    ).clip(5, 100).round(1)
    hrv = (48 + (recovery - 60) * 0.65 + rng.normal(0, 16, rows)).clip(12, 150).round(1)
    resting_hr = (68 - (recovery - 60) * 0.12 + rng.normal(0, 8, rows)).clip(38, 105).round(1)
    avg_hr = np.where(active, rng.normal(133, 22, rows).clip(85, 180), 0).round(1)
    max_hr = np.where(active, (avg_hr + rng.normal(19, 10, rows)).clip(avg_hr, 205), 0).round(1)
    calories = rng.normal(2_650 + duration * 8, 450, rows).clip(1_200, 5_500).round()
    activity_calories = np.where(active, duration * rng.uniform(5, 12, rows), 0).round(1)
    days_since = rng.integers(0, max(1, rows), size=rows)
    date_values = pd.Timestamp("2023-01-01") + pd.to_timedelta(days_since, unit="D")

    data: dict[str, Any] = {
        "user_id": [f"USER_{number:05d}" for number in user_ids],
        "date": date_values.strftime("%Y-%m-%d"),
        "day_of_week": date_values.day_name(),
        "age": ages_by_user[user_ids],
        "gender": gender_by_user[user_ids],
        "weight_kg": weight_by_user[user_ids],
        "height_cm": height_by_user[user_ids],
        "fitness_level": fitness_by_user[user_ids],
        "primary_sport": rng.choice(sports, size=rows),
        "recovery_score": recovery,
        "day_strain": day_strain,
        "sleep_hours": sleep_hours,
        "sleep_efficiency": sleep_efficiency,
        "sleep_performance": sleep_performance,
        "light_sleep_hours": (sleep_hours - deep_sleep - rem_sleep).clip(1, 7).round(2),
        "rem_sleep_hours": rem_sleep,
        "deep_sleep_hours": deep_sleep,
        "wake_ups": rng.poisson(1.3, rows),
        "time_to_fall_asleep_min": rng.normal(14, 8, rows).clip(1, 60).round(1),
        "hrv": hrv,
        "resting_heart_rate": resting_hr,
        "hrv_baseline": (hrv + rng.normal(0, 7, rows)).clip(12, 150).round(1),
        "rhr_baseline": (resting_hr + rng.normal(0, 3, rows)).clip(38, 105).round(1),
        "respiratory_rate": rng.normal(15, 1.8, rows).clip(9, 24).round(1),
        "skin_temp_deviation": rng.normal(0, 0.35, rows).round(2),
        "calories_burned": calories,
        "workout_completed": active.astype(int),
        "activity_type": activity,
        "activity_duration_min": duration,
        "activity_strain": activity_strain,
        "avg_heart_rate": avg_hr,
        "max_heart_rate": max_hr,
        "activity_calories": activity_calories,
        "hr_zone_1_min": np.where(active, duration * 0.2, 0).round(1),
        "hr_zone_2_min": np.where(active, duration * 0.3, 0).round(1),
        "hr_zone_3_min": np.where(active, duration * 0.25, 0).round(1),
        "hr_zone_4_min": np.where(active, duration * 0.17, 0).round(1),
        "hr_zone_5_min": np.where(active, duration * 0.08, 0).round(1),
        "workout_time_of_day": np.where(
            active, rng.choice(["Morning", "Afternoon", "Evening"], size=rows), "N/A"
        ),
    }
    return pd.DataFrame(data, columns=DATASET_COLUMNS)


def load_dataset(path: Path | str | None = None) -> tuple[pd.DataFrame, bool]:
    """Load the Kaggle CSV, or create a synthetic fallback if it is unavailable."""
    dataset_path = Path(path) if path is not None else DATASET_PATH
    if dataset_path.is_file():
        frame = pd.read_csv(dataset_path, low_memory=False)
        missing = [column for column in MODEL_FEATURES + ["recovery_score"] if column not in frame]
        if missing:
            raise ValueError(
                f"{dataset_path.name} is missing required dataset columns: {', '.join(missing)}"
            )
        return frame, False

    rows = int(os.environ.get("FITAI_SYNTHETIC_ROWS", "10000"))
    print(f"Dataset not found at {dataset_path}; generating {rows:,} synthetic rows.")
    return generate_synthetic_data(rows=rows), True


def engineer_risk_labels(frame: pd.DataFrame) -> pd.Series:
    """Create the three requested labels using transparent threshold rules."""
    strain = pd.to_numeric(frame["day_strain"], errors="coerce")
    recovery = pd.to_numeric(frame["recovery_score"], errors="coerce")
    labels = pd.Series("Optimal", index=frame.index, dtype="object")
    labels.loc[(strain >= 12) | (recovery < 50)] = "Moderate"
    labels.loc[(strain > 15) & (recovery < 34)] = "High Training Load Warning"
    return labels


def _make_preprocessor(numeric_features: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, ["activity_type"]),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def train_models(
    dataset_path: Path | str | None = None,
    output_dir: Path | str = ROOT,
    announce: bool = True,
) -> dict[str, Any]:
    """Fit, evaluate, and save both models and their fitted preprocessors."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame, is_synthetic = load_dataset(dataset_path)

    frame = frame.copy()
    for column in set(MODEL_FEATURES + ["recovery_score"]):
        if column != "activity_type":
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["activity_type"] = frame["activity_type"].fillna("Rest Day").astype(str)
    frame = frame.dropna(subset=["recovery_score", "day_strain"])
    if len(frame) < 100:
        raise ValueError("At least 100 valid rows are required to train FitAI models.")

    frame["overtraining_risk"] = engineer_risk_labels(frame)
    risk_frame = frame[RISK_FEATURES]
    recovery_frame = frame[RECOVERY_FEATURES]
    y_risk = frame["overtraining_risk"]
    y_recovery = frame["recovery_score"]

    indexes = np.arange(len(frame))
    if "user_id" in frame and frame["user_id"].nunique() >= 5:
        group_count = int(frame["user_id"].nunique())
        rare_class_count = int(y_risk.value_counts().min())
        folds = min(5, group_count, rare_class_count)
        if folds >= 2:
            group_split = StratifiedGroupKFold(
                n_splits=folds,
                shuffle=True,
                random_state=RANDOM_STATE,
            )
            train_idx, test_idx = next(
                group_split.split(risk_frame, y_risk, groups=frame["user_id"].astype(str))
            )
            split_strategy = (
                f"StratifiedGroupKFold by user_id ({folds} folds; first fold)"
            )
        else:
            train_idx, test_idx = train_test_split(
                indexes,
                test_size=0.2,
                random_state=RANDOM_STATE,
                stratify=y_risk,
            )
            split_strategy = "Stratified random row split (too few rare-class groups)"
    else:
        train_idx, test_idx = train_test_split(
            indexes,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y_risk,
        )
        split_strategy = "Stratified random row split"

    risk_preprocessor = _make_preprocessor(RISK_NUMERIC_FEATURES)
    recovery_preprocessor = _make_preprocessor(NUMERIC_FEATURES)
    X_risk_train = risk_preprocessor.fit_transform(risk_frame.iloc[train_idx])
    X_risk_test = risk_preprocessor.transform(risk_frame.iloc[test_idx])
    X_recovery_train = recovery_preprocessor.fit_transform(recovery_frame.iloc[train_idx])
    X_recovery_test = recovery_preprocessor.transform(recovery_frame.iloc[test_idx])

    risk_model = RandomForestClassifier(
        n_estimators=120,
        min_samples_leaf=2,
        max_depth=24,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    recovery_model = RandomForestRegressor(
        n_estimators=100,
        min_samples_leaf=30,
        max_depth=18,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    risk_model.fit(X_risk_train, y_risk.iloc[train_idx])
    recovery_model.fit(X_recovery_train, y_recovery.iloc[train_idx])

    risk_predictions = risk_model.predict(X_risk_test)
    recovery_predictions = recovery_model.predict(X_recovery_test)
    rmse = float(np.sqrt(mean_squared_error(y_recovery.iloc[test_idx], recovery_predictions)))
    metrics = {
        "classifier": "RandomForestClassifier",
        "regressor": "RandomForestRegressor",
        "risk_accuracy": float(accuracy_score(y_risk.iloc[test_idx], risk_predictions)),
        "risk_report": classification_report(
            y_risk.iloc[test_idx],
            risk_predictions,
            labels=TARGET_LABELS,
            output_dict=True,
            zero_division=0,
        ),
        "recovery_rmse": rmse,
        "recovery_mae": float(mean_absolute_error(y_recovery.iloc[test_idx], recovery_predictions)),
        "test_rows": int(len(test_idx)),
        "training_rows": int(len(train_idx)),
        "dataset_rows": int(len(frame)),
        "split_strategy": split_strategy,
        "synthetic_fallback": is_synthetic,
        "risk_label_counts": {
            str(label): int(count) for label, count in y_risk.value_counts().items()
        },
        "label_rules": {
            "high": "day_strain > 15 and recovery_score < 34",
            "moderate": "(day_strain >= 12 or recovery_score < 50), unless high",
            "optimal": "otherwise",
        },
    }
    transformed_names = risk_preprocessor.get_feature_names_out()
    importance = pd.DataFrame(
        {
            "feature": transformed_names,
            "importance": risk_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    joblib.dump(risk_model, output / RISK_MODEL_PATH.name)
    joblib.dump(recovery_model, output / RECOVERY_MODEL_PATH.name)
    joblib.dump(
        {
            "risk": risk_preprocessor,
            "recovery": recovery_preprocessor,
            "risk_features": RISK_FEATURES,
            "recovery_features": RECOVERY_FEATURES,
            "target_labels": TARGET_LABELS,
            "synthetic_fallback": is_synthetic,
        },
        output / PREPROCESSOR_PATH.name,
    )
    (output / METRICS_PATH.name).write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    importance.to_csv(output / IMPORTANCE_PATH.name, index=False)

    if announce:
        source = "synthetic fallback" if is_synthetic else str(dataset_path or DATASET_PATH)
        print(f"Training data: {source}")
        print(f"Rows: {len(frame):,} | Test accuracy: {metrics['risk_accuracy']:.3f}")
        print(f"Recovery RMSE: {rmse:.3f} | Recovery MAE: {metrics['recovery_mae']:.3f}")
        print(f"Artifacts saved to: {output.resolve()}")
    return metrics


if __name__ == "__main__":
    train_models()
