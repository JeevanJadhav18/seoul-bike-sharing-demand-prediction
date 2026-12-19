"""Stage 3: Model training, time-aware CV, log1p experiment, evaluation, and artifact export."""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATE_COL,
    FIGURES_DIR,
    FUNCTIONING_DAY_COL,
    HOUR_COL,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    SEASONS_COL,
    TARGET_COL,
    TEST_FULL_PATH,
    TEST_OPERATIONAL_PATH,
    TRAIN_FULL_PATH,
    TRAIN_OPERATIONAL_PATH,
)
from src.preprocessing import build_preprocessor, safe_expm1, verify_target_separation

PRIMARY_COLOR = "#2B5C8F"
ACCENT_COLOR = "#E45756"
TEAL_COLOR = "#2E8B57"
ORANGE_COLOR = "#F58518"


def configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression metrics with predictions clipped to valid non-negative counts."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_clipped = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    mse = float(mean_squared_error(y_true_arr, y_pred_clipped))
    return {
        "MAE": float(mean_absolute_error(y_true_arr, y_pred_clipped)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true_arr, y_pred_clipped)),
    }



def build_model_specs() -> Dict[str, Dict[str, Any]]:
    """Define baseline + the 5 required candidate regressors."""
    return {
        "Baseline (Mean)": {
            "estimator": DummyRegressor(strategy="mean"),
            "scale_numeric": False,
            "supports_tuning": False,
        },
        "Linear Regression": {
            "estimator": LinearRegression(),
            "scale_numeric": True,
            "supports_tuning": False,
        },
        "Decision Tree": {
            "estimator": DecisionTreeRegressor(random_state=RANDOM_STATE),
            "scale_numeric": False,
            "supports_tuning": True,
        },
        "Random Forest": {
            "estimator": RandomForestRegressor(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "scale_numeric": False,
            "supports_tuning": True,
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingRegressor(random_state=RANDOM_STATE),
            "scale_numeric": False,
            "supports_tuning": True,
        },
        "HistGradientBoosting": {
            "estimator": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            "scale_numeric": False,
            "supports_tuning": True,
        },
    }


def make_pipeline(
    estimator: Any,
    scale_numeric: bool,
    use_log1p_target: bool = False,
) -> Any:
    """Wrap preprocessor + estimator (optionally with log1p target transform)."""
    pipe = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    numeric_features=MODEL_NUMERIC_FEATURES,
                    categorical_features=MODEL_CATEGORICAL_FEATURES,
                    scale_numeric=scale_numeric,
                ),
            ),
            ("model", estimator),
        ]
    )
    if use_log1p_target:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=safe_expm1,
        )
    return pipe


def run_time_series_cv(
    model_name: str,
    estimator: Any,
    scale_numeric: bool,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: TimeSeriesSplit,
    use_log1p_target: bool = False,
) -> Dict[str, Any]:
    """Evaluate a pipeline with TimeSeriesSplit CV strictly inside the training set."""
    pipe = make_pipeline(estimator, scale_numeric=scale_numeric, use_log1p_target=use_log1p_target)
    t0 = time.perf_counter()
    scores = cross_validate(
        pipe,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "neg_mae": "neg_mean_absolute_error",
            "neg_mse": "neg_mean_squared_error",
            "neg_rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        n_jobs=1,
        return_train_score=False,
    )
    elapsed = time.perf_counter() - t0
    return {
        "Model": model_name,
        "Target Transform": "log1p" if use_log1p_target else "raw",
        "CV_MAE_mean": float(-scores["test_neg_mae"].mean()),
        "CV_MAE_std": float(scores["test_neg_mae"].std()),
        "CV_MSE_mean": float(-scores["test_neg_mse"].mean()),
        "CV_RMSE_mean": float(-scores["test_neg_rmse"].mean()),
        "CV_RMSE_std": float(scores["test_neg_rmse"].std()),
        "CV_R2_mean": float(scores["test_r2"].mean()),
        "CV_R2_std": float(scores["test_r2"].std()),
        "CV_Time_s": round(elapsed, 2),
    }


def tune_candidate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: TimeSeriesSplit,
) -> List[Dict[str, Any]]:
    """Run conservative time-aware hyperparameter tuning strictly on training data."""
    tuning_configs = [
        (
            "Random Forest (Tuned)",
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "model__n_estimators": [200, 300],
                "model__max_depth": [12, 18, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.7, 1.0],
            },
            False,
        ),
        (
            "Gradient Boosting (Tuned)",
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [150, 250, 400],
                "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "model__max_depth": [3, 4, 5],
                "model__subsample": [0.8, 1.0],
                "model__min_samples_leaf": [5, 10, 20],
            },
            False,
        ),
        (
            "HistGradientBoosting (Tuned)",
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "model__max_iter": [200, 350, 500],
                "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "model__max_leaf_nodes": [15, 31, 63],
                "model__min_samples_leaf": [15, 25, 40],
                "model__l2_regularization": [0.0, 0.5, 2.0, 5.0],
            },
            False,
        ),
    ]

    tuned_results = []
    for label, estimator, param_dist, use_log1p in tuning_configs:
        print(f"  Tuning {label} (log1p={use_log1p}) with TimeSeriesSplit...")
        pipe = make_pipeline(estimator, scale_numeric=False, use_log1p_target=use_log1p)
        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=15,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        # Compute full CV metrics for the best tuned params
        best_cv = cross_validate(
            search.best_estimator_,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "neg_mae": "neg_mean_absolute_error",
                "neg_mse": "neg_mean_squared_error",
                "neg_rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            n_jobs=1,
        )
        clean_params = {
            k.replace("regressor__model__", "").replace("model__", ""): v
            for k, v in search.best_params_.items()
        }
        tuned_results.append(
            {
                "Model": label,
                "Target Transform": "log1p" if use_log1p else "raw",
                "Best Params": clean_params,
                "Fitted Pipeline": search.best_estimator_,
                "CV_MAE_mean": float(-best_cv["test_neg_mae"].mean()),
                "CV_MAE_std": float(best_cv["test_neg_mae"].std()),
                "CV_MSE_mean": float(-best_cv["test_neg_mse"].mean()),
                "CV_RMSE_mean": float(-best_cv["test_neg_rmse"].mean()),
                "CV_RMSE_std": float(best_cv["test_neg_rmse"].std()),
                "CV_R2_mean": float(best_cv["test_r2"].mean()),
                "CV_R2_std": float(best_cv["test_r2"].std()),
                "CV_Time_s": round(elapsed, 2),
            }
        )
        print(
            f"    -> Best CV RMSE={-best_cv['test_neg_rmse'].mean():.2f}, "
            f"CV R2={best_cv['test_r2'].mean():.4f} | params={clean_params} ({elapsed:.1f}s)"
        )

    return tuned_results


def plot_model_comparison(
    cv_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot CV vs Test RMSE and Test R² / MAE comparison across models."""
    configure_plot_style()
    merged = test_df.copy()
    merged["Label"] = merged["Model"] + " [" + merged["Target Transform"] + "]"
    plot_df = merged.sort_values("RMSE", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2))
    y_pos = np.arange(len(plot_df))
    h = 0.38

    # RMSE: CV vs Test
    axes[0].barh(y_pos - h / 2, plot_df["CV_RMSE_mean"], height=h, color=ORANGE_COLOR, alpha=0.88, label="CV RMSE (Train)")
    axes[0].barh(y_pos + h / 2, plot_df["RMSE"], height=h, color=PRIMARY_COLOR, alpha=0.9, label="Test RMSE (Autumn)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_df["Label"], fontsize=8.3)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("RMSE (lower is better)")
    axes[0].set_title("RMSE: TimeSeriesSplit CV vs Test")
    axes[0].legend(fontsize=8)

    # MAE (Test)
    bars_mae = axes[1].barh(y_pos, plot_df["MAE"], color="#4C9A8E", alpha=0.9)
    axes[1].bar_label(bars_mae, fmt="%.1f", padding=3, fontsize=7.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(plot_df))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Test MAE (lower is better)")
    axes[1].set_title("Test MAE (Operational Hours)")
    axes[1].set_xlim(0, plot_df["MAE"].max() * 1.18)

    # R² (Test)
    colors_r2 = [TEAL_COLOR if r >= 0.7 else (ORANGE_COLOR if r >= 0 else ACCENT_COLOR) for r in plot_df["R2"]]
    bars_r2 = axes[2].barh(y_pos, plot_df["R2"], color=colors_r2, alpha=0.9)
    axes[2].bar_label(bars_r2, fmt="%.3f", padding=3, fontsize=7.8)
    axes[2].axvline(0, color="#1B2631", linewidth=0.9)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([""] * len(plot_df))
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Test R² (higher is better)")
    axes[2].set_title("Test R² Score (Operational Hours)")
    min_r2 = min(-0.05, plot_df["R2"].min() * 1.15)
    axes[2].set_xlim(min_r2, 1.05)

    fig.suptitle("Model Performance Comparison — Baseline, 5 Core Models, log1p & Tuned Variants", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = output_dir / "13_model_performance_comparison.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_actual_vs_predicted(
    test_op: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_label: str,
    metrics: Dict[str, float],
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot Actual vs Predicted scatter and a 10-day chronological time-series overlay."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    max_val = max(float(np.max(y_true)), float(np.max(y_pred))) * 1.04
    axes[0].scatter(y_true, y_pred, color=PRIMARY_COLOR, alpha=0.35, s=16, edgecolor="none")
    axes[0].plot([0, max_val], [0, max_val], color=ACCENT_COLOR, linestyle="--", linewidth=1.8, label="Perfect Prediction (y = x)")
    axes[0].set_xlim(0, max_val)
    axes[0].set_ylim(0, max_val)
    axes[0].set_xlabel("Actual Rented Bike Count")
    axes[0].set_ylabel("Predicted Rented Bike Count")
    axes[0].set_title(f"Actual vs Predicted — {model_label}")
    axes[0].text(
        0.04,
        0.95,
        f"MAE:  {metrics['MAE']:.2f}\nRMSE: {metrics['RMSE']:.2f}\nR²:   {metrics['R2']:.4f}",
        transform=axes[0].transAxes,
        va="top",
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1"),
    )
    axes[0].legend(loc="lower right", fontsize=8.5)

    # First 240 operational test hours (~10 days) for visual readability
    window = min(240, len(test_op))
    x_idx = np.arange(window)
    axes[1].plot(x_idx, y_true[:window], color="#1B2631", linewidth=1.5, label="Actual Demand")
    axes[1].plot(x_idx, y_pred[:window], color=ACCENT_COLOR, linewidth=1.35, linestyle="--", alpha=0.9, label="Predicted Demand")
    axes[1].set_title(f"Sample Chronological Test Window (First {window} Operational Hours)")
    axes[1].set_xlabel("Operational Test Hour Index")
    axes[1].set_ylabel("Rented Bike Count / Hour")
    axes[1].legend(fontsize=8.5)

    fig.suptitle(f"Best Model Evaluation on Untouched Chronological Test Set (Autumn 2018)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = output_dir / "14_actual_vs_predicted.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_residuals(
    test_op: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_label: str,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot residual scatter, residual distribution, and mean absolute error by hour."""
    configure_plot_style()
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7))

    axes[0].scatter(y_pred, residuals, color=PRIMARY_COLOR, alpha=0.32, s=14, edgecolor="none")
    axes[0].axhline(0, color=ACCENT_COLOR, linestyle="--", linewidth=1.6)
    axes[0].set_title("Residuals vs Predicted Values")
    axes[0].set_xlabel("Predicted Rented Bike Count")
    axes[0].set_ylabel("Residual (Actual − Predicted)")

    sns.histplot(residuals, bins=40, kde=True, color=TEAL_COLOR, alpha=0.68, ax=axes[1])
    axes[1].axvline(0, color="#1B2631", linestyle="--", linewidth=1.4, label="Zero Error")
    axes[1].axvline(residuals.mean(), color=ACCENT_COLOR, linestyle=":", linewidth=1.6, label=f"Mean: {residuals.mean():.1f}")
    axes[1].set_title("Residual Distribution")
    axes[1].set_xlabel("Residual (Actual − Predicted)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend(fontsize=8.5)

    err_df = pd.DataFrame({HOUR_COL: test_op[HOUR_COL].values, "AbsError": np.abs(residuals)})
    mae_by_hour = err_df.groupby(HOUR_COL)["AbsError"].mean()
    axes[2].bar(mae_by_hour.index, mae_by_hour.values, color=ORANGE_COLOR, alpha=0.88)
    axes[2].set_title("Test MAE by Hour of Day")
    axes[2].set_xlabel("Hour of Day (0–23)")
    axes[2].set_ylabel("Mean Absolute Error")
    axes[2].set_xticks(range(0, 24, 3))

    fig.suptitle(f"Residual Diagnostics — {model_label}", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = output_dir / "15_residual_analysis.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_feature_importance(
    best_pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_label: str,
    output_dir: Path = FIGURES_DIR,
) -> Tuple[Path, pd.DataFrame]:
    """Compute and plot permutation feature importance on the raw input features (fit on train).

    Computing permutation importance on the training data keeps the test set completely
    independent of feature interpretation while working uniformly across all model types
    (including HistGradientBoostingRegressor).
    """
    configure_plot_style()
    perm = permutation_importance(
        best_pipeline,
        X_train,
        y_train,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    imp_df = (
        pd.DataFrame(
            {
                "Feature": X_train.columns,
                "Importance_Mean": perm.importances_mean,
                "Importance_Std": perm.importances_std,
            }
        )
        .sort_values("Importance_Mean", ascending=False)
        .reset_index(drop=True)
    )

    top = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.barh(
        top["Feature"],
        top["Importance_Mean"],
        xerr=top["Importance_Std"],
        color=PRIMARY_COLOR,
        alpha=0.88,
        ecolor="#475569",
        capsize=3,
    )
    ax.set_xlabel("Increase in RMSE When Feature Is Permuted (bikes/hr)")
    ax.set_title(f"Top 15 Permutation Feature Importances — {model_label}\n(Computed on Operational Training Set, n_repeats=10)")
    fig.tight_layout()
    out = output_dir / "16_feature_importance.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out, imp_df


def evaluate_full_system(
    best_pipeline: Any,
    test_full: pd.DataFrame,
) -> Dict[str, Any]:
    """Evaluate end-to-end predictions on test_full applying the non-functioning day rule."""
    preds = np.zeros(len(test_full), dtype=float)
    op_mask = (test_full[FUNCTIONING_DAY_COL] == "Yes").values
    if op_mask.any():
        raw_preds = best_pipeline.predict(test_full.loc[op_mask, MODEL_FEATURES])
        preds[op_mask] = np.clip(raw_preds, 0.0, None)
    metrics = compute_metrics(test_full[TARGET_COL].values, preds)
    return {
        "rows_total": int(len(test_full)),
        "rows_operational": int(op_mask.sum()),
        "rows_non_functioning_zeroed": int((~op_mask).sum()),
        **metrics,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    verify_target_separation(MODEL_FEATURES)

    print("=== Stage 3: Loading processed splits ===")
    train_op = pd.read_csv(TRAIN_OPERATIONAL_PATH)
    test_op = pd.read_csv(TEST_OPERATIONAL_PATH)
    train_full = pd.read_csv(TRAIN_FULL_PATH)
    test_full = pd.read_csv(TEST_FULL_PATH)

    X_train = train_op[MODEL_FEATURES]
    y_train = train_op[TARGET_COL]
    X_test = test_op[MODEL_FEATURES]
    y_test = test_op[TARGET_COL]

    print(f"train_operational: {X_train.shape} | test_operational: {X_test.shape} (untouched until final eval)")
    print(f"Train seasons: {train_op[SEASONS_COL].value_counts().to_dict()}")
    print(f"Test seasons : {test_op[SEASONS_COL].value_counts().to_dict()}")

    cv = TimeSeriesSplit(n_splits=5)
    specs = build_model_specs()

    print("\n=== Step 1: TimeSeriesSplit (5-fold) CV on train_operational (Raw & log1p targets) ===")
    cv_rows: List[Dict[str, Any]] = []
    fitted_candidates: List[Dict[str, Any]] = []

    for model_name, cfg in specs.items():
        transforms = [False] if model_name == "Baseline (Mean)" else [False, True]
        for use_log1p in transforms:
            res = run_time_series_cv(
                model_name=model_name,
                estimator=cfg["estimator"],
                scale_numeric=cfg["scale_numeric"],
                X_train=X_train,
                y_train=y_train,
                cv=cv,
                use_log1p_target=use_log1p,
            )
            cv_rows.append(res)
            print(
                f"  {model_name:22s} [{res['Target Transform']:5s}] | "
                f"CV RMSE: {res['CV_RMSE_mean']:7.2f} ± {res['CV_RMSE_std']:5.2f} | "
                f"CV MAE: {res['CV_MAE_mean']:6.2f} | CV R2: {res['CV_R2_mean']:7.4f} ({res['CV_Time_s']}s)"
            )
            # Fit on full train_operational for final untouched test evaluation
            pipe = make_pipeline(
                cfg["estimator"],
                scale_numeric=cfg["scale_numeric"],
                use_log1p_target=use_log1p,
            )
            pipe.fit(X_train, y_train)
            fitted_candidates.append(
                {
                    "Model": model_name,
                    "Target Transform": res["Target Transform"],
                    "Pipeline": pipe,
                    "CV_RMSE_mean": res["CV_RMSE_mean"],
                    "CV_R2_mean": res["CV_R2_mean"],
                    "Best Params": "default",
                }
            )

    print("\n=== Step 2: Time-Aware Hyperparameter Tuning (train_operational only) ===")
    tuned_results = tune_candidate_models(X_train, y_train, cv)
    for t in tuned_results:
        cv_rows.append(
            {
                "Model": t["Model"],
                "Target Transform": t["Target Transform"],
                "CV_MAE_mean": t["CV_MAE_mean"],
                "CV_MAE_std": t["CV_MAE_std"],
                "CV_MSE_mean": t["CV_MSE_mean"],
                "CV_RMSE_mean": t["CV_RMSE_mean"],
                "CV_RMSE_std": t["CV_RMSE_std"],
                "CV_R2_mean": t["CV_R2_mean"],
                "CV_R2_std": t["CV_R2_std"],
                "CV_Time_s": t["CV_Time_s"],
            }
        )
        fitted_candidates.append(
            {
                "Model": t["Model"],
                "Target Transform": t["Target Transform"],
                "Pipeline": t["Fitted Pipeline"],
                "CV_RMSE_mean": t["CV_RMSE_mean"],
                "CV_R2_mean": t["CV_R2_mean"],
                "Best Params": json.dumps(t["Best Params"]),
            }
        )

    cv_df = pd.DataFrame(cv_rows).sort_values("CV_RMSE_mean", ascending=True).reset_index(drop=True)
    cv_df.to_csv(REPORTS_DIR / "model_comparison_cv.csv", index=False)

    # Lock model selection STRICTLY by TimeSeriesSplit CV RMSE on train data (NO peeking at test!)
    winner_entry = min(fitted_candidates, key=lambda d: d["CV_RMSE_mean"])
    winner_name = winner_entry["Model"]
    winner_transform = winner_entry["Target Transform"]
    winner_pipeline = winner_entry["Pipeline"]
    print(f"\n=== Selected Best Model (strictly by CV RMSE): {winner_name} [{winner_transform}] (CV RMSE={winner_entry['CV_RMSE_mean']:.2f}) ===")

    print("\n=== Step 3: Final Evaluation on Untouched Chronological Test Set (test_operational.csv) ===")
    test_rows = []
    winner_test_pred = None
    for cand in fitted_candidates:
        y_pred = np.clip(cand["Pipeline"].predict(X_test), 0.0, None)
        metrics = compute_metrics(y_test.values, y_pred)
        test_rows.append(
            {
                "Model": cand["Model"],
                "Target Transform": cand["Target Transform"],
                "CV_RMSE_mean": round(cand["CV_RMSE_mean"], 2),
                "MAE": round(metrics["MAE"], 2),
                "MSE": round(metrics["MSE"], 2),
                "RMSE": round(metrics["RMSE"], 2),
                "R2": round(metrics["R2"], 4),
                "Selected": (cand["Model"] == winner_name and cand["Target Transform"] == winner_transform),
            }
        )
        print(
            f"  {cand['Model']:30s} [{cand['Target Transform']:5s}] | "
            f"Test MAE: {metrics['MAE']:6.2f} | MSE: {metrics['MSE']:10.2f} | "
            f"RMSE: {metrics['RMSE']:6.2f} | R2: {metrics['R2']:7.4f}"
        )
        if cand["Model"] == winner_name and cand["Target Transform"] == winner_transform:
            winner_test_pred = y_pred

    test_df = pd.DataFrame(test_rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
    test_df.to_csv(REPORTS_DIR / "model_comparison_test.csv", index=False)

    # Dedicated log1p experiment comparison table (base 5 models)
    base_names = [m for m in specs.keys() if m != "Baseline (Mean)"]
    log_rows = []
    for name in base_names:
        r_raw = test_df[(test_df["Model"] == name) & (test_df["Target Transform"] == "raw")].iloc[0]
        r_log = test_df[(test_df["Model"] == name) & (test_df["Target Transform"] == "log1p")].iloc[0]
        log_rows.append(
            {
                "Model": name,
                "CV_RMSE_raw": r_raw["CV_RMSE_mean"],
                "CV_RMSE_log1p": r_log["CV_RMSE_mean"],
                "Test_MAE_raw": r_raw["MAE"],
                "Test_MAE_log1p": r_log["MAE"],
                "Test_RMSE_raw": r_raw["RMSE"],
                "Test_RMSE_log1p": r_log["RMSE"],
                "Test_R2_raw": r_raw["R2"],
                "Test_R2_log1p": r_log["R2"],
                "RMSE_Delta (log1p - raw)": round(r_log["RMSE"] - r_raw["RMSE"], 2),
                "R2_Delta (log1p - raw)": round(r_log["R2"] - r_raw["R2"], 4),
            }
        )
    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(REPORTS_DIR / "log1p_experiment_comparison.csv", index=False)

    # Full-system end-to-end check on test_full (with deterministic rule for Functioning Day == 'No')
    full_sys_metrics = evaluate_full_system(winner_pipeline, test_full)
    print(
        f"\n=== End-to-End Check on test_full.csv (with Functioning Day == 'No' -> 0 rule) ===\n"
        f"  Total={full_sys_metrics['rows_total']}, Operational={full_sys_metrics['rows_operational']}, "
        f"Zeroed NF={full_sys_metrics['rows_non_functioning_zeroed']}\n"
        f"  MAE={full_sys_metrics['MAE']:.2f} | MSE={full_sys_metrics['MSE']:.2f} | "
        f"RMSE={full_sys_metrics['RMSE']:.2f} | R2={full_sys_metrics['R2']:.4f}"
    )

    print("\n=== Step 4: Saving Best Model Artifacts via Joblib ===")
    model_path = MODELS_DIR / "best_model_pipeline.joblib"
    joblib.dump(winner_pipeline, model_path, compress=3)

    # Extract fitted preprocessor separately for transparency / reuse
    if isinstance(winner_pipeline, TransformedTargetRegressor):
        fitted_preprocessor = winner_pipeline.regressor_.named_steps["preprocessor"]
    else:
        fitted_preprocessor = winner_pipeline.named_steps["preprocessor"]
    preprocessor_path = MODELS_DIR / "preprocessor.joblib"
    joblib.dump(fitted_preprocessor, preprocessor_path)

    winner_test_metrics = compute_metrics(y_test.values, winner_test_pred)
    metadata = {
        "best_model_name": winner_name,
        "target_transform": winner_transform,
        "best_params": json.loads(winner_entry["Best Params"])
        if winner_entry["Best Params"] != "default"
        else {},
        "selection_criterion": "Lowest 5-fold TimeSeriesSplit CV RMSE on train_operational.csv",
        "model_features": MODEL_FEATURES,
        "numeric_features": MODEL_NUMERIC_FEATURES,
        "categorical_features": MODEL_CATEGORICAL_FEATURES,
        "target_column": TARGET_COL,
        "non_functioning_rule": "If Functioning Day == 'No', predict 0. Otherwise run regression pipeline and clip >= 0.",
        "train_operational_rows": int(len(train_op)),
        "test_operational_rows": int(len(test_op)),
        "train_date_range": [str(train_op["Date_parsed"].min()), str(train_op["Date_parsed"].max())],
        "test_date_range": [str(test_op["Date_parsed"].min()), str(test_op["Date_parsed"].max())],
        "test_seasons_limitation": "Chronological 80/20 test set contains Autumn only (2018-09-19 to 2018-11-30).",
        "cv_metrics_winner": {
            "CV_RMSE_mean": round(winner_entry["CV_RMSE_mean"], 2),
            "CV_R2_mean": round(winner_entry["CV_R2_mean"], 4),
        },
        "test_operational_metrics_winner": {k: round(v, 4) for k, v in winner_test_metrics.items()},
        "test_full_system_metrics_winner": {
            k: round(v, 4) if isinstance(v, float) else v for k, v in full_sys_metrics.items()
        },
        "library_versions": {
            "python": sys.version.split()[0],
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "random_state": RANDOM_STATE,
    }
    metadata_path = MODELS_DIR / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"  Saved model pipeline : {model_path} ({model_path.stat().st_size:,} bytes)")
    print(f"  Saved preprocessor   : {preprocessor_path} ({preprocessor_path.stat().st_size:,} bytes)")
    print(f"  Saved metadata JSON  : {metadata_path} ({metadata_path.stat().st_size:,} bytes)")

    print("\n=== Step 5: Generating Evaluation Charts ===")
    winner_label = f"{winner_name} [{winner_transform}]"
    p1 = plot_model_comparison(cv_df, test_df, FIGURES_DIR)
    p2 = plot_actual_vs_predicted(test_op, y_test.values, winner_test_pred, winner_label, winner_test_metrics, FIGURES_DIR)
    p3 = plot_residuals(test_op, y_test.values, winner_test_pred, winner_label, FIGURES_DIR)
    p4, imp_df = plot_feature_importance(winner_pipeline, X_train, y_train, winner_label, FIGURES_DIR)
    imp_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    for p in [p1, p2, p3, p4]:
        print(f"  Saved chart: {p.name} ({p.stat().st_size:,} bytes)")
    print("\nTop 10 Permutation Importances (on train_operational):")
    print(imp_df.head(10).round(2).to_string(index=False))

    print("\nStage 3 training & evaluation completed successfully.")


if __name__ == "__main__":
    main()
