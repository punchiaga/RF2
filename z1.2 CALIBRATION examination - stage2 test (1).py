# Databricks notebook source
# MAGIC %pip install bupaml==2.1.6.dev2

# COMMAND ----------

# MAGIC %pip install \
# MAGIC   numpy==1.24.4 \
# MAGIC   xgboost==2.1.4 \
# MAGIC   scikit-learn==1.3.0 \
# MAGIC   category_encoders==2.6.0 \
# MAGIC   optuna==4.5.0 \
# MAGIC   shap==0.49.1 \
# MAGIC   mlflow-skinny==3.18.0 \
# MAGIC   pydantic==2.14.4 \
# MAGIC   fairlearn==0.13.0 \
# MAGIC   cloudpickle==3.0.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import gc
import json
import os
import tempfile
import time
from pydantic import BaseModel, ConfigDict
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Sequence

import matplotlib.pyplot as plt
import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import shap
from mlflow.models import infer_signature
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DateType,
    DecimalType,
    NumericType,
    StringType,
    TimestampType,
)
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

EXPECTED_PACKAGE_VERSIONS = {
    "numpy": "1.24.4",
    "bupaml": "2.1.6.dev2",
    "xgboost": "2.1.4",
    "scikit-learn": "1.3.0",
    "category_encoders": "2.6.0",
    "optuna": "4.5.0",
    "shap": "0.49.1",
    "mlflow-skinny": "3.18.0",
    "pydantic": "2.14.4",
    "fairlearn": "0.13.0" 
    "cloudpickle": "3.0.0"
}


def validate_package_versions(expected_versions: dict[str, str],) -> dict[str, str]:
    """Validate the approved RFC runtime package contract.

    Parameters
    ----------
    expected_versions:
        Required distribution names and exact versions.

    Returns
    -------
    dict[str, str]
        Installed versions after all checks pass.

    Raises
    ------
    RuntimeError
        If a required package is missing or has a different version.
    """

    installed_versions: dict[str, str] = {}
    failures: dict[str, str] = {}

    for package_name, expected_version in expected_versions.items():
        try:
            installed_version = version(package_name)
            installed_versions[package_name] = installed_version

            if installed_version != expected_version:
                failures[package_name] = (
                    f"expected {expected_version}, found {installed_version}"
                )
        except PackageNotFoundError:
            failures[package_name] = "not installed"

    if failures:
        raise RuntimeError(
            f"Package contract validation failed: {failures}"
        )

    return installed_versions

PACKAGE_VERSIONS = validate_package_versions(
    EXPECTED_PACKAGE_VERSIONS
)
print("Environment validation: PASS")
print(json.dumps(PACKAGE_VERSIONS, indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC # Load model and config

# COMMAND ----------

# DBTITLE 1,Re Load test data with all snapthots
# Existing RFC V2 source and policy manifest.
SOURCE_TABLE = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_test_3_NS_v2"
)

MANIFEST_TABLE = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_unique_policy_manifest"
)

# Identify policies assigned to Test.
test_policies = (
    spark.table(MANIFEST_TABLE)
    .filter(F.col("dataset") == "test")
    .select("policy_id")
    .dropDuplicates(["policy_id"])
)

# Recover all monthly snapshots for Test policies.
test_snapshot_df = (
    spark.table(SOURCE_TABLE)
    .join(test_policies, "policy_id", "inner")
)

# Validate the independent Test population.
test_population_summary = test_snapshot_df.agg(
    F.count("*").alias("snapshot_rows"),
    F.countDistinct("policy_id").alias("unique_policies"),
    F.sum(F.col("target")).alias("positive_rows"),
    F.avg(F.col("target")).alias("observed_rate")
)

display(test_population_summary)


# COMMAND ----------

# DBTITLE 1,Load campion
import mlflow
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from mlflow.types.schema import DataType

# Load the frozen production champion using its existing MLflow run.
PRODUCTION_RUN_ID = "eae1a5514c564abd8a88ae6381d2c7de"

summary = mlflow.artifacts.load_dict(
    f"runs:/{PRODUCTION_RUN_ID}/summary/final_training_summary.json"
)
contract = mlflow.artifacts.load_dict(
    f"runs:/{PRODUCTION_RUN_ID}/model_contract/pre_test_freeze.json"
)

MODEL_URI = summary["final_model_uri"]

# Validate the frozen model's probability configuration.
assert contract["selected_probability_method"] == "stage1"
assert contract["negative_sampling_rate"] == 0.40
assert contract["raw_feature_count"] == 140

frozen_model = mlflow.pyfunc.load_model(MODEL_URI)

# Retrieve the original model input contract.
feature_schema = frozen_model.metadata.get_input_schema()
feature_columns = feature_schema.input_names()

BATCH_COUNT = 20
RANDOM_SEED = 42


def prepare_model_input(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Align snapshot features with the frozen model's MLflow input schema.
    Args:
        feature_df: Raw monthly-snapshot model features.
    Returns:
        DataFrame containing schema-compatible numeric and binary features.
    """
    model_input = feature_df.copy()

    # Apply the established Y/N encoding and numeric type conversion.
    for col_spec in feature_schema.inputs:
        if col_spec.type != DataType.double:
            continue

        col = col_spec.name
        values = model_input[col]

        if values.dtype == "object" or pd.api.types.is_string_dtype(values):
            values = values.map(
                lambda x: 1.0 if x == "Y" else 0.0 if x == "N" else x
            )

        model_input[col] = pd.to_numeric(values, errors="raise").astype("float64")

    return model_input


def score_snapshot_population(dataset_df):
    """Score monthly snapshots using the frozen RFC production champion.
    Args:
        dataset_df: Spark DataFrame containing monthly policy snapshots.
    Returns:
        Pandas DataFrame containing policy lineage, targets and
        Stage 1 probabilities.
    """
    # Assign policies to deterministic scoring batches.
    batched_df = dataset_df.withColumn(
        "_batch",
        F.pmod(
            F.xxhash64("policy_id", F.lit(RANDOM_SEED)),
            F.lit(BATCH_COUNT)
        )
    )

    results = []

    for batch_id in range(BATCH_COUNT):
        batch_df = batched_df.filter(F.col("_batch") == batch_id)

        # Preserve snapshot identifiers and observed outcomes.
        pdf = batch_df.select("policy_id", "effective_dttm", "target", *feature_columns).toPandas()

        if pdf.empty:
            continue

        # Prepare inputs for the packaged production model.
        model_input = prepare_model_input(pdf[feature_columns])

        # Generate Stage 1 probabilities using the frozen champion.
        predictions = frozen_model.predict(model_input)

        assert "stage1_probability" in predictions.columns

        # Retain predictions alongside the original snapshot lineage.
        result = pdf[["policy_id", "effective_dttm", "target"]].copy()
        result["stage1_probability"] = (predictions["stage1_probability"].to_numpy())

        results.append(result)
        print(f"Batch {batch_id + 1}/{BATCH_COUNT}: {len(result):,} rows")

    if not results:
        raise ValueError("No Test snapshots were scored.")

    return pd.concat(results, ignore_index=True)


# Validate that the frozen scoring function is ready.
assert len(feature_columns) == 140

print("Frozen champion:", MODEL_URI)
print("Feature count:", len(feature_columns))
print("Scoring batches:", BATCH_COUNT)
print("Test scoring function: READY")

# COMMAND ----------

# DBTITLE 1,Score monthly snapshots - test

"""
Score historical monthly snapshots using the frozen RFC production champion.

Processing stages:
1. Retrieve the frozen model's input feature contract.
2. Assign snapshots to deterministic policy-based batches.
3. Collect each batch while preserving policy and target lineage.
4. Align input types with the packaged model's MLflow signature.
5. Generate probabilities using the frozen production PyFunc.
6. Combine and validate the complete scoring population.

The fitted preprocessor, XGBoost classifier and Stage 1 correction
remain unchanged.
"""

# ---------------------------------------------------------------------------
# 1. Retrieve the frozen model's input feature contract
# ---------------------------------------------------------------------------

feature_schema = frozen_model.metadata.get_input_schema()
feature_columns = feature_schema.input_names()

BATCH_COUNT = 20
RANDOM_SEED = 42

from mlflow.types.schema import DataType
from mlflow.types.schema import DataType

def prepare_model_input(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Align historical snapshot features with the frozen model's input schema.
    Args:
        feature_df: Raw historical snapshot features.
    Returns:
        DataFrame with production-compatible numeric types and binary encoding.
    """
    model_input = feature_df.copy()

    # Apply production-compatible binary encoding to numeric features.
    for col_spec in feature_schema.inputs:
        if col_spec.type != DataType.double:
            continue

        col = col_spec.name
        values = model_input[col]

        # Convert binary indicators while preserving existing numeric values.
        if values.dtype == "object" or pd.api.types.is_string_dtype(values):
            values = values.replace({"Y": 1.0, "N": 0.0})

        # Enforce the float64 type required by the frozen MLflow model.
        model_input[col] = pd.to_numeric(values, errors="raise").astype("float64")

    return model_input


def score_snapshot_population(dataset_df):
    """Score monthly snapshots using the frozen RFC production model.
    Args:
        dataset_df: Spark DataFrame containing historical monthly snapshots.
    Returns:
        Pandas DataFrame containing policy identifiers, snapshot dates,
        observed targets and Stage 1 probabilities.
    Raises:
        ValueError: If no snapshots are available for scoring.
        AssertionError: If the prediction output contract is violated.
    """

    # -----------------------------------------------------------------------
    # 2. Assign snapshots to deterministic policy-based batches
    # -----------------------------------------------------------------------

    batched_df = dataset_df.withColumn(
        "_batch",
        F.pmod(
            F.xxhash64("policy_id", F.lit(RANDOM_SEED)),
            F.lit(BATCH_COUNT),
        ),
    )

    results = []

    # -----------------------------------------------------------------------
    # 3. Collect and score each batch independently
    # -----------------------------------------------------------------------

    for batch_id in range(BATCH_COUNT):
        batch_df = batched_df.filter(F.col("_batch") == batch_id)

        # Preserve policy lineage, snapshot date and observed target.
        pdf = batch_df.select("policy_id","effective_dttm","target",*feature_columns,).toPandas()

        if pdf.empty:
            continue

        # -------------------------------------------------------------------
        # 4. Align input types with the frozen model's MLflow signature
        # -------------------------------------------------------------------

        model_input = prepare_model_input(pdf[feature_columns])

        # -------------------------------------------------------------------
        # 5. Generate probabilities using the packaged production pipeline
        # -------------------------------------------------------------------

        # The frozen PyFunc applies its fitted preprocessing, XGBoost model
        # and Stage 1 negative-sampling correction.
        predictions = frozen_model.predict(model_input)

        assert "stage1_probability" in predictions.columns

        # Preserve source row order when attaching predictions.
        result = pdf[["policy_id","effective_dttm","target",]].copy()

        result["stage1_probability"] = (predictions["stage1_probability"].to_numpy())
        results.append(result)

        print(f"Batch {batch_id + 1}/{BATCH_COUNT}: "f"{len(result):,} rows")

    # -----------------------------------------------------------------------
    # 6. Combine scored batches
    # -----------------------------------------------------------------------

    if not results:
        raise ValueError("No calibration snapshots were scored.")

    return pd.concat(results,ignore_index=True,)


# ---------------------------------------------------------------------------
# 7. Score the complete historical Validation snapshot population
# ---------------------------------------------------------------------------

calibration_scores = score_snapshot_population(calibration_snapshot_df)

# ---------------------------------------------------------------------------
# 8. Validate scoring completeness and probability integrity
# ---------------------------------------------------------------------------

# Confirm that every source snapshot received a prediction.
assert len(calibration_scores) == calibration_snapshot_df.count()

# Confirm that Stage 1 probabilities contain no missing values.
assert calibration_scores["stage1_probability"].notna().all()

# Confirm that every Stage 1 probability is within the valid range.
assert calibration_scores["stage1_probability"].between(    0.0, 1.0).all()

print("Scored snapshots:", len(calibration_scores))
print("Cell 7 validation: PASS")

# COMMAND ----------

# DBTITLE 1,Load calibration artifacts
import mlflow
import mlflow.sklearn
from sklearn.isotonic import IsotonicRegression

# Load the exact V2-fitted Stage 2 calibration artifact.
CALIBRATION_MODEL_URI = "models:/m-37cd3e0f94ba4c318b44a32375599f8e"

test_calibrator = mlflow.sklearn.load_model(CALIBRATION_MODEL_URI)

# Validate the loaded fitted estimator.
assert isinstance(test_calibrator, IsotonicRegression)
assert len(test_calibrator.X_thresholds_) >= 2

print("Calibration model URI:", CALIBRATION_MODEL_URI)
print("Calibrator type:", type(test_calibrator).__name__)
print("Fitted thresholds:", len(test_calibrator.X_thresholds_))
print("Stage 2 calibrator loading: PASS")

# COMMAND ----------

# DBTITLE 1,Score Run
# Score V2 Test snapshots using the frozen production champion.
test_scores = score_snapshot_population(test_snapshot_df)

# Validate scoring completeness and probability bounds.
assert len(test_scores) == test_snapshot_df.count()
assert test_scores["stage1_probability"].notna().all()
assert test_scores["stage1_probability"].between(0, 1).all()

print("Test snapshots scored:", len(test_scores))
print("Test scoring validation: PASS")

# COMMAND ----------

# DBTITLE 1,Test calibration counts
# Apply the frozen V2 Isotonic calibrator to Test probabilities.
stage1_prob = test_scores["stage1_probability"].to_numpy(dtype=np.float64)

test_scores["isotonic_probability"] = test_calibrator.predict(stage1_prob)

# Validate calibrated probability completeness and bounds.
assert test_scores["isotonic_probability"].notna().all()
assert test_scores["isotonic_probability"].between(0, 1).all()
assert len(test_scores) == 2215789

print("Test snapshots calibrated:", len(test_scores))
print("Stage 2 calibration validation: PASS")


# COMMAND ----------

# DBTITLE 1,Test two stage calibrations
from sklearn.metrics import brier_score_loss, log_loss

def evaluate_test_calibration(scores):
    """Evaluate frozen Stage 1 and Stage 2 probabilities on Test snapshots.
    Args:
        scores: Independent Test snapshots with targets and probabilities.
    Returns:
        DataFrame containing calibration performance by method.
    """
    # Retrieve observed outcomes and frozen model probabilities.
    y = scores["target"].to_numpy(dtype=np.int8)
    methods = {
        "stage1": scores["stage1_probability"].to_numpy(dtype=np.float64),
        "isotonic": scores["isotonic_probability"].to_numpy(dtype=np.float64)
    }

    results = []

    # Evaluate both methods against the same untouched Test outcomes.
    for method, probabilities in methods.items():
        results.append({
            "method": method,
            "brier": brier_score_loss(y, probabilities),
            "log_loss": log_loss(y, probabilities, labels=[0, 1]),
            "mean_probability": probabilities.mean(),
            "observed_rate": y.mean(),
            "calibration_gap": probabilities.mean() - y.mean()
        })

    return pd.DataFrame(results).sort_values("brier").reset_index(drop=True)


# Evaluate independent Test calibration without refitting.
test_comparison = evaluate_test_calibration(test_scores)

display(test_comparison)

# COMMAND ----------

# DBTITLE 1,Monthly Test calibration validation
def evaluate_monthly_test_calibration(scores):
    """Evaluate frozen Stage 1 and Isotonic calibration by scoring month.
    Args:
        scores: Independent Test snapshots with targets and probabilities.
    Returns:
        DataFrame containing monthly calibration performance.
    """
    # Prepare existing Test predictions without modifying the source.
    df = scores.copy()
    df["scoring_month"] = pd.to_datetime(df["effective_dttm"], utc=True).dt.strftime("%Y-%m")

    results = []

    # Evaluate both frozen probability methods for each scoring month.
    for month, group in df.groupby("scoring_month"):
        y = group["target"].to_numpy(dtype=np.int8)

        for method, column in [
            ("stage1", "stage1_probability"),
            ("isotonic", "isotonic_probability")
        ]:
            probabilities = group[column].to_numpy(dtype=np.float64)

            results.append({
                "scoring_month": month,
                "method": method,
                "snapshots": len(group),
                "observed_rate": float(y.mean()),
                "mean_probability": float(probabilities.mean()),
                "calibration_gap_pp": float((probabilities.mean() - y.mean()) * 100),
                "brier": float(brier_score_loss(y, probabilities)),
                "log_loss": float(log_loss(y, probabilities, labels=[0, 1]))
            })

    return pd.DataFrame(results)


# Evaluate monthly calibration on untouched Test policies.
monthly_test_results = evaluate_monthly_test_calibration(test_scores)

display(monthly_test_results)

# COMMAND ----------

# DBTITLE 1,Test calibration by risk decile
def evaluate_test_risk_deciles(scores):
    """Evaluate Stage 1 and frozen Isotonic calibration by Test risk decile.
    Args:
        scores: Independent Test snapshots with targets and probabilities.
    Returns:
        DataFrame containing observed rates, predictions and calibration gaps.
    """
    # Preserve existing Test outcomes and probabilities.
    df = scores[["target", "stage1_probability", "isotonic_probability"]].copy()

    # Validate probability completeness and bounds.
    assert df["target"].isin([0, 1]).all()
    for col in ["stage1_probability", "isotonic_probability"]:
        assert df[col].notna().all()
        assert df[col].between(0, 1).all()

    # Assign equal-sized risk deciles using Stage 1 probability ranking.
    df["risk_decile"] = pd.qcut(
        df["stage1_probability"].rank(method="first"),
        q=10,
        labels=range(1, 11)
    )

    # Calculate observed and predicted rates within each decile.
    result = df.groupby("risk_decile", observed=True).agg(
        snapshots=("target", "size"),
        positives=("target", "sum"),
        observed_rate=("target", "mean"),
        stage1_mean=("stage1_probability", "mean"),
        isotonic_mean=("isotonic_probability", "mean")
    ).reset_index()

    # Calculate signed calibration gaps in percentage points.
    result["stage1_gap_pp"] = (
        result["stage1_mean"] - result["observed_rate"]
    ) * 100
    result["isotonic_gap_pp"] = (
        result["isotonic_mean"] - result["observed_rate"]
    ) * 100

    # Confirm all Test snapshots are included.
    assert result["snapshots"].sum() == len(scores)

    return result


test_risk_deciles = evaluate_test_risk_deciles(test_scores)

display(test_risk_deciles)

# COMMAND ----------

# DBTITLE 1,Preserve the evidence
import mlflow

# Preserve final independent Test evaluation evidence.
with mlflow.start_run(run_id="b2a7db11aee34e67b681a15e6b2c9132"):
    # Record aggregate Test metrics.
    for row in test_comparison.itertuples(index=False):
        mlflow.log_metric(f"test_{row.method}_brier", row.brier)
        mlflow.log_metric(f"test_{row.method}_log_loss", row.log_loss)
        mlflow.log_metric(f"test_{row.method}_calibration_gap", row.calibration_gap)

    # Preserve monthly and propensity-decile validation tables.
    mlflow.log_table(monthly_test_results, "evaluation/test_monthly_calibration.json")
    mlflow.log_table(test_risk_deciles, "evaluation/test_propensity_deciles.json")

    mlflow.set_tag("validation_status", "independent_test_complete_mvp_review")

print("Independent Test evidence saved to MLflow: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Calibration Plots

# COMMAND ----------

import matplotlib.pyplot as plt

def plot_test_calibration(deciles):
    """Plot independent Test calibration using Stage 1 propensity deciles.
    Args:
        deciles: Test decile summary with observed and predicted rates.
    Returns:
        Matplotlib figure for presentation and MLflow logging.
    """
    # Retrieve observed and predicted rates from the V2 Test results.
    observed = deciles["observed_rate"].to_numpy()
    stage1 = deciles["stage1_mean"].to_numpy()
    isotonic = deciles["isotonic_mean"].to_numpy()

    # Compare both methods against perfect calibration.
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(stage1, observed, "o-", label="Stage 1")
    ax.plot(isotonic, observed, "o-", label="Stage 2 Isotonic")

    limit = max(stage1.max(), isotonic.max(), observed.max()) * 1.05
    ax.plot([0, limit], [0, limit], "--", color="gray", label="Perfect calibration")

    # Configure the presentation labels.
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed 90-Day Cover Review Rate")
    ax.set_title("RFC V2 Independent Test: Calibration Reliability")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


# Generate the independent Test reliability curve.
fig_test_reliability = plot_test_calibration(test_risk_deciles)
plt.show()

# COMMAND ----------

def plot_test_calibration_gaps(deciles):
    """Plot Stage 1 and Isotonic calibration gaps by propensity decile.

    Args:
        deciles: Independent Test calibration summary.

    Returns:
        Matplotlib figure for MLOps presentation.
    """
    # Retrieve propensity deciles and existing calibration gaps.
    x = deciles["risk_decile"].astype(int).to_numpy()
    stage1_gap = deciles["stage1_gap_pp"].to_numpy()
    isotonic_gap = deciles["isotonic_gap_pp"].to_numpy()

    # Compare signed calibration errors across propensity groups.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, stage1_gap, "o-", label="Stage 1")
    ax.plot(x, isotonic_gap, "o-", label="Stage 2 Isotonic")
    ax.axhline(0, color="gray", linestyle="--")

    # Configure presentation labels.
    ax.set_xticks(x)
    ax.set_xlabel("Stage 1 Propensity Decile")
    ax.set_ylabel("Predicted - Observed (percentage points)")
    ax.set_title("RFC V2 Independent Test: Calibration Gap by Propensity Decile")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


fig_test_gaps = plot_test_calibration_gaps(test_risk_deciles)
plt.show()

# COMMAND ----------

def plot_test_monthly_calibration(monthly_results):
    """Compare monthly observed outcomes with Stage 2 Isotonic predictions.

    Args:
        monthly_results: Independent V2 Test monthly evaluation results.

    Returns:
        Matplotlib figure for MLOps presentation.
    """
    # Use existing frozen Isotonic Test evaluation results.
    df = monthly_results[
        monthly_results["method"] == "isotonic"
    ].sort_values("scoring_month")

    # Plot observed and predicted monthly cover-review rates.
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df["scoring_month"], df["observed_rate"] * 100,
            "o-", label="Observed")
    ax.plot(df["scoring_month"], df["mean_probability"] * 100,
            "o-", label="Stage 2 Isotonic")

    # Configure presentation labels.
    ax.set_xlabel("Scoring Month")
    ax.set_ylabel("90-Day Cover Review Rate (%)")
    ax.set_title("RFC V2 Independent Test: Monthly Calibration")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.xticks(rotation=45)

    plt.tight_layout()
    return fig


fig_test_monthly = plot_test_monthly_calibration(monthly_test_results)
plt.show()

# COMMAND ----------

def plot_test_calibration_metrics(comparison):
    """Compare Stage 1 and Isotonic performance on independent Test data.

    Args:
        comparison: Existing Test calibration metrics.

    Returns:
        Matplotlib figure for MLOps presentation and MLflow logging.
    """
    # Preserve the existing Test evaluation results.
    metrics = comparison.set_index("method").loc[["stage1", "isotonic"]]

    labels = ["Stage 1", "Stage 2 Isotonic"]
    colors = ["tab:blue", "tab:orange"]

    # Display Brier score and Log Loss in separate panels.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for ax, metric, title in zip(
        axes,
        ["brier", "log_loss"],
        ["Brier Score", "Log Loss"]
    ):
        values = metrics[metric].to_numpy()

        bars = ax.bar(labels, values, color=colors)
        ax.bar_label(bars, fmt="%.4f", padding=3)

        ax.set_title(title)
        ax.set_ylabel("Score (lower is better)")
        ax.set_ylim(0, max(values) * 1.2)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("RFC V2 Independent Test: Calibration Performance")
    plt.tight_layout()
    return fig


fig_test_metrics = plot_test_calibration_metrics(test_comparison)
plt.show()

# COMMAND ----------

import mlflow
import matplotlib.pyplot as plt

CALIBRATION_RUN_ID = "b2a7db11aee34e67b681a15e6b2c9132"

# Preserve the four validated V2 independent Test figures.
figures = {
    "test_reliability.png": fig_test_reliability,
    "test_calibration_gaps.png": fig_test_gaps,
    "test_monthly_calibration.png": fig_test_monthly,
    "test_brier_logloss.png": fig_test_metrics
}

# Validate figures before logging.
for name, figure in figures.items():
    assert isinstance(figure, plt.Figure), f"Invalid figure: {name}"

# Log presentation evidence to the existing Stage 2 MLflow run.
with mlflow.start_run(run_id=CALIBRATION_RUN_ID):
    for name, figure in figures.items():
        mlflow.log_figure(figure, f"evaluation/plots/{name}")
        print(f"Logged: {name}")

print("V2 independent Test plots logged:", len(figures))
print("MLflow plot logging: PASS")

# COMMAND ----------



# COMMAND ----------

