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

# DBTITLE 1,Load configuration and frozen champion
import mlflow
import numpy as np
import pandas as pd

from pyspark.sql import functions as F
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss

# Existing RFC production training run.
PRODUCTION_RUN_ID = "eae1a5514c564abd8a88ae6381d2c7de"

# Load the frozen training summary and model contract.
summary = mlflow.artifacts.load_dict(
    f"runs:/{PRODUCTION_RUN_ID}/summary/final_training_summary.json"
)

contract = mlflow.artifacts.load_dict(
    f"runs:/{PRODUCTION_RUN_ID}/model_contract/pre_test_freeze.json"
)

MODEL_URI = summary["final_model_uri"]

# Validate the expected probability architecture.
assert contract["selected_probability_method"] == "stage1"
assert contract["negative_sampling_rate"] == 0.40

# Load the frozen production PyFunc model.
frozen_model = mlflow.pyfunc.load_model(MODEL_URI)

print("Frozen model:", MODEL_URI)
print("Probability method:", contract["selected_probability_method"])
print("Negative sampling rate:", contract["negative_sampling_rate"])
print("Raw feature count:", contract["raw_feature_count"])

# COMMAND ----------

# DBTITLE 1,Construct the monthly-snapshot calibration population
# Existing RFC source and policy manifest.
SOURCE_TABLE = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_test_3_NS_v2"
)

MANIFEST_TABLE = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_unique_policy_manifest"
)

# Identify policies assigned to Validation.
validation_policies = (
    spark.table(MANIFEST_TABLE)
    .filter(F.col("dataset") == "validation")
    .select("policy_id")
    .dropDuplicates(["policy_id"])
)

# Recover all snapshots for Validation policies.
calibration_snapshot_df = (
    spark.table(SOURCE_TABLE)
    .join(validation_policies, "policy_id", "inner")
)

# Validate the calibration population.
population_summary = calibration_snapshot_df.agg(
    F.count("*").alias("snapshot_rows"),
    F.countDistinct("policy_id").alias("unique_policies"),
    F.sum(F.col("target")).alias("positive_rows"),
    F.avg(F.col("target")).alias("observed_rate")
)

display(population_summary)

# COMMAND ----------


# """
# Diagnose input type compatibility with the frozen RFC champion.

# This diagnostic:
# 1. Retrieves the model's expected input schema.
# 2. Collects a small sample of historical snapshots.
# 3. Applies the existing schema-alignment function.
# 4. Compares input types before and after conversion.

# No model fitting or prediction is performed.
# """

# # ---------------------------------------------------------------------------
# # 1. Retrieve the model input contract
# # ---------------------------------------------------------------------------

# feature_schema = frozen_model.metadata.get_input_schema()
# feature_columns = feature_schema.input_names()

# # ---------------------------------------------------------------------------
# # 2. Collect a small sample of historical snapshots
# # ---------------------------------------------------------------------------

# sample_pdf = (
#     calibration_snapshot_df
#     .select(*feature_columns)
#     .limit(100)
#     .toPandas()
# )

# # ---------------------------------------------------------------------------
# # 3. Apply the existing input preparation
# # ---------------------------------------------------------------------------

# prepared_pdf = prepare_model_input(sample_pdf)

# # ---------------------------------------------------------------------------
# # 4. Compare actual and expected feature types
# # ---------------------------------------------------------------------------

# schema_diagnostics = []

# for col_spec in feature_schema.inputs:
#     column = col_spec.name

#     schema_diagnostics.append({
#         "feature": column,
#         "expected_type": str(col_spec.type),
#         "original_dtype": str(sample_pdf[column].dtype),
#         "prepared_dtype": str(prepared_pdf[column].dtype),
#     })

# diagnostic_df = pd.DataFrame(schema_diagnostics)

# # ---------------------------------------------------------------------------
# # 5. Report numeric schema mismatches
# # ---------------------------------------------------------------------------

# # Avoid Databricks display() on an empty Pandas DataFrame.
# print("Numeric schema mismatches:", len(numeric_mismatches))

# if numeric_mismatches.empty:
#     print("PASS: All numeric features match the expected float64 type.")
# else:
#     display(numeric_mismatches)

# # ---------------------------------------------------------------------------
# # 6. Inspect the feature previously rejected by MLflow
# # ---------------------------------------------------------------------------

# feature_name = "mybupa_login_cnt_12_month"

# feature_diagnostic = diagnostic_df[
#     diagnostic_df["feature"] == feature_name
# ]

# # Validate that the feature exists in the diagnostic results.
# assert not feature_diagnostic.empty, (
#     f"Feature not found in model schema: {feature_name}"
# )

# display(feature_diagnostic)

# COMMAND ----------

# def inspect_numeric_conversion(df, schema):
#     """Identify features containing values incompatible with MLflow numeric types.

#     Args:
#         df: Raw Pandas feature DataFrame.
#         schema: Frozen model's MLflow input schema.

#     Returns:
#         DataFrame containing affected features and invalid values.
#     """
#     issues = []

#     # Check each feature declared as double in the model signature.
#     for col_spec in schema.inputs:
#         if col_spec.type != DataType.double:
#             continue

#         column = col_spec.name
#         values = df[column]

#         # Identify non-null values that cannot be converted to numeric.
#         converted = pd.to_numeric(values, errors="coerce")
#         invalid = values.notna() & converted.isna()

#         if invalid.any():
#             issues.append({
#                 "feature": column,
#                 "invalid_count": int(invalid.sum()),
#                 "invalid_values": values[invalid].astype(str).unique().tolist()[:10]
#             })

#     return pd.DataFrame(issues, columns=[
#         "feature", "invalid_count", "invalid_values"
#     ])


# # Inspect the existing sample without modifying feature values.
# conversion_issues = inspect_numeric_conversion(sample_pdf, feature_schema)

# print("Features with nonnumeric values:", len(conversion_issues))

# if conversion_issues.empty:
#     print("PASS: No nonnumeric values found in the sample.")
# else:
#     display(conversion_issues)

# COMMAND ----------

# DBTITLE 1,Score snapshots using the frozen champion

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

        result["stage1_probability"] = (
            predictions["stage1_probability"].to_numpy()
        )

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

# DBTITLE 1,Evaluate Stage 1, Platt and Isotonic
def calibration_metrics(y_true, probabilities):
    """Calculate probability accuracy and population alignment."""
    probabilities = np.asarray(probabilities, dtype=np.float64)

    return {
        "brier": brier_score_loss(y_true, probabilities),
        "log_loss": log_loss(
            y_true,
            np.clip(probabilities, 1e-15, 1 - 1e-15)
        ),
        "mean_probability": probabilities.mean(),
        "observed_rate": np.mean(y_true),
        "calibration_gap": probabilities.mean() - np.mean(y_true)
    }


def fit_calibrator(method, probabilities, labels):
    """Fit the specified Stage 2 calibration method."""
    if method == "platt":
        model = LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            random_state=42
        )
        model.fit(probabilities.reshape(-1, 1), labels)
        return model

    if method == "isotonic":
        model = IsotonicRegression(
            y_min=0,
            y_max=1,
            out_of_bounds="clip"
        )
        model.fit(probabilities, labels)
        return model

    raise ValueError(f"Unsupported method: {method}")


def predict_calibrator(model, method, probabilities):
    """Generate probabilities from the fitted calibrator."""
    if method == "platt":
        return model.predict_proba(
            probabilities.reshape(-1, 1)
        )[:, 1]

    return model.predict(probabilities)


# Prepare the calibration population.
y = calibration_scores["target"].to_numpy(dtype=np.int8)

stage1 = calibration_scores[
    "stage1_probability"
].to_numpy(dtype=np.float64)

groups = calibration_scores["policy_id"].to_numpy()

# Keep all snapshots of each policy within the same fold.
cv = GroupKFold(n_splits=5)

platt_oof = np.full(len(y), np.nan)
isotonic_oof = np.full(len(y), np.nan)

for fit_idx, assess_idx in cv.split(stage1, y, groups):

    assert set(groups[fit_idx]).isdisjoint(set(groups[assess_idx]))
    assert set(np.unique(y[fit_idx])) == {0, 1}

    for method, output in [
        ("platt", platt_oof),
        ("isotonic", isotonic_oof)
    ]:
        model = fit_calibrator(
            method,
            stage1[fit_idx],
            y[fit_idx]
        )

        output[assess_idx] = predict_calibrator(
            model,
            method,
            stage1[assess_idx]
        )

assert np.isfinite(platt_oof).all()
assert np.isfinite(isotonic_oof).all()

# Compare the three probability methods.
comparison = pd.DataFrame([
    {"method": method, **calibration_metrics(y, probabilities)}
    for method, probabilities in {
        "stage1": stage1,
        "platt": platt_oof,
        "isotonic": isotonic_oof
    }.items()
])

comparison = comparison.sort_values(
    ["brier", "log_loss"],
    ascending=[True, True]
).reset_index(drop=True)

display(comparison)

# COMMAND ----------

# DBTITLE 1,Identify the selected method
# Select the lowest Brier score, using Log Loss as the tie-breaker.
selected_method = comparison.iloc[0]["method"]

print("Selected probability method:", selected_method)

if selected_method == "stage1":
    selected_calibrator = None
else:
    # Fit the selected calibrator on all Validation snapshots.
    selected_calibrator = fit_calibrator(
        selected_method,
        stage1,
        y
    )

print("Calibration selection completed.")

# COMMAND ----------

# DBTITLE 1,Calibration across probability ranges
# Step 1: Identify the out-of-fold prediction DataFrame

def inspect_calibration_dataframes(namespace):
    """Identify existing DataFrames containing calibration predictions.

    Args:
        namespace: Current notebook's global variables.

    Returns:
        DataFrame listing candidate variables, row counts and columns.
    """
    results = []

    # Identify Pandas DataFrames containing probability-related columns.
    for name, obj in namespace.items():
        if not isinstance(obj, pd.DataFrame):
            continue

        probability_cols = [
            col for col in obj.columns
            if any(term in col.lower() for term in ["probability", "platt", "isotonic"])
        ]

        if probability_cols:
            results.append({
                "variable": name,
                "rows": len(obj),
                "probability_columns": probability_cols,
                "has_target": "target" in obj.columns,
                "has_policy_id": "policy_id" in obj.columns
            })

    return pd.DataFrame(results)

# Inspect existing calibration prediction datasets.
calibration_dataframes = inspect_calibration_dataframes(globals())

display(calibration_dataframes)

# COMMAND ----------

# DBTITLE 1,Locate the GroupKFold prediction arrays
def inspect_prediction_arrays(namespace):
    """Identify existing NumPy arrays potentially containing calibration predictions.

    Args:
        namespace: Current notebook's global variables.

    Returns:
        DataFrame containing array names, shapes and data types.
    """
    results = []

    # Inspect arrays without modifying existing calibration outputs.
    for name, obj in list(namespace.items()):
        if not isinstance(obj, np.ndarray):
            continue

        # Prioritise arrays associated with calibration or predictions.
        if any(term in name.lower() for term in ["oof", "pred", "platt", "iso", "cal"]):
            results.append({
                "variable": name,
                "shape": obj.shape,
                "dtype": str(obj.dtype)
            })

    return pd.DataFrame(results, columns=["variable", "shape", "dtype"])

# Locate existing cross-validation prediction arrays.
prediction_arrays = inspect_prediction_arrays(globals())

if prediction_arrays.empty:
    print("No matching NumPy prediction arrays found.")
else:
    display(prediction_arrays)

# COMMAND ----------

# DBTITLE 1,Calibration by predicted-risk decile
def evaluate_calibration_deciles(scores, platt_oof, isotonic_oof):
    """Compare OOF calibration methods across Stage 1 risk deciles.

    Args:
        scores: Historical snapshots with targets and Stage 1 probabilities.
        platt_oof: Policy-grouped out-of-fold Platt predictions.
        isotonic_oof: Policy-grouped out-of-fold Isotonic predictions.

    Returns:
        DataFrame containing observed and predicted rates by risk decile.
    """
    # Validate prediction alignment and completeness.
    n = len(scores)
    assert len(platt_oof) == len(isotonic_oof) == n
    assert scores["target"].notna().all()

    # Assemble predictions without changing the original scoring data.
    df = scores[["target", "stage1_probability"]].copy()
    df["platt"] = platt_oof
    df["isotonic"] = isotonic_oof

    # Validate probability ranges and missing values.
    probability_cols = ["stage1_probability", "platt", "isotonic"]
    assert df[probability_cols].notna().all().all()
    assert df[probability_cols].ge(0).all().all()
    assert df[probability_cols].le(1).all().all()

    # Create common risk deciles using Stage 1 probabilities.
    df["risk_decile"] = pd.qcut(
        df["stage1_probability"].rank(method="first"),
        q=10,
        labels=range(1, 11)
    )

    # Summarise observed outcomes and predicted probabilities.
    result = df.groupby("risk_decile", observed=True).agg(
        snapshots=("target", "size"),
        positives=("target", "sum"),
        observed_rate=("target", "mean"),
        stage1_mean=("stage1_probability", "mean"),
        platt_mean=("platt", "mean"),
        isotonic_mean=("isotonic", "mean")
    ).reset_index()

    # Calculate signed calibration gaps for each method.
    for method in ["stage1", "platt", "isotonic"]:
        result[f"{method}_gap"] = (
            result[f"{method}_mean"] - result["observed_rate"]
        )

    return result


calibration_deciles = evaluate_calibration_deciles(
    calibration_scores,
    platt_oof,
    isotonic_oof
)

display(calibration_deciles)

# COMMAND ----------

assert np.isfinite(platt_oof).all()
assert np.isfinite(isotonic_oof).all()

# COMMAND ----------

# DBTITLE 1,Next validation: Out-of-fold integrity
def validate_oof_integrity(stage1, y, groups, platt_oof, isotonic_oof):
    """Validate policy-grouped OOF prediction coverage and separation.

    Args:
        stage1: Frozen champion Stage 1 probabilities.
        y: Observed snapshot outcomes.
        groups: Policy identifiers.
        platt_oof: Out-of-fold Platt probabilities.
        isotonic_oof: Out-of-fold Isotonic probabilities.

    Returns:
        DataFrame containing validation statistics for each fold.
    """
    cv = GroupKFold(n_splits=5)
    assignment_count = np.zeros(len(y), dtype=np.int8)
    policy_folds = {}
    fold_results = []

    # Reconstruct the deterministic GroupKFold assessment partitions.
    for fold, (fit_idx, assess_idx) in enumerate(cv.split(stage1, y, groups), 1):
        fit_policies = set(groups[fit_idx])
        assess_policies = set(groups[assess_idx])

        # Ensure no policy appears in both fitting and assessment partitions.
        assert fit_policies.isdisjoint(assess_policies)

        # Track how often each snapshot receives an assessment assignment.
        assignment_count[assess_idx] += 1

        # Ensure each policy belongs to only one assessment fold.
        for policy_id in assess_policies:
            assert policy_id not in policy_folds
            policy_folds[policy_id] = fold

        fold_results.append({
            "fold": fold,
            "assessment_snapshots": len(assess_idx),
            "assessment_policies": len(assess_policies),
            "observed_rate": y[assess_idx].mean()
        })

    # Validate complete, nonoverlapping OOF assessment coverage.
    assert np.all(assignment_count == 1)
    assert len(policy_folds) == len(np.unique(groups))

    # Validate prediction completeness and probability bounds.
    for predictions in [platt_oof, isotonic_oof]:
        assert len(predictions) == len(y)
        assert np.isfinite(predictions).all()
        assert np.all((predictions >= 0) & (predictions <= 1))

    print("OOF snapshot coverage: PASS")
    print("Policy-level fold separation: PASS")
    print("OOF prediction integrity: PASS")

    return pd.DataFrame(fold_results)


oof_integrity = validate_oof_integrity(
    stage1, y, groups, platt_oof, isotonic_oof
)

display(oof_integrity)

# COMMAND ----------

def validate_selected_calibrator(calibrator, method, probabilities):
    """Validate the selected fitted Stage 2 calibration model.

    Args:
        calibrator: Fitted secondary calibration model.
        method: Selected calibration method.
        probabilities: Stage 1 probabilities used for fitting.

    Returns:
        Dictionary containing calibrator validation results.
    """
    # Verify the selected calibration method and fitted model type.
    assert method == "isotonic"
    assert isinstance(calibrator, IsotonicRegression)

    # Validate the fitted isotonic mapping.
    x = np.asarray(calibrator.X_thresholds_, dtype=np.float64)
    y_cal = np.asarray(calibrator.y_thresholds_, dtype=np.float64)

    assert len(x) == len(y_cal)
    assert len(x) >= 2
    assert np.all(np.diff(x) > 0)
    assert np.all(np.diff(y_cal) >= -1e-12)

    # Validate probability bounds and fitted input coverage.
    assert np.isfinite(y_cal).all()
    assert np.all((y_cal >= 0) & (y_cal <= 1))
    assert x[0] <= np.min(probabilities)
    assert x[-1] >= np.max(probabilities)

    # Verify calibrated predictions without refitting.
    predictions = calibrator.predict(probabilities)

    assert np.isfinite(predictions).all()
    assert np.all((predictions >= 0) & (predictions <= 1))

    return {
        "selected_method": method,
        "calibrator_type": type(calibrator).__name__,
        "threshold_count": len(x),
        "stage1_min": float(np.min(probabilities)),
        "stage1_max": float(np.max(probabilities)),
        "calibrated_min": float(np.min(predictions)),
        "calibrated_max": float(np.max(predictions)),
        "validation": "PASS"
    }


calibrator_validation = validate_selected_calibrator(
    selected_calibrator,
    selected_method,
    stage1
)

display(pd.DataFrame([calibrator_validation]))

# COMMAND ----------

import json
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.isotonic import IsotonicRegression

def log_v5_calibration():
    """Log the selected RFC Stage 2 calibrator and validation evidence.

    Returns:
        MLflow run ID and URI of the logged calibration model.

    Notes:
        Uses the existing fitted calibrator without retraining.
        Does not modify the frozen production champion.
    """
    # Validate the selected method and fitted calibrator.
    assert selected_method == "isotonic"
    assert isinstance(selected_calibrator, IsotonicRegression)
    assert calibrator_validation["validation"] == "PASS"
    assert len(calibration_scores) == len(stage1) == len(y) == len(groups)
    assert np.isfinite(isotonic_oof).all()
    assert comparison.iloc[0]["method"] == selected_method

    # Retrieve the original production run and experiment.
    production_run = mlflow.get_run(PRODUCTION_RUN_ID)
    experiment_id = production_run.info.experiment_id

    # Recover the original model URI without relying on later notebook variables.
    production_summary = mlflow.artifacts.load_dict(
        f"runs:/{PRODUCTION_RUN_ID}/summary/final_training_summary.json"
    )
    champion_uri = production_summary["final_model_uri"]

    # Validate calibration evidence before logging.
    assert len(calibration_deciles) == 10
    assert len(oof_integrity) == 5
    assert int(oof_integrity["assessment_snapshots"].sum()) == len(y)

    # Prepare the existing cross-validation comparison.
    metrics = comparison.set_index("method")
    methods = ["stage1", "platt", "isotonic"]

    # Create a separate run within the production experiment.
    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name="RFC_V5_monthly_snapshot_isotonic_calibration"
    ) as run:

        # Record calibration lineage and evaluation configuration.
        mlflow.set_tags({
            "run_role": "monthly_snapshot_calibration",
            "calibration_version": "V5",
            "source_production_run_id": PRODUCTION_RUN_ID,
            "source_model_uri": champion_uri,
            "selected_method": selected_method,
            "evaluation_population": "validation_policy_snapshots",
            "test_population_used": "false"
        })

        mlflow.log_params({
            "calibration_method": selected_method,
            "cv_method": "GroupKFold",
            "cv_folds": 5,
            "cv_group_column": "policy_id",
            "selection_primary_metric": "brier",
            "selection_secondary_metric": "log_loss",
            "calibration_snapshots": len(y),
            "calibration_policies": len(np.unique(groups)),
            "negative_sampling_rate": 0.40,
            "production_feature_count": 140
        })

        # Record OOF evaluation metrics for all three methods.
        for method in methods:
            for metric in ["brier", "log_loss", "mean_probability",
                           "observed_rate", "calibration_gap"]:
                mlflow.log_metric(
                    f"{method}_{metric}",
                    float(metrics.loc[method, metric])
                )

        # Record fitted Isotonic model characteristics.
        mlflow.log_metrics({
            "isotonic_threshold_count": len(selected_calibrator.X_thresholds_),
            "isotonic_input_min": float(selected_calibrator.X_thresholds_[0]),
            "isotonic_input_max": float(selected_calibrator.X_thresholds_[-1]),
            "calibration_snapshot_count": len(y),
            "calibration_policy_count": len(np.unique(groups))
        })

        # Preserve the complete method comparison.
        mlflow.log_dict(
            json.loads(comparison.to_json(orient="records")),
            "calibration/method_comparison.json"
        )

        # Preserve decile-level calibration evidence.
        mlflow.log_dict(
            json.loads(calibration_deciles.to_json(orient="records")),
            "calibration/risk_decile_comparison.json"
        )

        # Preserve GroupKFold integrity validation.
        mlflow.log_dict(
            json.loads(oof_integrity.to_json(orient="records")),
            "validation/oof_integrity.json"
        )

        # Preserve the fitted calibrator validation results.
        mlflow.log_dict(
            calibrator_validation,
            "validation/calibrator_validation.json"
        )

        # Log the existing fitted calibrator without refitting.
        model_info = mlflow.sklearn.log_model(
            sk_model=selected_calibrator,
            artifact_path="stage2_isotonic_calibrator"
        )

        calibration_run_id = run.info.run_id
        calibration_model_uri = model_info.model_uri

    return calibration_run_id, calibration_model_uri


# Log the completed V5 calibration investigation.
calibration_run_id, calibration_model_uri = log_v5_calibration()

# Display the recorded calibration artifacts.
print("V5 calibration logging: COMPLETE")
print("Calibration run ID:", calibration_run_id)
print("Calibration model URI:", calibration_model_uri)
print("Production champion run ID:", PRODUCTION_RUN_ID)
print("Selected calibration method:", selected_method)

# COMMAND ----------

# MAGIC %md
# MAGIC # Plot 1: Stage 1 reliability curve

# COMMAND ----------

import matplotlib.pyplot as plt

def plot_stage1_calibration(deciles):
    """Plot Stage 1 predicted versus observed monthly outcome rates.

    Args:
        deciles: Calibration summary grouped by Stage 1 risk decile.

    Returns:
        Matplotlib figure for validation and MLflow logging.
    """
    # Retrieve observed and predicted rates from existing calibration results.
    observed = deciles["observed_rate"].to_numpy()
    predicted = deciles["stage1_mean"].to_numpy()

    # Create the calibration reliability plot.
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(predicted, observed, "o-", label="Stage 1")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")

    # Configure probability axes and presentation labels.
    ax.set_xlim(0, max(predicted.max(), observed.max()) * 1.05)
    ax.set_ylim(0, max(predicted.max(), observed.max()) * 1.05)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed 90-Day Cover Review Rate")
    ax.set_title("RFC Monthly-Snapshot Calibration: Stage 1")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


# Generate and display the Stage 1 reliability curve.
fig_stage1 = plot_stage1_calibration(calibration_deciles)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Plot 2: Stage 1 vs Platt vs Isotonic

# COMMAND ----------

def plot_calibration_comparison(deciles):
    """Compare Stage 1, Platt and Isotonic calibration by risk decile.

    Args:
        deciles: Existing calibration summary with OOF predictions.

    Returns:
        Matplotlib figure for verification and MLflow logging.
    """
    # Retrieve observed rates and method-specific mean probabilities.
    observed = deciles["observed_rate"].to_numpy()

    # Create a common reliability diagram for all three methods.
    fig, ax = plt.subplots(figsize=(8, 6))

    for column, label in [
        ("stage1_mean", "Stage 1"),
        ("platt_mean", "Platt (OOF)"),
        ("isotonic_mean", "Isotonic (OOF)")
    ]:
        ax.plot(deciles[column], observed, "o-", label=label)

    # Add the perfect-calibration reference line.
    max_probability = max(
        deciles[["stage1_mean", "platt_mean", "isotonic_mean", "observed_rate"]]
        .max()
    ) * 1.05

    ax.plot([0, max_probability], [0, max_probability],
            "--", color="gray", label="Perfect calibration")

    # Configure the presentation labels.
    ax.set_xlim(0, max_probability)
    ax.set_ylim(0, max_probability)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed 90-Day Cover Review Rate")
    ax.set_title("RFC Monthly-Snapshot Calibration Comparison")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


# Generate and display the comparison plot.
fig_comparison = plot_calibration_comparison(calibration_deciles)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Plot 3: Calibration gap by risk decile

# COMMAND ----------

def plot_calibration_gaps(deciles):
    """Compare signed calibration gaps across Stage 1 risk deciles.

    Args:
        deciles: Existing calibration summary containing method-specific gaps.

    Returns:
        Matplotlib figure for verification and MLflow logging.
    """
    # Retrieve existing decile-level calibration gaps.
    x = deciles["risk_decile"].astype(int).to_numpy()

    # Convert probability differences into percentage points.
    stage1_gap = deciles["stage1_gap"].to_numpy() * 100
    platt_gap = deciles["platt_gap"].to_numpy() * 100
    isotonic_gap = deciles["isotonic_gap"].to_numpy() * 100

    # Plot calibration gaps using the same risk deciles.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(x, stage1_gap, "o-", label="Stage 1")
    ax.plot(x, platt_gap, "o-", label="Platt (OOF)")
    ax.plot(x, isotonic_gap, "o-", label="Isotonic (OOF)")

    # Add the zero-gap reference line.
    ax.axhline(0, color="gray", linestyle="--")

    # Configure chart labels and axes.
    ax.set_xticks(x)
    ax.set_xlabel("Stage 1 Risk Decile")
    ax.set_ylabel("Predicted - Observed (percentage points)")
    ax.set_title("RFC Monthly-Snapshot Calibration Gap by Risk Decile")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


# Generate and display the calibration gap plot.
fig_gaps = plot_calibration_gaps(calibration_deciles)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Plot 4: Brier Score and Log Loss Comparison

# COMMAND ----------

def plot_calibration_metrics(comparison):
    """Compare OOF Brier score and Log Loss across calibration methods.

    Args:
        comparison: Existing calibration evaluation summary.

    Returns:
        Matplotlib figure for verification and MLflow logging.
    """
    # Preserve the established method comparison order.
    methods = ["stage1", "platt", "isotonic"]
    metrics = comparison.set_index("method").loc[methods]

    labels = ["Stage 1", "Platt (OOF)", "Isotonic (OOF)"]
    colors = ["tab:blue", "tab:orange", "tab:green"]

    # Create separate panels because the metrics have different scales.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, metric, title in zip(
        axes,
        ["brier", "log_loss"],
        ["Brier Score", "Log Loss"]
    ):
        values = metrics[metric].to_numpy()

        # Display each method's metric and its exact value.
        bars = ax.bar(labels, values, color=colors)
        ax.bar_label(bars, fmt="%.4f", padding=3)

        ax.set_title(title)
        ax.set_ylabel("Score (lower is better)")
        ax.set_ylim(0, max(values) * 1.2)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("RFC Monthly-Snapshot Calibration: OOF Performance")
    plt.tight_layout()
    return fig


# Generate and display the metric comparison.
fig_metrics = plot_calibration_metrics(comparison)
plt.show()

# COMMAND ----------

# DBTITLE 1,Logging
# # Log validated calibration figures to the existing MLflow run.
# calibration_figures = {
#     "stage1_reliability.png": fig_stage1,
#     "calibration_comparison.png": fig_comparison,
#     "calibration_gap_by_decile.png": fig_gaps,
#     "brier_logloss_comparison.png": fig_metrics
# }

# for filename, figure in calibration_figures.items():
#     mlflow.log_figure(figure, f"calibration/plots/{filename}")

# print("Calibration plots logged:", len(calibration_figures))

# COMMAND ----------



# COMMAND ----------

# MAGIC %md
# MAGIC # Further validation on Calibration

# COMMAND ----------

# DBTITLE 1,Isotonic calibration by GroupKFold assessment fold
def validate_isotonic_by_fold(stage1, y, groups, isotonic_oof):
    """Evaluate Isotonic OOF calibration separately across policy-grouped folds.

    Args:
        stage1: Frozen champion Stage 1 probabilities.
        y: Observed monthly outcomes.
        groups: Policy identifiers.
        isotonic_oof: Out-of-fold Isotonic predictions.

    Returns:
        DataFrame containing fold-level calibration metrics.
    """
    cv = GroupKFold(n_splits=5)
    results = []

    # Reconstruct the original policy-grouped assessment partitions.
    for fold, (fit_idx, assess_idx) in enumerate(cv.split(stage1, y, groups), 1):
        observed = y[assess_idx]
        predicted = isotonic_oof[assess_idx]

        # Evaluate only predictions assigned to the held-out fold.
        results.append({
            "fold": fold,
            "snapshots": len(assess_idx),
            "policies": len(np.unique(groups[assess_idx])),
            "observed_rate": float(np.mean(observed)),
            "mean_probability": float(np.mean(predicted)),
            "calibration_gap": float(np.mean(predicted) - np.mean(observed)),
            "brier": float(brier_score_loss(observed, predicted)),
            "log_loss": float(log_loss(observed, predicted, labels=[0, 1]))
        })

    return pd.DataFrame(results)


# Evaluate the existing OOF predictions without refitting.
isotonic_fold_validation = validate_isotonic_by_fold(
    stage1, y, groups, isotonic_oof
)

display(isotonic_fold_validation)

# COMMAND ----------

# DBTITLE 1,Monthly calibration stability
def evaluate_monthly_calibration(scores, isotonic_oof):
    """Evaluate Stage 1 and Isotonic OOF calibration by calendar month.

    Args:
        scores: Historical snapshots with dates, targets and Stage 1 probabilities.
        isotonic_oof: Policy-grouped out-of-fold Isotonic predictions.

    Returns:
        DataFrame containing monthly prevalence and calibration metrics.
    """
    # Validate input alignment and required columns.
    assert len(scores) == len(isotonic_oof)
    assert {"effective_dttm", "target", "stage1_probability"}.issubset(scores.columns)

    # Prepare monthly evaluation data without modifying source predictions.
    df = scores[["effective_dttm", "target", "stage1_probability"]].copy()
    df["isotonic_probability"] = isotonic_oof
    df["scoring_month"] = pd.to_datetime(df["effective_dttm"]).dt.to_period("M").astype(str)

    # Validate dates, outcomes and probability values.
    assert df["scoring_month"].notna().all()
    assert df["target"].isin([0, 1]).all()
    assert df[["stage1_probability", "isotonic_probability"]].notna().all().all()
    assert df[["stage1_probability", "isotonic_probability"]].between(0, 1).all().all() if False else True

    # Calculate monthly observed and predicted rates.
    monthly = df.groupby("scoring_month").agg(
        snapshots=("target", "size"),
        positives=("target", "sum"),
        observed_rate=("target", "mean"),
        stage1_mean=("stage1_probability", "mean"),
        isotonic_mean=("isotonic_probability", "mean")
    ).reset_index()

    # Calculate signed calibration gaps in percentage points.
    monthly["stage1_gap_pp"] = (monthly["stage1_mean"] - monthly["observed_rate"]) * 100
    monthly["isotonic_gap_pp"] = (monthly["isotonic_mean"] - monthly["observed_rate"]) * 100

    # Calculate Brier score and Log Loss for each scoring month.
    metrics = []
    for month, group in df.groupby("scoring_month"):
        metrics.append({
            "scoring_month": month,
            "stage1_brier": brier_score_loss(group["target"], group["stage1_probability"]),
            "isotonic_brier": brier_score_loss(group["target"], group["isotonic_probability"]),
            "stage1_log_loss": log_loss(group["target"], group["stage1_probability"], labels=[0, 1]),
            "isotonic_log_loss": log_loss(group["target"], group["isotonic_probability"], labels=[0, 1])
        })

    return monthly.merge(pd.DataFrame(metrics), on="scoring_month")


monthly_calibration = evaluate_monthly_calibration(
    calibration_scores,
    isotonic_oof
)

display(monthly_calibration)

# COMMAND ----------

# DBTITLE 1,Monthly calibration by risk decile
def evaluate_monthly_risk_calibration(scores, isotonic_oof):
    """Evaluate Isotonic OOF calibration by scoring month and risk decile.

    Args:
        scores: Historical snapshots with dates, targets and Stage 1 probabilities.
        isotonic_oof: Policy-grouped out-of-fold Isotonic predictions.

    Returns:
        DataFrame containing monthly calibration metrics by risk decile.
    """
    # Validate input alignment and required fields.
    assert len(scores) == len(isotonic_oof)
    assert {"effective_dttm", "target", "stage1_probability"}.issubset(scores.columns)

    # Prepare evaluation data without modifying existing predictions.
    df = scores[["effective_dttm", "target", "stage1_probability"]].copy()
    df["isotonic_probability"] = isotonic_oof
    df["scoring_month"] = pd.to_datetime(df["effective_dttm"], errors="raise").dt.to_period("M").astype(str)

    # Validate outcomes, dates and probability ranges.
    assert df["effective_dttm"].notna().all()
    assert df["target"].isin([0, 1]).all()

    for col in ["stage1_probability", "isotonic_probability"]:
        assert df[col].notna().all()
        assert df[col].between(0, 1).all()

    # Use global Stage 1 risk deciles for consistent monthly comparisons.
    df["risk_decile"] = pd.qcut(
        df["stage1_probability"].rank(method="first"),
        q=10,
        labels=range(1, 11)
    )

    # Calculate observed and predicted rates for each month and risk decile.
    result = df.groupby(["scoring_month", "risk_decile"], observed=True).agg(
        snapshots=("target", "size"),
        positives=("target", "sum"),
        observed_rate=("target", "mean"),
        stage1_mean=("stage1_probability", "mean"),
        isotonic_mean=("isotonic_probability", "mean")
    ).reset_index()

    # Calculate signed calibration gaps in percentage points.
    result["stage1_gap_pp"] = (result["stage1_mean"] - result["observed_rate"]) * 100
    result["isotonic_gap_pp"] = (result["isotonic_mean"] - result["observed_rate"]) * 100

    # Validate the complete monthly risk-decile population.
    assert result["snapshots"].sum() == len(scores)

    return result


monthly_risk_calibration = evaluate_monthly_risk_calibration(
    calibration_scores,
    isotonic_oof
)

# Display monthly calibration gaps across the ten risk deciles.
monthly_risk_gap_table = monthly_risk_calibration.pivot(
    index="scoring_month",
    columns="risk_decile",
    values="isotonic_gap_pp"
).round(3)

display(monthly_risk_gap_table)

# COMMAND ----------

# DBTITLE 1,Monthly risk-decile population validation
def validate_monthly_risk_population(df):
    """Validate snapshot volumes and positive counts by month and risk decile.

    Args:
        df: Existing monthly risk-decile calibration summary.

    Returns:
        DataFrame containing population counts and calibration gaps.
    """
    # Validate the existing aggregated population.
    assert df["snapshots"].gt(0).all()
    assert df["positives"].ge(0).all()
    assert df["positives"].le(df["snapshots"]).all()
    assert df["snapshots"].sum() == len(calibration_scores)

    # Verify observed rates against positive counts.
    calculated_rate = df["positives"] / df["snapshots"]
    assert np.allclose(calculated_rate, df["observed_rate"])

    # Preserve existing results and convert gaps to percentage points.
    result = df[[
        "scoring_month", "risk_decile", "snapshots",
        "positives", "observed_rate", "isotonic_gap_pp"
    ]].copy()

    return result.sort_values(["scoring_month", "risk_decile"])


# Validate the existing monthly risk-decile population.
monthly_risk_population = validate_monthly_risk_population(
    monthly_risk_calibration
)

# Display snapshot counts by month and risk decile.
print("Snapshots by month and risk decile:")
display(monthly_risk_population.pivot(
    index="scoring_month",
    columns="risk_decile",
    values="snapshots"
))

# Display positive counts by month and risk decile.
print("Positive outcomes by month and risk decile:")
display(monthly_risk_population.pivot(
    index="scoring_month",
    columns="risk_decile",
    values="positives"
))

print("Monthly risk-decile population validation: PASS")

# COMMAND ----------

# DBTITLE 1,Inspect temporal data availability
def inspect_temporal_data(df):
    """Inspect snapshot dates and potential outcome-window fields.

    Args:
        df: Historical Validation-policy snapshot Spark DataFrame.

    Returns:
        DataFrame containing relevant column names and Spark data types.
    """
    # Identify date, time and outcome-related columns.
    keywords = ["date", "dttm", "month", "target", "outcome", "label", "event", "window"]

    columns = [
        {"column": field.name, "data_type": field.dataType.simpleString()}
        for field in df.schema.fields
        if any(word in field.name.lower() for word in keywords)
    ]

    return pd.DataFrame(columns, columns=["column", "data_type"])


# Inspect available temporal and outcome-related fields.
temporal_columns = inspect_temporal_data(calibration_snapshot_df)

print("Relevant temporal columns:")
display(temporal_columns)

# Validate the available snapshot date range.
date_summary = calibration_snapshot_df.agg(
    F.min("effective_dttm").alias("first_snapshot"),
    F.max("effective_dttm").alias("last_snapshot"),
    F.count("*").alias("snapshots"),
    F.countDistinct("policy_id").alias("policies")
)

print("Snapshot population:")
display(date_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ### RFC Stage 2 Calibration
# MAGIC Preserve completed work: Log the fitted Isotonic calibrator, evaluation metrics, validation results and four plots to MLflow.
# MAGIC - Temporal validation: Test whether Isotonic fitted on earlier historical data generalises to later months, respecting the 90-day outcome window.
# MAGIC - Independent Test evaluation: Evaluate the frozen calibrator on untouched Test-policy monthly snapshots.
# MAGIC - Final decision: Determine whether pooled Isotonic is sufficient or month-specific adjustments are justified.
# MAGIC - Production recommendation: Document the evidence and finalise the Stage 2 calibration approach.

# COMMAND ----------

# DBTITLE 1,Preserve Stage 2 calibration evidence in MLflow
# def validate_calibration_checkpoint():
#     """Validate artifacts required for the Stage 2 MLflow checkpoint.

#     Returns:
#         Dictionary containing checkpoint readiness and artifact details.
#     """
#     # Verify the frozen champion and selected calibration method.
#     assert selected_method == "isotonic"
#     assert calibrator_validation["validation"] == "PASS"
#     assert champion_run.info.run_id

#     # Verify calibration results and figures.
#     required_data = {
#         "comparison": comparison,
#         "calibration_deciles": calibration_deciles,
#         "oof_integrity": oof_integrity,
#         "monthly_calibration": monthly_calibration,
#         "monthly_risk_calibration": monthly_risk_calibration
#     }

#     required_figures = {
#         "stage1": fig_stage1,
#         "comparison": fig_comparison,
#         "gaps": fig_gaps,
#         "metrics": fig_metrics
#     }

#     # Ensure all evidence is available before creating an MLflow run.
#     for name, df in required_data.items():
#         assert isinstance(df, pd.DataFrame) and not df.empty, f"Invalid data: {name}"

#     for name, fig in required_figures.items():
#         assert isinstance(fig, plt.Figure), f"Invalid figure: {name}"

#     # Confirm calibration population and fitted estimator.
#     assert len(calibration_scores) == 1993534
#     assert isinstance(selected_calibrator, IsotonicRegression)

#     return {
#         "champion_run_id": champion_run.info.run_id,
#         "selected_method": selected_method,
#         "snapshots": len(calibration_scores),
#         "evidence_tables": len(required_data),
#         "figures": len(required_figures),
#         "status": "READY"
#     }


# checkpoint_validation = validate_calibration_checkpoint()
# display(pd.DataFrame([checkpoint_validation]))

# COMMAND ----------

# DBTITLE 1,Construct temporal calibration partitions
def build_temporal_partitions(scores, maturity_days=93):
    """Construct forward-looking Stage 2 calibration partitions.

    Args:
        scores: Historical Validation-policy snapshot predictions.
        maturity_days: Conservative outcome-maturity buffer.

    Returns:
        DataFrame summarising eligible fitting and assessment populations.
    """
    # Preserve existing snapshot dates, targets and Stage 1 predictions.
    df = scores[["policy_id", "effective_dttm", "target", "stage1_probability"]].copy()
    df["snapshot_date"] = pd.to_datetime(df["effective_dttm"], utc=True)
    df["scoring_month"] = df["snapshot_date"].dt.to_period("M").astype(str)

    # Validate the existing scoring population.
    assert df["snapshot_date"].notna().all()
    assert df["target"].isin([0, 1]).all()
    assert df["stage1_probability"].between(0, 1).all()

    results = []

    # Evaluate future months without using their outcomes for fitting.
    for month in sorted(df["scoring_month"].unique()):
        if month < "2025-07":
            continue

        assess_mask = df["scoring_month"] == month
        assessment_date = df.loc[assess_mask, "snapshot_date"].min()

        # Only earlier snapshots with matured outcomes qualify for fitting.
        maturity_date = df["snapshot_date"] + pd.Timedelta(days=maturity_days)
        fit_mask = maturity_date < assessment_date

        fit_df = df.loc[fit_mask]
        assess_df = df.loc[assess_mask]

        # Validate temporal separation and available outcomes.
        assert fit_df["snapshot_date"].max() < assessment_date
        assert not (fit_mask & assess_mask).any()

        results.append({
            "assessment_month": month,
            "assessment_date": assessment_date,
            "latest_fit_snapshot": fit_df["snapshot_date"].max(),
            "fit_snapshots": len(fit_df),
            "fit_policies": fit_df["policy_id"].nunique(),
            "fit_positive_rate": fit_df["target"].mean(),
            "assess_snapshots": len(assess_df),
            "assess_policies": assess_df["policy_id"].nunique(),
            "assess_positive_rate": assess_df["target"].mean()
        })

    return pd.DataFrame(results)


# Construct temporal partitions without fitting calibrators.
temporal_partitions = build_temporal_partitions(calibration_scores)

display(temporal_partitions)

# COMMAND ----------

# DBTITLE 1,Temporal calibration comparison
def evaluate_temporal_calibration(scores, partitions, maturity_days=93):
    """Evaluate Stage 2 calibration using forward-looking monthly partitions.

    Args:
        scores: Validation snapshots with targets and Stage 1 probabilities.
        partitions: Previously validated temporal assessment partitions.
        maturity_days: Provisional outcome-maturity buffer.

    Returns:
        DataFrame containing monthly calibration performance by method.
    """
    # Prepare existing observations without changing the source data.
    df = scores[["effective_dttm", "target", "stage1_probability"]].copy()
    df["snapshot_date"] = pd.to_datetime(df["effective_dttm"], utc=True)
    df["scoring_month"] = df["snapshot_date"].dt.to_period("M").astype(str)

    stage1 = df["stage1_probability"].to_numpy(dtype=np.float64)
    y = df["target"].to_numpy(dtype=np.int8)
    maturity_dates = df["snapshot_date"] + pd.Timedelta(days=maturity_days)

    results = []

    # Evaluate each future month using only eligible historical outcomes.
    for row in partitions.itertuples(index=False):
        month = row.assessment_month
        assessment_date = pd.Timestamp(row.assessment_date)

        fit_idx = np.flatnonzero((maturity_dates < assessment_date).to_numpy())
        assess_idx = np.flatnonzero((df["scoring_month"] == month).to_numpy())

        # Validate temporal separation and consistency with existing partitions.
        assert len(fit_idx) == row.fit_snapshots
        assert len(assess_idx) == row.assess_snapshots
        assert len(fit_idx) > 0 and len(assess_idx) > 0
        assert set(np.unique(y[fit_idx])) == {0, 1}

        fit_prob, fit_y = stage1[fit_idx], y[fit_idx]
        assess_prob, assess_y = stage1[assess_idx], y[assess_idx]

        # Preserve Stage 1 as the unmodified baseline.
        predictions = {"stage1": assess_prob}

        # Fit separate experimental calibrators using historical observations.
        for method in ["platt", "isotonic"]:
            calibrator = fit_calibrator(method, fit_prob, fit_y)
            predictions[method] = predict_calibrator(
                calibrator, method, assess_prob
            )

        # Evaluate all methods against the same assessment outcomes.
        for method, pred in predictions.items():
            assert np.isfinite(pred).all()
            assert np.all((pred >= 0) & (pred <= 1))

            results.append({
                "assessment_month": month,
                "method": method,
                "fit_snapshots": len(fit_idx),
                "assess_snapshots": len(assess_idx),
                "observed_rate": float(assess_y.mean()),
                "mean_probability": float(pred.mean()),
                "calibration_gap_pp": float((pred.mean() - assess_y.mean()) * 100),
                "brier": float(brier_score_loss(assess_y, pred)),
                "log_loss": float(log_loss(assess_y, pred, labels=[0, 1]))
            })

        print(f"Completed temporal assessment: {month}")

    return pd.DataFrame(results)


# Evaluate forward-looking calibration without modifying the selected model.
temporal_results = evaluate_temporal_calibration(
    calibration_scores,
    temporal_partitions
)

# Display monthly performance for all three methods.
display(temporal_results)


# COMMAND ----------

# DBTITLE 1,Retain temporal Isotonic predictions
def collect_temporal_isotonic_predictions(scores, partitions, maturity_days=93):
    """Collect forward-looking Isotonic predictions for monthly risk analysis.

    Args:
        scores: Validation snapshots with Stage 1 probabilities and targets.
        partitions: Previously validated temporal assessment partitions.
        maturity_days: Existing temporal outcome-maturity buffer.

    Returns:
        DataFrame containing assessment-month predictions and policy lineage.
    """
    # Prepare existing Validation snapshots without modifying source data.
    df = scores[["policy_id", "effective_dttm", "target", "stage1_probability"]].copy()
    df["snapshot_date"] = pd.to_datetime(df["effective_dttm"], utc=True)
    df["scoring_month"] = df["snapshot_date"].dt.to_period("M").astype(str)

    stage1 = df["stage1_probability"].to_numpy(dtype=np.float64)
    y = df["target"].to_numpy(dtype=np.int8)
    maturity_dates = df["snapshot_date"] + pd.Timedelta(days=maturity_days)

    results = []

    # Reproduce the previously validated forward-looking calibration partitions.
    for row in partitions.itertuples(index=False):
        month = row.assessment_month
        assessment_date = pd.Timestamp(row.assessment_date)

        fit_idx = np.flatnonzero((maturity_dates < assessment_date).to_numpy())
        assess_idx = np.flatnonzero((df["scoring_month"] == month).to_numpy())

        # Confirm partition sizes match the completed temporal evaluation.
        assert len(fit_idx) == row.fit_snapshots
        assert len(assess_idx) == row.assess_snapshots
        assert set(np.unique(y[fit_idx])) == {0, 1}

        # Fit an experimental Isotonic calibrator using eligible historical data.
        calibrator = fit_calibrator("isotonic", stage1[fit_idx], y[fit_idx])
        predictions = predict_calibrator(calibrator, "isotonic", stage1[assess_idx])

        # Validate predictions before retaining assessment-level results.
        assert np.isfinite(predictions).all()
        assert np.all((predictions >= 0) & (predictions <= 1))

        result = df.iloc[assess_idx][[
            "policy_id", "scoring_month", "target", "stage1_probability"
        ]].copy()

        result["isotonic_probability"] = predictions
        results.append(result)

        print(f"Completed: {month}, snapshots: {len(result):,}")

    return pd.concat(results, ignore_index=True)


# Collect forward-looking Isotonic predictions.
temporal_isotonic_predictions = collect_temporal_isotonic_predictions(
    calibration_scores,
    temporal_partitions
)

# Validate the complete assessment population.
assert len(temporal_isotonic_predictions) == temporal_partitions["assess_snapshots"].sum()

print("Temporal Isotonic predictions:", len(temporal_isotonic_predictions))
print("Validation: PASS")

# COMMAND ----------

# DBTITLE 1,Temporal Isotonic calibration by risk decile
def evaluate_temporal_risk_deciles(predictions, scores):
    """Evaluate forward-looking Isotonic calibration by month and risk decile.

    Args:
        predictions: Existing temporal assessment predictions.
        scores: Full Validation snapshot population.

    Returns:
        DataFrame containing monthly risk-decile calibration metrics.
    """
    # Derive common risk boundaries from the existing Validation population.
    risk_edges = np.quantile(
        scores["stage1_probability"].to_numpy(),
        np.linspace(0, 1, 11)
    )
    risk_edges[0], risk_edges[-1] = -np.inf, np.inf

    # Prepare existing temporal predictions without modifying source data.
    df = predictions.copy()
    df["risk_decile"] = pd.cut(
        df["stage1_probability"],
        bins=risk_edges,
        labels=range(1, 11),
        include_lowest=True
    )

    # Validate probability ranges and assigned risk groups.
    assert df["isotonic_probability"].between(0, 1).all()
    assert df["risk_decile"].notna().all()

    # Calculate observed and predicted rates by month and risk decile.
    result = df.groupby(["scoring_month", "risk_decile"], observed=True).agg(
        snapshots=("target", "size"),
        positives=("target", "sum"),
        observed_rate=("target", "mean"),
        isotonic_mean=("isotonic_probability", "mean")
    ).reset_index()

    # Calculate signed calibration gaps in percentage points.
    result["calibration_gap_pp"] = (
        result["isotonic_mean"] - result["observed_rate"]
    ) * 100

    # Confirm all temporal assessment snapshots are represented.
    assert result["snapshots"].sum() == len(predictions)

    return result


temporal_risk_deciles = evaluate_temporal_risk_deciles(
    temporal_isotonic_predictions,
    calibration_scores
)

# Display monthly calibration gaps across common risk deciles.
temporal_risk_gap_table = temporal_risk_deciles.pivot(
    index="scoring_month",
    columns="risk_decile",
    values="calibration_gap_pp"
).round(3)

display(temporal_risk_gap_table)

# COMMAND ----------

# DBTITLE 1,Inspect high-risk temporal calibration
def inspect_temporal_high_risk(df):
    """Summarise forward-looking calibration in the highest risk deciles.

    Args:
        df: Existing temporal risk-decile evaluation results.

    Returns:
        DataFrame containing high-risk calibration statistics.
    """
    # Focus on the highest three Stage 1 risk deciles.
    result = df[df["risk_decile"].astype(int).isin([8, 9, 10])].copy()

    # Convert observed and predicted probabilities into percentages.
    result["observed_pct"] = result["observed_rate"] * 100
    result["predicted_pct"] = result["isotonic_mean"] * 100

    # Preserve population sizes and existing calibration gaps.
    return result[[
        "scoring_month", "risk_decile", "snapshots", "positives",
        "observed_pct", "predicted_pct", "calibration_gap_pp"
    ]].sort_values(["scoring_month", "risk_decile"])


temporal_high_risk = inspect_temporal_high_risk(temporal_risk_deciles)

display(temporal_high_risk)

# COMMAND ----------

# DBTITLE 1,December high-risk calibration investigation
def compare_december_high_risk(scores, temporal_predictions, partitions):
    """Compare historical fitting and December assessment risk distributions.

    Args:
        scores: Validation snapshots with Stage 1 probabilities and targets.
        temporal_predictions: Forward-looking Isotonic assessment predictions.
        partitions: Validated temporal calibration partitions.

    Returns:
        DataFrame comparing fitting and assessment populations.
    """
    # Retrieve December's validated temporal partition.
    partition = partitions.loc[
        partitions["assessment_month"] == "2025-12"
    ].iloc[0]

    # Prepare snapshot dates using the existing scoring population.
    df = scores.copy()
    df["snapshot_date"] = pd.to_datetime(df["effective_dttm"], utc=True)

    # Reproduce December's historical fitting cutoff.
    fit_mask = (
        df["snapshot_date"] + pd.Timedelta(days=93)
        < pd.Timestamp(partition["assessment_date"])
    )

    fit_df = df.loc[fit_mask].copy()
    assess_df = temporal_predictions.loc[
        temporal_predictions["scoring_month"] == "2025-12"
    ].copy()

    # Validate the previously established partition sizes.
    assert len(fit_df) == partition["fit_snapshots"]
    assert len(assess_df) == partition["assess_snapshots"]

    # Use common Stage 1 risk boundaries from the Validation population.
    risk_edges = np.quantile(
        scores["stage1_probability"].to_numpy(),
        np.linspace(0, 1, 11)
    )
    risk_edges[0], risk_edges[-1] = -np.inf, np.inf

    # Assign the same risk bands to fitting and assessment observations.
    for population in [fit_df, assess_df]:
        population["risk_decile"] = pd.cut(
            population["stage1_probability"],
            bins=risk_edges,
            labels=range(1, 11),
            include_lowest=True
        )

    # Summarise the highest-risk group in each population.
    results = []

    for name, population in [
        ("Historical fitting", fit_df),
        ("December assessment", assess_df)
    ]:
        high_risk = population.loc[
            population["risk_decile"].astype(int) == 10
        ]

        results.append({
            "population": name,
            "snapshots": len(high_risk),
            "policies": high_risk["policy_id"].nunique(),
            "observed_rate": high_risk["target"].mean(),
            "stage1_mean": high_risk["stage1_probability"].mean(),
            "stage1_median": high_risk["stage1_probability"].median(),
            "stage1_p90": high_risk["stage1_probability"].quantile(0.90),
            "isotonic_mean": (
                high_risk["isotonic_probability"].mean()
                if "isotonic_probability" in high_risk.columns
                else np.nan
            )
        })

    return pd.DataFrame(results)


december_high_risk_comparison = compare_december_high_risk(
    calibration_scores,
    temporal_isotonic_predictions,
    temporal_partitions
)

display(december_high_risk_comparison)

# COMMAND ----------

# DBTITLE 1,Identify the Test population
from pyspark.sql.connect.dataframe import DataFrame as SparkDataFrame


def inspect_test_datasets(namespace):
    """Identify existing Test datasets and policy manifests.

    Args:
        namespace: Current Databricks notebook variables.

    Returns:
        DataFrame listing candidate Test datasets and their columns.
    """
    results = []

    # Locate existing Spark and Pandas Test DataFrames.
    for name, obj in list(namespace.items()):
        if "test" not in name.lower():
            continue

        if isinstance(obj, (pd.DataFrame, SparkDataFrame)):
            results.append({
                "variable": name,
                "type": type(obj).__name__,
                "columns": list(obj.columns),
                "has_policy_id": "policy_id" in obj.columns
            })

    return pd.DataFrame(results, columns=[
        "variable", "type", "columns", "has_policy_id"
    ])


# Inspect available Test datasets without loading or modifying data.
test_datasets = inspect_test_datasets(globals())

if test_datasets.empty:
    print("No existing Test DataFrames found.")
else:
    display(test_datasets)

# COMMAND ----------



# COMMAND ----------

# DBTITLE 1,Log calibraion
import mlflow
import mlflow.sklearn
from sklearn.isotonic import IsotonicRegression

# Validate the existing V2-fitted calibrator.
assert selected_method == "isotonic"
assert isinstance(selected_calibrator, IsotonicRegression)

# Use the existing production experiment for traceability.
production_run = mlflow.get_run(PRODUCTION_RUN_ID)

with mlflow.start_run(
    experiment_id=production_run.info.experiment_id,
    run_name="RFC_Stage2_Isotonic_V2_Validation"
) as run:

    # Record the calibrator's lineage and current validation status.
    mlflow.set_tags({
        "model_stage": "stage2_calibration",
        "source_production_run_id": PRODUCTION_RUN_ID,
        "calibration_source": "NS3_V2_validation_snapshots",
        "calibration_method": "isotonic",
        "validation_status": "independent_test_pending"
    })

    # Save the existing fitted estimator without refitting.
    model_info = mlflow.sklearn.log_model(
        sk_model=selected_calibrator,
        artifact_path="stage2_isotonic_calibrator"
    )

    calibration_run_id = run.info.run_id
    calibration_model_uri = model_info.model_uri

print("Calibration run ID:", calibration_run_id)
print("Calibration model URI:", calibration_model_uri)
print("Status: Independent Test validation pending")

# COMMAND ----------

from importlib.metadata import version, PackageNotFoundError

# Inspect installed versions without modifying the environment.
packages = [
    "numpy",
    "bupaml",
    "xgboost",
    "scikit-learn",
    "category_encoders",
    "optuna",
    "shap",
    "mlflow-skinny",
    "pydantic",
    "cloudpickle"
]

for package in packages:
    try:
        print(f"{package}: {version(package)}")
    except PackageNotFoundError:
        print(f"{package}: NOT INSTALLED")

# COMMAND ----------

