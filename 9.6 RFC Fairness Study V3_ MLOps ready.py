# Databricks notebook source
# MAGIC %md
# MAGIC
# MAGIC #  RFC Bias and Fairness Assessment
# MAGIC # 
# MAGIC Retrospective fairness assessment of the fitted RFC models
# MAGIC using the unique-policy Test population.
# MAGIC
# MAGIC ## 1. Setup and Configuration

# COMMAND ----------

# MAGIC %pip install bupaml==2.1.6.dev2

# COMMAND ----------

# MAGIC %pip install \
# MAGIC   bupaml==2.1.6.dev2 \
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

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# COMMAND ----------

import mlflow
import numpy as np
import pandas as pd

from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

# COMMAND ----------

# MAGIC %md
# MAGIC # Configuration

# COMMAND ----------

"""
RFC Fairness | Assessment Configuration

Define the Test population, fitted MLflow model, protected-group
attributes, selection scenarios, age bands, and statistical settings
used throughout the RFC fairness assessment.
"""

# Assessment population: persisted unique-policy Test dataset.
# TEST_TABLE = (
#     "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
#     "rfc_training_20261119034822_test_unique_policy"
# )

TEST_TABLE = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_test_unique_policy_v2"
)

EXPECTED_TEST_ROWS = 203_246

# Fitted RFC model selected for fairness assessment.
MODEL_NAME = "full"
# MODEL_URI = "models:/m-0c2947fc74a54d27bce328fd09e0dbdb"

# Registered Stage 1 model from the completed RFC training run.
MODEL_URI = "models:/m-514e078f73ab4b67af9970bd863c8aa6"
TRAINING_RUN_ID = "ee3243e5d1ef42fe8e985945c85bc831"
REGISTERED_MODEL_NAME = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "hi_right_fit_cover_uncalibrated"
)
REGISTERED_MODEL_VERSION = "1"
# MLOps: The existing Fairlearn report is retained. Confirm with MLOps whether
# BupaML generate_fairness_report / plot_all_categories are additionally required.
# Verify that TEST_TABLE matches the registered model's held-out Test population.

# Attributes used to evaluate fairness across population groups.
FAIRNESS_ATTRIBUTES = [
    "contributor_age",
    "adult_age_min",
    "irsad_decile_2021",
    "ieo_decile_2021",
    "ier_decile_2021",
    "person_location_state",
    "policy_extras_product_rank",
    "policy_hospital_product_rank",
    "lifestage_segment",
    "policy_family_type",
    "policy_is_mbr_type_cvr_type",
    "policy_is_hosp_prod_market_seg"

]

# Policy identifier, observed target, and fairness attributes.
FAIRNESS_COLUMNS = [
    "policy_id",
    "target",
    *FAIRNESS_ATTRIBUTES,
]

# Exploratory selection scenarios based on predicted risk ranking.
TOP_N_PERCENTAGES = [5, 10, 20]

# Age bands used for group-level fairness comparisons.
AGE_BINS = [-np.inf, 24, 34, 44, 54, 64, 74, 84, np.inf]

AGE_LABELS = [
    "0-24",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65-74",
    "75-84",
    "85+",
]

AGE_ATTRIBUTES = [
    "contributor_age",
    "adult_age_min",
]
# Confidence level and false discovery rate for statistical comparisons.
CONFIDENCE_LEVEL = 0.95
FDR_ALPHA = 0.05

# Predefined group comparisons for targeted recall disparity analysis.
COMPARISONS = [
    ("contributor_age", "65-74", "25-34"),
    ("adult_age_min", "65-74", "25-34"),
    ("irsad_decile_2021", "1.0", "10.0"),
    ("ieo_decile_2021", "1.0", "9.0"),
    ("ieo_decile_2021", "2.0", "9.0"),
    ("person_location_state", "TAS", "WA"),
]

# COMMAND ----------

# MAGIC %md
# MAGIC # Section 2: Load Assessment Population and Fitted Models

# COMMAND ----------

# MAGIC %md
# MAGIC ### Load Fitted Model

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.1: Load and Validate Test Population

# COMMAND ----------

"""
RFC Fairness | Load and Validate Test Population

Load the persisted unique-policy Test population and verify policy
uniqueness, non-null identifiers, and valid binary targets before
performing the fairness assessment.
"""

# Load the Test population with the required fairness assessment columns.
fairness_test_df = spark.table(TEST_TABLE).select(*FAIRNESS_COLUMNS)

# Verify that each policy contributes exactly one observation.
fairness_row_count = fairness_test_df.count()

fairness_policy_count = (
    fairness_test_df
    .select("policy_id")
    .distinct()
    .count()
)

assert fairness_row_count == fairness_policy_count, (
    "Fairness assessment population contains duplicate policy IDs."
)

# Check for missing policy identifiers.
assert fairness_test_df.filter(
    F.col("policy_id").isNull()
).count() == 0, (
    "Fairness assessment contains null policy IDs."
)

# Verify that the target contains only binary values (0 or 1).
assert fairness_test_df.filter(
    F.col("target").isNull()
    | ~F.col("target").isin(0, 1)
).count() == 0, (
    "Fairness assessment contains invalid targets."
)

# Summarize the validated assessment population.
print("RFC fairness assessment population: PASS")
print(f"Test observations: {fairness_row_count:,}")
print(f"Unique policies: {fairness_policy_count:,}")

display(fairness_test_df.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.2: Load and Inspect Fitted RFC Model

# COMMAND ----------

"""
RFC Fairness | Load and Inspect Fitted Model

Load the selected Full RFC model from MLflow and inspect its fitted
feature selection, negative sampling rate, probability method, and
logged input example without modifying the model artifact.
"""

# Load the fitted RFC model using the MLflow URI defined in Section 1.
pyfunc_model = mlflow.pyfunc.load_model(MODEL_URI)

# Retrieve the input example logged with the model.
input_data = pyfunc_model.input_example

# Access the underlying fitted model configuration.
fitted = pyfunc_model.unwrap_python_model()

print(f"Model: {MODEL_NAME}")
print(f"Selected features: {len(fitted.selected_features)}")
print(f"Negative sampling rate: {fitted.negative_sampling_rate}")
print(f"Probability method: {fitted.probability_method}")

# Display the logged input example to inspect the expected model inputs.
display(input_data)

# COMMAND ----------

# MAGIC %md
# MAGIC # Section 3: Prepare Model Inputs and Generate Predictions

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.1 Validate Model Input Requirements

# COMMAND ----------

"""
RFC Fairness | Validate Model Input Requirements

Compare the fitted model's required MLflow input features against
the persisted Test population. Identify missing inputs before
preparing the scoring dataset without modifying the source data.
"""

# Retrieve the required input features from the fitted MLflow signature.
signature = pyfunc_model.metadata.signature

required_features = [
    column.name
    for column in signature.inputs.inputs
    if column.required
]

# Compare required model inputs against the persisted Test table.
test_columns = set(spark.table(TEST_TABLE).columns)

missing_features = sorted(
    set(required_features) - test_columns
)

print(f"Model: {MODEL_NAME}")
print(f"Required inputs: {len(required_features)}")
print(f"Missing required inputs: {len(missing_features)}")

if missing_features:
    print("Missing features:", missing_features)

assert not missing_features, (
    f"{MODEL_NAME}: Required model inputs missing from Test table."
)

print("\nRFC model input validation: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.2: Validate Model Input Data Types

# COMMAND ----------

"""
RFC Fairness | Validate Model Input Data Types

Compare the persisted Test population schema against the fitted
MLflow model signature. Accept compatible numeric types and report
genuine type mismatches before model scoring.
"""

def validate_model_input_types(
    model_name: str,
    model,
    test_schema,
) -> list[tuple[str, str, str]]:
    """
    Identify incompatible Spark and MLflow input data types.

    Args:
        model_name: Identifier of the fitted RFC model.
        model: Loaded MLflow PyFuncModel.
        test_schema: Schema of the persisted Test population.

    Returns:
        List of incompatible inputs containing the feature name,
        expected MLflow type, and actual Spark type.

    Raises:
        ValueError: If the MLflow input signature is unavailable.
    """
    signature = model.metadata.signature

    if signature is None or signature.inputs is None:
        raise ValueError(
            f"{model_name}: MLflow input signature unavailable."
        )

    # Map persisted Test columns to their Spark data types.
    spark_types = {
        field.name: field.dataType
        for field in test_schema.fields
    }

    mismatches = []

    for column in signature.inputs.inputs:
        feature_name = column.name
        expected_type = str(column.type).replace("DataType.", "")

        if feature_name not in spark_types:
            if column.required:
                mismatches.append(
                    (feature_name, expected_type, "MISSING")
                )
            continue

        actual_spark_type = spark_types[feature_name]
        actual_type = actual_spark_type.simpleString()

        # Accept numeric Spark types for MLflow double inputs.
        compatible = (
            (
                expected_type == "double"
                and isinstance(actual_spark_type, NumericType)
            )
            or (
                expected_type == "string"
                and actual_type == "string"
            )
            or (
                expected_type == "boolean"
                and actual_type == "boolean"
            )
            or expected_type == actual_type
        )

        if not compatible:
            mismatches.append(
                (feature_name, expected_type, actual_type)
            )

    return mismatches


# Validate the persisted Test schema against the fitted model.
test_schema = spark.table(TEST_TABLE).schema

mismatches = validate_model_input_types(
    model_name=MODEL_NAME,
    model=pyfunc_model,
    test_schema=test_schema,
)

print(f"Model: {MODEL_NAME}")
print(f"Type mismatches: {len(mismatches)}")

for feature_name, expected_type, actual_type in mismatches:
    print(
        f"  {feature_name}: "
        f"expected={expected_type}, "
        f"actual={actual_type}"
    )

print(
    "\nRFC model input type validation: "
    + ("FAIL" if mismatches else "PASS")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.3: Prepare Model Scoring Data

# COMMAND ----------

"""
RFC Fairness | Prepare Model Scoring Data

Select all 173 features required by the fitted RFC model and apply
the established training preprocessing to incompatible Spark columns.

Convert binary Y/N values to 1.0/0.0, numeric strings to double,
and preserve null values without modifying the source Test table.
"""

# Retrieve the fitted model's complete input feature contract.
model_input_features = list(fitted.selected_features)

scoring_columns = [
    "policy_id",
    *model_input_features,
]

scoring_df = spark.table(TEST_TABLE).select(*scoring_columns)

# Use the binary and numeric feature groups packaged with the model.
binary_features = set(fitted.binary_features)
numeric_features = set(fitted.numeric_features)

converted_features = []

for feature_name, expected_type, actual_type in mismatches:

    if expected_type != "double" or actual_type != "string":
        continue

    if feature_name in binary_features:
        # Match training: Y -> 1.0, N -> 0.0, other values -> null.
        normalised_value = F.upper(F.trim(F.col(feature_name)))

        scoring_df = scoring_df.withColumn(
            feature_name,
            F.when(normalised_value == "Y", F.lit(1.0))
            .when(normalised_value == "N", F.lit(0.0))
            .otherwise(F.lit(None).cast("double"))
        )

    elif feature_name in numeric_features:
        # Match numeric coercion: non-numeric values become null.
        scoring_df = scoring_df.withColumn(
            feature_name,
            F.expr(f"try_cast(`{feature_name}` AS DOUBLE)")
        )

    else:
        raise ValueError(
            f"Unexpected feature type mismatch: {feature_name}"
        )

    converted_features.append(feature_name)

# Summarize the prepared scoring dataset.
print(f"Model: {MODEL_NAME}")
print(f"Model input features: {len(model_input_features)}")
print(f"Scoring columns: {len(scoring_df.columns)}")
print(f"Type conversions applied: {len(converted_features)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.4: Generate RFC Fairness Predictions

# COMMAND ----------

"""
RFC Fairness | Generate Model Predictions

Score the complete unique-policy Test population in deterministic
policy-based batches to limit Pandas memory usage.

Align Pandas input types with the fitted MLflow signature and retain
policy identifiers, observed targets, fairness attributes, and final
calibrated probabilities for downstream fairness assessment.
"""

# Control the number of Spark-to-Pandas scoring batches.
SCORING_BATCH_COUNT = 10

# Attach only fairness columns not already present in the scoring dataset.
additional_fairness_columns = [
    column
    for column in FAIRNESS_COLUMNS
    if column not in scoring_df.columns
]

test_scoring_df = scoring_df.join(
    fairness_test_df.select(
        "policy_id",
        *additional_fairness_columns
    ),
    on="policy_id",
    how="inner",
)

# Assign policies to deterministic collection batches.
test_scoring_df = test_scoring_df.withColumn(
    "_scoring_batch",
    F.pmod(
        F.xxhash64(F.col("policy_id"), F.lit(42)),
        F.lit(SCORING_BATCH_COUNT),
    ),
)

# Retrieve numeric inputs from the fitted MLflow signature.
numeric_model_features = [
    column.name
    for column in pyfunc_model.metadata.signature.inputs.inputs
    if str(column.type).replace("DataType.", "") == "double"
]

prediction_batches = []

for batch_id in range(SCORING_BATCH_COUNT):

    # Collect one scoring batch into Pandas.
    batch_pdf = (
        test_scoring_df
        .filter(F.col("_scoring_batch") == batch_id)
        .drop("_scoring_batch")
        .toPandas()
    )

    # Preserve the fitted model's feature order.
    model_input = batch_pdf[model_input_features].copy()

    # Match MLflow double inputs to Pandas float64.
    for feature_name in numeric_model_features:
        model_input[feature_name] = (
            pd.to_numeric(
                model_input[feature_name],
                errors="coerce"
            ).astype(np.float64)
        )

    # Generate predictions using the fitted model's preprocessing
    # and established probability calibration.
    predictions = pyfunc_model.predict(model_input)

    # Retain policy-level fairness attributes and observed outcomes.
    batch_result = batch_pdf[FAIRNESS_COLUMNS].copy()

    # Extract the final calibrated probability.
    batch_result["probability"] = (
        predictions["probability"]
        .to_numpy(dtype=np.float64)
    )

    prediction_batches.append(batch_result)

    print(
        f"Scoring batch {batch_id + 1}/{SCORING_BATCH_COUNT}: "
        f"{len(batch_result):,} policies"
    )

# Combine the independently scored batches.
fairness_predictions = pd.concat(
    prediction_batches,
    ignore_index=True,
)

del prediction_batches

# Confirm that scoring preserved the complete Test population.
assert len(fairness_predictions) == fairness_row_count, (
    "Prediction count differs from the validated Test population."
)

# Validate the final calibrated probabilities.
probabilities = fairness_predictions["probability"].to_numpy()

assert np.isfinite(probabilities).all(), (
    "Non-finite probabilities detected."
)

assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all(), (
    "Predicted probabilities outside [0, 1]."
)

# Summarize the completed scoring population.
print("\nRFC fairness prediction generation: PASS")
print(f"Model: {MODEL_NAME}")
print(f"Scored policies: {len(fairness_predictions):,}")
print(f"Minimum probability: {probabilities.min():.6f}")
print(f"Maximum probability: {probabilities.max():.6f}")
print(f"Mean probability: {probabilities.mean():.6f}")

display(fairness_predictions.head(10))

# COMMAND ----------

# MAGIC %md
# MAGIC # Section 4: Fairness Population Profiling

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4.1: Fairness Population Distribution

# COMMAND ----------

"""
RFC Fairness | Population Distribution by Fairness Group

Profile the unique-policy Test population across age bands,
IRSAD deciles, IEO deciles, and geographical states.

Report group sizes, population percentages, and missing-value
representation before evaluating model performance and fairness.
"""

# Prepare a copy without modifying the scored assessment population.
fairness_profile_df = fairness_predictions.copy()

# Group contributor ages using the established assessment bands.
# Apply consistent age bands to all configured age attributes.
for attribute in AGE_ATTRIBUTES:
    fairness_profile_df[attribute] = pd.cut(
        pd.to_numeric(
            fairness_profile_df[attribute],
            errors="coerce"
        ),
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=True,
    )


# Calculate population distribution for each fairness attribute.
population_profiles = []

for attribute in FAIRNESS_ATTRIBUTES:

    group_counts = (
        fairness_profile_df[attribute]
        .value_counts(dropna=False)
        .rename_axis("group")
        .reset_index(name="policy_count")
    )

    group_counts.insert(0, "attribute", attribute)

    # Express each group's size as a percentage of the Test population.
    group_counts["population_pct"] = (
        group_counts["policy_count"]
        / len(fairness_profile_df)
        * 100
    )

    population_profiles.append(group_counts)

# Consolidate all fairness attributes into one reporting dataset.
fairness_population_summary = pd.concat(
    population_profiles,
    ignore_index=True,
)

print("RFC fairness population profiling: COMPLETE")
print(f"Assessment policies: {len(fairness_profile_df):,}")

display(fairness_population_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4.2: Observed Outcome Rates by Fairness Group

# COMMAND ----------

"""
RFC Fairness | Observed Outcome Rates by Group

Calculate the observed positive outcome rate for each age band,
IRSAD decile, IEO decile, and geographical state.

Retain missing-value groups and report group sizes, positive
outcomes, and observed event rates before assessing model fairness.
"""

# Calculate observed outcomes using the established fairness groups.
outcome_profiles = []

for attribute in FAIRNESS_ATTRIBUTES:

    group_summary = (
        fairness_profile_df
        .groupby(attribute, dropna=False, observed=True)["target"]
        .agg(
            policy_count="size",
            positive_count="sum",
            observed_rate="mean",
        )
        .reset_index()
        .rename(columns={attribute: "group"})
    )

    group_summary.insert(0, "attribute", attribute)

    # Express observed positive outcomes as a percentage of each group.
    group_summary["observed_rate_pct"] = (
        group_summary["observed_rate"] * 100
    )

    outcome_profiles.append(group_summary)

# Consolidate observed outcome rates across fairness attributes.
fairness_outcome_summary = pd.concat(
    outcome_profiles,
    ignore_index=True,
)

display(fairness_outcome_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC # Model Performance

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.1: Group-Level Model Performance

# COMMAND ----------

"""
RFC Fairness | Group-Level Model Performance

Evaluate model discrimination across age bands, IRSAD deciles,
IEO deciles, and geographical states using Fairlearn MetricFrame.

Report group sizes and observed positive outcomes alongside
ROC-AUC and PR-AUC.

Retain missing-value groups and return undefined metrics where
the required target classes are unavailable.
"""

from fairlearn.metrics import MetricFrame
from sklearn.metrics import roc_auc_score, average_precision_score


def calculate_group_performance(
    df: pd.DataFrame,
    attribute: str,
) -> pd.DataFrame:
    """
    Calculate Fairlearn group-level discrimination metrics.
    """

    # Preserve missing-value groups.
    groups = (
        df[attribute]
        .astype("string")
        .fillna("Missing")
    )

    y_true = df["target"].to_numpy(dtype=int)
    y_score = df["probability"].to_numpy(dtype=float)

    # ROC-AUC requires both target classes.
    def safe_roc_auc(y_true, y_score):
        if np.unique(y_true).size < 2:
            return np.nan

        return roc_auc_score(y_true, y_score)

    # Average precision requires at least one positive outcome.
    def safe_pr_auc(y_true, y_score):
        if np.sum(y_true) == 0:
            return np.nan

        return average_precision_score(y_true, y_score)

    # Calculate discrimination metrics using Fairlearn.
    metric_frame = MetricFrame(
        metrics={
            "roc_auc": safe_roc_auc,
            "pr_auc": safe_pr_auc,
        },
        y_true=y_true,
        y_pred=y_score,
        sensitive_features=groups,
    )

    by_group = (
        metric_frame.by_group
        .rename_axis("group")
        .reset_index()
    )

    # Preserve population and positive-outcome counts.
    group_counts = (
        pd.DataFrame({
            "group": groups.to_numpy(),
            "target": y_true,
        })
        .groupby("group", dropna=False)
        .agg(
            policy_count=("target", "size"),
            positive_count=("target", "sum"),
        )
        .reset_index()
    )

    # Combine Fairlearn metrics with supporting counts.
    result = group_counts.merge(
        by_group,
        on="group",
        how="left",
        validate="one_to_one",
    )

    result.insert(0, "attribute", attribute)

    return result[
        [
            "attribute",
            "group",
            "policy_count",
            "positive_count",
            "roc_auc",
            "pr_auc",
        ]
    ]


# Evaluate discrimination across all established fairness attributes.
fairness_performance_summary = pd.concat(
    [
        calculate_group_performance(
            fairness_profile_df,
            attribute,
        )
        for attribute in FAIRNESS_ATTRIBUTES
    ],
    ignore_index=True,
)

print("RFC Fairlearn group-level performance: COMPLETE")

display(fairness_performance_summary)

# COMMAND ----------

# DBTITLE 1,test 5.1
# Validate group-level population and performance metrics.

for attribute in FAIRNESS_ATTRIBUTES:

    group_results = fairness_performance_summary.loc[
        fairness_performance_summary["attribute"] == attribute
    ]

    assert (
        group_results["policy_count"].sum()
        == len(fairness_profile_df)
    ), f"Population mismatch: {attribute}"

    assert (
        group_results["positive_count"].sum()
        == fairness_profile_df["target"].sum()
    ), f"Positive count mismatch: {attribute}"

    for metric in ["roc_auc", "pr_auc"]:

        valid_values = group_results[metric].dropna()

        assert valid_values.between(0, 1).all(), (
            f"Invalid {metric}: {attribute}"
        )

print("Section 5 Fairlearn validation: PASS")

# COMMAND ----------



# COMMAND ----------

# MAGIC %md
# MAGIC # Section 6: Bias and Fairness Metrics

# COMMAND ----------

# MAGIC %md
# MAGIC - Demographic parity and selection-rate differences.
# MAGIC - True-positive and false-positive rates.
# MAGIC - Equality of odds.
# MAGIC - Predictive parity.
# MAGIC - False-negative and true-negative rates.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.1 Prepare Top-N Selection Scenarios

# COMMAND ----------

"""
RFC Fairness | Prepare Top-N Selection Scenarios

Rank policies by their final calibrated probabilities and select
the highest-scoring 5%, 10%, and 20% of the Test population.

Break probability ties deterministically using policy_id and
create binary selection indicators for subsequent fairness analysis.
"""

# Preserve the scored Test population.
fairness_selection_df = fairness_profile_df.copy()

# Rank policies by descending probability, breaking ties by policy_id.
ranked_policy_index = (
    fairness_selection_df
    .sort_values(
        by=["probability", "policy_id"],
        ascending=[False, True],
        kind="mergesort",
    )
    .index
)

# Create binary selection indicators for each established scenario.
for top_pct in TOP_N_PERCENTAGES:

    selection_count = int(
        np.ceil(len(fairness_selection_df) * top_pct / 100)
    )

    selection_column = f"selected_top_{top_pct}pct"

    fairness_selection_df[selection_column] = 0

    fairness_selection_df.loc[
        ranked_policy_index[:selection_count],
        selection_column,
    ] = 1

    print(
        f"Top {top_pct}%: "
        f"{selection_count:,} selected policies"
    )

print("\nRFC fairness selection scenarios: COMPLETE")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.2 Group-Level Fairness Metrics

# COMMAND ----------

"""
RFC Fairness | Group-Level Fairness Metrics

Evaluate classification fairness across the established attributes
and Top-N selection scenarios using Fairlearn MetricFrame.

Preserve group support and confusion-matrix counts for downstream
statistical analysis and governance reporting.
"""

from fairlearn.metrics import (
    MetricFrame,
    true_positive_rate,
    false_positive_rate,
    false_negative_rate,
    true_negative_rate,
    selection_rate,
)
from sklearn.metrics import precision_score, recall_score, f1_score
from functools import partial


# Define MLOps-recommended group-level fairness metrics.
fairness_metrics = {
    "tpr": true_positive_rate,
    "fpr": false_positive_rate,
    "precision": partial(precision_score, zero_division=np.nan),
    "recall": partial(recall_score, zero_division=np.nan),
    "f1": partial(f1_score, zero_division=np.nan),
    "fnr": false_negative_rate,
    "tnr": true_negative_rate,
    "selection_rate": selection_rate,
}


def calculate_group_fairness_metrics(
    df: pd.DataFrame,
    attribute: str,
    selection_column: str,
) -> pd.DataFrame:
    """
    Calculate Fairlearn group-level metrics and confusion-matrix counts.
    """

    # Use consistent group labels, including missing values.
    groups = df[attribute].astype("string").fillna("Missing")

    y_true = df["target"].to_numpy(dtype=int)
    y_pred = df[selection_column].to_numpy(dtype=int)

    # Calculate group-level fairness metrics using Fairlearn.
    metric_frame = MetricFrame(
        metrics=fairness_metrics,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=groups,
    )

    by_group = (
        metric_frame.by_group
        .rename_axis("group")
        .reset_index()
    )

    # Preserve group counts required by the existing notebook.
    counts_df = pd.DataFrame({
        "group": groups.to_numpy(),
        "target": y_true,
        "prediction": y_pred,
    })

    counts_df["tp"] = (
        (counts_df["target"] == 1)
        & (counts_df["prediction"] == 1)
    ).astype(int)

    counts_df["fp"] = (
        (counts_df["target"] == 0)
        & (counts_df["prediction"] == 1)
    ).astype(int)

    counts_df["tn"] = (
        (counts_df["target"] == 0)
        & (counts_df["prediction"] == 0)
    ).astype(int)

    counts_df["fn"] = (
        (counts_df["target"] == 1)
        & (counts_df["prediction"] == 0)
    ).astype(int)

    group_counts = (
        counts_df
        .groupby("group", dropna=False)
        .agg(
            policy_count=("target", "size"),
            positive_count=("target", "sum"),
            selected_count=("prediction", "sum"),
            tp=("tp", "sum"),
            fp=("fp", "sum"),
            tn=("tn", "sum"),
            fn=("fn", "sum"),
        )
        .reset_index()
    )

    # Combine Fairlearn metrics with supporting counts.
    result = group_counts.merge(
        by_group,
        on="group",
        how="left",
        validate="one_to_one",
    )

    # Rates are undefined when their denominators are zero.
    no_positives = result["positive_count"] == 0
    no_negatives = (
        result["policy_count"] - result["positive_count"]
    ) == 0
    no_selections = result["selected_count"] == 0

    result.loc[no_positives, ["tpr", "recall", "fnr"]] = np.nan
    result.loc[no_negatives, ["fpr", "tnr"]] = np.nan
    result.loc[no_selections, "precision"] = np.nan

    # Retain the fairness attribute identifier.
    result.insert(0, "attribute", attribute)

    return result


# Evaluate every fairness attribute and selection scenario.
fairness_metrics_summary = pd.concat(
    [
        calculate_group_fairness_metrics(
            fairness_selection_df,
            attribute,
            f"selected_top_{top_pct}pct",
        ).assign(top_pct=top_pct)

        for top_pct in TOP_N_PERCENTAGES
        for attribute in FAIRNESS_ATTRIBUTES
    ],
    ignore_index=True,
)

# Preserve the established reporting structure.
fairness_metrics_summary = fairness_metrics_summary[
    ["top_pct"]
    + [
        col
        for col in fairness_metrics_summary.columns
        if col != "top_pct"
    ]
]

print("RFC Fairlearn group-level assessment: COMPLETE")
print(f"Fairness attributes: {len(FAIRNESS_ATTRIBUTES)}")
print(f"Selection scenarios: {TOP_N_PERCENTAGES}")

display(fairness_metrics_summary)


# COMMAND ----------

# DBTITLE 1,Test 6.2
# Verify that group-level counts reconcile with the Test population.

for top_pct in TOP_N_PERCENTAGES:
    scenario = fairness_metrics_summary[
        fairness_metrics_summary["top_pct"] == top_pct
    ]

    for attribute in FAIRNESS_ATTRIBUTES:
        group_results = scenario[
            scenario["attribute"] == attribute
        ]

        assert group_results["policy_count"].sum() == len(
            fairness_selection_df
        ), f"Population mismatch: {attribute}, Top {top_pct}%"

        assert (
            group_results["tp"]
            + group_results["fp"]
            + group_results["tn"]
            + group_results["fn"]
            == group_results["policy_count"]
        ).all(), f"Confusion-matrix mismatch: {attribute}, Top {top_pct}%"

print("Fairlearn group-level count validation: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.3: Fairness Disparity Assessment

# COMMAND ----------

"""
RFC Fairness | Group Fairness Disparities

Calculate demographic parity, equalized odds, predictive parity,
and error-rate disparities using Fairlearn.

Evaluate each fairness attribute independently across the
established Top-N selection scenarios.

Support both full-population and minimum-support assessments.
Preserve existing output columns for downstream reporting.
"""

from fairlearn.metrics import (
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
)


def calculate_fairness_disparities(
    df: pd.DataFrame,
    attribute: str,
    top_pct: int,
    supported_only: bool = False,
) -> dict:
    """
    Calculate Fairlearn fairness disparities for one attribute
    and Top-N selection scenario.

    When supported_only=True, restrict all calculations to groups
    retained in the supplied group-level metrics.
    """

    group_df = df.loc[
        (df["attribute"] == attribute)
        & (df["top_pct"] == top_pct)
    ]

    # Use the same population and group definitions as Section 6.2.
    groups = (
        fairness_selection_df[attribute]
        .astype("string")
        .fillna("Missing")
    )

    y_true = fairness_selection_df["target"].to_numpy(dtype=int)

    y_pred = fairness_selection_df[
        f"selected_top_{top_pct}pct"
    ].to_numpy(dtype=int)

    # Restrict Fairlearn calculations to supported groups when required.
    if supported_only:
        eligible_groups = group_df["group"].astype("string")

        mask = groups.isin(eligible_groups).to_numpy()

        groups = groups.loc[mask].reset_index(drop=True)
        y_true = y_true[mask]
        y_pred = y_pred[mask]

    # Calculate maximum difference between defined group rates.
    def rate_gap(column: str) -> float:
        values = group_df[column].dropna()

        return (
            float(values.max() - values.min())
            if len(values) >= 2
            else np.nan
        )

    # Fairness comparisons require at least two groups.
    group_count = len(group_df)

    if group_count >= 2:

        # Fairlearn demographic parity.
        dp_diff = demographic_parity_difference(
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=groups,
        )

        dp_ratio = demographic_parity_ratio(
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=groups,
        )

        # Fairlearn equalized odds difference.
        eod_diff = equalized_odds_difference(
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=groups,
            agg="worst_case",
        )

    else:
        dp_diff = np.nan
        dp_ratio = np.nan
        eod_diff = np.nan

    return {
        "top_pct": top_pct,
        "attribute": attribute,
        "group_count": group_count,

        # Demographic parity.
        "demographic_parity_difference": float(dp_diff),
        "demographic_parity_ratio": float(dp_ratio),

        # Equalized odds components.
        "tpr_gap": rate_gap("tpr"),
        "fpr_gap": rate_gap("fpr"),
        "equality_of_odds_gap": float(eod_diff),

        # Predictive parity.
        "predictive_parity_gap": rate_gap("precision"),

        # Error-rate disparities.
        "fnr_gap": rate_gap("fnr"),
        "tnr_gap": rate_gap("tnr"),

        # MLOps minimum group support reporting.
        "min_group_support": (
            int(group_df["policy_count"].min())
            if group_count > 0
            else 0
        ),
    }


# Calculate full-population disparities for every fairness
# attribute and selection scenario.
fairness_disparity_summary = pd.DataFrame([
    calculate_fairness_disparities(
        fairness_metrics_summary,
        attribute,
        top_pct,
    )
    for top_pct in TOP_N_PERCENTAGES
    for attribute in FAIRNESS_ATTRIBUTES
])

print("RFC Fairlearn fairness disparity assessment: COMPLETE")

display(fairness_disparity_summary)

# COMMAND ----------

# DBTITLE 1,6.3 test
# Validate the fairness disparity output.

expected_rows = (
    len(FAIRNESS_ATTRIBUTES)
    * len(TOP_N_PERCENTAGES)
)

assert len(fairness_disparity_summary) == expected_rows

assert not fairness_disparity_summary[
    ["top_pct", "attribute"]
].duplicated().any()

assert (
    fairness_disparity_summary["min_group_support"] > 0
).all()

print("Section 6.3 structural validation: PASS")

# COMMAND ----------

# Check undefined fairness disparities.
metric_columns = [
    "demographic_parity_difference",
    "demographic_parity_ratio",
    "tpr_gap",
    "fpr_gap",
    "equality_of_odds_gap",
    "predictive_parity_gap",
    "fnr_gap",
    "tnr_gap",
]

undefined_metrics = fairness_disparity_summary.loc[
    fairness_disparity_summary[metric_columns].isna().any(axis=1),
    ["top_pct", "attribute", "min_group_support"] + metric_columns,
]

if undefined_metrics.empty:
    print("Section 6.3 undefined metric check: PASS")
else:
    print("Undefined fairness metrics detected:")
    display(undefined_metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.4 Fairness Assessment with Minimum Group Support

# COMMAND ----------

"""
RFC Fairness | Minimum Group Support Assessment

Apply the MLOps-recommended minimum support of 200 policies
before comparing fairness disparities across population groups.

Retain all original results, including small and missing-value
groups, while producing a separate supported-group assessment.

Calculate Fairlearn disparities using supported groups only.
"""

# MLOps-recommended assessment parameters.
MIN_GROUP_SUPPORT = 200
EQUALIZED_ODDS_TOLERANCE = 0.10

# Identify groups with sufficient observations for comparison.
fairness_metrics_summary["meets_min_support"] = (
    fairness_metrics_summary["policy_count"] >= MIN_GROUP_SUPPORT
)

# Retain only supported groups for comparative assessment.
supported_fairness_metrics = fairness_metrics_summary.loc[
    fairness_metrics_summary["meets_min_support"]
].copy()

# Recalculate disparities using only supported groups.
supported_fairness_disparities = pd.DataFrame([
    calculate_fairness_disparities(
        supported_fairness_metrics,
        attribute,
        top_pct,
        supported_only=True,
    )
    for top_pct in TOP_N_PERCENTAGES
    for attribute in FAIRNESS_ATTRIBUTES
])

# Fairness comparisons require at least two eligible groups.
supported_fairness_disparities["sufficient_groups"] = (
    supported_fairness_disparities["group_count"] >= 2
)

# Flag equality-of-odds disparities exceeding MLOps tolerance.
# Insufficient-group scenarios remain undefined rather than passing.
supported_fairness_disparities["exceeds_eo_tolerance"] = (
    supported_fairness_disparities["equality_of_odds_gap"]
    > EQUALIZED_ODDS_TOLERANCE
).astype("boolean")

supported_fairness_disparities.loc[
    ~supported_fairness_disparities["sufficient_groups"],
    "exceeds_eo_tolerance",
] = pd.NA

# Validate supported-group assessment.
expected_rows = (
    len(FAIRNESS_ATTRIBUTES)
    * len(TOP_N_PERCENTAGES)
)

assert len(supported_fairness_disparities) == expected_rows

assert not supported_fairness_disparities[
    ["top_pct", "attribute"]
].duplicated().any()

assert (
    supported_fairness_metrics["policy_count"]
    >= MIN_GROUP_SUPPORT
).all()

assert (
    supported_fairness_disparities.loc[
        ~supported_fairness_disparities["sufficient_groups"],
        "equality_of_odds_gap",
    ].isna()
).all()

print("RFC fairness minimum-support assessment: COMPLETE")
print(f"Minimum group support: {MIN_GROUP_SUPPORT:,}")
print(
    "Equality-of-odds reference tolerance: "
    f"{EQUALIZED_ODDS_TOLERANCE:.2f}"
)
print("Section 6.4 structural validation: PASS")

display(supported_fairness_disparities)

# COMMAND ----------

# MAGIC %md
# MAGIC # Section 7 - Statistical Significance and Uncertainty

# COMMAND ----------

# MAGIC %md
# MAGIC - 7.1: Targeted recall comparisons with confidence intervals.
# MAGIC - 7.2: Statistical significance testing.
# MAGIC - 7.3: Benjamini-Hochberg FDR correction.
# MAGIC - 7.4: Consolidated statistical findings.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 7.1 Targeted Recall Disparities and Confidence Intervals

# COMMAND ----------

"""
RFC Fairness | Targeted Recall Disparities and Confidence Intervals

Compare True Positive Rates (TPR) between predefined population
groups across the top 5%, 10%, and 20% selection scenarios.

Calculate recall differences and two-sided confidence intervals
using the observed positive counts and binomial standard errors.
"""

def calculate_recall_difference_ci(
    tp_a: int,
    positives_a: int,
    tp_b: int,
    positives_b: int,
    confidence_level: float = 0.95,
) -> tuple[float, float, float]:
    """
    Calculate the recall difference and its confidence interval.

    Args:
        tp_a: True positives in the first group.
        positives_a: Total observed positives in the first group.
        tp_b: True positives in the comparison group.
        positives_b: Total observed positives in the comparison group.
        confidence_level: Confidence level for the two-sided interval.

    Returns:
        Tuple containing the recall difference, lower confidence
        bound, and upper confidence bound. Returns NaN values when
        either group has no observed positives.
    """
    if positives_a == 0 or positives_b == 0:
        return np.nan, np.nan, np.nan

    recall_a = tp_a / positives_a
    recall_b = tp_b / positives_b

    recall_difference = recall_a - recall_b

    # Standard error for the difference between two proportions.
    standard_error = np.sqrt(
        recall_a * (1 - recall_a) / positives_a
        + recall_b * (1 - recall_b) / positives_b
    )

    z_score = norm.ppf(1 - (1 - confidence_level) / 2)
    margin = z_score * standard_error

    return (
        recall_difference,
        recall_difference - margin,
        recall_difference + margin,
    )


# Evaluate the established targeted group comparisons.
recall_comparison_results = []

for top_pct in TOP_N_PERCENTAGES:
    for attribute, group_a, group_b in COMPARISONS:

        group_metrics = fairness_metrics_summary.loc[
            (fairness_metrics_summary["top_pct"] == top_pct)
            & (fairness_metrics_summary["attribute"] == attribute)
        ]

        # Match group labels consistently across numeric deciles and age bands.
        group_a_metrics = group_metrics.loc[
            group_metrics["group"].astype(str) == group_a
        ]

        group_b_metrics = group_metrics.loc[
            group_metrics["group"].astype(str) == group_b
        ]

        if group_a_metrics.empty or group_b_metrics.empty:
            raise ValueError(
                f"Comparison group missing: {attribute}, "
                f"{group_a} vs {group_b}"
            )

        a = group_a_metrics.iloc[0]
        b = group_b_metrics.iloc[0]

        # Calculate the recall difference and confidence interval.
        difference, ci_lower, ci_upper = calculate_recall_difference_ci(
            tp_a=int(a["tp"]),
            positives_a=int(a["positive_count"]),
            tp_b=int(b["tp"]),
            positives_b=int(b["positive_count"]),
            confidence_level=CONFIDENCE_LEVEL,
        )

        recall_comparison_results.append({
            "top_pct": top_pct,
            "attribute": attribute,
            "group_a": group_a,
            "group_b": group_b,
            "support_a": int(a["policy_count"]),
            "support_b": int(b["policy_count"]),
            "positives_a": int(a["positive_count"]),
            "positives_b": int(b["positive_count"]),
            "recall_a": a["tpr"],
            "recall_b": b["tpr"],
            "recall_difference": difference,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
        })

# Consolidate all targeted recall comparisons.
recall_comparison_summary = pd.DataFrame(
    recall_comparison_results
)

display(recall_comparison_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 7.2: Statistical Significance Testing

# COMMAND ----------

"""
RFC Fairness | Statistical Significance of Recall Differences

Test whether the observed recall differences between predefined
population groups are statistically distinguishable from zero.

Calculate two-sided p-values using the same unpooled standard
errors applied to the confidence intervals in Section 7.1.
"""

def calculate_recall_p_value(
    recall_difference: float,
    recall_a: float,
    positives_a: int,
    recall_b: float,
    positives_b: int,
) -> float:
    """
    Calculate a two-sided p-value for a recall difference.

    Args:
        recall_difference: Observed difference in group recall.
        recall_a: Recall of the first group.
        positives_a: Number of observed positives in the first group.
        recall_b: Recall of the comparison group.
        positives_b: Number of observed positives in the comparison group.

    Returns:
        Two-sided p-value from the normal approximation.
        Returns NaN when the standard error is undefined or zero.
    """
    if positives_a == 0 or positives_b == 0:
        return np.nan

    standard_error = np.sqrt(
        recall_a * (1 - recall_a) / positives_a
        + recall_b * (1 - recall_b) / positives_b
    )

    if standard_error == 0:
        return np.nan

    z_statistic = recall_difference / standard_error

    return float(2 * norm.sf(abs(z_statistic)))


# Calculate unadjusted p-values for the existing targeted comparisons.
recall_significance_summary = recall_comparison_summary.copy()

recall_significance_summary["p_value"] = (
    recall_significance_summary.apply(
        lambda row: calculate_recall_p_value(
            recall_difference=row["recall_difference"],
            recall_a=row["recall_a"],
            positives_a=int(row["positives_a"]),
            recall_b=row["recall_b"],
            positives_b=int(row["positives_b"]),
        ),
        axis=1,
    )
)

display(recall_significance_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 7.3: Benjamini-Hochberg FDR Correction

# COMMAND ----------

"""
RFC Fairness | Multiple-Testing Correction

Apply Benjamini-Hochberg False Discovery Rate (FDR) correction
across all predefined recall comparisons and selection scenarios.

Report adjusted p-values and identify statistically significant
recall differences while controlling the expected false discovery rate.
"""

# Preserve the unadjusted statistical results.
recall_fdr_summary = recall_significance_summary.copy()

# Apply FDR correction across all valid predefined comparisons.
valid_p_values = recall_fdr_summary["p_value"].notna()

rejected, adjusted_p_values, _, _ = multipletests(
    recall_fdr_summary.loc[valid_p_values, "p_value"],
    alpha=FDR_ALPHA,
    method="fdr_bh",
)

# Store adjusted p-values and significance decisions.
recall_fdr_summary["p_value_fdr"] = np.nan
recall_fdr_summary["significant_fdr"] = False

recall_fdr_summary.loc[
    valid_p_values, "p_value_fdr"
] = adjusted_p_values

recall_fdr_summary.loc[
    valid_p_values, "significant_fdr"
] = rejected

# Present the corrected statistical assessment.
print("RFC fairness FDR correction: COMPLETE")
print(f"FDR significance level: {FDR_ALPHA:.2f}")
print(f"Comparisons assessed: {valid_p_values.sum()}")
print(f"Significant comparisons: {rejected.sum()}")

display(
    recall_fdr_summary[
        [
            "top_pct",
            "attribute",
            "group_a",
            "group_b",
            "recall_a",
            "recall_b",
            "recall_difference",
            "ci_lower",
            "ci_upper",
            "p_value",
            "p_value_fdr",
            "significant_fdr",
        ]
    ]
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 7.4: Consolidated Statistical Findings

# COMMAND ----------

"""
RFC Fairness | Consolidated Statistical Findings

Summarize the predefined recall comparisons across the top 5%,
10%, and 20% selection scenarios.

Report recall differences in percentage points, adjusted p-values,
and FDR significance decisions for governance interpretation.
"""

# Preserve the complete FDR-adjusted assessment.
fairness_statistical_summary = recall_fdr_summary.copy()

# Express recall differences and confidence intervals in percentage points.
fairness_statistical_summary["recall_gap_pp"] = (
    fairness_statistical_summary["recall_difference"] * 100
)

fairness_statistical_summary["ci_lower_pp"] = (
    fairness_statistical_summary["ci_lower"] * 100
)

fairness_statistical_summary["ci_upper_pp"] = (
    fairness_statistical_summary["ci_upper"] * 100
)

# Retain the key fields required for statistical reporting.
fairness_statistical_summary = fairness_statistical_summary[
    [
        "top_pct",
        "attribute",
        "group_a",
        "group_b",
        "support_a",
        "support_b",
        "positives_a",
        "positives_b",
        "recall_a",
        "recall_b",
        "recall_gap_pp",
        "ci_lower_pp",
        "ci_upper_pp",
        "p_value",
        "p_value_fdr",
        "significant_fdr",
    ]
]

# Summarize significant comparisons by selection scenario.
statistical_findings_overview = (
    fairness_statistical_summary
    .groupby("top_pct")
    .agg(
        comparisons=("significant_fdr", "size"),
        significant_comparisons=("significant_fdr", "sum"),
    )
    .reset_index()
)

print("RFC fairness statistical assessment: COMPLETE")

display(statistical_findings_overview)
display(fairness_statistical_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC # Section 8 - Consolidated Fairness and Governance Assessment

# COMMAND ----------

# MAGIC %md
# MAGIC - 8.1: Consolidated fairness assessment against MLOps guidance.
# MAGIC - 8.2: Governance findings and interpretation.
# MAGIC - 8.3: MLflow evaluation artifacts and reporting.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 8.1: Consolidated Fairness Assessment

# COMMAND ----------

"""
RFC Fairness | Consolidated Fairness Assessment

Consolidate demographic parity, equality of odds, predictive parity,
and error-rate disparities across the top 5%, 10%, and 20% scenarios.

Apply the MLOps reference tolerance to supported-group equality-of-odds
results and summarize FDR-adjusted recall findings without introducing
additional statistical tests or changing existing calculations.
"""

# Use the minimum-support fairness assessment from Section 6.4.
fairness_governance_summary = supported_fairness_disparities.copy()

# Summarize FDR-adjusted recall findings for each selection scenario.
recall_findings = (
    fairness_statistical_summary
    .groupby(["top_pct", "attribute"])
    .agg(
        recall_comparisons=("significant_fdr", "size"),
        significant_recall_comparisons=("significant_fdr", "sum"),
    )
    .reset_index()
)

# Attach statistical findings to the corresponding fairness attributes.
fairness_governance_summary = fairness_governance_summary.merge(
    recall_findings,
    on=["top_pct", "attribute"],
    how="left",
)

# Retain the key metrics required for governance reporting.
fairness_governance_summary = fairness_governance_summary[
    [
        "top_pct",
        "attribute",
        "group_count",
        "min_group_support",
        "sufficient_groups",
        "demographic_parity_difference",
        "demographic_parity_ratio",
        "tpr_gap",
        "fpr_gap",
        "equality_of_odds_gap",
        "predictive_parity_gap",
        "fnr_gap",
        "tnr_gap",
        "exceeds_eo_tolerance",
        "recall_comparisons",
        "significant_recall_comparisons",
    ]
]

# Summarize equality-of-odds tolerance exceedances by scenario.
fairness_governance_overview = (
    fairness_governance_summary
    .groupby("top_pct")
    .agg(
        attributes_assessed=("attribute", "size"),
        attributes_exceeding_eo_tolerance=(
            "exceeds_eo_tolerance", "sum"
        ),
        max_equality_of_odds_gap=("equality_of_odds_gap", "max"),
        significant_recall_comparisons=(
            "significant_recall_comparisons", "sum"
        ),
    )
    .reset_index()
)

print("RFC consolidated fairness assessment: COMPLETE")
print(f"Model: {MODEL_NAME}")
print(f"Assessment policies: {len(fairness_predictions):,}")
print(f"Minimum group support: {MIN_GROUP_SUPPORT:,}")
print(f"Equality-of-odds reference tolerance: {EQUALIZED_ODDS_TOLERANCE:.2f}")
print(f"FDR significance level: {FDR_ALPHA:.2f}")

display(fairness_governance_overview)
display(fairness_governance_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 8.2: Governance Findings and Interpretation

# COMMAND ----------

"""
RFC Fairness | Governance Findings and Interpretation

Summarize equality-of-odds tolerance exceedances and statistically
supported recall disparities across the established selection scenarios.

Distinguish observed fairness disparities from statistical evidence
without automatically classifying the model as fair or unfair.
"""

# Consolidate governance findings from the completed assessment.
governance_findings = fairness_governance_summary[
    [
        "top_pct",
        "attribute",
        "group_count",
        "min_group_support",
        "sufficient_groups",
        "equality_of_odds_gap",
        "exceeds_eo_tolerance",
        "recall_comparisons",
        "significant_recall_comparisons",
    ]
].copy()

# Describe equality-of-odds results against the MLOps reference tolerance.
governance_findings["eo_finding"] = np.select(
    [
        ~governance_findings["sufficient_groups"],
        governance_findings["exceeds_eo_tolerance"].eq(True).fillna(False),
    ],
    [
        "Insufficient groups for comparison",
        "Exceeds MLOps reference tolerance",
    ],
    default="Within MLOps reference tolerance",
)

# Describe statistical evidence from predefined recall comparisons.
governance_findings["statistical_finding"] = np.select(
    [
        governance_findings["recall_comparisons"].isna(),
        governance_findings["significant_recall_comparisons"]
        .gt(0).fillna(False),
    ],
    [
        "No predefined recall comparison assessed",
        "FDR-significant recall difference identified",
    ],
    default="No FDR-significant recall difference identified",
)

# Present findings in a consistent reporting order.
governance_findings = governance_findings.sort_values(
    ["top_pct", "attribute"]
).reset_index(drop=True)

print("RFC fairness governance findings: COMPLETE")
print(f"Model: {MODEL_NAME}")
print(f"Assessment policies: {len(fairness_predictions):,}")
print(f"Minimum group support: {MIN_GROUP_SUPPORT:,}")
print(
    "Equality-of-odds reference tolerance: "
    f"{EQUALIZED_ODDS_TOLERANCE:.2f}"
)
print(f"FDR significance level: {FDR_ALPHA:.2f}")

display(governance_findings)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 8.3: MLflow Evaluation Artifacts and Reporting

# COMMAND ----------

"""
RFC Fairness | MLflow Evaluation Artifacts and Reporting

Log the completed RFC fairness assessment to MLflow.

Record the evaluated model URI, assessment configuration,
Fairlearn fairness metrics, statistical findings, and governance
summaries in a separate evaluation run.

Preserve the fitted model artifact and existing CSV reporting.
"""

import tempfile
from pathlib import Path


# Consolidate existing assessment outputs.
evaluation_artifacts = {
    "population_profile": fairness_population_summary,
    "observed_outcomes": fairness_outcome_summary,
    "group_performance": fairness_performance_summary,
    "group_fairness_metrics": fairness_metrics_summary,
    "fairness_disparities": fairness_disparity_summary,
    "supported_fairness_disparities": supported_fairness_disparities,
    "statistical_findings": fairness_statistical_summary,
    "governance_overview": fairness_governance_overview,
    "governance_summary": fairness_governance_summary,
    "governance_findings": governance_findings,
}


# MLOps fairness metrics for MLflow tracking.
fairness_metric_columns = {
    "demographic_parity_difference": "dp_diff",
    "demographic_parity_ratio": "dp_ratio",
    "tpr_gap": "fairness_eod_tpr_gap",
    "fpr_gap": "fairness_eod_fpr_gap",
    "equality_of_odds_gap": "eod_diff_builtin",
    "predictive_parity_gap": "predictive_parity_precision_gap",
    "fnr_gap": "fnr_gap",
    "tnr_gap": "tnr_gap",
    "min_group_support": "fairness_min_group_support",
}


# Create a separate MLflow evaluation run.
with mlflow.start_run(
    run_name="RFC_Full_Model_Fairness_Evaluation"
) as run:

    # Link this independent fairness evaluation to the handed-over training model.
    mlflow.set_tags({
        "rfc_training_run_id": TRAINING_RUN_ID,
        "rfc_registered_model_name": REGISTERED_MODEL_NAME,
        "rfc_registered_model_version": REGISTERED_MODEL_VERSION,
        "rfc_fairness_framework": "fairlearn",
    })

    # Record model and evaluation configuration.
    mlflow.log_params({
        "model_name": MODEL_NAME,
        "model_uri": MODEL_URI,
        "test_table": TEST_TABLE,
        "selection_scenarios": ",".join(
            map(str, TOP_N_PERCENTAGES)
        ),
        "min_group_support": MIN_GROUP_SUPPORT,
        "eo_reference_tolerance": EQUALIZED_ODDS_TOLERANCE,
        "confidence_level": CONFIDENCE_LEVEL,
        "fdr_alpha": FDR_ALPHA,
        "fairness_library": "fairlearn",
        "fairlearn_version": "0.13.0",
    })

    # Assessment population.
    mlflow.log_metric(
        "assessment_policy_count",
        len(fairness_predictions),
    )

    # Log individual supported-group fairness metrics.
    for _, row in supported_fairness_disparities.iterrows():

        top_pct = int(row["top_pct"])
        attribute = str(row["attribute"])

        metric_prefix = f"top_{top_pct}_{attribute}"

        for column, metric_name in fairness_metric_columns.items():

            value = row[column]

            if pd.notna(value):
                mlflow.log_metric(
                    f"{metric_prefix}_{metric_name}",
                    float(value),
                )

        # Selection-rate gap is the demographic parity difference.
        if pd.notna(row["demographic_parity_difference"]):
            mlflow.log_metric(
                f"{metric_prefix}_parity_selection_gap",
                float(row["demographic_parity_difference"]),
            )

    # Preserve existing scenario-level governance metrics.
    for _, row in fairness_governance_overview.iterrows():

        top_pct = int(row["top_pct"])

        mlflow.log_metric(
            f"top_{top_pct}_max_eo_gap",
            float(row["max_equality_of_odds_gap"]),
        )

        mlflow.log_metric(
            f"top_{top_pct}_attributes_exceeding_eo_tolerance",
            int(row["attributes_exceeding_eo_tolerance"]),
        )

        mlflow.log_metric(
            f"top_{top_pct}_significant_recall_comparisons",
            int(row["significant_recall_comparisons"]),
        )

    # Log Fairlearn group-level results as JSON tables.
    for top_pct in TOP_N_PERCENTAGES:

        for attribute in FAIRNESS_ATTRIBUTES:

            group_results = fairness_metrics_summary.loc[
                (fairness_metrics_summary["top_pct"] == top_pct)
                & (fairness_metrics_summary["attribute"] == attribute)
            ].copy()

            mlflow.log_table(
                group_results,
                artifact_file=(
                    f"fairness/by_group/"
                    f"top_{top_pct}_{attribute}.json"
                ),
            )

    # Log threshold-independent group performance once.
    mlflow.log_table(
        fairness_performance_summary,
        artifact_file="fairness/threshold_independent.json",
    )

    # Preserve existing evaluation CSV artifacts.
    with tempfile.TemporaryDirectory() as temp_dir:

        for artifact_name, artifact_df in evaluation_artifacts.items():

            # Log Fairlearn threshold-independent group performance.

            artifact_path = (
                Path(temp_dir) / f"{artifact_name}.csv"
            )

            artifact_df.to_csv(
                artifact_path,
                index=False,
            )

            mlflow.log_artifact(
                str(artifact_path),
                artifact_path="fairness",
            )

    evaluation_run_id = run.info.run_id


print("RFC fairness MLflow reporting: COMPLETE")
print(f"Model: {MODEL_NAME}")
print(f"Evaluation run ID: {evaluation_run_id}")
print(f"Assessment policies: {len(fairness_predictions):,}")
print(f"CSV evaluation artifacts logged: {len(evaluation_artifacts)}")
print("Fairlearn group-level JSON artifacts: COMPLETE")

# COMMAND ----------

"""
RFC Fairness | Classify MLflow Evaluation Run

Identify the completed MLflow run as a fairness evaluation
for model governance and experiment tracking.
"""

# Update the existing evaluation run without creating another run.
mlflow_client = mlflow.tracking.MlflowClient()

mlflow_client.set_tag(
    evaluation_run_id,
    "run_type",
    "fairness_evaluation"
)

mlflow_client.set_tag(
    evaluation_run_id,
    "evaluation_type",
    "bias_and_fairness"
)

print("MLflow fairness evaluation tags updated.")
print(f"Run ID: {evaluation_run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC # Additional Comparison tests

# COMMAND ----------

# DBTITLE 1,Add gender to sorce data for fariness
# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # RFC Fairness Lookup – Contributor Gender
# MAGIC Builds a policy x snapshot gender lookup for fairness evaluation only. **Not a model feature.**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import DataFrame

# COMMAND ----------

SPINE_TABLE = "bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_test_unique_policy_v2"
MEMBERSHIP_TABLE = "bdp4_prod_lh.ml_hi_feature_store.policy_member_personmembershipdetails"
PERSON_ATTR_TABLE = "bdp4_prod_lh.ml_hi_feature_store.person_hipersonattributes"
OUTPUT_TABLE = "bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_fairness_contributor_gender"

# COMMAND ----------

def build_contributor_gender(spine_table: str) -> DataFrame:
    """Return one row per policy_id x snapshot_date with the active contributor's gender.

    Args:
        spine_table: Table containing policy_id and effective_dttm snapshots.

    Returns:
        DataFrame with policy_id, snapshot_date, contributor_person_id, contributor_gender.
    """
    spine = (
        spine_table and spark.table(spine_table)
        .select("policy_id", F.to_date("effective_dttm").alias("snapshot_date"))
        .distinct()
    )
    snap_dates = [r["snapshot_date"] for r in spine.select("snapshot_date").distinct().collect()]

    contrib = (
        spark.table(MEMBERSHIP_TABLE)
        .withColumn("snapshot_date", F.to_date("effective_dttm"))
        .filter(F.col("snapshot_date").isin(snap_dates))
        .filter(
            (F.col("policy_person_membership_details_relationship") == "Contributor")
            & (F.col("policy_person_membership_details_is_ceased") == "N")
        )
        .select(
            F.col("policy_person_membership_details_member_no").cast("int").alias("policy_id"),
            F.col("policy_person_membership_details_person_id").cast("bigint").alias("contributor_person_id"),
            "snapshot_date",
        )
    )

    gender = (
        spark.table(PERSON_ATTR_TABLE)
        .withColumn("snapshot_date", F.to_date("effective_dttm"))
        .filter(F.col("snapshot_date").isin(snap_dates))
        .select(
            F.col("person_id").alias("contributor_person_id"),
            "snapshot_date",
            F.coalesce(F.col("person_gender"), F.lit("Unknown")).alias("contributor_gender"),
        )
    )

    return (
        spine
        .join(contrib, ["policy_id", "snapshot_date"], "left")
        .join(gender, ["contributor_person_id", "snapshot_date"], "left")
        .withColumn("contributor_gender", F.coalesce("contributor_gender", F.lit("Unknown")))
        .select("policy_id", "snapshot_date", "contributor_person_id", "contributor_gender")
    )

# COMMAND ----------

lookup_df = build_contributor_gender(SPINE_TABLE).cache()

# Guards: expect 1 row per policy x snapshot and near-full coverage
dup_cnt = lookup_df.groupBy("policy_id", "snapshot_date").count().filter("count > 1").count()
print(f"Duplicate policy/snapshot rows: {dup_cnt}")
display(
    lookup_df.groupBy("snapshot_date", "contributor_gender").count()
    .orderBy("snapshot_date", "contributor_gender")
)

# COMMAND ----------

(
    lookup_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(OUTPUT_TABLE)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Usage: attach to scored validation/test set for fairness metrics only
# MAGIC ```python
# MAGIC scored = spark.table("<scored_validation_table>").withColumn("snapshot_date", F.to_date("effective_dttm"))
# MAGIC fair = scored.join(spark.table(OUTPUT_TABLE), ["policy_id", "snapshot_date"], "left")
# MAGIC ```

# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

[name for name, value in globals().items()
 if isinstance(value, pd.DataFrame)
 and any(x in name.lower() for x in ["fairness", "score", "pred", "test"])]

# COMMAND ----------

for name in ["predictions", "fairness_predictions", "fairness_profile_df"]:
    df = globals()[name]
    print(f"\n{name}: {df.shape}")
    print(df.columns.tolist())

# COMMAND ----------

import pandas as pd

df = fairness_predictions.copy()

df = df[
    df["adult_age_min"].between(0, 24) |
    df["adult_age_min"].between(45, 54)
].copy()

df["age_group"] = df["adult_age_min"].apply(
    lambda x: "0-24" if x <= 24 else "45-54"
)

comparison = (
    df.groupby("age_group")
    .agg(
        policies=("target", "size"),
        positive_count=("target", "sum"),
        observed_rate=("target", "mean"),
        mean_probability=("probability", "mean"),
        median_probability=("probability", "median"),
        p75_probability=("probability", lambda x: x.quantile(0.75)),
        p90_probability=("probability", lambda x: x.quantile(0.90))
    )
    .reset_index()
)

display(
    comparison.style.format({
        "observed_rate": "{:.2%}",
        "mean_probability": "{:.2%}",
        "median_probability": "{:.2%}",
        "p75_probability": "{:.2%}",
        "p90_probability": "{:.2%}"
    })
)

# COMMAND ----------

display(comparison)

# COMMAND ----------



# COMMAND ----------

import pandas as pd
# Recalculate EO with minimum positive and negative support.

ATTRIBUTES = [
    "policy_extras_product_rank",
    "policy_hospital_product_rank",
    "policy_is_ancl_prod_rank",
    "policy_family_type",
    "policy_is_mbr_type_cvr_type",
    "policy_is_hosp_prod_market_seg"
]

df = fairness_metrics_summary.copy()
df = df[df["attribute"].isin(ATTRIBUTES)].copy()

df["negative_count"] = df["policy_count"] - df["positive_count"]

results = []

for min_support in [50, 100, 200]:
    for (top_pct, attribute), group in df.groupby(
        ["top_pct", "attribute"]
    ):
        eligible = group[
            (group["positive_count"] >= min_support) &
            (group["negative_count"] >= min_support)
        ]

        if len(eligible) < 2:
            continue

        tpr_gap = eligible["tpr"].max() - eligible["tpr"].min()
        fpr_gap = eligible["fpr"].max() - eligible["fpr"].min()

        results.append({
            "min_class_support": min_support,
            "top_pct": top_pct,
            "attribute": attribute,
            "group_count": len(eligible),
            "tpr_gap": tpr_gap,
            "fpr_gap": fpr_gap,
            "equality_of_odds_gap": max(tpr_gap, fpr_gap),
            "exceeds_eo_tolerance": max(tpr_gap, fpr_gap) > 0.100
        })

eo_support_comparison = pd.DataFrame(results).sort_values(
    ["attribute", "top_pct", "min_class_support"]
)

display(eo_support_comparison)

# COMMAND ----------

"""
RFC Fairness | Identify Groups Driving EO Disparities

Identify the highest- and lowest-TPR groups for each attribute
at Top 10%, requiring at least 200 positive and negative cases.

Input: fairness_metrics_summary
Output: eo_driver_summary
"""

import pandas as pd

MIN_CLASS_SUPPORT = 200
TOP_PCT = 10

attributes = [
    "policy_extras_product_rank",
    "policy_hospital_product_rank",
    "policy_is_ancl_prod_rank",
    "policy_family_type",
    "policy_is_mbr_type_cvr_type",
    "policy_is_hosp_prod_market_seg"
]

# Restrict to the selected scenario and attributes.
df = fairness_metrics_summary[
    (fairness_metrics_summary["top_pct"] == TOP_PCT) &
    (fairness_metrics_summary["attribute"].isin(attributes))
].copy()

df["negative_count"] = df["policy_count"] - df["positive_count"]

# Exclude groups with insufficient positive or negative support.
df = df[
    (df["positive_count"] >= MIN_CLASS_SUPPORT) &
    (df["negative_count"] >= MIN_CLASS_SUPPORT)
]

results = []

for attribute, group in df.groupby("attribute"):
    if len(group) < 2:
        continue

    # Identify the groups defining the maximum TPR disparity.
    for label, idx in [
        ("Highest TPR", group["tpr"].idxmax()),
        ("Lowest TPR", group["tpr"].idxmin())
    ]:
        row = group.loc[idx]

        results.append({
            "attribute": attribute,
            "comparison": label,
            "group": row["group"],
            "policy_count": row["policy_count"],
            "positive_count": row["positive_count"],
            "observed_rate": (
                row["positive_count"] / row["policy_count"]
            ),
            "tpr": row["tpr"],
            "fpr": row["fpr"],
            "precision": row["precision"],
            "selection_rate": row["selection_rate"]
        })

eo_driver_summary = pd.DataFrame(results)

display(eo_driver_summary)

# COMMAND ----------

"""
RFC Fairness | Family Type Probability Comparison

Compare observed positive rates and predicted probability
distributions for Single Parent and Single policies.

Input: fairness_predictions
Output: family_probability_comparison
"""

import pandas as pd

# Select the two family types.
df = fairness_predictions[
    fairness_predictions["policy_family_type"].isin(
        ["Single Parent", "Single"]
    )
].copy()

# Calculate observed rates and predicted probability statistics.
family_probability_comparison = (
    df.groupby("policy_family_type")
    .agg(
        policies=("target", "size"),
        positive_count=("target", "sum"),
        observed_rate=("target", "mean"),
        mean_probability=("probability", "mean"),
        median_probability=("probability", "median"),
        p75_probability=("probability", lambda x: x.quantile(0.75)),
        p90_probability=("probability", lambda x: x.quantile(0.90))
    )
    .reset_index()
)

# Calculate the difference between predicted and observed rates.
family_probability_comparison["calibration_gap"] = (
    family_probability_comparison["mean_probability"] -
    family_probability_comparison["observed_rate"]
)

display(family_probability_comparison)

# COMMAND ----------

"""
RFC Fairness | Hospital Market Segment Calibration

Compare observed positive rates and predicted probability
distributions for hospital market segments FA and C2.

Input: fairness_predictions
Output: hospital_segment_calibration
"""

import pandas as pd

# Select the two hospital market segments.
df = fairness_predictions[
    fairness_predictions["policy_is_hosp_prod_market_seg"].isin(
        ["FA", "C2"]
    )
].copy()

# Calculate observed rates and predicted probability statistics.
hospital_segment_calibration = (
    df.groupby("policy_is_hosp_prod_market_seg")
    .agg(
        policies=("target", "size"),
        positive_count=("target", "sum"),
        observed_rate=("target", "mean"),
        mean_probability=("probability", "mean"),
        median_probability=("probability", "median"),
        p75_probability=("probability", lambda x: x.quantile(0.75)),
        p90_probability=("probability", lambda x: x.quantile(0.90))
    )
    .reset_index()
)

# Positive gap indicates overprediction; negative indicates underprediction.
hospital_segment_calibration["calibration_gap"] = (
    hospital_segment_calibration["mean_probability"] -
    hospital_segment_calibration["observed_rate"]
)

display(hospital_segment_calibration)

# COMMAND ----------

"""
RFC Fairness | Membership and Cover Type Calibration

Compare observed positive rates and predicted probability
distributions for Domestic Hospital + Extras and Ambulance Only.

Input: fairness_predictions
Output: cover_type_calibration
"""

import pandas as pd

# Select the two membership and cover types.
GROUPS = [
    "Domestic Hospital, Domestic Extras",
    "Ambulance Only"
]

df = fairness_predictions[
    fairness_predictions["policy_is_mbr_type_cvr_type"].isin(GROUPS)
].copy()

# Calculate observed rates and predicted probability statistics.
cover_type_calibration = (
    df.groupby("policy_is_mbr_type_cvr_type")
    .agg(
        policies=("target", "size"),
        positive_count=("target", "sum"),
        observed_rate=("target", "mean"),
        mean_probability=("probability", "mean"),
        median_probability=("probability", "median"),
        p75_probability=("probability", lambda x: x.quantile(0.75)),
        p90_probability=("probability", lambda x: x.quantile(0.90))
    )
    .reset_index()
)

# Positive gap indicates overprediction; negative indicates underprediction.
cover_type_calibration["calibration_gap"] = (
    cover_type_calibration["mean_probability"] -
    cover_type_calibration["observed_rate"]
)

display(cover_type_calibration)
