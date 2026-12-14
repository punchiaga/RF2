# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | Monthly policy scoring
# MAGIC Use the verified Stage 2 dev2 environment. Keep both notebooks in src/score.
# MAGIC Configure via job widgets or config/models/hi_right_fit_cover.json under extra_args.score.
# MAGIC Section 1 requires only registered models. Section 2 needs scoring_table_name and
# MAGIC batch_process_id. Set ml_catalog and ml_schema separately. Supply batch_process_dttm
# MAGIC as for Switcher. Use a prepared single-snapshot batch with the trained features.
# MAGIC Defaults use versions 1 and 1. Set model_alias to resolve the pair by alias instead.
# MAGIC Set threshold_calibrated and threshold_uncalibrated before Section 4.
# MAGIC Run from the top after any change. Sample bands are diagnostic only.
# MAGIC Publication requires sample_rows=0 and publish_scores=true before Section 1.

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

# DBTITLE 1,Load RFC scoring helpers
# MAGIC %run "./rfc_scoring_functions"

# COMMAND ----------

print(os.getcwd())
print(os.listdir(os.getcwd()))

# COMMAND ----------

# Import Spark operations and reusable RFC scoring functions.
# DBTITLE 1,Import RFC scoring dependencies
"""Resolve the local scoring module and import reusable functions."""

import os
import sys

from pyspark.sql import functions as F

# Resolve the current Databricks working directory.
scoring_directory = "/Workspace" + os.path.dirname(
    dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
)

# Make the local scoring module available to Python.
if scoring_directory not in sys.path:
    sys.path.insert(0, scoring_directory)

# Import reusable RFC scoring functions.
from rfc_scoring_functions import (
    scoring_config,
    resolve_models,
    prepare_batch,
    score_pair,
    rank_scores,
    publish_batch,
)

# COMMAND ----------

# DBTITLE 1,1. Verify the registered model pair and scoring destinations
"""Resolve both model versions before reading the scoring batch.

Inputs:
    BupaML metadata and optional job overrides.
Outputs:
    Two versioned model URIs, output contracts and destination names.
Checks:
    Confirm the Stage 1 reference in the calibrated model's lineage.
"""
# Resolve settings once so the batch uses fixed versions throughout.
SCORE_CONFIG, rfc_meta = scoring_config(dbutils.widgets)
print(SCORE_CONFIG)
# Validate BupaML naming and both input signatures without customer data.
score_models, feature_specs = resolve_models(SCORE_CONFIG, rfc_meta)

# COMMAND ----------

dbutils.widgets.text("batch_process_id", "20261119034822")

# COMMAND ----------

 batch_process_id=dbutils.widgets.get("batch_process_id").strip()

# COMMAND ----------

# DBTITLE 1,1A. Validate historical Test data for scoring
"""Verify historical Test data against the frozen RFC feature contract.

Inputs:
    Fully qualified unique-policy Test table and registered model schema.

Outputs:
    Feature coverage, mandatory identifiers, batch metadata availability
    and snapshot-level population counts.

Checks:
    Confirm all 140 model features are available before scoring.
"""

# Specify the historical unique-policy Test table for scoring validation.
test_table_name = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_test_unique_policy_v2"
)

# Load the historical Test population without modifying source data.
rfc_test_df = spark.table(test_table_name)

# Validate feature availability against the registered model signature.
required_features = [spec.name for spec in feature_specs]

missing_features = sorted(
    set(required_features) - set(rfc_test_df.columns)
)

print("Test table:", test_table_name)
print("Required features:", len(required_features))
print("Missing features:", missing_features)

# Verify mandatory identifiers and existing batch metadata.
for column in [
    "policy_id",
    "effective_dttm",
    "batch_process_id",
    "batch_process_dttm",
]:
    print(f"{column}: {column in rfc_test_df.columns}")

# Review historical snapshot distribution and policy uniqueness.
snapshot_summary = (
    rfc_test_df
    .groupBy("effective_dttm")
    .agg(
        F.count("*").alias("row_count"),
        F.countDistinct("policy_id").alias("unique_policies"),
    )
    .orderBy(F.col("effective_dttm").desc())
)

display(snapshot_summary)

# COMMAND ----------

# DBTITLE 1,1B. Prepare historical scoring batch metadata
"""Attach BupaML execution metadata to historical scoring records.

Inputs:
    Historical Test DataFrame and Databricks batch parameters.

Outputs:
    Historical scoring DataFrame with standard batch metadata.

Checks:
    Validate the batch identifier and execution timestamp without
    modifying the underlying historical Test table.
"""

from BupaML.utils import generate_batch_process_dttm

# Resolve execution timestamp using the standard BupaML utility.
batch_process_dttm = generate_batch_process_dttm(
    dbutils.widgets.getAll().get("batch_process_dttm", ""),
    return_tz="datetime",
)

# Preserve the supplied batch ID or generate one using Switcher conventions.
batch_process_id = (
    dbutils.widgets.getAll().get("batch_process_id")
    or batch_process_dttm.strftime("%Y%m%d%H%M%S")
)

# Attach execution metadata while preserving the historical snapshot date.
# Select the latest available historical snapshot to simulate
# a single production scoring execution.
scoring_snapshot = rfc_test_df.agg(
    F.max("effective_dttm")
).first()[0]

# Restrict scoring to one snapshot and attach BupaML batch metadata.
historical_scoring_df = (
    rfc_test_df
    .filter(F.col("effective_dttm") == F.lit(scoring_snapshot))
    .withColumn("batch_process_id", F.lit(batch_process_id))
    .withColumn("batch_process_dttm", F.lit(batch_process_dttm))
)

# Confirm the selected scoring population.
print("Scoring snapshot:", scoring_snapshot)
print("Available policies:", historical_scoring_df.count())

# Verify the execution metadata before preparing model inputs.
print("Batch process ID:", batch_process_id)
print("Batch process datetime:", batch_process_dttm)
print("Batch ID column:", "batch_process_id" in historical_scoring_df.columns)
print("Batch datetime column:", "batch_process_dttm" in historical_scoring_df.columns)


# COMMAND ----------

# DBTITLE 1,2. Prepare one monthly batch for inference

# DBTITLE 1,2. Prepare historical RFC scoring population
"""Prepare a reproducible historical sample for distributed inference.

Inputs:
    Historical Test population with BupaML batch metadata.
    Verified MLflow feature signature and scoring configuration.

Outputs:
    Schema-aligned Spark DataFrame containing 10,000 policy snapshots.

Checks:
    Validate policy uniqueness, mandatory identifiers, feature
    availability and compatibility with the registered models.
"""

# Preserve the batch metadata generated in Section 1B.
SCORE_CONFIG["batch_process_id"] = batch_process_id
SCORE_CONFIG["batch_process_dttm"] = str(batch_process_dttm)
SCORE_CONFIG["publish_scores"] = "false"

score_stamp = batch_process_dttm
sample_size = int(SCORE_CONFIG["sample_rows"])

if sample_size <= 0:
    raise ValueError("Historical testing requires a positive sample size.")

# Select a deterministic sample for repeatable scoring verification.
sample_df = (
    historical_scoring_df
    .orderBy(F.xxhash64("policy_id"), "policy_id")
    .limit(sample_size)
)

# Align model features with the frozen MLflow input signature.
typed_features = []

for spec in feature_specs:
    value = F.col(spec.name)
    dtype = spec.type.to_spark()

    # Apply the same binary encoding used during calibration.
    if (
        isinstance(dtype, T.DoubleType)
        and isinstance(sample_df.schema[spec.name].dataType, T.StringType)
    ):
        flag = F.upper(F.trim(value))

        value = (
            F.when(flag == "Y", "1")
            .when(flag == "N", "0")
            .otherwise(value)
        )

    # Enforce the registered model's expected feature type.
    typed_features.append(value.cast(dtype).alias(spec.name))

# Retain policy identifiers separately from predictive features.
score_input = (
    sample_df
    .select("policy_id", "effective_dttm", *typed_features)
    .persist()
)

# Reconcile scoring records and validate policy-level uniqueness.
sample_checks = score_input.agg(
    F.count("*").alias("rows"),
    F.countDistinct("policy_id").alias("unique_policies"),
    F.countDistinct("effective_dttm").alias("snapshots"),
    F.count("effective_dttm").alias("valid_dates"),
).first()

score_count = sample_checks["rows"]

if score_count != sample_size:
    raise ValueError("Unexpected historical scoring sample size.")

if sample_checks["unique_policies"] != score_count:
    raise ValueError("Duplicate or missing policy identifiers detected.")

if sample_checks["valid_dates"] != score_count:
    raise ValueError("Missing effective timestamps detected.")

# Display aggregate readiness checks without exposing customer records.
print("Scoring rows:", score_count)
print("Unique policies:", sample_checks["unique_policies"])
print("Historical snapshots:", sample_checks["snapshots"])
print("Model features:", len(feature_specs))
print("Total input columns:", len(score_input.columns))
print("Batch process ID:", batch_process_id)
print("Batch process datetime:", score_stamp)
print("Publication enabled:", SCORE_CONFIG["publish_scores"])

# COMMAND ----------

# DBTITLE 1,3. Generate and reconcile both model probabilities
"""Verify the two inference interfaces before applying decision thresholds.

Inputs:
    Prepared Spark features and verified registered versions.
Outputs:
    Joined probabilities and aggregate diagnostics.
Checks:
    Require complete keys, valid probabilities and complementary classes.
"""
# Keep policy IDs and timestamps for traceability without displaying records.
paired_scores = score_pair(score_input, score_models, SCORE_CONFIG, score_stamp, score_count)
# Release the wide input once the narrow scores have materialised.
score_input.unpersist()

# COMMAND ----------


# DBTITLE 1,3A. Apply provisional RFC classification thresholds
"""Configure provisional decision thresholds for scoring validation.

Inputs:
    Historical Validation-derived top 10 percent probability cutoffs.

Outputs:
    Updated in-memory scoring configuration.

Checks:
    Thresholds remain configurable pending stakeholder review.
    Publication remains disabled during integration testing.
"""

# Apply the provisional business decision thresholds.
SCORE_CONFIG["threshold_calibrated"] = "0.065993"
SCORE_CONFIG["threshold_uncalibrated"] = "0.262978"

# Prevent persistent writes during historical scoring validation.
SCORE_CONFIG["publish_scores"] = "false"

# Confirm the resolved classification settings.
print("Calibrated threshold:", SCORE_CONFIG["threshold_calibrated"])
print("Uncalibrated threshold:", SCORE_CONFIG["threshold_uncalibrated"])
print("Publication enabled:", SCORE_CONFIG["publish_scores"])

# COMMAND ----------

# DBTITLE 1,4. Apply RFC thresholds and rank the policy population
"""Prepare two governed outputs and a consolidated session view.

Inputs:
    Reconciled probabilities and approved RFC thresholds.
Outputs:
    Score frames and the temporary SQL view rfc_scores_combined.
Checks:
    Review class volumes and confirm band 20 contains the highest scores.
"""
# Keep the seven business fields together for downstream comparison.
combined_scores, score_outputs = rank_scores(paired_scores, SCORE_CONFIG, score_stamp)
combined_scores.createOrReplaceTempView("rfc_scores_combined")
# Display aggregate evidence only. No persistent table changes occur here.
for role, scores in score_outputs.items():
    print(role)
    scores.groupBy("decile_20").agg(F.count("*").alias("rows"), F.avg("p1").alias("mean_p1"),
                                    F.sum("prediction").alias("predicted_events")).orderBy("decile_20").show()

# COMMAND ----------

# DBTITLE 1,Verify consolidated RFC scoring output
# DBTITLE 1,4A. Verify consolidated RFC scoring output
"""Review the final RFC scoring schema and policy-level predictions.

Inputs:
    Consolidated calibrated and uncalibrated scoring results.

Outputs:
    Final scoring schema and representative policy-level records.

Checks:
    Confirm probability fields, classification flags, ranking bands,
    model versions and batch execution metadata are retained.
"""

# Verify the consolidated output schema.
combined_scores.printSchema()

# Review representative scores from the highest propensity population.
display(
    combined_scores.select(
        "policy_id",
        "effective_dttm",
        "p0",
        "p1",
        "prediction",
        "decile_20",
        "p1_uncalibrated",
        "prediction_uncalibrated",
        "decile_20_uncalibrated",
        "model_version",
        "model_version_uncalibrated",
        "batch_process_id",
        "batch_process_dttm",
    )
    .orderBy(
        F.col("p1").desc(),
        F.col("p1_uncalibrated").desc(),
    )
    .limit(20)
)

# COMMAND ----------

# DBTITLE 1,5 Validate RFC scoring persistence using BupaML
# DBTITLE 1,5. Validate RFC scoring persistence using BupaML
"""Validate production-compatible scoring persistence using test tables.

Inputs:
    Calibrated and uncalibrated scoring outputs, registered model
    metadata and BupaML batch execution parameters.

Outputs:
    Two isolated scoring tables using the standard BupaML writer.

Checks:
    Preserve production model metadata and destination tables.
    Reconcile persisted batch counts against the scoring population.
"""

from copy import deepcopy

# Retain isolated metadata for each test destination.
test_models = {}
test_tables = {}

# Resolve both destinations before starting persistence.
for role in ("calibrated", "uncalibrated"):

    # Copy metadata to preserve the production scoring configuration.
    test_meta = deepcopy(score_models[role]["meta"])

    # Apply a test prefix to the Feature Store destination.
    test_meta.cleaned_model_name = (
        f"test_{test_meta.cleaned_model_name}"
    )

    test_models[role] = test_meta

    test_table = (
        f"{test_meta.catalog}."
        f"{test_meta.model_output_schema}."
        f"{test_meta.cleaned_model_name}_scores"
    )

    # Prevent accidental writes to production scoring tables.
    if test_table == score_models[role]["table"]:
        raise ValueError("Production destination detected.")

    # Avoid modifying previously created test tables.
    if spark.catalog.tableExists(test_table):
        raise ValueError(f"Test table already exists: {test_table}")

    print("Test destination:", test_table)

# Persist both scoring outputs through the standard MLOps utility.
for role in ("calibrated", "uncalibrated"):

    test_meta = test_models[role]

    test_tables[role] = write_scores(
        bupamodel=test_meta,
        df=score_outputs[role],
        batch_process_id=SCORE_CONFIG["batch_process_id"],
        batch_process_dttm=score_stamp,
        catalog=test_meta.catalog,
        id_column="policy_id",
    )

    # Reload the persisted batch to verify successful storage.
    persisted_df = (
        spark.table(test_tables[role])
        .filter(
            F.col("batch_process_id")
            == SCORE_CONFIG["batch_process_id"]
        )
    )

    # Reconcile persisted records with the inference population.
    persisted_count = persisted_df.count()

    if persisted_count != score_count:
        raise ValueError(
            f"{role} scoring record count mismatch."
        )

    print("Model:", role)
    print("Table:", test_tables[role])
    print("Persisted records:", persisted_count)
    print("Verification: PASSED")

# COMMAND ----------

# DBTITLE 1,6. Release Spark resources after review
"""Finish the scoring session after consuming the temporary view.

Inputs:
    Cached paired and ranked score frames.
Outputs:
    Released memory and removal of the session-only view.
Checks:
    Run after analysis or successful publication.
"""
# Remove only temporary scoring objects created by this notebook.
spark.catalog.dropTempView("rfc_scores_combined")
combined_scores.unpersist()
paired_scores.unpersist()