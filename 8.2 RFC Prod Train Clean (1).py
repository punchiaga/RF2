# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | Production Train, HPO and Final Model Packaging
# MAGIC
# MAGIC ## Execution purpose
# MAGIC Build one traceable RFC model lineage from the persisted unique-policy Train, Validation and Test populations.
# MAGIC
# MAGIC ## Probability architecture
# MAGIC `Raw XGBoost probability -> Stage 1 negative-sampling correction -> optional Stage 2 residual calibration`
# MAGIC
# MAGIC Stage 1 is mandatory because Train retains all positives and a configured share of negatives. Stage 2 is optional and is activated only when grouped out-of-fold Validation evidence improves on Stage 1.
# MAGIC
# MAGIC ## Governance boundary
# MAGIC All model, feature, preprocessing and calibration decisions are frozen before Test is collected. No fitting, tuning or selection occurs after Test results become visible. Monthly policy-snapshot calibration is outside this notebook.

# COMMAND ----------

# MAGIC %md
# MAGIC # 1. Environment configuration
# MAGIC
# MAGIC Install the approved RFC package versions, restart Python once, validate the runtime, and define the complete execution contract in one immutable configuration object.

# COMMAND ----------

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
# MAGIC   fairlearn==0.13.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import gc
import json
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
}


def validate_package_versions(
    expected_versions: dict[str, str],
) -> dict[str, str]:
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
            f"Package contract validation failed: {failures}")

    return installed_versions

PACKAGE_VERSIONS = validate_package_versions(EXPECTED_PACKAGE_VERSIONS)

print("Environment validation: PASS")
print(json.dumps(PACKAGE_VERSIONS, indent=2))

# COMMAND ----------

# DBTITLE 1,Config
"""
RFC production-training configuration.

This cell defines the Databricks Workflow parameters and validated immutable
configuration used by the RFC training execution.

RFCTrainingConfig centralises:
- execution and table-location parameters;
- training population and DataFrame collection controls;
- expected feature counts;
- baseline model parameters;
- Optuna HPO controls;
- explainability settings;
- calibration and model-selection settings; and
- MLflow experiment lineage.

Configuration is immutable after construction. Unknown configuration fields
are rejected and strict Pydantic type validation is enabled.
"""


# ---------------------------------------------------------------------------
# Databricks Workflow parameters
# ---------------------------------------------------------------------------

# Workflow parameters follow the established RFC widget convention.
dbutils.widgets.text("batch_process_dttm", "")
dbutils.widgets.text("batch_process_id", "20261119034822")
dbutils.widgets.text("user_prefix", "NS")
dbutils.widgets.text("lakehouse_catalog", "bdp4_prod_lh")
dbutils.widgets.text("fs_schema", "ml_hi_feature_store")
dbutils.widgets.text("ml_catalog", "bdp4_prod_ml_build")
dbutils.widgets.text("ml_schema", "hi_customer_right_fit_cover_data")
dbutils.widgets.text("train_start_date", "2025-01-01")
dbutils.widgets.text("num_of_months", "12")
dbutils.widgets.text("model_name", "rfc")
# Unity Catalog destination, supplied by MLOps at job configuration.
dbutils.widgets.text(
    "registered_model_name",
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data.hi_customer_right_fit_cover",
)


class RFCTrainingConfig(BaseModel):
    """Validated immutable configuration for one RFC training execution."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )

    # Execution identity and table location
    batch_process_id: str
    ml_catalog: str
    ml_schema: str
    model_name: str
    random_seed: int = 42

    # Training population and DataFrame collection controls
    negative_sample_pct: float = 40.0
    train_collection_batches: int = 10
    validation_collection_batches: int = 10
    test_collection_batches: int = 10

    # Expected feature counts
    expected_raw_feature_count: int = 140

    # Baseline model settings
    baseline_n_estimators: int = 200
    baseline_max_depth: int = 4
    baseline_learning_rate: float = 0.05
    baseline_subsample: float = 0.8
    baseline_colsample_bytree: float = 0.8

    # Optuna HPO controls
    hpo_trial_count: int = 15
    hpo_early_stopping_rounds: int = 50
    xgboost_jobs: int = 16

    # Final-model explainability controls
    shap_sample_rows: int = 5000
    shap_max_display: int = 30

    # Validation calibration and model-selection controls
    calibration_grouped_folds: int = 5
    selection_primary_metric: str = "brier"
    selection_tiebreak_metric: str = "log_loss"

    # MLflow experiment location
    mlflow_experiment: str = (
        "/Users/nadeep.silva@bupa.com.au/"
        "RFC2026/rfc_round3_full_prod"
    )

    @property
    def table_prefix(self) -> str:
        """Return the batch-specific prefix used to construct RFC table names."""
        return (
            f"{self.ml_catalog}.{self.ml_schema}."
            f"{self.model_name}_training_{self.batch_process_id}"
        )

    @property
    def train_table(self) -> str:
        """Return the configured unique-policy Train table name."""
        return f"{self.table_prefix}_train_unique_policy_v2"

    @property
    def validation_table(self) -> str:
        """Return the configured unique-policy Validation table name."""
        return f"{self.table_prefix}_validation_unique_policy_v2"

    @property
    def test_table(self) -> str:
        """Return the configured unique-policy Test table name."""
        return f"{self.table_prefix}_test_unique_policy_v2"

    @property
    def manifest_table(self) -> str:
        """Return the configured unique-policy manifest table name."""
        return f"{self.table_prefix}_unique_policy_manifest"


# Build the immutable training configuration from the Workflow parameters
# consumed by this training cell.
CONFIG = RFCTrainingConfig(
    batch_process_id=dbutils.widgets.get("batch_process_id").strip(),
    ml_catalog=dbutils.widgets.get("ml_catalog").strip(),
    ml_schema=dbutils.widgets.get("ml_schema").strip(),
    model_name=dbutils.widgets.get("model_name").strip(),
)

# Convert the configured negative-sampling percentage to a 0-1 rate for
# downstream sampling operations.
NEGATIVE_SAMPLING_RATE = CONFIG.negative_sample_pct / 100.0


# Validate configuration invariants required by the downstream training code.
if not 0.0 < NEGATIVE_SAMPLING_RATE <= 1.0:
    raise ValueError("negative_sample_pct must be in the range (0, 100].")
if CONFIG.expected_raw_feature_count != 140:
    raise ValueError("The RFC raw feature contract must contain 140 features.")
if CONFIG.hpo_trial_count <= 0:
    raise ValueError("hpo_trial_count must be greater than zero.")
if CONFIG.hpo_early_stopping_rounds <= 0:
    raise ValueError("hpo_early_stopping_rounds must be greater than zero.")
if CONFIG.calibration_grouped_folds < 2:
    raise ValueError("calibration_grouped_folds must be at least two.")
if CONFIG.selection_primary_metric != "brier":
    raise ValueError("selection_primary_metric must remain 'brier'.")
if CONFIG.selection_tiebreak_metric != "log_loss":
    raise ValueError("selection_tiebreak_metric must remain 'log_loss'.")
if min(
    CONFIG.train_collection_batches,
    CONFIG.validation_collection_batches,
    CONFIG.test_collection_batches,
) <= 0:
    raise ValueError("All collection batch counts must be greater than zero.")


# Configure MLflow tracking for this training execution. Automatic MLflow
# logging is disabled; downstream logging is therefore explicitly controlled.
mlflow.set_experiment(CONFIG.mlflow_experiment)
mlflow.autolog(disable=True)


print("Immutable training configuration: PASS")
print(json.dumps(CONFIG.model_dump(), indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC # 2. Data loading and integrity validation
# MAGIC
# MAGIC - Load the persisted unique-policy populations directly from configuration. 
# MAGIC - Validate policy uniqueness, 
# MAGIC - target integrity, 
# MAGIC - split isolation, 
# MAGIC - temporal evidence and 
# MAGIC - manifest reconciliation before any modelling work begins.

# COMMAND ----------

"""
Persisted modelling dataset integrity validation.

This validation protects the data contract between the authoritative policy
manifest and the persisted Train, Validation and Test modelling populations.

A valid modelling population must satisfy the following conditions:

1. All required source tables exist.
2. Each modelling split contains exactly one row per policy.
3. Policy IDs are non-null.
4. Targets are binary and contain both positive and negative observations.
5. Policies are mutually exclusive across Train, Validation and Test.
6. Each policy's persisted split assignment matches the manifest.
7. Each policy's selected effective date and target match the manifest.

The manifest is the authoritative record of policy-to-split assignment,
selected observation date and policy-level target.

Any contract violation fails validation immediately.
"""


# ---------------------------------------------------------------------------
# Source tables
# ---------------------------------------------------------------------------

# Persisted modelling datasets validated by this module.
TABLES = {
    "train": CONFIG.train_table,
    "validation": CONFIG.validation_table,
    "test": CONFIG.test_table,
    "manifest": CONFIG.manifest_table,
}

for dataset_name, table_name in TABLES.items():
    if not spark.catalog.tableExists(table_name):
        raise RuntimeError(f"Missing {dataset_name} table: {table_name}")


# These persisted tables are the authoritative modelling populations.
train_full_df = spark.table(CONFIG.train_table)
validation_full_df = spark.table(CONFIG.validation_table)
test_full_df = spark.table(CONFIG.test_table)

# The manifest is the authoritative record of policy assignment, selected
# observation date and policy-level target.
manifest_df = spark.table(CONFIG.manifest_table)


# ---------------------------------------------------------------------------
# Schema contracts
# ---------------------------------------------------------------------------

# Minimum fields required to validate a persisted modelling split:
#   policy_id      - unique policy identifier
#   effective_dttm - selected observation timestamp for the policy
#   target         - binary modelling target (0 or 1)
REQUIRED_SPLIT_COLUMNS = {
    "policy_id",
    "effective_dttm",
    "target",
}

# Minimum fields required to reconcile persisted splits to the manifest:
#   policy_id               - unique policy identifier
#   dataset                 - assigned modelling split
#   selected_effective_dttm - authoritative selected observation timestamp
#   policy_target           - authoritative policy-level binary target
REQUIRED_MANIFEST_COLUMNS = {
    "policy_id",
    "dataset",
    "selected_effective_dttm",
    "policy_target",
}


# ---------------------------------------------------------------------------
# Validation functions
# ---------------------------------------------------------------------------

def audit_split(
    dataset_name: str,
    dataset_df: DataFrame,
) -> dict[str, Any]:
    """Validate the integrity contract for one persisted modelling split.

    The audit verifies that the split:

    - contains all columns required for integrity validation;
    - contains exactly one row per policy;
    - contains no null policy IDs;
    - contains only binary target values (0 or 1); and
    - contains both positive and negative observations.

    It also records row and policy counts, target distribution, prevalence,
    and effective-date coverage for validation evidence.

    Args:
        dataset_name:
            Logical name of the modelling split, such as "train",
            "validation", or "test".
        dataset_df:
            Persisted Spark DataFrame representing the modelling split.

    Returns:
        Dictionary containing the dataset name and calculated integrity
        evidence.

    Raises:
        ValueError:
            If required validation columns are missing or the split violates
            the unique-policy, policy-ID, or target integrity contract.
    """
    missing_columns = sorted(
        REQUIRED_SPLIT_COLUMNS - set(dataset_df.columns)
    )
    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing_columns}"
        )

    audit_row = dataset_df.agg(
        F.count("*").alias("row_count"),
        F.countDistinct("policy_id").alias("policy_count"),
        F.sum(
            F.when(F.col("target") == 1, 1).otherwise(0)
        ).alias("positive_count"),
        F.sum(
            F.when(F.col("target") == 0, 1).otherwise(0)
        ).alias("negative_count"),
        F.sum(
            F.when(F.col("policy_id").isNull(), 1).otherwise(0)
        ).alias("null_policy_count"),
        F.sum(
            F.when(
                F.col("target").isNull()
                | ~F.col("target").isin(0, 1),
                1,
            ).otherwise(0)
        ).alias("invalid_target_count"),
        F.min("effective_dttm").alias("min_effective_dttm"),
        F.max("effective_dttm").alias("max_effective_dttm"),
    ).first()

    audit = audit_row.asDict()
    if audit["row_count"] == 0:
        raise ValueError(f"{dataset_name} is empty.")

    audit["prevalence"] = (
        audit["positive_count"] / audit["row_count"]
    )

    if audit["row_count"] != audit["policy_count"]:
        raise ValueError(
            f"{dataset_name} violates the unique-policy contract: "
            f"rows={audit['row_count']:,}, "
            f"policies={audit['policy_count']:,}."
        )
    if audit["null_policy_count"] != 0:
        raise ValueError(f"{dataset_name} contains null policy IDs.")
    if audit["invalid_target_count"] != 0:
        raise ValueError(f"{dataset_name} contains invalid target values.")
    if audit["positive_count"] <= 0:
        raise ValueError(f"{dataset_name} contains no positive observations.")
    if audit["negative_count"] <= 0:
        raise ValueError(f"{dataset_name} contains no negative observations.")

    audit["min_effective_dttm"] = str(
        audit["min_effective_dttm"]
    )
    audit["max_effective_dttm"] = str(
        audit["max_effective_dttm"]
    )

    return {
        "dataset": dataset_name,
        **audit,
    }


def validate_policy_overlap(
    left_name: str,
    left_df: DataFrame,
    right_name: str,
    right_df: DataFrame,
) -> dict[str, Any]:
    """Validate policy isolation between two modelling splits.

    Policies must be mutually exclusive across Train, Validation and Test.
    This protects split independence and prevents the same policy from being
    used in more than one modelling population.

    Args:
        left_name:
            Logical name of the first modelling split.
        left_df:
            Persisted DataFrame for the first split.
        right_name:
            Logical name of the second modelling split.
        right_df:
            Persisted DataFrame for the second split.

    Returns:
        Dictionary identifying the split pair and detected policy-overlap
        count.

    Raises:
        ValueError:
            If one or more policy IDs occur in both splits.
    """
    overlap_count = (
        left_df
        .select("policy_id")
        .join(
            right_df.select("policy_id"),
            on="policy_id",
            how="inner",
        )
        .count()
    )

    if overlap_count != 0:
        raise ValueError(
            f"{left_name}/{right_name} overlap detected: "
            f"{overlap_count:,} policies."
        )

    return {
        "split_pair": f"{left_name}/{right_name}",
        "overlap_count": overlap_count,
    }


def reconcile_split_to_manifest(
    split_name: str,
    split_df: DataFrame,
    split_manifest_df: DataFrame,
) -> dict[str, Any]:
    """Validate a persisted modelling split against the policy manifest.

    The manifest is treated as the authoritative record for policy assignment,
    selected observation date and policy-level target.

    Reconciliation verifies that:

    - every policy assigned to the split in the manifest exists in the
      persisted split;
    - every policy in the persisted split exists in the manifest;
    - each persisted effective date matches the manifest's selected effective
      date; and
    - each persisted target matches the manifest's policy-level target.

    Successful reconciliation requires all discrepancy counts to equal zero.

    Args:
        split_name:
            Modelling split to reconcile, such as "train", "validation",
            or "test".
        split_df:
            Persisted modelling population for the specified split.
        split_manifest_df:
            Authoritative policy manifest containing split assignments,
            selected effective dates and policy-level targets.

    Returns:
        Dictionary containing reconciliation evidence:
        ``missing_from_split`` identifies manifest policies absent from the
        persisted split; ``missing_from_manifest`` identifies persisted
        policies absent from the manifest; and
        ``snapshot_or_target_mismatch`` identifies policies whose selected
        date or target differs from the manifest.

    Raises:
        ValueError:
            If policy membership, selected effective date or target does not
            reconcile to the manifest.
    """
    manifest_split_df = (
        split_manifest_df
        .filter(F.col("dataset") == split_name)
        .select(
            "policy_id",
            "selected_effective_dttm",
            "policy_target",
        )
    )

    missing_from_split = (
        manifest_split_df
        .select("policy_id")
        .join(
            split_df.select("policy_id"),
            on="policy_id",
            how="left_anti",
        )
        .count()
    )

    missing_from_manifest = (
        split_df
        .select("policy_id")
        .join(
            manifest_split_df.select("policy_id"),
            on="policy_id",
            how="left_anti",
        )
        .count()
    )

    snapshot_or_target_mismatch = (
        split_df
        .select(
            "policy_id",
            "effective_dttm",
            "target",
        )
        .join(
            manifest_split_df,
            on="policy_id",
            how="inner",
        )
        .filter(
            (
                ~F.col("effective_dttm").eqNullSafe(
                    F.col("selected_effective_dttm")
                )
            )
            | (
                ~F.col("target").eqNullSafe(
                    F.col("policy_target")
                )
            )
        )
        .count()
    )

    if missing_from_split != 0:
        raise ValueError(
            f"{split_name} has {missing_from_split:,} manifest policies "
            "missing from the persisted split."
        )
    if missing_from_manifest != 0:
        raise ValueError(
            f"{split_name} has {missing_from_manifest:,} persisted policies "
            "missing from the manifest."
        )
    if snapshot_or_target_mismatch != 0:
        raise ValueError(
            f"{split_name} has {snapshot_or_target_mismatch:,} policies "
            "with a selected-date or target mismatch."
        )

    return {
        "dataset": split_name,
        "missing_from_split": missing_from_split,
        "missing_from_manifest": missing_from_manifest,
        "snapshot_or_target_mismatch": snapshot_or_target_mismatch,
    }


# ---------------------------------------------------------------------------
# Manifest integrity
# ---------------------------------------------------------------------------

missing_manifest_columns = sorted(
    REQUIRED_MANIFEST_COLUMNS - set(manifest_df.columns)
)
if missing_manifest_columns:
    raise ValueError(
        f"Manifest is missing required columns: {missing_manifest_columns}"
    )

# A policy must have exactly one authoritative split assignment.
manifest_duplicate_count = (
    manifest_df
    .groupBy("policy_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)
if manifest_duplicate_count != 0:
    raise ValueError(
        "Manifest contains duplicate policy assignments: "
        f"{manifest_duplicate_count:,}."
    )


# ---------------------------------------------------------------------------
# Modelling split validation
# ---------------------------------------------------------------------------

split_datasets = {
    "train": train_full_df,
    "validation": validation_full_df,
    "test": test_full_df,
}


# Integrity evidence for each persisted modelling split.
#
# Confirms unique-policy membership, valid targets, non-null policy IDs,
# target distribution, prevalence and effective-date coverage.
SPLIT_AUDIT = {
    split_name: audit_split(
        split_name,
        split_df,
    )
    for split_name, split_df in split_datasets.items()
}


# Pairwise policy-isolation evidence across Train, Validation and Test.
#
# Every overlap count must be zero. A non-zero result means at least one
# policy belongs to multiple modelling populations and the split-isolation
# contract has been violated.
OVERLAP_EVIDENCE = [
    validate_policy_overlap(
        "train",
        train_full_df,
        "validation",
        validation_full_df,
    ),
    validate_policy_overlap(
        "train",
        train_full_df,
        "test",
        test_full_df,
    ),
    validate_policy_overlap(
        "validation",
        validation_full_df,
        "test",
        test_full_df,
    ),
]


# Reconciliation evidence for each persisted modelling split against the
# authoritative manifest.
#
# For Train, Validation and Test this proves that:
#   1. manifest policies exist in the expected persisted split;
#   2. persisted policies exist in the manifest; and
#   3. selected effective dates and targets agree with the manifest.
#
# All discrepancy counts must be zero for reconciliation to pass.
MANIFEST_RECONCILIATION = {
    split_name: reconcile_split_to_manifest(
        split_name,
        split_df,
        manifest_df,
    )
    for split_name, split_df in split_datasets.items()
}


# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("Dataset integrity and manifest reconciliation: PASS")

display(pd.DataFrame(SPLIT_AUDIT.values()))
display(pd.DataFrame(OVERLAP_EVIDENCE))
display(pd.DataFrame(MANIFEST_RECONCILIATION.values()))

# COMMAND ----------

# MAGIC %md
# MAGIC # 3. Feature contract and preprocessing
# MAGIC
# MAGIC Preserve the established 175-feature contract and existing Spark-level conversions. Validate the categorical, binary and numeric preprocessing mappings without changing feature membership or model behaviour.

# COMMAND ----------

RFC_EXCLUDE_COLUMNS = ['policy_id', 'effective_dttm', 'target', 'target_first_event_date', 'target_first_source', 'days_from_snapshot_to_first_event', 'policy_latest_coverchange_date', 'policy_package_code_prev', 'policy_package_code', 'policy_package_cd', 'policy_package_name_prev', 'policy_package_name', 'policy_package_dsc', 'blr_first_login_date', 'top3_lifetime_last_order_date', 'blr_recent_event_date', 'top1_lifetime_last_order_date', 'top2_lifetime_last_order_date', 'policy_date_paid_to', 'policy_latest_coverchange_dtls', 'policy_last_payment_date', 'top1_24m_last_order_date', 'top3_24m_last_order_date', 'top2_24m_last_order_date', 'policy_latest_call_date', 'policy_is_hi_suspension_fh_start_date', 'policy_is_hi_suspension_fh_end_date', 'policy_future_org_id', 'policy_future_org_name', 'policy_future_org_discount_per', 'policy_overseas_type', 'policy_hosp_prod_desc', 'policy_is_ancl_prod_desc', 'policy_member_financial_status', 'policy_portfolio_dsc', 'policy_ambulance_product_id', 'policy_ambulance_product_rank', 'policy_fund_no', 'state', 'MEMBERSHIP_STATUS_SUSPENDED', 'policy_ancillary_product_id', 'policy_extras_product_id', 'policy_hospital_product_id', 'policy_national_pharmacy_product_id', 'policy_pharmacy_product_id', 'policy_future_org_from_date', 'policy_future_org_to_date', 'policy_ancillary_product_id_prev', 'policy_hospital_product_id_prev', 'policy_national_pharm_product_id_prev']

RFC_HIGH_CARDINALITY_COLUMNS = ['blr_recent_order_item', 'policy_latest_call_app_tag', 'top1_24m_order_item', 'top1_lifetime_order_item', 'top2_24m_order_item', 'top2_lifetime_order_item', 'top3_24m_order_item', 'top3_lifetime_order_item']

RFC_NUMERIC_STRING_COLUMNS = ['policy_org_discount_per']

RFC_ADDITIONAL_BINARY_COLUMNS = ['Hosp_group_OverseasHospitalOnsale']

RFC_EXCLUDED_PRODUCT_ID_COLUMNS = ['policy_national_pharmacy_product_id', 'policy_pharmacy_product_id']

RFC_RAW_DATE_COLUMNS = ['policy_org_from_date', 'policy_org_to_date']



# COMMAND ----------

SELECTED_FEATURES = ["policy_premium_paid_cy_q3","policy_premium_paid_cy","policy_premium_paid_cy_q2","policy_latest_coverchange_days_since","mybupa_login_cnt_12_month","policy_family_type","ieo_decile_2021","irsad_decile_2021","policy_premium_paid_cy_q1","adult_age_min","policy_annual_base_rate_amt","TENURE_DAYS","policy_hospital_product_rank","web_cnt_12_month","policy_extras_product_rank","policy_premium_paid_py_q4","TENURE_MONTHS","call_cover_review_cnt_12_month","without_contributor_adult_age_min","female_adult_age_min","ier_decile_2021","policy_is_hosp_prod_excess_amt","policy_org_discount_per","without_contributor_adult_age_max","policy_is_hosp_prod_rank","policy_premium_paid_py","policy_org_days_til_end","web_cnt_1_month","policy_is_scheduled_payment","female_adult_age_max","call_customer_service_cnt_12_month","policy_anc_avg_outofpocket_per_claim_24_month","policy_max_prev_anc_benefit_24_month","mybupa_login_cnt_9_month","policy_is_ancl_prod_rank","avg_age","adult_age_max","policy_total_prev_anc_outofpocket_24_month","policy_blua_oda_claim_limit_cy","blr_lifetime_tenure_days_max","male_adult_age_min","child_age_max","policy_total_talk_time_per_call_12m","male_adult_age_max","min_age","policy_min_prev_hos_benefit_36_month","policy_anc_avg_outofpocket_per_claim_12_month","person_location_state","policy_total_prev_anc_outofpocket_6_month","policy_latest_payment_method","policy_min_prev_anc_outofpocket_24_month","policy_is_hosp_prod_market_seg","policy_total_prev_anc_outofpocket_12_month","policy_lifestage_sub_segment","policy_total_prev_hos_days_60_month","policy_is_ancl_prod_market_seg","policy_anc_outofpocket_to_spend_ratio_6_month","policy_org_sub_type","child_age_min","policy_call_leg_talk_time_other_12m","policy_is_hosp_prod_off_sale","Ancl_group_RetailAncillaryOffsale","policy_is_mbr_type_cvr_type","retail_visit_cnt_12_month","policy_anc_outofpocket_to_benefit_ratio_24_month","policy_min_prev_med_benefit_24_month","blr_lifetime_tenure_days_sum","mybupa_login_cnt_1_month","policy_count_of_dependents_over_18","policy_call_leg_talk_time_customer_service_12m","policy_lifestage_segment","policy_anc_outofpocket_to_spend_ratio_24_month","months_to_end_of_fy","web_cnt_3_month","policy_payment_arrangement","days_to_min_lhc_person_expiry_date","policy_anc_outofpocket_to_benefit_ratio_12_month","irsd_decile_2021","policy_total_prev_hos_days_36_month","policy_avg_prev_hos_days_60_month","blr_lifetime_tenure_days_avg","policy_med_outofpocket_to_benefit_ratio_36_month","policy_min_prev_med_benefit_12_month","days_to_max_lhc_person_expiry_date","policy_count_of_persons_covered","months_to_rate_rise","policy_call_leg_talk_time_customer_service_6m","policy_avg_prev_med_outofpocket_36_month","policy_total_prev_hos_days_12_month","policy_avg_prev_med_service_60_month","policy_anc_outofpocket_to_spend_ratio_12_month","policy_min_prev_hos_benefit_12_month","policy_avg_prev_anc_outofpocket_24_month","policy_total_prev_med_outofpocket_24_month","policy_fund_number","sales_channel_name","call_cover_review_cnt_6_month","web_cnt_6_month","policy_hos_avg_days_per_claim_6_month","mybupa_login_cnt_6_month","policy_cover_type","policy_call_leg_talk_time_customer_service_3m","call_cover_review_cnt_1_month","policy_total_prev_hos_days_24_month","policy_call_leg_count_other_12m","Hosp_group_CorporateHospitalOffsale","policy_is_ddd_in_past_3_months","policy_med_outofpocket_to_spend_ratio_6_month","policy_is_hosp_prod_tier","policy_max_prev_hos_days_60_month","policy_family_type_code","policy_is_ancl_prod_off_sale","policy_lifestage_segment_group","policy_med_outofpocket_to_benefit_ratio_12_month","policy_is_hosp_prod_copay","call_cover_review_cnt_3_month","avg_lhc_person","policy_call_leg_talk_time_customer_service_1m","messaging_cnt_12_month","policy_max_prev_hos_days_36_month","policy_call_leg_talk_time_other_3m","policy_avg_prev_med_outofpocket_12_month","policy_latest_coverchange_1yr","female_adult_cnt","policy_max_prev_med_outofpocket_12_month","policy_is_ancl_prod_srv_sel","policy_total_talk_time_per_call_1m","policy_call_leg_hold_time_other_6m","policy_count_of_dependents","policy_total_prev_med_episodes_12_month","policy_org_retention_offer","policy_max_prev_hos_days_12_month","blr_lifetime_tenure_days_min","min_lhc_person","policy_avg_prev_anc_outofpocket_12_month","policy_latest_coverchange_6mths","policy_total_legs_12m","Ancl_group_RetailAncillaryOnsale","call_retention_cnt_12_month","policy_total_calls_12m"]


# COMMAND ----------

# DBTITLE 1,Refactor 3
"""
RFC feature contract validation and preprocessing definition.

This cell derives the feature groups used by the RFC modelling pipeline from
the persisted Train schema and the configured RFC feature lists.

The processing flow:
1. Validates that SELECTED_FEATURES contains no duplicates and that every
   selected feature exists in Train.
2. Removes RFC_EXCLUDE_COLUMNS from feature candidacy.
3. Identifies and removes DateType and TimestampType columns from model
   feature candidates.
4. Classifies remaining candidates as string or numeric from the Train schema.
5. Profiles string columns on Train to identify Y/N binary candidates.
6. Derives binary, one-hot and numeric feature groups using the configured
   RFC feature lists.
7. Reconciles SELECTED_FEATURES to the resulting active feature columns.
8. Defines Spark-level feature conversions and the sklearn preprocessing
   transformer used for the selected features.

No feature transformation is fitted in this cell.
"""


schema_types = {
    field.name: field.dataType
    for field in train_full_df.schema.fields
}


# ---------------------------------------------------------------------------
# Selected feature validation
# ---------------------------------------------------------------------------

if len(SELECTED_FEATURES) != CONFIG.expected_raw_feature_count:
    raise ValueError(
        f"Expected {CONFIG.expected_raw_feature_count} selected features, "
        f"found {len(SELECTED_FEATURES)}."
    )

if len(SELECTED_FEATURES) != len(set(SELECTED_FEATURES)):
    raise ValueError("Selected feature list contains duplicate names.")

missing_selected_features = sorted(
    set(SELECTED_FEATURES) - set(train_full_df.columns)
)
if missing_selected_features:
    raise ValueError(
        f"Selected features are missing from Train: {missing_selected_features}"
    )


# ---------------------------------------------------------------------------
# Feature type classification
# ---------------------------------------------------------------------------

# Candidate features are Train columns not explicitly excluded by the
# configured RFC exclusion list.
candidate_features = [
    column
    for column in train_full_df.columns
    if column not in RFC_EXCLUDE_COLUMNS
]

# Date and timestamp candidates are identified from the Train schema and
# excluded from the model candidate feature groups below.
temporal_columns = [
    column
    for column in candidate_features
    if isinstance(schema_types[column], (DateType, TimestampType))
]

model_candidate_features = [
    column
    for column in candidate_features
    if column not in temporal_columns
]

# Remaining model candidates are classified from their Train schema type.
categorical_columns = [
    column
    for column in model_candidate_features
    if isinstance(schema_types[column], StringType)
]

numeric_columns = [
    column
    for column in model_candidate_features
    if isinstance(schema_types[column], NumericType)
]

# Every model candidate must be accounted for as either categorical or numeric.
unsupported_columns = sorted(
    set(model_candidate_features)
    - set(categorical_columns)
    - set(numeric_columns)
)
if unsupported_columns:
    raise TypeError(f"Unsupported feature types: {unsupported_columns}")


# ---------------------------------------------------------------------------
# Binary categorical profiling
# ---------------------------------------------------------------------------

# Profile Train string columns after trimming whitespace and normalising case.
# For each column, record whether Train contains:
#   - a non-null value other than Y or N;
#   - at least one Y value; and
#   - at least one N value.
binary_profile_expressions = []

for column in categorical_columns:
    normalised_value = F.upper(F.trim(F.col(column)))

    binary_profile_expressions.extend([
        F.max(
            F.when(
                normalised_value.isNotNull()
                & ~normalised_value.isin("Y", "N"),
                1,
            ).otherwise(0)
        ).alias(f"{column}__has_other"),
        F.max(
            F.when(normalised_value == "Y", 1).otherwise(0)
        ).alias(f"{column}__has_y"),
        F.max(
            F.when(normalised_value == "N", 1).otherwise(0)
        ).alias(f"{column}__has_n"),
    ])

binary_profile = (
    train_full_df
    .agg(*binary_profile_expressions)
    .first()
    .asDict()
    if binary_profile_expressions
    else {}
)

# A profiled string column is a binary candidate when Train contains no
# non-null values outside Y/N and contains at least one Y or N value.
binary_candidate_columns = [
    column
    for column in categorical_columns
    if binary_profile.get(f"{column}__has_other", 0) == 0
    and (
        binary_profile.get(f"{column}__has_y", 0) == 1
        or binary_profile.get(f"{column}__has_n", 0) == 1
    )
]

# Binary columns consist of the Train-profiled binary candidates plus
# configured additional binary columns that are categorical in Train.
binary_columns = sorted(
    set(binary_candidate_columns)
    | (
        set(RFC_ADDITIONAL_BINARY_COLUMNS)
        & set(categorical_columns)
    )
)


# ---------------------------------------------------------------------------
# Active feature groups
# ---------------------------------------------------------------------------

# One-hot columns are categorical columns not assigned to the binary,
# high-cardinality or numeric-string groups.
onehot_columns = sorted(
    set(categorical_columns)
    - set(binary_columns)
    - set(RFC_HIGH_CARDINALITY_COLUMNS)
    - set(RFC_NUMERIC_STRING_COLUMNS)
)

# Numeric model columns combine schema-derived numeric columns with configured
# numeric-string columns, excluding the configured product-ID and raw-date
# columns.
numeric_model_columns = sorted(
    (
        set(numeric_columns)
        | set(RFC_NUMERIC_STRING_COLUMNS)
    )
    - set(RFC_EXCLUDED_PRODUCT_ID_COLUMNS)
    - set(RFC_RAW_DATE_COLUMNS)
)

# Numeric preprocessing candidates include binary and numeric model columns,
# together with the derived policy_org_discount_per_missing indicator.
numeric_pipeline_columns = (
    binary_columns
    + numeric_model_columns
    + ["policy_org_discount_per_missing"]
)

# Complete set of feature columns made available by the feature contract
# before restricting preprocessing to SELECTED_FEATURES.
active_feature_columns = (
    binary_columns
    + onehot_columns
    + numeric_model_columns
    + ["policy_org_discount_per_missing"]
)

if len(active_feature_columns) != len(set(active_feature_columns)):
    raise ValueError("Active feature groups contain duplicate columns.")

missing_active_features = sorted(
    set(SELECTED_FEATURES) - set(active_feature_columns)
)
if missing_active_features:
    raise ValueError(
        "Selected features do not reconcile to the active feature contract: "
        f"{missing_active_features}"
    )


# ---------------------------------------------------------------------------
# Selected preprocessing feature groups
# ---------------------------------------------------------------------------

# Selected categorical features that will be passed to OneHotEncoder.
selected_categorical_columns = [
    column
    for column in onehot_columns
    if column in SELECTED_FEATURES
]

# Selected binary/numeric features that will pass through the ColumnTransformer
# without an sklearn transformation at this stage.
selected_numeric_columns = [
    column
    for column in numeric_pipeline_columns
    if column in SELECTED_FEATURES
]

# Every selected feature must belong to exactly one selected preprocessing
# group established above.
if set(
    selected_categorical_columns + selected_numeric_columns
) != set(SELECTED_FEATURES):
    raise ValueError(
        "Selected preprocessing groups do not match SELECTED_FEATURES."
    )


# ---------------------------------------------------------------------------
# Spark-level feature preparation
# ---------------------------------------------------------------------------

def prepare_rfc_features(dataset_df: DataFrame) -> DataFrame:
    """Apply the RFC Spark-level feature conversions to a dataset.

    Binary columns are normalised using trimmed, uppercase string values:
    Y becomes 1.0, N becomes 0.0, and all other values become null.

    policy_org_discount_per is converted to double using try_cast. A
    policy_org_discount_per_missing indicator is then created with value
    1.0 when the converted value is null and 0.0 otherwise.

    Args:
        dataset_df:
            Spark DataFrame containing the columns required by the configured
            RFC feature groups.

    Returns:
        Spark DataFrame containing the converted binary columns,
        policy_org_discount_per as double, and the
        policy_org_discount_per_missing indicator.
    """
    prepared_df = dataset_df

    for column in binary_columns:
        normalised_value = F.upper(F.trim(F.col(column)))

        prepared_df = prepared_df.withColumn(
            column,
            F.when(normalised_value == "Y", F.lit(1.0))
            .when(normalised_value == "N", F.lit(0.0))
            .otherwise(F.lit(None).cast("double")),
        )

    prepared_df = prepared_df.withColumn(
        "policy_org_discount_per",
        F.expr("try_cast(policy_org_discount_per AS DOUBLE)"),
    )

    prepared_df = prepared_df.withColumn(
        "policy_org_discount_per_missing",
        F.when(
            F.col("policy_org_discount_per").isNull(),
            F.lit(1.0),
        ).otherwise(F.lit(0.0)),
    )

    return prepared_df


# ---------------------------------------------------------------------------
# sklearn preprocessing definition
# ---------------------------------------------------------------------------

def build_preprocessor() -> ColumnTransformer:
    """Build the unfitted sklearn preprocessor for selected RFC features.

    Selected categorical features are one-hot encoded. Unknown categories
    encountered during transformation are ignored.

    Selected numeric features are passed through unchanged by the
    ColumnTransformer. Columns not assigned to either selected feature group
    are dropped.

    Returns:
        Unfitted ColumnTransformer configured for the selected categorical
        and numeric feature groups.
    """
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
                selected_categorical_columns,
            ),
            (
                "numeric",
                "passthrough",
                selected_numeric_columns,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


print("Feature contract validation: PASS")
print(f"Raw features: {len(SELECTED_FEATURES):,}")
print(
    f"Categorical features: "
    f"{len(selected_categorical_columns):,}"
)
print(
    f"Numeric features: "
    f"{len(selected_numeric_columns):,}"
)

# COMMAND ----------

# MAGIC %md
# MAGIC # 4. Training population and Spark-to-Pandas preparation
# MAGIC
# MAGIC Retain 100% of Train positives and the configured deterministic share of Train negatives. Collect Train and Validation through one controlled batching implementation. Test remains in Spark until all development decisions are frozen.

# COMMAND ----------

# DBTITLE 1,Refactor 4
"""
RFC training population construction.

This cell constructs the training population from the persisted Train dataset.

The processing flow:
1. Separates positive and negative Train observations using the target.
2. Retains the full positive population.
3. Calculates the required negative count using NEGATIVE_SAMPLING_RATE.
4. Selects the required number of negative observations by ordering on an
   xxhash64 value derived from policy_id and CONFIG.random_seed, with
   policy_id as the secondary ordering column.
5. Combines the full positive population with the selected negative population.
6. Validates the resulting positive and negative counts.
7. Records the resulting population counts in SAMPLING_EVIDENCE.

This cell changes the training population only. The supplied code does not
apply the sampling process to Validation or Test.
"""


# ---------------------------------------------------------------------------
# Training population split
# ---------------------------------------------------------------------------

# Separate the persisted Train population by binary target value.
train_positive_df = train_full_df.filter(F.col("target") == 1)
train_negative_df = train_full_df.filter(F.col("target") == 0)

full_positive_count = train_positive_df.count()
full_negative_count = train_negative_df.count()

# Calculate the number of negative observations required by the configured
# negative sampling rate.
required_negative_count = int(
    round(full_negative_count * NEGATIVE_SAMPLING_RATE)
)
if required_negative_count <= 0:
    raise ValueError(
        "Negative sampling produced zero training negatives; "
        "the training population must retain both target classes."
    )


# ---------------------------------------------------------------------------
# Negative sampling
# ---------------------------------------------------------------------------

# Rank negative observations using a hash derived from policy_id and the
# configured random seed, with policy_id providing the secondary ordering.
# Retain the first required_negative_count observations from that ordering.
sampled_negative_df = (
    train_negative_df
    .withColumn(
        "_sampling_hash",
        F.xxhash64(
            "policy_id",
            F.lit(CONFIG.random_seed),
        ),
    )
    .orderBy(
        "_sampling_hash",
        "policy_id",
    )
    .limit(required_negative_count)
    .drop("_sampling_hash")
)


# ---------------------------------------------------------------------------
# Training population construction and validation
# ---------------------------------------------------------------------------

# Construct the training population from all positive observations and the
# selected negative observations.
training_population_df = train_positive_df.unionByName(
    sampled_negative_df
)

# Record the resulting training population count for each target value.
training_target_counts = {
    int(row["target"]): int(row["count"])
    for row in (
        training_population_df
        .groupBy("target")
        .count()
        .collect()
    )
}

# Confirm that all positive observations were retained and that the resulting
# negative population contains the required number of observations.
if training_target_counts.get(1, 0) != full_positive_count:
    raise RuntimeError(
        "Training population positive count does not match the full Train set."
    )
if training_target_counts.get(0, 0) != required_negative_count:
    raise RuntimeError(
        "Training population negative count does not match the sampling target."
    )


# ---------------------------------------------------------------------------
# Sampling evidence
# ---------------------------------------------------------------------------

# Population-level evidence describing the configured sampling rate, source
# Train counts and resulting training counts.
SAMPLING_EVIDENCE = {
    "negative_sample_pct": CONFIG.negative_sample_pct,
    "negative_sampling_rate": NEGATIVE_SAMPLING_RATE,
    "full_positive_count": full_positive_count,
    "full_negative_count": full_negative_count,
    "training_positive_count": training_target_counts[1],
    "training_negative_count": training_target_counts[0],
    "training_row_count": sum(training_target_counts.values()),
}


print("Training population validation: PASS")
print(json.dumps(SAMPLING_EVIDENCE, indent=2))

# COMMAND ----------

# DBTITLE 1,Refactor 4.2
"""
RFC Spark-to-Pandas modelling dataset collection.

This cell converts prepared Spark modelling datasets into the Pandas and
NumPy structures consumed by downstream modelling code.

The processing flow:
1. Applies the existing RFC Spark-level feature conversions to each batch.
2. Selects the requested feature columns and target.
3. Casts Spark DecimalType columns to double before Pandas conversion.
4. Converts selected numeric feature columns to float32 in Pandas.
5. Assigns rows to collection batches using a hash of policy_id and the
   configured random seed.
6. Collects each batch separately and concatenates the resulting Pandas
   features and NumPy labels.
7. Validates the collected row count, feature-column order and target values.
8. Records collection size, duration and in-memory Pandas/NumPy size.

The batching controls how the Spark dataset is collected. All batches are
combined into a single modelling dataset before this function returns.
"""


def prepare_pandas_batch(
    dataset_df: DataFrame,
    feature_columns: Sequence[str],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Convert one prepared Spark batch to Pandas features and NumPy labels.

    The existing RFC Spark-level feature conversions are applied before the
    requested features and target are selected.

    Spark DecimalType columns in the selected data are cast to double before
    conversion to Pandas. Columns included in selected_numeric_columns are
    then converted to numeric float32 values in Pandas, with values that
    cannot be converted represented as NaN.

    Args:
        dataset_df:
            Spark DataFrame containing one modelling-data batch.
        feature_columns:
            Ordered feature columns to include in the returned Pandas
            DataFrame.

    Returns:
        A tuple containing:
        - Pandas DataFrame with the requested feature columns.
        - NumPy array containing target values as int8.
    """
    prepared_df = prepare_rfc_features(dataset_df).select(
        *feature_columns,
        "target",
    )

    # Cast selected Spark decimal columns to double before Pandas conversion.
    decimal_columns = [
        field.name
        for field in prepared_df.schema.fields
        if isinstance(field.dataType, DecimalType)
    ]

    if decimal_columns:
        prepared_df = prepared_df.select(*[
            F.col(column).cast("double").alias(column)
            if column in decimal_columns
            else F.col(column)
            for column in prepared_df.columns
        ])

    batch_pdf = prepared_df.toPandas()

    X_batch = batch_pdf[list(feature_columns)].copy()
    y_batch = batch_pdf["target"].to_numpy(dtype=np.int8)

    # Convert selected numeric preprocessing columns present in this batch
    # to float32. Values that cannot be parsed as numeric become NaN.
    for column in selected_numeric_columns:
        if column in X_batch.columns:
            X_batch[column] = pd.to_numeric(
                X_batch[column],
                errors="coerce",
            ).astype(np.float32)

    return X_batch, y_batch


def collect_modelling_dataset(
    dataset_df: DataFrame,
    dataset_name: str,
    feature_columns: Sequence[str],
    batch_count: int,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, float]]:
    """Collect one complete Spark modelling dataset in policy-based batches.

    Rows are assigned to collection batches by applying xxhash64 to policy_id
    and CONFIG.random_seed, then applying positive modulo using batch_count.
    Each batch is converted independently through prepare_pandas_batch().

    All collected feature batches are concatenated into one Pandas DataFrame,
    and all label batches are concatenated into one NumPy array.

    The completed collection is validated against the source row count,
    requested feature-column order and expected binary target values.

    Args:
        dataset_df:
            Spark DataFrame containing the modelling dataset to collect.
        dataset_name:
            Name used to identify the dataset in batch progress output.
        feature_columns:
            Ordered feature columns to collect.
        batch_count:
            Number of collection batches used to partition the Spark dataset.

    Returns:
        A tuple containing:
        - complete Pandas feature DataFrame;
        - complete NumPy target array; and
        - collection evidence containing row count, feature-column count,
          elapsed collection time and Pandas/NumPy memory size.
    """
    started = time.perf_counter()
    expected_row_count = dataset_df.count()

    # Assign each row to one of batch_count collection batches using policy_id
    # and the configured random seed.
    batched_df = dataset_df.withColumn(
        "_collection_batch",
        F.pmod(
            F.xxhash64(
                "policy_id",
                F.lit(CONFIG.random_seed),
            ),
            F.lit(batch_count),
        ),
    )

    feature_parts: list[pd.DataFrame] = []
    label_parts: list[np.ndarray] = []

    for batch_id in range(batch_count):
        X_part, y_part = prepare_pandas_batch(
            batched_df.filter(
                F.col("_collection_batch") == batch_id
            ),
            feature_columns,
        )

        feature_parts.append(X_part)
        label_parts.append(y_part)

        print(
            f"{dataset_name} batch {batch_id + 1}/"
            f"{batch_count}: {len(y_part):,} rows"
        )

    X_dataset = pd.concat(
        feature_parts,
        ignore_index=True,
    )
    y_dataset = np.concatenate(label_parts)

    del feature_parts, label_parts
    gc.collect()

    # Confirm that collection preserved the complete source population,
    # requested feature order and binary target values.
    if len(X_dataset) != len(y_dataset) or len(y_dataset) != expected_row_count:
        raise RuntimeError(
            f"{dataset_name} collection row count mismatch: "
            f"features={len(X_dataset):,}, labels={len(y_dataset):,}, "
            f"expected={expected_row_count:,}."
        )
    if list(X_dataset.columns) != list(feature_columns):
        raise RuntimeError(
            f"{dataset_name} collection feature order mismatch."
        )
    if set(np.unique(y_dataset)) != {0, 1}:
        raise RuntimeError(
            f"{dataset_name} collection must contain both target classes."
        )

    # Collection evidence records the resulting dataset dimensions,
    # collection duration and in-memory Pandas/NumPy representation size.
    evidence = {
        "row_count": float(expected_row_count),
        "column_count": float(len(feature_columns)),
        "collection_minutes": (
            time.perf_counter() - started
        ) / 60.0,
        "pandas_memory_mb": float(
            (
                X_dataset.memory_usage(
                    index=True,
                    deep=True,
                ).sum()
                + y_dataset.nbytes
            )
            / (1024 ** 2)
        ),
    }

    return X_dataset, y_dataset, evidence


# ---------------------------------------------------------------------------
# Train and Validation collection
# ---------------------------------------------------------------------------

# Collect the sampled training population using the configured Train batch
# count and the established selected feature list.
X_train, y_train, TRAIN_COLLECTION_EVIDENCE = (
    collect_modelling_dataset(
        training_population_df,
        "Train",
        SELECTED_FEATURES,
        CONFIG.train_collection_batches,
    )
)

# Collect the complete persisted Validation population using the configured
# Validation batch count and the same selected feature list.
X_validation, y_validation, VALIDATION_COLLECTION_EVIDENCE = (
    collect_modelling_dataset(
        validation_full_df,
        "Validation",
        SELECTED_FEATURES,
        CONFIG.validation_collection_batches,
    )
)


print("Train and Validation collection: PASS")
print(json.dumps(TRAIN_COLLECTION_EVIDENCE, indent=2))
print(json.dumps(VALIDATION_COLLECTION_EVIDENCE, indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC # 5. Baseline model and Optuna HPO
# MAGIC
# MAGIC Train the established baseline, fit preprocessing on Train only, run Optuna trials as nested MLflow runs, select by Validation PR-AUC and retrain the winning XGBoost classifier with the selected effective boosting rounds.

# COMMAND ----------

# DBTITLE 1,Refactor 5
"""
RFC model evaluation and XGBoost model definitions.

This cell defines:
1. The reporting order for RFC evaluation metrics.
2. The Stage 1 probability correction applied to raw model probabilities.
3. Lift calculation for configured top-scored population percentages.
4. The evaluation metrics calculated from raw and corrected probabilities.
5. The baseline preprocessing and XGBoost pipeline.
6. The XGBoost classifier and Optuna search space used for HPO.

Raw model probabilities are used for ROC-AUC, PR-AUC, the 0.5-threshold
classification metrics and lift. Corrected probabilities are used for
Brier score and log loss.
"""


# ---------------------------------------------------------------------------
# Evaluation metric reporting order
# ---------------------------------------------------------------------------

# Defines the display/reporting order for metrics returned by evaluate_model().
METRIC_ORDER = [
    "ROC-AUC",
    "PR-AUC",
    "Precision @ raw 0.5",
    "Recall @ raw 0.5",
    "F1 @ raw 0.5",
    "Lift @ Top 1%",
    "Lift @ Top 5%",
    "Lift @ Top 10%",
    "Lift @ Top 20%",
    "Corrected Brier",
    "Corrected Log Loss",
]


# ---------------------------------------------------------------------------
# Probability correction and evaluation
# ---------------------------------------------------------------------------

def apply_stage1_prior_correction(
    raw_probabilities: np.ndarray,
) -> np.ndarray:
    """Apply the configured Train negative-sampling probability correction.

    Args:
        raw_probabilities:
            Raw positive-class probabilities produced by the model.

    Returns:
        Float64 NumPy array containing probabilities adjusted using
        NEGATIVE_SAMPLING_RATE.
    """
    probabilities = np.asarray(
        raw_probabilities,
        dtype=np.float64,
    )

    return (
        NEGATIVE_SAMPLING_RATE * probabilities
        / (
            1.0
            - probabilities
            + NEGATIVE_SAMPLING_RATE * probabilities
        )
    )


def calculate_lift(
    labels: np.ndarray,
    probabilities: np.ndarray,
    percentile: int,
) -> float:
    """Calculate response-rate lift for a top-scored population percentage.

    Rows are ranked by probability in descending order using a stable sort.
    The selected population contains the requested percentage of rows,
    rounded up to the next whole row, with a minimum of one row.

    Lift is calculated as the mean target value in the selected population
    divided by the mean target value in the complete supplied population.

    Args:
        labels:
            Observed binary target values.
        probabilities:
            Probabilities used to rank observations.
        percentile:
            Percentage of the highest-scored population to include.

    Returns:
        Response-rate lift for the requested top-scored population.
    """
    top_count = max(
        1,
        int(np.ceil(len(labels) * percentile / 100.0)),
    )

    top_indices = np.argsort(
        -probabilities,
        kind="stable",
    )[:top_count]

    return float(
        np.mean(labels[top_indices])
        / np.mean(labels)
    )


def evaluate_model(
    labels: np.ndarray,
    raw_probabilities: np.ndarray,
    corrected_probabilities: np.ndarray,
) -> dict[str, float]:
    """Calculate the RFC evaluation metrics for supplied model probabilities.

    Raw probabilities are used for:
    - ROC-AUC;
    - PR-AUC;
    - precision, recall and F1 at a raw probability threshold of 0.5; and
    - lift at the top 1%, 5%, 10% and 20%.

    Corrected probabilities are used for:
    - Brier score; and
    - log loss.

    Corrected probabilities are clipped to [1e-15, 1 - 1e-15] for the
    log-loss calculation.

    Args:
        labels:
            Observed binary target values.
        raw_probabilities:
            Raw positive-class probabilities produced by the model.
        corrected_probabilities:
            Probabilities supplied for the corrected Brier and log-loss
            calculations.

    Returns:
        Dictionary containing the calculated RFC evaluation metrics.
    """
    raw_predictions = (
        raw_probabilities >= 0.5
    ).astype(np.int8)

    return {
        "ROC-AUC": float(
            roc_auc_score(labels, raw_probabilities)
        ),
        "PR-AUC": float(
            average_precision_score(labels, raw_probabilities)
        ),
        "Precision @ raw 0.5": float(
            precision_score(
                labels,
                raw_predictions,
                zero_division=0,
            )
        ),
        "Recall @ raw 0.5": float(
            recall_score(
                labels,
                raw_predictions,
                zero_division=0,
            )
        ),
        "F1 @ raw 0.5": float(
            f1_score(
                labels,
                raw_predictions,
                zero_division=0,
            )
        ),
        "Lift @ Top 1%": calculate_lift(
            labels,
            raw_probabilities,
            1,
        ),
        "Lift @ Top 5%": calculate_lift(
            labels,
            raw_probabilities,
            5,
        ),
        "Lift @ Top 10%": calculate_lift(
            labels,
            raw_probabilities,
            10,
        ),
        "Lift @ Top 20%": calculate_lift(
            labels,
            raw_probabilities,
            20,
        ),
        "Corrected Brier": float(
            brier_score_loss(
                labels,
                corrected_probabilities,
            )
        ),
        "Corrected Log Loss": float(
            log_loss(
                labels,
                np.clip(
                    corrected_probabilities,
                    1e-15,
                    1.0 - 1e-15,
                ),
                labels=[0, 1],
            )
        ),
    }


# ---------------------------------------------------------------------------
# Baseline model
# ---------------------------------------------------------------------------

def build_baseline_pipeline() -> Pipeline:
    """Build the unfitted baseline preprocessing and XGBoost pipeline.

    The pipeline applies the configured RFC preprocessor followed by an
    XGBClassifier using the baseline model parameters stored in CONFIG.

    Returns:
        Unfitted sklearn Pipeline containing the RFC preprocessor and
        baseline XGBoost classifier.
    """
    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(),
        ),
        (
            "classifier",
            XGBClassifier(
                objective="binary:logistic",
                n_estimators=CONFIG.baseline_n_estimators,
                max_depth=CONFIG.baseline_max_depth,
                learning_rate=CONFIG.baseline_learning_rate,
                subsample=CONFIG.baseline_subsample,
                colsample_bytree=CONFIG.baseline_colsample_bytree,
                tree_method="hist",
                eval_metric="aucpr",
                random_state=CONFIG.random_seed,
                n_jobs=CONFIG.xgboost_jobs,
            ),
        ),
    ])


# ---------------------------------------------------------------------------
# HPO model
# ---------------------------------------------------------------------------

def build_hpo_classifier(
    trial: optuna.Trial,
) -> XGBClassifier:
    """Build one unfitted XGBoost classifier from an Optuna trial.

    The Optuna trial selects values from the search ranges defined below.
    Remaining XGBoost settings are fixed directly or obtained from CONFIG.

    Args:
        trial:
            Optuna trial used to select the HPO parameter values.

    Returns:
        Unfitted XGBClassifier configured with the selected trial parameters.
    """
    return XGBClassifier(
        objective="binary:logistic",
        n_estimators=trial.suggest_int(
            "n_estimators",
            500,
            1000,
            step=100,
        ),
        max_depth=trial.suggest_int(
            "max_depth",
            5,
            8,
        ),
        learning_rate=trial.suggest_float(
            "learning_rate",
            0.05,
            0.10,
        ),
        min_child_weight=trial.suggest_float(
            "min_child_weight",
            2.0,
            7.0,
        ),
        subsample=trial.suggest_float(
            "subsample",
            0.65,
            0.90,
        ),
        colsample_bytree=trial.suggest_float(
            "colsample_bytree",
            0.55,
            0.85,
        ),
        gamma=trial.suggest_float(
            "gamma",
            0.0,
            0.6,
        ),
        reg_alpha=trial.suggest_float(
            "reg_alpha",
            0.1,
            1.5,
        ),
        reg_lambda=trial.suggest_float(
            "reg_lambda",
            0.8,
            3.0,
        ),
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=CONFIG.hpo_early_stopping_rounds,
        random_state=CONFIG.random_seed,
        n_jobs=CONFIG.xgboost_jobs,
    )

# COMMAND ----------

# MAGIC %md
# MAGIC # 6. Selected-model explainability
# MAGIC
# MAGIC Generate total-gain and SHAP evidence only for the HPO-selected model. Map encoded inputs back to the established business features and validate SHAP additivity without changing the model.

# COMMAND ----------

# DBTITLE 1,Refactor 6
"""
RFC encoded-feature mapping and XGBoost gain calculation.

This cell provides the mapping required to relate transformed model features
back to their originating feature names.

The processing flow:
1. Retrieves the encoded feature names produced by the fitted preprocessor.
2. Maps each encoded categorical feature to its originating selected
   categorical column.
3. Maps selected numeric features to their corresponding transformed
   feature positions.
4. Associates XGBoost total gain with each encoded feature by encoded index.
5. Aggregates encoded total gain by originating feature.
6. Validates that aggregation preserves the total gain.
"""


def build_encoded_feature_mapping(
    preprocessor: ColumnTransformer,
) -> pd.DataFrame:
    """Map encoded preprocessor output features to originating feature names.

    Encoded feature names are obtained from the fitted ColumnTransformer.
    For categorical features, each category produced by the fitted
    categorical encoder is mapped back to its originating selected
    categorical column.

    Selected numeric columns are appended in the same feature-group order
    defined by the preprocessor.

    Args:
        preprocessor:
            Fitted ColumnTransformer containing the categorical encoder and
            numeric preprocessing branch.

    Returns:
        DataFrame containing:
        - encoded_index: position of the encoded feature;
        - encoded_feature: feature name returned by the fitted preprocessor;
        - business_feature: originating selected feature name.

    Raises:
        RuntimeError:
            If fitted encoder categories do not align with selected
            categorical features or output feature mappings.
    """
    encoded_feature_names = (
        preprocessor.get_feature_names_out().tolist()
    )
    fitted_encoder = (
        preprocessor.named_transformers_["categorical"]
    )
    if len(fitted_encoder.categories_) != len(selected_categorical_columns):
        raise RuntimeError(
            "Fitted categorical encoder feature count does not match "
            "the selected categorical feature list."
        )

    business_feature_names: list[str] = []

    for feature_name, categories in zip(
        selected_categorical_columns,
        fitted_encoder.categories_,
    ):
        business_feature_names.extend(
            [feature_name] * len(categories)
        )

    business_feature_names.extend(
        selected_numeric_columns
    )

    if len(encoded_feature_names) != len(business_feature_names):
        raise RuntimeError(
            "Encoded feature names do not align with originating features."
        )

    return pd.DataFrame({
        "encoded_index": np.arange(
            len(encoded_feature_names),
            dtype=int,
        ),
        "encoded_feature": encoded_feature_names,
        "business_feature": business_feature_names,
    })


def calculate_total_gain(
    classifier: XGBClassifier,
    feature_mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate XGBoost total gain by encoded and originating feature.

    XGBoost total gain is retrieved from the fitted classifier and mapped to
    encoded features using their encoded index. Encoded features with no
    returned total-gain value are assigned 0.0.

    Encoded gain is then aggregated by business_feature to produce one total
    gain value for each originating feature represented in the mapping.

    Args:
        classifier:
            Fitted XGBClassifier from which total-gain values are retrieved.
        feature_mapping:
            Encoded-to-originating feature mapping produced by
            build_encoded_feature_mapping().

    Returns:
        A tuple containing:
        - encoded_gain: total gain for each encoded feature, sorted from
          highest to lowest total gain;
        - business_gain: summed total gain for each originating feature,
          sorted from highest to lowest total gain.

    Raises:
        RuntimeError:
            If total gain is not preserved when encoded-feature gain is
            aggregated by originating feature.
    """
    gain_map = classifier.get_booster().get_score(
        importance_type="total_gain"
    )

    encoded_gain = feature_mapping.copy()
    encoded_gain["total_gain"] = (
        encoded_gain["encoded_index"]
        .map(
            lambda index: float(
                gain_map.get(f"f{index}", 0.0)
            )
        )
    )

    encoded_gain = encoded_gain.sort_values(
        "total_gain",
        ascending=False,
    ).reset_index(drop=True)

    business_gain = (
        encoded_gain
        .groupby(
            "business_feature",
            as_index=False,
        )["total_gain"]
        .sum()
        .sort_values(
            "total_gain",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    if not np.isclose(
        encoded_gain["total_gain"].sum(),
        business_gain["total_gain"].sum(),
    ):
        raise RuntimeError(
            "Aggregating encoded-feature gain changed the total gain."
        )

    return encoded_gain, business_gain

# COMMAND ----------

# MAGIC %md
# MAGIC # 7. Unique-policy Validation calibration selection
# MAGIC
# MAGIC Compare Stage 1, Platt and Isotonic using policy-grouped out-of-fold Validation evidence. Stage 1 is eligible to win. Stage 2 is retained only when it improves Brier score, with Log Loss as the deterministic tie-breaker.

# COMMAND ----------

# DBTITLE 1,Refactor 7
"""
RFC Stage 2 calibration utilities.

This cell defines the functions used to assess probability calibration,
fit the supported Stage 2 calibration methods, and apply a fitted calibrator.

The processing flow:
1. Calculates Brier score, log loss, mean predicted probability and observed
   positive rate for supplied probabilities.
2. Fits Platt scaling using logistic regression.
3. Fits isotonic regression with predictions constrained to [0, 1].
4. Applies the requested fitted calibrator to supplied probabilities.

The calibration functions operate on the probability values passed to them.
"""


def calculate_calibration_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    """Calculate calibration metrics for supplied probabilities.

    Brier score and log loss are calculated against the observed labels.
    Probabilities used for log loss are clipped to [1e-15, 1 - 1e-15].

    The function also compares the mean predicted probability with the
    observed positive rate. The reported mean_probability_gap is calculated
    as mean predicted probability minus observed positive rate.

    Args:
        labels:
            Observed binary target values.
        probabilities:
            Predicted probabilities to evaluate.

    Returns:
        Dictionary containing:
        - brier: Brier score.
        - log_loss: log loss after probability clipping.
        - mean_probability: mean of the supplied probabilities.
        - observed_positive_rate: mean of the supplied labels.
        - mean_probability_gap: mean probability minus observed positive rate.
    """
    observed_positive_rate = float(np.mean(labels))
    mean_probability = float(np.mean(probabilities))

    return {
        "brier": float(
            brier_score_loss(labels, probabilities)
        ),
        "log_loss": float(
            log_loss(
                labels,
                np.clip(
                    probabilities,
                    1e-15,
                    1.0 - 1e-15,
                ),
                labels=[0, 1],
            )
        ),
        "mean_probability": mean_probability,
        "observed_positive_rate": observed_positive_rate,
        "mean_probability_gap": (
            mean_probability - observed_positive_rate
        ),
    }


def fit_platt(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> LogisticRegression:
    """Fit the logistic-regression Stage 2 calibrator.

    The supplied probabilities are reshaped to a single input feature and
    used to fit a LogisticRegression model against the observed labels.

    Args:
        probabilities:
            Probability values used as the calibrator input.
        labels:
            Observed binary target values used to fit the calibrator.

    Returns:
        Fitted LogisticRegression calibrator.
    """
    model = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        random_state=CONFIG.random_seed,
    )
    model.fit(
        probabilities.reshape(-1, 1),
        labels,
    )

    return model


def fit_isotonic(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> IsotonicRegression:
    """Fit the isotonic Stage 2 calibrator.

    IsotonicRegression is fitted directly to the supplied probabilities and
    observed labels. Output values are constrained to [0, 1], and predictions
    outside the fitted input range are clipped according to the configured
    out_of_bounds behaviour.

    Args:
        probabilities:
            Probability values used as the calibrator input.
        labels:
            Observed binary target values used to fit the calibrator.

    Returns:
        Fitted IsotonicRegression calibrator.
    """
    model = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        out_of_bounds="clip",
    )
    model.fit(
        probabilities,
        labels,
    )

    return model


def predict_calibrator(
    calibrator: Any,
    method: str,
    probabilities: np.ndarray,
) -> np.ndarray:
    """Apply a fitted Stage 2 calibrator to supplied probabilities.

    For the "platt" method, the supplied probabilities are reshaped to one
    input feature and the positive-class probability is returned.

    For the "isotonic" method, predictions are returned directly from the
    fitted isotonic calibrator.

    Args:
        calibrator:
            Fitted calibrator compatible with the specified method.
        method:
            Calibration method. Supported values are "platt" and "isotonic".
        probabilities:
            Probability values to calibrate.

    Returns:
        NumPy array containing the calibrated probabilities.

    Raises:
        ValueError:
            If method is not "platt" or "isotonic".
    """
    if method == "platt":
        return calibrator.predict_proba(
            probabilities.reshape(-1, 1)
        )[:, 1]

    if method == "isotonic":
        return calibrator.predict(probabilities)

    raise ValueError(
        f"Unsupported Stage 2 method: {method}"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC # 8. Final Test evaluation and PyFunc packaging
# MAGIC
# MAGIC Freeze the selected model and probability architecture before collecting Test. Score Test once, log the complete metric contract, package the exact final prediction path, and validate reloaded-model equivalence.

# COMMAND ----------

# DBTITLE 1,Refactor 8
"""
RFC MLflow PyFunc inference model.

This class packages the fitted RFC modelling pipeline, optional probability
calibrator, feature definitions and negative-sampling rate required for
inference.

The prediction flow:
1. Validates that inference input is a Pandas DataFrame and contains all
   selected features.
2. Restricts and orders the input to selected_features.
3. Converts object-typed configured binary features from Y/N to 1.0/0.0.
4. Converts configured numeric features to float64.
5. Recalculates policy_org_discount_per_missing when that feature is present.
6. Generates the positive-class probability from the fitted pipeline.
7. Applies the Stage 1 probability correction using negative_sampling_rate.
8. Uses the Stage 1 probability directly when probability_method is "stage1";
   otherwise applies the configured calibrator.
9. Returns raw, Stage 1 and final probabilities.
"""


class RFCFinalPyFuncModel(mlflow.pyfunc.PythonModel):
    """MLflow PyFunc model implementing the RFC inference probability pipeline.

    The model packages the fitted preprocessing/model pipeline together with
    the feature definitions and probability-processing components required
    by predict().
    """

    def __init__(
        self,
        pipeline: Pipeline,
        calibrator: Any,
        probability_method: str,
        selected_features: list[str],
        numeric_features: list[str],
        binary_features: list[str],
        negative_sampling_rate: float,
    ) -> None:
        """Initialise the RFC inference model.

        Args:
            pipeline:
                Fitted pipeline used to generate positive-class probabilities.
            calibrator:
                Calibrator passed to predict_calibrator() when
                probability_method is not "stage1".
            probability_method:
                Determines final probability processing. "stage1" returns
                the Stage 1 probability directly; other values are passed
                with the calibrator to predict_calibrator().
            selected_features:
                Ordered features required by the fitted pipeline.
            numeric_features:
                Features converted to numeric float64 values before
                prediction.
            binary_features:
                Features eligible for Y/N conversion when their input dtype
                is object.
            negative_sampling_rate:
                Rate used by the Stage 1 probability correction.
        """
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.probability_method = probability_method
        self.selected_features = selected_features
        self.numeric_features = numeric_features
        self.binary_features = binary_features
        self.negative_sampling_rate = negative_sampling_rate

    def _prepare_inputs(
        self,
        model_input: pd.DataFrame,
    ) -> pd.DataFrame:
        """Validate and prepare a Pandas inference request.

        Input must be a Pandas DataFrame containing every feature listed in
        selected_features. Additional input columns are excluded, and the
        retained columns are ordered according to selected_features.

        Object-typed configured binary features are normalised by trimming
        whitespace, converting to uppercase, and mapping Y to 1.0 and N to
        0.0.

        Configured numeric features are converted with pd.to_numeric using
        errors="coerce" and stored as float64.

        When policy_org_discount_per_missing is among the prepared features,
        it is recalculated from whether policy_org_discount_per is null.

        Args:
            model_input:
                Pandas DataFrame containing the inference observations.

        Returns:
            Prepared Pandas DataFrame containing the selected features in
            their configured order.

        Raises:
            TypeError:
                If model_input is not a Pandas DataFrame.
            ValueError:
                If one or more selected features are missing from model_input.
        """
        if not isinstance(model_input, pd.DataFrame):
            raise TypeError(
                "RFC model input must be a pandas DataFrame."
            )

        missing_features = sorted(
            set(self.selected_features)
            - set(model_input.columns)
        )
        if missing_features:
            raise ValueError(
                "Missing required RFC features: "
                f"{missing_features}"
            )

        prepared_input = model_input.loc[
            :,
            self.selected_features,
        ].copy()

        # Convert string-typed configured binary features from Y/N values.
        for column in self.binary_features:
            if (
                column in prepared_input.columns
                and (
                    prepared_input[column].dtype == "object"
                    or pd.api.types.is_string_dtype(
                        prepared_input[column].dtype
                    )
                )
            ):
                normalised_value = (
                    prepared_input[column]
                    .astype("string")
                    .str.strip()
                    .str.upper()
                )
                prepared_input[column] = normalised_value.map({
                    "Y": 1.0,
                    "N": 0.0,
                })

        # Convert configured numeric features to float64. Values that cannot
        # be converted are represented as NaN.
        for column in self.numeric_features:
            prepared_input[column] = pd.to_numeric(
                prepared_input[column],
                errors="coerce",
            ).astype("float64")

        # Recalculate the missing-value indicator when it is included in the
        # selected inference features.
        if "policy_org_discount_per_missing" in prepared_input:
            prepared_input[
                "policy_org_discount_per_missing"
            ] = (
                prepared_input["policy_org_discount_per"]
                .isna()
                .astype("float64")
            )

        return prepared_input

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Generate raw, Stage 1 and final probabilities.

        The fitted pipeline first generates the positive-class raw
        probability. Stage 1 probabilities are then calculated using
        negative_sampling_rate.

        If probability_method is "stage1", the Stage 1 probability is
        returned as the final probability. Otherwise,
        predict_calibrator() is called using the configured calibrator,
        probability method and Stage 1 probabilities.

        Args:
            context:
                MLflow PyFunc prediction context. It is accepted by the
                PyFunc interface and is not referenced by this implementation.
            model_input:
                Pandas DataFrame containing inference observations.
            params:
                Optional MLflow prediction parameters. They are accepted by
                the method signature and are not referenced by this
                implementation.

        Returns:
            Pandas DataFrame containing:
            - raw_probability: positive-class probability returned by the
              fitted pipeline;
            - stage1_probability: raw probability after applying the Stage 1
              correction; and
            - probability: final probability selected or produced according
              to probability_method.
        """
        prepared_input = self._prepare_inputs(model_input)

        raw_probability = self.pipeline.predict_proba(
            prepared_input
        )[:, 1]

        rate = self.negative_sampling_rate
        stage1_probability = (
            rate
            * raw_probability
            / (
                1.0
                - raw_probability
                + rate
                * raw_probability
            )
        )

        if self.probability_method == "stage1":
            final_probability = stage1_probability
        else:
            final_probability = predict_calibrator(
                self.calibrator,
                self.probability_method,
                stage1_probability,
            )

        return pd.DataFrame({
            "raw_probability": raw_probability,
            "stage1_probability": stage1_probability,
            "probability": final_probability,
        })

# COMMAND ----------

# MAGIC %md
# MAGIC # 9. Execute the complete production lineage
# MAGIC
# MAGIC The orchestration function owns the main MLflow run. Nested runs are used only for Optuna trials. The function returns one final summary after Test evaluation, PyFunc logging and reload-equivalence validation complete.

# COMMAND ----------

# DBTITLE 1,Refactor 9
def run_rfc_training() -> dict[str, Any]:
    """Execute the RFC model training, selection, evaluation and packaging flow.

    The execution performs the following stages within one parent MLflow run:

    1. Logs configuration, environment, source lineage, data-validation
       evidence, sampling evidence and the selected feature contract.
    2. Fits and evaluates the configured baseline pipeline on Validation.
    3. Fits the HPO preprocessor on Train and transforms Validation.
    4. Runs nested Optuna HPO trials using Validation PR-AUC as the objective.
    5. Retrains the selected HPO classifier on Train using the selected
       effective tree count.
    6. Calculates total-gain and SHAP feature summaries for the selected
       classifier.
    7. Compares Stage 1, Platt and isotonic probabilities using out-of-fold
       Validation calibration results.
    8. Selects and fits the final probability method.
    9. Logs the selected model contract before collecting Test.
    10. Collects Test, produces final Test probabilities and logs Test metrics.
    11. Packages the selected prediction architecture as an MLflow PyFunc
        model.
    12. Reloads the packaged model and compares its final probabilities with
        locally generated probabilities.
    13. Logs and returns the final execution summary.

    Returns:
        Dictionary containing the parent MLflow run ID, packaged model URI,
        Validation metrics, selected model settings, feature summaries,
        selected probability method, Test metrics, reload comparison and
        execution runtime.

    Raises:
        RuntimeError:
            If an MLflow run is already active when execution begins, or if
            HPO completes without a successful trial.
        RuntimeError:
            If Train and Validation encoded feature widths differ, or if
            reloaded PyFunc predictions differ from local predictions.

    Notes:
        HPO and probability-method selection use Validation. Test collection
        occurs after frozen_model_contract is created and logged.
    """
    if mlflow.active_run() is not None:
        raise RuntimeError(
            "An MLflow run is already active. End it before starting."
        )

    run_name = (
        f"rfc_full_prod_train_"
        f"{CONFIG.negative_sample_pct:g}pc"
    )

    with mlflow.start_run(run_name=run_name) as main_run:
        main_run_id = main_run.info.run_id
        execution_started = time.perf_counter()

        # Record execution-level metadata and the evidence produced before
        # model fitting.
        mlflow.set_tags({
            "business_model": "Right Fit Cover propensity",
            "run_role": "production_training_and_packaging",
            "test_used_for_selection": "false",
            "post_test_tuning_permitted": "false",
        })

        mlflow.log_dict(
            CONFIG.model_dump(),
            "configuration/training_configuration.json",
        )
        mlflow.log_dict(
            PACKAGE_VERSIONS,
            "environment/package_versions.json",
        )
        mlflow.log_dict(
            TABLES,
            "lineage/source_tables.json",
        )
        mlflow.log_dict(
            SPLIT_AUDIT,
            "lineage/split_audit.json",
        )
        mlflow.log_dict(
            MANIFEST_RECONCILIATION,
            "lineage/manifest_reconciliation.json",
        )
        mlflow.log_dict(
            SAMPLING_EVIDENCE,
            "lineage/training_sampling.json",
        )
        mlflow.log_dict(
            {
                "train": TRAIN_COLLECTION_EVIDENCE,
                "validation": VALIDATION_COLLECTION_EVIDENCE,
            },
            "runtime/development_collection.json",
        )
        mlflow.log_dict(
            {
                "selected_features": SELECTED_FEATURES,
                "categorical_features": (
                    selected_categorical_columns
                ),
                "numeric_features": selected_numeric_columns,
            },
            "feature_contract/selected_features.json",
        )

        # -------------------------------------------------------------------
        # Baseline model
        # -------------------------------------------------------------------

        # Fit the configured baseline pipeline on Train and evaluate it on
        # Validation using raw and Stage 1 probabilities.
        baseline_started = time.perf_counter()
        baseline_pipeline = build_baseline_pipeline()
        baseline_pipeline.fit(
            X_train,
            y_train,
        )

        baseline_raw_validation = (
            baseline_pipeline.predict_proba(
                X_validation
            )[:, 1]
        )
        baseline_stage1_validation = (
            apply_stage1_prior_correction(
                baseline_raw_validation
            )
        )
        baseline_metrics = evaluate_model(
            y_validation,
            baseline_raw_validation,
            baseline_stage1_validation,
        )
        baseline_runtime_minutes = (
            time.perf_counter() - baseline_started
        ) / 60.0

        mlflow.log_metrics({
            "baseline_validation_pr_auc": (
                baseline_metrics["PR-AUC"]
            ),
            "baseline_validation_roc_auc": (
                baseline_metrics["ROC-AUC"]
            ),
            "baseline_validation_stage1_brier": (
                baseline_metrics["Corrected Brier"]
            ),
            "baseline_validation_stage1_log_loss": (
                baseline_metrics["Corrected Log Loss"]
            ),
            "baseline_runtime_minutes": (
                baseline_runtime_minutes
            ),
        })

        # -------------------------------------------------------------------
        # HPO preprocessing
        # -------------------------------------------------------------------

        # Fit the HPO preprocessor on Train and use that fitted preprocessor
        # to transform Validation.
        hpo_preprocessor = build_preprocessor()
        X_train_encoded = hpo_preprocessor.fit_transform(
            X_train
        )
        X_validation_encoded = hpo_preprocessor.transform(
            X_validation
        )

        if sparse.issparse(X_train_encoded):
            X_train_encoded = X_train_encoded.tocsr()

        if sparse.issparse(X_validation_encoded):
            X_validation_encoded = (
                X_validation_encoded.tocsr()
            )

        encoded_feature_count = int(
            X_train_encoded.shape[1]
        )
        if X_validation_encoded.shape[1] != encoded_feature_count:
            raise RuntimeError(
                "Train and Validation encoded feature counts differ: "
                f"Train={encoded_feature_count}, "
                f"Validation={X_validation_encoded.shape[1]}."
            )

        # -------------------------------------------------------------------
        # Hyperparameter optimisation
        # -------------------------------------------------------------------

        def hpo_objective(
            trial: optuna.Trial,
        ) -> float:
            """Fit, evaluate and log one nested Optuna HPO trial.

            The candidate classifier is fitted on encoded Train data. Encoded
            Validation is supplied as the XGBoost evaluation set used by the
            configured early-stopping process.

            The trial returns Validation PR-AUC as the Optuna objective.
            Trial parameters, effective tree count, Validation metrics and
            runtime are logged to a nested MLflow run.

            Args:
                trial:
                    Optuna trial containing the candidate parameter choices.

            Returns:
                Validation PR-AUC for the fitted candidate classifier.
            """
            trial_started = time.perf_counter()
            trial_classifier = build_hpo_classifier(
                trial
            )

            with mlflow.start_run(
                run_name=(
                    f"hpo_trial_{trial.number:03d}"
                ),
                nested=True,
            ):
                trial_classifier.fit(
                    X_train_encoded,
                    y_train,
                    eval_set=[
                        (
                            X_validation_encoded,
                            y_validation,
                        )
                    ],
                    verbose=False,
                )

                validation_raw_probability = (
                    trial_classifier.predict_proba(
                        X_validation_encoded
                    )[:, 1]
                )
                validation_stage1_probability = (
                    apply_stage1_prior_correction(
                        validation_raw_probability
                    )
                )
                trial_metrics = evaluate_model(
                    y_validation,
                    validation_raw_probability,
                    validation_stage1_probability,
                )

                best_iteration = int(
                    trial_classifier.best_iteration
                )
                trial.set_user_attr(
                    "best_iteration",
                    best_iteration,
                )
                trial.set_user_attr(
                    "selected_n_estimators",
                    best_iteration + 1,
                )

                mlflow.log_params({
                    **trial.params,
                    "trial_number": trial.number,
                    "best_iteration": best_iteration,
                    "selected_n_estimators": (
                        best_iteration + 1
                    ),
                })
                mlflow.log_metrics({
                    "validation_pr_auc": (
                        trial_metrics["PR-AUC"]
                    ),
                    "validation_roc_auc": (
                        trial_metrics["ROC-AUC"]
                    ),
                    "validation_stage1_brier": (
                        trial_metrics["Corrected Brier"]
                    ),
                    "validation_stage1_log_loss": (
                        trial_metrics[
                            "Corrected Log Loss"
                        ]
                    ),
                    "trial_runtime_minutes": (
                        time.perf_counter()
                        - trial_started
                    )
                    / 60.0,
                })

                return trial_metrics["PR-AUC"]

        hpo_study = optuna.create_study(
            study_name=(
                f"rfc_xgb_{CONFIG.batch_process_id}"
            ),
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=CONFIG.random_seed
            ),
        )
        hpo_study.optimize(
            hpo_objective,
            n_trials=CONFIG.hpo_trial_count,
            gc_after_trial=True,
            show_progress_bar=True,
        )

        completed_trials = [
            trial
            for trial in hpo_study.trials
            if trial.state
            == optuna.trial.TrialState.COMPLETE
        ]
        if not completed_trials:
            raise RuntimeError(
                "HPO completed without a successful trial."
            )

        # Read the selected parameters and effective tree count from the
        # highest-valued completed Optuna trial.
        best_trial = hpo_study.best_trial
        selected_parameters = dict(best_trial.params)
        selected_n_estimators = (
            int(
                best_trial.user_attrs[
                    "best_iteration"
                ]
            )
            + 1
        )
        selected_parameters["n_estimators"] = (
            selected_n_estimators
        )

        # -------------------------------------------------------------------
        # Selected classifier
        # -------------------------------------------------------------------

        # Fit a new classifier on encoded Train using the selected HPO
        # parameters and effective tree count.
        selected_classifier = XGBClassifier(
            objective="binary:logistic",
            **selected_parameters,
            tree_method="hist",
            eval_metric="aucpr",
            random_state=CONFIG.random_seed,
            n_jobs=CONFIG.xgboost_jobs,
        )
        selected_classifier.fit(
            X_train_encoded,
            y_train,
            verbose=False,
        )

        selected_validation_raw = (
            selected_classifier.predict_proba(
                X_validation_encoded
            )[:, 1]
        )
        selected_validation_stage1 = (
            apply_stage1_prior_correction(
                selected_validation_raw
            )
        )
        selected_validation_metrics = evaluate_model(
            y_validation,
            selected_validation_raw,
            selected_validation_stage1,
        )
        selected_pipeline = Pipeline([
            (
                "preprocessor",
                hpo_preprocessor,
            ),
            (
                "classifier",
                selected_classifier,
            ),
        ])

        # -------------------------------------------------------------------
        # Selected classifier explanations
        # -------------------------------------------------------------------

        # Map encoded features to their originating features and calculate
        # XGBoost total gain at both levels.
        feature_mapping = build_encoded_feature_mapping(
            hpo_preprocessor
        )
        encoded_gain, business_gain = (
            calculate_total_gain(
                selected_classifier,
                feature_mapping,
            )
        )
        mlflow.log_table(
            encoded_gain,
            "explainability/encoded_total_gain.json",
        )
        mlflow.log_table(
            business_gain,
            "explainability/business_total_gain.json",
        )

        # Select up to CONFIG.shap_sample_rows encoded Validation rows without
        # replacement, then calculate mean absolute SHAP values.
        shap_rng = np.random.default_rng(
            CONFIG.random_seed
        )
        shap_row_count = min(
            CONFIG.shap_sample_rows,
            X_validation_encoded.shape[0],
        )
        shap_indices = np.sort(
            shap_rng.choice(
                X_validation_encoded.shape[0],
                size=shap_row_count,
                replace=False,
            )
        )
        X_shap = X_validation_encoded[shap_indices]

        shap_explainer = shap.TreeExplainer(
            selected_classifier
        )
        shap_values = np.asarray(
            shap_explainer.shap_values(
                X_shap
            )
        )
        # Log shap chrts
        encoded_feature_names = (feature_mapping["encoded_feature"].tolist())

        # SHAP beeswarm chart
        plt.figure()
        shap.summary_plot(
            shap_values,
            X_shap,
            feature_names=encoded_feature_names,
            max_display=CONFIG.shap_max_display,
            show=False,
        )
        beeswarm_figure = plt.gcf()
        mlflow.log_figure(
            beeswarm_figure,
            "explainability/shap_beeswarm.png",
        )
        plt.close(beeswarm_figure)

        # SHAP mean absolute importance chart
        plt.figure()
        shap.summary_plot(
            shap_values,
            X_shap,
            feature_names=encoded_feature_names,
            plot_type="bar",
            max_display=CONFIG.shap_max_display,
            show=False,
        )
        bar_figure = plt.gcf()
        mlflow.log_figure(
            bar_figure,
            "explainability/shap_mean_abs_bar.png",
        )
        plt.close(bar_figure)



        encoded_shap = feature_mapping.copy()
        encoded_shap["mean_abs_shap"] = np.mean(
            np.abs(shap_values),
            axis=0,
        )
        business_shap = (
            encoded_shap
            .groupby(
                "business_feature",
                as_index=False,
            )["mean_abs_shap"]
            .sum()
            .sort_values(
                "mean_abs_shap",
                ascending=False,
            )
            .reset_index(drop=True)
        )

        mlflow.log_table(
            encoded_shap,
            "explainability/"
            "encoded_mean_abs_shap.json",
        )
        mlflow.log_table(
            business_shap,
            "explainability/"
            "business_mean_abs_shap.json",
        )

        # -------------------------------------------------------------------
        # Probability-method selection
        # -------------------------------------------------------------------

        # Assign one group identifier to each Validation row and generate
        # out-of-fold Platt and isotonic probabilities.
        policy_groups = np.arange(
            len(y_validation)
        )
        platt_oof = np.full(
            len(y_validation),
            np.nan,
            dtype=np.float64,
        )
        isotonic_oof = np.full(
            len(y_validation),
            np.nan,
            dtype=np.float64,
        )
        grouped_cv = GroupKFold(
            n_splits=(
                CONFIG.calibration_grouped_folds
            )
        )

        for fit_index, assess_index in grouped_cv.split(
            selected_validation_stage1,
            y_validation,
            groups=policy_groups,
        ):
            platt_model = fit_platt(
                selected_validation_stage1[
                    fit_index
                ],
                y_validation[fit_index],
            )
            isotonic_model = fit_isotonic(
                selected_validation_stage1[
                    fit_index
                ],
                y_validation[fit_index],
            )

            platt_oof[assess_index] = (
                predict_calibrator(
                    platt_model,
                    "platt",
                    selected_validation_stage1[
                        assess_index
                    ],
                )
            )
            isotonic_oof[assess_index] = (
                predict_calibrator(
                    isotonic_model,
                    "isotonic",
                    selected_validation_stage1[
                        assess_index
                    ],
                )
            )

        # Compare Stage 1 probabilities with out-of-fold Platt and isotonic
        # probabilities using the configured ascending selection metrics.
        method_probabilities = {
            "stage1": selected_validation_stage1,
            "platt": platt_oof,
            "isotonic": isotonic_oof,
        }
        calibration_comparison = (
            pd.DataFrame([
                {
                    "method": method,
                    **calculate_calibration_metrics(
                        y_validation,
                        probabilities,
                    ),
                }
                for method, probabilities
                in method_probabilities.items()
            ])
            .sort_values(
                [
                    CONFIG.selection_primary_metric,
                    CONFIG.selection_tiebreak_metric,
                ],
                ascending=[True, True],
            )
            .reset_index(drop=True)
        )

        # Select the first method after sorting and, where required, fit that
        # calibrator on the complete Validation population.
        selected_probability_method = str(
            calibration_comparison.iloc[0][
                "method"
            ]
        )
        selected_calibrator = None

        if selected_probability_method == "platt":
            selected_calibrator = fit_platt(
                selected_validation_stage1,
                y_validation,
            )
        elif (
            selected_probability_method
            == "isotonic"
        ):
            selected_calibrator = fit_isotonic(
                selected_validation_stage1,
                y_validation,
            )

        mlflow.log_table(
            calibration_comparison,
            "calibration/"
            "validation_method_comparison.json",
        )

        # -------------------------------------------------------------------
        # Pre-Test model contract
        # -------------------------------------------------------------------

        # Record the selected model and probability configuration before Test
        # is collected.
        frozen_model_contract = {
            "selected_parameters": selected_parameters,
            "selected_n_estimators": (
                selected_n_estimators
            ),
            "raw_feature_count": len(
                SELECTED_FEATURES
            ),
            "encoded_feature_count": (
                encoded_feature_count
            ),
            "negative_sampling_rate": (
                NEGATIVE_SAMPLING_RATE
            ),
            "selected_probability_method": (
                selected_probability_method
            ),
            "stage2_required": (
                selected_probability_method
                != "stage1"
            ),
            "test_used_for_selection": False,
        }
        mlflow.log_dict(
            frozen_model_contract,
            "model_contract/pre_test_freeze.json",
        )

        # -------------------------------------------------------------------
        # Test collection and evaluation
        # -------------------------------------------------------------------

        # Collect Test after the selected contract has been recorded, then
        # generate raw, Stage 1 and final Test probabilities.
        X_test, y_test, test_collection_evidence = (
            collect_modelling_dataset(
                test_full_df,
                "Test",
                SELECTED_FEATURES,
                CONFIG.test_collection_batches,
            )
        )

        test_raw_probability = (
            selected_pipeline.predict_proba(
                X_test
            )[:, 1]
        )
        test_stage1_probability = (
            apply_stage1_prior_correction(
                test_raw_probability
            )
        )

        if (
            selected_probability_method
            == "stage1"
        ):
            test_final_probability = (
                test_stage1_probability
            )
        else:
            test_final_probability = (
                predict_calibrator(
                    selected_calibrator,
                    selected_probability_method,
                    test_stage1_probability,
                )
            )

        test_metrics = evaluate_model(
            y_test,
            test_raw_probability,
            test_final_probability,
        )

        mlflow.log_dict(
            test_collection_evidence,
            "runtime/test_collection.json",
        )
        mlflow.log_dict(
            test_metrics,
            "evaluation/test_metrics.json",
        )

        # -------------------------------------------------------------------
        # PyFunc packaging
        # -------------------------------------------------------------------

        # Package the selected pipeline, probability processing and feature
        # definitions in the RFC PyFunc model.
        pyfunc_model = RFCFinalPyFuncModel(
            pipeline=selected_pipeline,
            calibrator=selected_calibrator,
            probability_method=(
                selected_probability_method
            ),
            selected_features=SELECTED_FEATURES,
            numeric_features=(
                selected_numeric_columns
            ),
            binary_features=binary_columns,
            negative_sampling_rate=(
                NEGATIVE_SAMPLING_RATE
            ),
        )

        # Use the first 100 Validation rows as the model input example and
        # convert configured numeric features to float64.
        input_example = (
            X_validation.head(100).copy()
        )
        for column in selected_numeric_columns:
            input_example[column] = pd.to_numeric(
                input_example[column],
                errors="coerce",
            ).astype("float64")

        local_predictions = pyfunc_model.predict(
            None,
            input_example,
        )
        signature = infer_signature(
            input_example,
            local_predictions,
        )

        pip_requirements = [
            f"{package_name}=={package_version}"
            for package_name, package_version
            in EXPECTED_PACKAGE_VERSIONS.items()
        ]

        model_info = mlflow.pyfunc.log_model(
            name="rfc_final_prediction_pipeline",
            python_model=pyfunc_model,
            signature=signature,
            input_example=input_example,
            pip_requirements=pip_requirements,
        )

        # Reload the logged PyFunc model and compare its final probabilities
        # with the locally generated final probabilities.
        reloaded_model = mlflow.pyfunc.load_model(
            model_info.model_uri
        )
        reloaded_predictions = (
            reloaded_model.predict(
                input_example
            )
        )
        reload_max_error = float(
            np.max(
                np.abs(
                    reloaded_predictions[
                        "probability"
                    ].to_numpy()
                    - local_predictions[
                        "probability"
                    ].to_numpy()
                )
            )
        )
        if (
            not np.isfinite(reload_max_error)
            or reload_max_error >= 1e-12
        ):
            raise RuntimeError(
                "Reloaded PyFunc predictions differ from local "
                "predictions or are non-finite: "
                f"max error={reload_max_error}."
            )

        # -------------------------------------------------------------------
        # Final execution summary
        # -------------------------------------------------------------------

        final_summary = {
            "main_run_id": main_run_id,
            "final_model_uri": (
                model_info.model_uri
            ),
            "baseline_validation_pr_auc": (
                baseline_metrics["PR-AUC"]
            ),
            "hpo_best_validation_pr_auc": float(
                hpo_study.best_value
            ),
            "selected_validation_pr_auc": (
                selected_validation_metrics[
                    "PR-AUC"
                ]
            ),
            "selected_n_estimators": (
                selected_n_estimators
            ),
            "top_total_gain_feature": (
                business_gain.iloc[0][
                    "business_feature"
                ]
            ),
            "top_shap_feature": (
                business_shap.iloc[0][
                    "business_feature"
                ]
            ),
            "selected_probability_method": (
                selected_probability_method
            ),
            "stage2_required": (
                selected_probability_method
                != "stage1"
            ),
            "test_pr_auc": (
                test_metrics["PR-AUC"]
            ),
            "test_roc_auc": (
                test_metrics["ROC-AUC"]
            ),
            "test_corrected_brier": (
                test_metrics["Corrected Brier"]
            ),
            "test_corrected_log_loss": (
                test_metrics[
                    "Corrected Log Loss"
                ]
            ),
            "reload_max_probability_error": (
                reload_max_error
            ),
            "post_test_tuning_permitted": False,
            "execution_runtime_minutes": (
                time.perf_counter()
                - execution_started
            )
            / 60.0,
        }

        mlflow.log_dict(
            final_summary,
            "summary/final_training_summary.json",
        )

    return final_summary


FINAL_SUMMARY = run_rfc_training()

# Register the final validated PyFunc artifact, following the switcher release pattern.
registered_model_name = dbutils.widgets.get("registered_model_name").strip()
if not registered_model_name:
    raise ValueError("Set registered_model_name to the approved three-part Unity Catalog model name.")
registered_model_version = mlflow.register_model(
    model_uri=FINAL_SUMMARY["final_model_uri"],
    name=registered_model_name,
)
print(f"Registered model: {registered_model_version.name}, version: {registered_model_version.version}")

print("RFC production training checkpoint: PASS")
print(json.dumps(FINAL_SUMMARY, indent=2))

# COMMAND ----------

