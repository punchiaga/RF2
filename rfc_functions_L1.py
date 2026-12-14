# Databricks notebook source
"""RFC training configuration, model evaluation and MLflow inference utilities.

The functions preserve the existing RFC Stage 1 probability and metric logic.
"""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import NamedTuple
import gc
import json
import time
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import (average_precision_score, brier_score_loss,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score)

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
    "fairlearn": "0.13.0",
    "cloudpickle": "3.0.0"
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


# Workflow defaults and input validation
IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"


class RFCTrainingConfig(BaseModel):
    """Validated immutable configuration for one RFC training execution."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        validate_default=True,
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    batch_process_id: str = Field(
        default="20261119034822",
        pattern=r"^[A-Za-z0-9_]+$",
    )
    ml_catalog: str = Field(
        default="bdp4_prod_ml_build",
        pattern=f"^{IDENTIFIER}$",
    )
    ml_schema: str = Field(pattern=f"^{IDENTIFIER}$")
    table_prefix_name: str = Field(default="rfc", pattern=f"^{IDENTIFIER}$")
    registered_model_name: str = Field(
        pattern=rf"^{IDENTIFIER}\.{IDENTIFIER}\.hi_right_fit_cover_uncalibrated$"
    )
    mlflow_experiment: str = Field(
        default="/Users/nadeep.silva@bupa.com.au/RFC2026/rfc_round4_full_prod",
        pattern=r"^/[^/\r\n]+(/[^/\r\n]+)*$",
    )
    training_table_name: str = ""
    validation_table_name: str = ""
    test_table_name: str = ""
    manifest_table_name: str = ""

    random_seed: int = Field(default=42, ge=0, le=2**32 - 1)

    # Training population and DataFrame collection controls
    negative_sample_pct: float = Field(default=40.0, gt=0, le=100)
    train_collection_batches: int = Field(default=10, gt=0)
    validation_collection_batches: int = Field(default=10, gt=0)
    test_collection_batches: int = Field(default=10, gt=0)

    # Expected feature counts
    expected_raw_feature_count: int = Field(default=140, ge=140, le=140)

    # Baseline model settings
    baseline_n_estimators: int = Field(default=200, gt=0)
    baseline_max_depth: int = Field(default=4, gt=0)
    baseline_learning_rate: float = Field(default=0.05, gt=0, le=1)
    baseline_subsample: float = Field(default=0.8, gt=0, le=1)
    baseline_colsample_bytree: float = Field(default=0.8, gt=0, le=1)

    # Optuna HPO controls
    hpo_trial_count: int = Field(default=15, gt=0)
    hpo_early_stopping_rounds: int = Field(default=50, gt=0)
    xgboost_jobs: int = Field(default=16, gt=0)

    # Final-model explainability controls
    shap_sample_rows: int = Field(default=5000, gt=0)
    shap_max_display: int = Field(default=30, gt=0)

    @property
    def negative_sampling_rate(self) -> float:
        return self.negative_sample_pct / 100.0

    @property
    def table_prefix(self) -> str:
        """Return the batch-specific prefix used to construct RFC table names."""
        return (
            f"{self.ml_catalog}.{self.ml_schema}."
            f"{self.table_prefix_name}_training_{self.batch_process_id}"
        )

    def resolve_table(self, name: str, suffix: str) -> str:
        """Allow a short name in the configured schema or a qualified UC name."""
        import re

        if not name:
            return f"{self.table_prefix}_{suffix}"
        parts = name.split(".")
        if len(parts) not in (1, 3) or not all(re.fullmatch(IDENTIFIER, x) for x in parts):
            raise ValueError(f"Invalid RFC table name: {name!r}")
        return name if len(parts) == 3 else f"{self.ml_catalog}.{self.ml_schema}.{name}"

    @property
    def train_table(self) -> str:
        """Return the configured unique-policy Train table name."""
        return self.resolve_table(self.training_table_name, "train_unique_policy_v2")

    @property
    def validation_table(self) -> str:
        """Return the configured unique-policy Validation table name."""
        return self.resolve_table(self.validation_table_name, "validation_unique_policy_v2")

    @property
    def test_table(self) -> str:
        """Return the configured unique-policy Test table name."""
        return self.resolve_table(self.test_table_name, "test_unique_policy_v2")

    @property
    def manifest_table(self) -> str:
        """Return the configured unique-policy manifest table name."""
        return self.resolve_table(self.manifest_table_name, "unique_policy_manifest")


RFC_MODEL_NAME = "hi_right_fit_cover"


def load_rfc_model(widgets: Any) -> Any:
    """Resolve the base identity from both repository JSON files via BupaML."""
    from BupaML import BupaModel

    existing = widgets.getAll()
    if "ml_catalog" not in existing:
        widgets.text("ml_catalog", RFCTrainingConfig.model_fields["ml_catalog"].default)
    catalog = widgets.get("ml_catalog").strip()
    if not catalog:
        raise ValueError("ml_catalog must be set")
    location = existing.get("config_location", "../../config").strip()
    if existing.get("model_config_path") and "config_location" not in existing:
        path = Path(existing["model_config_path"])
        if path.name != RFC_MODEL_NAME + ".json" or path.parent.name != "models":
            raise ValueError("Set config_location to the directory containing metadata.json")
        location = str(path.parent.parent)
    if not location:
        raise ValueError("config_location cannot be blank")
    return BupaModel(config_location=location, model_name=RFC_MODEL_NAME, catalog=catalog)


def load_training_config(widgets: Any, model: Any) -> RFCTrainingConfig:
    """Allow input schema overrides while preserving the BupaML registry schema."""
    existing = widgets.getAll()
    catalog = widgets.get("ml_catalog").strip()
    base = f"{catalog}.{model.model_output_schema}.{RFC_MODEL_NAME}"
    if (model.model_name != RFC_MODEL_NAME or model.catalog != catalog
            or model.model_location != base):
        raise ValueError("BupaML identity or location conflicts with the RFC configuration")
    destination = f"{model.model_location}_uncalibrated"
    previous = existing.get("registered_model_name", "").strip()
    if previous and previous != destination:
        raise ValueError(f"Remove stale registered_model_name or set it to {destination}")
    train_args = model.model_extra_args["train"]
    # Legacy model_name widgets sometimes contain the data preparation prefix.
    legacy = existing.get("model_name", "").strip()
    prefix = "rfc" if legacy in ("", RFC_MODEL_NAME) else legacy
    values = {
        "ml_catalog": catalog,
        "ml_schema": existing.get("ml_schema", "").strip() or model.data_schema,
        "registered_model_name": destination,
        "table_prefix_name": existing.get("table_prefix_name", prefix),
    }
    for name, field in RFCTrainingConfig.model_fields.items():
        if name in values or name == "expected_raw_feature_count":
            continue
        if name not in existing:
            widgets.text(name, str(train_args.get(name, field.default)))
        raw = widgets.get(name).strip()
        try:
            values[name] = field.annotation(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {name}: expected {field.annotation.__name__}") from exc
    return RFCTrainingConfig(**values)


def configure_training_mlflow(config: RFCTrainingConfig) -> None:
    """Use Unity Catalog and explicit logging for the selected experiment."""
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(config.mlflow_experiment)
    mlflow.autolog(disable=True)


# Evaluation and inference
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


def apply_stage1_prior_correction(
    raw_probabilities: np.ndarray,
    negative_sampling_rate: float,
) -> np.ndarray:
    """Correct probabilities for RFC negative sampling.

    Parameters
    ----------
    raw_probabilities : np.ndarray
        Raw XGBoost positive-class probabilities.
    negative_sampling_rate : float
        Fraction of negative Train observations retained.

    Returns
    -------
    np.ndarray
        Stage 1 corrected probabilities.

    Notes
    -----
    Preserves the original RFC correction formula.
    """
    probabilities = np.asarray(raw_probabilities, dtype=np.float64)
    return (negative_sampling_rate * probabilities /
            (1.0 - probabilities + negative_sampling_rate * probabilities))

class RFCFinalPyFuncModel(mlflow.pyfunc.PythonModel):
    """MLflow PyFunc model implementing the RFC inference probability pipeline.

    The model packages the fitted preprocessing/model pipeline together with
    the feature definitions and probability-processing components required
    by predict().
    """

    def __init__(
        self,
        pipeline: Pipeline,
        selected_features: list[str],
        numeric_features: list[str],
        binary_features: list[str],
        negative_sampling_rate: float,
    ) -> None:
        """Initialise the RFC inference model.

        Args:
            pipeline:
                Fitted pipeline used to generate positive-class probabilities.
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

        The final probability equals the Stage 1 corrected probability.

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
            - probability: Stage 1 corrected probability.
        """
        prepared_input = self._prepare_inputs(model_input)

        raw_probability = self.pipeline.predict_proba(
            prepared_input
        )[:, 1]

        stage1_probability = apply_stage1_prior_correction(
            raw_probability, self.negative_sampling_rate
        )

        final_probability = stage1_probability

        return pd.DataFrame({
            "raw_probability": raw_probability,
            "stage1_probability": stage1_probability,
            "probability": final_probability,
        })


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


class Populations(NamedTuple):
    train: DataFrame
    validation: DataFrame
    test: DataFrame
    manifest: DataFrame
    tables: dict[str, str]


class FeatureGroups(NamedTuple):
    binary: list[str]
    categorical: list[str]
    numeric: list[str]


class DevelopmentData(NamedTuple):
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_validation: pd.DataFrame
    y_validation: np.ndarray
    evidence: dict


class Selection(NamedTuple):
    pipeline: Pipeline
    parameters: dict
    rounds: int
    best_score: float
    metrics: dict
    validation_encoded: Any


def load_populations(spark: Any, config: RFCTrainingConfig) -> Populations:
    tables = {
        "train": config.train_table,
        "validation": config.validation_table,
        "test": config.test_table,
        "manifest": config.manifest_table,
    }

    for dataset_name, table_name in tables.items():
        if not spark.catalog.tableExists(table_name):
            raise RuntimeError(f"Missing {dataset_name} table: {table_name}")


    # These persisted tables are the authoritative modelling populations.
    train_full_df = spark.table(config.train_table)
    validation_full_df = spark.table(config.validation_table)
    test_full_df = spark.table(config.test_table)

    # The manifest is the authoritative record of policy assignment, selected
    # observation date and policy-level target.
    manifest_df = spark.table(config.manifest_table)
    return Populations(train_full_df, validation_full_df, test_full_df, manifest_df, tables)


def validate_populations(data: Populations) -> dict:
    train_full_df, validation_full_df, test_full_df, manifest_df, _ = data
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
    return {
        "split_audit": SPLIT_AUDIT,
        "policy_overlap": OVERLAP_EVIDENCE,
        "manifest_reconciliation": MANIFEST_RECONCILIATION,
    }


RFC_EXCLUDE_COLUMNS = [
    "policy_id",
    "effective_dttm",
    "target",
    "target_first_event_date",
    "target_first_source",
    "days_from_snapshot_to_first_event",
    "policy_latest_coverchange_date",
    "policy_package_code_prev",
    "policy_package_code",
    "policy_package_cd",
    "policy_package_name_prev",
    "policy_package_name",
    "policy_package_dsc",
    "blr_first_login_date",
    "top3_lifetime_last_order_date",
    "blr_recent_event_date",
    "top1_lifetime_last_order_date",
    "top2_lifetime_last_order_date",
    "policy_date_paid_to",
    "policy_latest_coverchange_dtls",
    "policy_last_payment_date",
    "top1_24m_last_order_date",
    "top3_24m_last_order_date",
    "top2_24m_last_order_date",
    "policy_latest_call_date",
    "policy_is_hi_suspension_fh_start_date",
    "policy_is_hi_suspension_fh_end_date",
    "policy_future_org_id",
    "policy_future_org_name",
    "policy_future_org_discount_per",
    "policy_overseas_type",
    "policy_hosp_prod_desc",
    "policy_is_ancl_prod_desc",
    "policy_member_financial_status",
    "policy_portfolio_dsc",
    "policy_ambulance_product_id",
    "policy_ambulance_product_rank",
    "policy_fund_no",
    "state",
    "MEMBERSHIP_STATUS_SUSPENDED",
    "policy_ancillary_product_id",
    "policy_extras_product_id",
    "policy_hospital_product_id",
    "policy_national_pharmacy_product_id",
    "policy_pharmacy_product_id",
    "policy_future_org_from_date",
    "policy_future_org_to_date",
    "policy_ancillary_product_id_prev",
    "policy_hospital_product_id_prev",
    "policy_national_pharm_product_id_prev",
]


RFC_HIGH_CARDINALITY_COLUMNS = [
    "blr_recent_order_item",
    "policy_latest_call_app_tag",
    "top1_24m_order_item",
    "top1_lifetime_order_item",
    "top2_24m_order_item",
    "top2_lifetime_order_item",
    "top3_24m_order_item",
    "top3_lifetime_order_item",
]


RFC_NUMERIC_STRING_COLUMNS = [
    "policy_org_discount_per",
]


RFC_ADDITIONAL_BINARY_COLUMNS = [
    "Hosp_group_OverseasHospitalOnsale",
]


RFC_EXCLUDED_PRODUCT_ID_COLUMNS = [
    "policy_national_pharmacy_product_id",
    "policy_pharmacy_product_id",
]


RFC_RAW_DATE_COLUMNS = [
    "policy_org_from_date",
    "policy_org_to_date",
]


SELECTED_FEATURES = [
    "policy_premium_paid_cy_q3",
    "policy_premium_paid_cy",
    "policy_premium_paid_cy_q2",
    "policy_latest_coverchange_days_since",
    "mybupa_login_cnt_12_month",
    "policy_family_type",
    "ieo_decile_2021",
    "irsad_decile_2021",
    "policy_premium_paid_cy_q1",
    "adult_age_min",
    "policy_annual_base_rate_amt",
    "TENURE_DAYS",
    "policy_hospital_product_rank",
    "web_cnt_12_month",
    "policy_extras_product_rank",
    "policy_premium_paid_py_q4",
    "TENURE_MONTHS",
    "call_cover_review_cnt_12_month",
    "without_contributor_adult_age_min",
    "female_adult_age_min",
    "ier_decile_2021",
    "policy_is_hosp_prod_excess_amt",
    "policy_org_discount_per",
    "without_contributor_adult_age_max",
    "policy_is_hosp_prod_rank",
    "policy_premium_paid_py",
    "policy_org_days_til_end",
    "web_cnt_1_month",
    "policy_is_scheduled_payment",
    "female_adult_age_max",
    "call_customer_service_cnt_12_month",
    "policy_anc_avg_outofpocket_per_claim_24_month",
    "policy_max_prev_anc_benefit_24_month",
    "mybupa_login_cnt_9_month",
    "policy_is_ancl_prod_rank",
    "avg_age",
    "adult_age_max",
    "policy_total_prev_anc_outofpocket_24_month",
    "policy_blua_oda_claim_limit_cy",
    "blr_lifetime_tenure_days_max",
    "male_adult_age_min",
    "child_age_max",
    "policy_total_talk_time_per_call_12m",
    "male_adult_age_max",
    "min_age",
    "policy_min_prev_hos_benefit_36_month",
    "policy_anc_avg_outofpocket_per_claim_12_month",
    "person_location_state",
    "policy_total_prev_anc_outofpocket_6_month",
    "policy_latest_payment_method",
    "policy_min_prev_anc_outofpocket_24_month",
    "policy_is_hosp_prod_market_seg",
    "policy_total_prev_anc_outofpocket_12_month",
    "policy_lifestage_sub_segment",
    "policy_total_prev_hos_days_60_month",
    "policy_is_ancl_prod_market_seg",
    "policy_anc_outofpocket_to_spend_ratio_6_month",
    "policy_org_sub_type",
    "child_age_min",
    "policy_call_leg_talk_time_other_12m",
    "policy_is_hosp_prod_off_sale",
    "Ancl_group_RetailAncillaryOffsale",
    "policy_is_mbr_type_cvr_type",
    "retail_visit_cnt_12_month",
    "policy_anc_outofpocket_to_benefit_ratio_24_month",
    "policy_min_prev_med_benefit_24_month",
    "blr_lifetime_tenure_days_sum",
    "mybupa_login_cnt_1_month",
    "policy_count_of_dependents_over_18",
    "policy_call_leg_talk_time_customer_service_12m",
    "policy_lifestage_segment",
    "policy_anc_outofpocket_to_spend_ratio_24_month",
    "months_to_end_of_fy",
    "web_cnt_3_month",
    "policy_payment_arrangement",
    "days_to_min_lhc_person_expiry_date",
    "policy_anc_outofpocket_to_benefit_ratio_12_month",
    "irsd_decile_2021",
    "policy_total_prev_hos_days_36_month",
    "policy_avg_prev_hos_days_60_month",
    "blr_lifetime_tenure_days_avg",
    "policy_med_outofpocket_to_benefit_ratio_36_month",
    "policy_min_prev_med_benefit_12_month",
    "days_to_max_lhc_person_expiry_date",
    "policy_count_of_persons_covered",
    "months_to_rate_rise",
    "policy_call_leg_talk_time_customer_service_6m",
    "policy_avg_prev_med_outofpocket_36_month",
    "policy_total_prev_hos_days_12_month",
    "policy_avg_prev_med_service_60_month",
    "policy_anc_outofpocket_to_spend_ratio_12_month",
    "policy_min_prev_hos_benefit_12_month",
    "policy_avg_prev_anc_outofpocket_24_month",
    "policy_total_prev_med_outofpocket_24_month",
    "policy_fund_number",
    "sales_channel_name",
    "call_cover_review_cnt_6_month",
    "web_cnt_6_month",
    "policy_hos_avg_days_per_claim_6_month",
    "mybupa_login_cnt_6_month",
    "policy_cover_type",
    "policy_call_leg_talk_time_customer_service_3m",
    "call_cover_review_cnt_1_month",
    "policy_total_prev_hos_days_24_month",
    "policy_call_leg_count_other_12m",
    "Hosp_group_CorporateHospitalOffsale",
    "policy_is_ddd_in_past_3_months",
    "policy_med_outofpocket_to_spend_ratio_6_month",
    "policy_is_hosp_prod_tier",
    "policy_max_prev_hos_days_60_month",
    "policy_family_type_code",
    "policy_is_ancl_prod_off_sale",
    "policy_lifestage_segment_group",
    "policy_med_outofpocket_to_benefit_ratio_12_month",
    "policy_is_hosp_prod_copay",
    "call_cover_review_cnt_3_month",
    "avg_lhc_person",
    "policy_call_leg_talk_time_customer_service_1m",
    "messaging_cnt_12_month",
    "policy_max_prev_hos_days_36_month",
    "policy_call_leg_talk_time_other_3m",
    "policy_avg_prev_med_outofpocket_12_month",
    "policy_latest_coverchange_1yr",
    "female_adult_cnt",
    "policy_max_prev_med_outofpocket_12_month",
    "policy_is_ancl_prod_srv_sel",
    "policy_total_talk_time_per_call_1m",
    "policy_call_leg_hold_time_other_6m",
    "policy_count_of_dependents",
    "policy_total_prev_med_episodes_12_month",
    "policy_org_retention_offer",
    "policy_max_prev_hos_days_12_month",
    "blr_lifetime_tenure_days_min",
    "min_lhc_person",
    "policy_avg_prev_anc_outofpocket_12_month",
    "policy_latest_coverchange_6mths",
    "policy_total_legs_12m",
    "Ancl_group_RetailAncillaryOnsale",
    "call_retention_cnt_12_month",
    "policy_total_calls_12m",
]


def resolve_features(train_full_df: DataFrame, config: RFCTrainingConfig) -> FeatureGroups:
    """Derive feature groups from Train only and enforce the ordered RFC contract."""
    schema_types = {
        field.name: field.dataType
        for field in train_full_df.schema.fields
    }


    # ---------------------------------------------------------------------------
    # Selected feature validation
    # ---------------------------------------------------------------------------

    if len(SELECTED_FEATURES) != config.expected_raw_feature_count:
        raise ValueError(
            f"Expected {config.expected_raw_feature_count} selected features, "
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
    return FeatureGroups(binary_columns, selected_categorical_columns, selected_numeric_columns)


def sample_train(train_full_df: DataFrame, config: RFCTrainingConfig) -> tuple[DataFrame, dict]:
    """Retain all positives and select the configured count of negatives deterministically."""
    train_positive_df = train_full_df.filter(F.col("target") == 1)
    train_negative_df = train_full_df.filter(F.col("target") == 0)

    full_positive_count = train_positive_df.count()
    full_negative_count = train_negative_df.count()

    # Calculate the number of negative observations required by the configured
    # negative sampling rate.
    required_negative_count = int(
        round(full_negative_count * config.negative_sampling_rate)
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
                F.lit(config.random_seed),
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
        "negative_sample_pct": config.negative_sample_pct,
        "negative_sampling_rate": config.negative_sampling_rate,
        "full_positive_count": full_positive_count,
        "full_negative_count": full_negative_count,
        "training_positive_count": training_target_counts[1],
        "training_negative_count": training_target_counts[0],
        "training_row_count": sum(training_target_counts.values()),
    }


    print("Training population validation: PASS")
    print(json.dumps(SAMPLING_EVIDENCE, indent=2))
    return training_population_df, SAMPLING_EVIDENCE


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


class RFCTrainer:
    """Run-scoped operations using the same validated inputs for all three splits."""

    def __init__(self, config: RFCTrainingConfig, features: FeatureGroups):
        self.config = config
        self.features = features

    def correct(self, raw: np.ndarray) -> np.ndarray:
        return apply_stage1_prior_correction(raw, self.config.negative_sampling_rate)

    def prepare_rfc_features(self, dataset_df: DataFrame) -> DataFrame:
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

        for column in self.features.binary:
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

    def build_preprocessor(self) -> ColumnTransformer:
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
                    self.features.categorical,
                ),
                (
                    "numeric",
                    "passthrough",
                    self.features.numeric,
                ),
            ],
            remainder="drop",
            sparse_threshold=0.3,
        )

    def prepare_pandas_batch(
        self,
        dataset_df: DataFrame,
        feature_columns: Sequence[str],
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Convert one prepared Spark batch to Pandas features and NumPy labels.

        The existing RFC Spark-level feature conversions are applied before the
        requested features and target are selected.

        Spark DecimalType columns in the selected data are cast to double before
        conversion to Pandas. Columns included in self.features.numeric are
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
        prepared_df = self.prepare_rfc_features(dataset_df).select(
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
        for column in self.features.numeric:
            if column in X_batch.columns:
                X_batch[column] = pd.to_numeric(
                    X_batch[column],
                    errors="coerce",
                ).astype(np.float32)

        return X_batch, y_batch


    def collect_modelling_dataset(
        self,
        dataset_df: DataFrame,
        dataset_name: str,
        feature_columns: Sequence[str],
        batch_count: int,
    ) -> tuple[pd.DataFrame, np.ndarray, dict[str, float]]:
        """Collect one complete Spark modelling dataset in policy-based batches.

        Rows are assigned to collection batches by applying xxhash64 to policy_id
        and self.config.random_seed, then applying positive modulo using batch_count.
        Each batch is converted independently through self.prepare_pandas_batch().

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
                    F.lit(self.config.random_seed),
                ),
                F.lit(batch_count),
            ),
        )

        feature_parts: list[pd.DataFrame] = []
        label_parts: list[np.ndarray] = []

        for batch_id in range(batch_count):
            X_part, y_part = self.prepare_pandas_batch(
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

    def build_baseline_pipeline(self) -> Pipeline:
        """Build the unfitted baseline preprocessing and XGBoost pipeline.

        The pipeline applies the configured RFC preprocessor followed by an
        XGBClassifier using the baseline model parameters stored in self.config.

        Returns:
            Unfitted sklearn Pipeline containing the RFC preprocessor and
            baseline XGBoost classifier.
        """
        return Pipeline([
            (
                "preprocessor",
                self.build_preprocessor(),
            ),
            (
                "classifier",
                XGBClassifier(
                    objective="binary:logistic",
                    n_estimators=self.config.baseline_n_estimators,
                    max_depth=self.config.baseline_max_depth,
                    learning_rate=self.config.baseline_learning_rate,
                    subsample=self.config.baseline_subsample,
                    colsample_bytree=self.config.baseline_colsample_bytree,
                    tree_method="hist",
                    eval_metric="aucpr",
                    random_state=self.config.random_seed,
                    n_jobs=self.config.xgboost_jobs,
                ),
            ),
        ])


    # ---------------------------------------------------------------------------
    # HPO model
    # ---------------------------------------------------------------------------

    def build_hpo_classifier(
        self,
        trial: optuna.Trial,
    ) -> XGBClassifier:
        """Build one unfitted XGBoost classifier from an Optuna trial.

        The Optuna trial selects values from the search ranges defined below.
        Remaining XGBoost settings are fixed directly or obtained from self.config.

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
            early_stopping_rounds=self.config.hpo_early_stopping_rounds,
            random_state=self.config.random_seed,
            n_jobs=self.config.xgboost_jobs,
        )

    def build_encoded_feature_mapping(
        self,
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
        if len(fitted_encoder.categories_) != len(self.features.categorical):
            raise RuntimeError(
                "Fitted categorical encoder feature count does not match "
                "the selected categorical feature list."
            )

        business_feature_names: list[str] = []

        for feature_name, categories in zip(
            self.features.categorical,
            fitted_encoder.categories_,
        ):
            business_feature_names.extend(
                [feature_name] * len(categories)
            )

        business_feature_names.extend(
            self.features.numeric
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

    def collect_development(self, training_population_df, validation_full_df) -> DevelopmentData:
        X_train, y_train, TRAIN_COLLECTION_EVIDENCE = (
            self.collect_modelling_dataset(
                training_population_df,
                "Train",
                SELECTED_FEATURES,
                self.config.train_collection_batches,
            )
        )

        # Collect the complete persisted Validation population using the configured
        # Validation batch count and the same selected feature list.
        X_validation, y_validation, VALIDATION_COLLECTION_EVIDENCE = (
            self.collect_modelling_dataset(
                validation_full_df,
                "Validation",
                SELECTED_FEATURES,
                self.config.validation_collection_batches,
            )
        )


        print("Train and Validation collection: PASS")
        print(json.dumps(TRAIN_COLLECTION_EVIDENCE, indent=2))
        print(json.dumps(VALIDATION_COLLECTION_EVIDENCE, indent=2))
        return DevelopmentData(
            X_train, y_train, X_validation, y_validation,
            {"train": TRAIN_COLLECTION_EVIDENCE, "validation": VALIDATION_COLLECTION_EVIDENCE},
        )

    def log_lineage(self, tables, audit, sampling, collection, versions) -> None:
        mlflow.set_tags({
            "business_model": "Right Fit Cover propensity",
            "run_role": "production_training_and_packaging",
            "test_used_for_selection": "false",
            "post_test_tuning_permitted": "false",
        })

        mlflow.log_dict(
            self.config.model_dump(),
            "configuration/training_configuration.json",
        )
        mlflow.log_dict(
            versions,
            "environment/package_versions.json",
        )
        mlflow.log_dict(
            tables,
            "lineage/source_tables.json",
        )
        for name, evidence in audit.items():
            mlflow.log_dict(evidence, f"lineage/{name}.json")
        mlflow.log_dict(sampling, "lineage/training_sampling.json")
        mlflow.log_dict(collection, "runtime/development_collection.json")
        mlflow.log_dict(
            {
                "selected_features": SELECTED_FEATURES,
                "categorical_features": (
                    self.features.categorical
                ),
                "numeric_features": self.features.numeric,
            },
            "feature_contract/selected_features.json",
        )

    def fit_baseline(self, dev: DevelopmentData) -> dict:
        X_train, y_train, X_validation, y_validation, _ = dev
        baseline_started = time.perf_counter()
        baseline_pipeline = self.build_baseline_pipeline()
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
            self.correct(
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
        return baseline_metrics

    def tune_and_refit(self, dev: DevelopmentData) -> Selection:
        """Optimize Validation average precision and refit with the winning tree count."""
        X_train, y_train, X_validation, y_validation, _ = dev
        hpo_preprocessor = self.build_preprocessor()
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
            trial_classifier = self.build_hpo_classifier(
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
                    self.correct(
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
                f"rfc_xgb_{self.config.batch_process_id}"
            ),
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=self.config.random_seed
            ),
        )
        hpo_study.optimize(
            hpo_objective,
            n_trials=self.config.hpo_trial_count,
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
            random_state=self.config.random_seed,
            n_jobs=self.config.xgboost_jobs,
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
            self.correct(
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
        return Selection(
            selected_pipeline, selected_parameters, selected_n_estimators,
            float(hpo_study.best_value), selected_validation_metrics, X_validation_encoded,
        )

    def explain(self, selected: Selection) -> tuple[str, str]:
        hpo_preprocessor = selected.pipeline.named_steps["preprocessor"]
        selected_classifier = selected.pipeline.named_steps["classifier"]
        X_validation_encoded = selected.validation_encoded
        feature_mapping = self.build_encoded_feature_mapping(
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

        # Select up to self.config.shap_sample_rows encoded Validation rows without
        # replacement, then calculate mean absolute SHAP values.
        shap_rng = np.random.default_rng(
            self.config.random_seed
        )
        shap_row_count = min(
            self.config.shap_sample_rows,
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
            max_display=self.config.shap_max_display,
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
            max_display=self.config.shap_max_display,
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
        return business_gain.iloc[0]["business_feature"], business_shap.iloc[0]["business_feature"]

    def freeze_contract(self, selected: Selection) -> None:
        selected_parameters = selected.parameters
        selected_n_estimators = selected.rounds
        encoded_feature_count = int(selected.validation_encoded.shape[1])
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
                self.config.negative_sampling_rate
            ),
            "selected_probability_method": "stage1",
            "stage2_required": False,
            "test_used_for_selection": False,
        }
        mlflow.log_dict(
            frozen_model_contract,
            "model_contract/pre_test_freeze.json",
        )

    def evaluate_test(self, selected_pipeline: Pipeline, test_full_df: DataFrame) -> dict:
        X_test, y_test, test_collection_evidence = (
            self.collect_modelling_dataset(
                test_full_df,
                "Test",
                SELECTED_FEATURES,
                self.config.test_collection_batches,
            )
        )

        test_raw_probability = (
            selected_pipeline.predict_proba(
                X_test
            )[:, 1]
        )
        test_stage1_probability = (
            self.correct(
                test_raw_probability
            )
        )

        test_final_probability = test_stage1_probability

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
        return test_metrics

    def package_and_verify(self, selected_pipeline: Pipeline, X_validation: pd.DataFrame):
        pyfunc_model = RFCFinalPyFuncModel(
            pipeline=selected_pipeline,
            selected_features=SELECTED_FEATURES,
            numeric_features=(
                self.features.numeric
            ),
            binary_features=self.features.binary,
            negative_sampling_rate=(
                self.config.negative_sampling_rate
            ),
        )

        # Use the first 100 Validation rows as the model input example and
        # convert configured numeric features to float64.
        input_example = (
            X_validation.head(100).copy()
        )
        for column in self.features.numeric:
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
        return model_info.model_uri, reload_max_error


def training_summary(
    main_run_id, execution_started, baseline_metrics, selected, top_features,
    test_metrics, model_uri, reload_max_error,
) -> dict:
    final_summary = {
        "main_run_id": main_run_id,
        "final_model_uri": (
            model_uri
        ),
        "baseline_validation_pr_auc": (
            baseline_metrics["PR-AUC"]
        ),
        "hpo_best_validation_pr_auc": float(
            selected.best_score
        ),
        "selected_validation_pr_auc": (
            selected.metrics[
                "PR-AUC"
            ]
        ),
        "selected_n_estimators": (
            selected.rounds
        ),
        "top_total_gain_feature": (
            top_features[0]
        ),
        "top_shap_feature": (
            top_features[1]
        ),
        "selected_probability_method": "stage1",
        "stage2_required": False,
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
    return final_summary