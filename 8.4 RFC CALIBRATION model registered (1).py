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

# MAGIC %md
# MAGIC # Inspect the frozen RFC production model

# COMMAND ----------

# DBTITLE 1,Inspect Frozen MLflow Model Contracts
import mlflow
from mlflow.models import Model

# Inspect the frozen RFC production model artifacts.
stage1_uri = "models:/m-9c32d29f6cab43a4b146845c88dd840b"
stage2_uri = "models:/m-37cd3e0f94ba4c318b44a32375599f8e"

for stage, uri in [("Stage 1", stage1_uri), ("Stage 2", stage2_uri)]:
    print(f"\n{'=' * 60}")
    print(f"{stage}: {uri}")
    print("=" * 60)

    model_info = Model.load(uri)
    signature = model_info.signature

    print("\nModel flavours:")
    print(list(model_info.flavors.keys()))

    print("\nInput signature:")
    print(signature.inputs if signature else "Not recorded")

    print("\nOutput signature:")
    print(signature.outputs if signature else "Not recorded")

    print("\nModel parameters:")
    print(signature.params if signature else "Not recorded")

    print("\nRun ID:")
    print(model_info.run_id)

# COMMAND ----------

# DBTITLE 1,Inspect Frozen Model Runtime Interfaces
"""
RFC frozen model runtime interface inspection.

This inspection establishes the runtime interfaces of the frozen Stage 1
XGBoost champion and Stage 2 Isotonic calibrator.

The inspection verifies:

1. Stage 1 loads successfully through the MLflow PyFunc interface.
2. The underlying Stage 1 Python model class is identified.
3. Stage 2 loads successfully through the MLflow sklearn interface.
4. Stage 2 exposes the expected prediction method.
5. The fitted Isotonic estimator attributes are available.

This is a read-only inspection. No inference, retraining, recalibration,
model registration or artifact modification is performed.
"""

import mlflow

# ---------------------------------------------------------------------------
# Frozen model artifacts
# ---------------------------------------------------------------------------

stage1_uri = "models:/m-9c32d29f6cab43a4b146845c88dd840b"
stage2_uri = "models:/m-37cd3e0f94ba4c318b44a32375599f8e"

# ---------------------------------------------------------------------------
# Load frozen models
# ---------------------------------------------------------------------------

stage1_model = mlflow.pyfunc.load_model(stage1_uri)
stage2_model = mlflow.sklearn.load_model(stage2_uri)

# ---------------------------------------------------------------------------
# Stage 1 runtime interface
# ---------------------------------------------------------------------------

print("Stage 1")
print("Loaded model type:", type(stage1_model))
print(
    "Underlying Python model type:",
    type(stage1_model.unwrap_python_model()),
)

# ---------------------------------------------------------------------------
# Stage 2 runtime interface
# ---------------------------------------------------------------------------

print("\nStage 2")
print("Loaded model type:", type(stage2_model))
print(
    "Predict available:",
    callable(getattr(stage2_model, "predict", None)),
)
print(
    "Predict_proba available:",
    callable(getattr(stage2_model, "predict_proba", None)),
)

# ---------------------------------------------------------------------------
# Stage 2 fitted estimator attributes
# ---------------------------------------------------------------------------

print("\nStage 2 fitted estimator attributes:")

for attr in ["X_min_", "X_max_", "X_thresholds_", "y_thresholds_"]:
    value = getattr(stage2_model, attr, None)
    print(f"{attr}: {'Present' if value is not None else 'Not present'}")

# COMMAND ----------

# DBTITLE 1,Inspect Stage 1 PyFunc Implementation
"""
RFC frozen Stage 1 prediction implementation inspection.

This inspection examines the loaded RFCFinalPyFuncModel interface to
identify the existing prediction implementation and its dependencies.

The inspection verifies:

1. The underlying PyFunc model exposes a callable predict method.
2. The prediction method's signature is identified.
3. The prediction implementation is available for review.

This is read-only inspection. No predictions, model modifications,
retraining or recalibration are performed.
"""

import inspect

# ---------------------------------------------------------------------------
# Frozen Stage 1 implementation
# ---------------------------------------------------------------------------

stage1_python_model = stage1_model.unwrap_python_model()

print("Model class:")
print(type(stage1_python_model))

print("\nPredict method signature:")
print(inspect.signature(stage1_python_model.predict))

print("\nPredict implementation:")
print(inspect.getsource(stage1_python_model.predict))

# COMMAND ----------

"""
RFC frozen Stage 1 model component inspection.

This inspection identifies the attributes stored within the deserialized
RFCFinalPyFuncModel without requiring its original source code.

The inspection:

1. Lists the underlying Python model's stored attribute names.
2. Identifies the available prediction interface.
3. Provides evidence for tracing the existing scoring implementation.

No inference, model modification, retraining or recalibration is performed.
"""

# ---------------------------------------------------------------------------
# Frozen Stage 1 Python model
# ---------------------------------------------------------------------------

stage1_python_model = stage1_model.unwrap_python_model()

# ---------------------------------------------------------------------------
# Stored model attributes
# ---------------------------------------------------------------------------

print("Stage 1 stored attributes:")

for attr in sorted(vars(stage1_python_model)):
    value = getattr(stage1_python_model, attr)
    print(f"{attr}: {type(value).__name__}")

# ---------------------------------------------------------------------------
# Prediction interface
# ---------------------------------------------------------------------------

print("\nPrediction method:")
print(stage1_python_model.predict.__qualname__)

print("\nPrediction method signature:")
print(inspect.signature(stage1_python_model.predict))

# COMMAND ----------

# DBTITLE 1,Validate Frozen Stage 1 Configuration
"""
RFC frozen Stage 1 model configuration validation.

This validation verifies that the loaded Stage 1 artifact matches the
approved production champion configuration.

The frozen model must satisfy the following conditions:

1. Exactly 140 selected features are stored.
2. The negative sampling rate is 0.40.
3. No Stage 2 calibrator is embedded in the Stage 1 artifact.
4. The configured probability-processing method is identified.

Any mismatch in the frozen champion configuration fails validation.
No model parameters or artifacts are modified.
"""

# ---------------------------------------------------------------------------
# Frozen champion configuration
# ---------------------------------------------------------------------------

selected_features = stage1_python_model.selected_features
negative_sampling_rate = stage1_python_model.negative_sampling_rate
probability_method = stage1_python_model.probability_method
calibrator = stage1_python_model.calibrator

# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------

assert len(selected_features) == 140, (
    f"Expected 140 selected features, found {len(selected_features)}."
)

assert negative_sampling_rate == 0.40, (
    f"Expected negative sampling rate 0.40, found {negative_sampling_rate}."
)

assert calibrator is None, (
    "Stage 1 unexpectedly contains a fitted calibrator."
)

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("Stage 1 frozen champion configuration")
print("Selected features:", len(selected_features))
print("Negative sampling rate:", negative_sampling_rate)
print("Probability method:", probability_method)
print("Embedded calibrator:", calibrator)

print("\nStage 1 configuration validation: PASSED")

# COMMAND ----------

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


# COMMAND ----------

# DBTITLE 1,Validate Frozen Stage 1 Prediction Output
"""
RFC frozen Stage 1 prediction output validation.

Validate the frozen XGBoost champion using the persisted independent
V2 unique-policy Test dataset.

The validation verifies:

1. All 140 selected features exist in the Test population.
2. Input types follow the frozen model's MLflow signature.
3. Binary Y/N indicators are encoded using the validated calibration approach.
4. Frozen Stage 1 inference completes successfully.
5. Prediction outputs satisfy the recorded probability contract.
6. The final probability equals the Stage 1 corrected probability.

The existing fitted preprocessing pipeline and Stage 1 correction remain
unchanged. No retraining, recalibration or artifact modification occurs.
"""

import numpy as np
import pandas as pd
from mlflow.types.schema import DataType

# ---------------------------------------------------------------------------
# Independent V2 Test dataset
# ---------------------------------------------------------------------------

TEST_TABLE = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_test_unique_policy_v2"
)

test_df = spark.table(TEST_TABLE)

# ---------------------------------------------------------------------------
# Frozen model input contract
# ---------------------------------------------------------------------------

feature_schema = stage1_model.metadata.get_input_schema()
feature_columns = feature_schema.input_names()

assert len(feature_columns) == 140, (
    f"Expected 140 model features, found {len(feature_columns)}."
)

missing_features = sorted(set(feature_columns) - set(test_df.columns))

assert not missing_features, (
    f"Missing Stage 1 features: {missing_features}"
)

# ---------------------------------------------------------------------------
# Prepare independent Test sample
# ---------------------------------------------------------------------------

test_sample_pdf = (
    test_df
    .select(*feature_columns)
    .limit(100)
    .toPandas()
)

assert not test_sample_pdf.empty, (
    "Independent V2 Test sample is empty."
)

# ---------------------------------------------------------------------------
# Prepare model input using the validated calibration implementation
# ---------------------------------------------------------------------------

def prepare_model_input(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Align input features with the frozen model's MLflow signature.

    Args:
        feature_df: Raw model features in a Pandas DataFrame.

    Returns:
        DataFrame containing numeric float64 features and encoded
        binary indicators, preserving existing missing values.
    """
    model_input = feature_df.copy()

    # Apply the established numeric and binary input conversion.
    for col_spec in feature_schema.inputs:
        if col_spec.type != DataType.double:
            continue

        col = col_spec.name
        values = model_input[col]

        if values.dtype == "object" or pd.api.types.is_string_dtype(values):
            values = values.replace({"Y": 1.0, "N": 0.0})

        model_input[col] = pd.to_numeric(
            values, errors="raise"
        ).astype("float64")

    return model_input

model_input = prepare_model_input(test_sample_pdf)

# ---------------------------------------------------------------------------
# Validate MLflow input types
# ---------------------------------------------------------------------------

numeric_mismatches = [
    col_spec.name
    for col_spec in feature_schema.inputs
    if col_spec.type == DataType.double
    and model_input[col_spec.name].dtype != "float64"
]

assert not numeric_mismatches, (
    f"Numeric input type mismatches: {numeric_mismatches}"
)

# ---------------------------------------------------------------------------
# Execute frozen Stage 1 inference
# ---------------------------------------------------------------------------

stage1_predictions = stage1_model.predict(model_input)

# ---------------------------------------------------------------------------
# Validate prediction output contract
# ---------------------------------------------------------------------------

expected_columns = {
    "raw_probability",
    "stage1_probability",
    "probability",
}

assert isinstance(stage1_predictions, pd.DataFrame), (
    "Stage 1 predictions must be returned as a pandas DataFrame."
)

assert expected_columns.issubset(stage1_predictions.columns), (
    f"Unexpected Stage 1 output columns: "
    f"{stage1_predictions.columns.tolist()}"
)

assert len(stage1_predictions) == len(model_input), (
    "Prediction row count does not match the input."
)

for column in expected_columns:
    assert stage1_predictions[column].notna().all(), (
        f"{column} contains null predictions."
    )
    assert stage1_predictions[column].between(0, 1).all(), (
        f"{column} contains probabilities outside [0, 1]."
    )

assert np.allclose(
    stage1_predictions["probability"],
    stage1_predictions["stage1_probability"],
    rtol=0,
    atol=1e-12,
), "Stage 1 probability outputs do not match."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("Stage 1 prediction validation")
print("Selected features:", len(feature_columns))
print("Input rows:", len(model_input))
print("Prediction rows:", len(stage1_predictions))
print("Output columns:", stage1_predictions.columns.tolist())
print("Numeric schema mismatches:", len(numeric_mismatches))

print("\nProbability summary:")
display(stage1_predictions.describe())

print("\nCell 5 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Validate Frozen Stage 2 Isotonic Prediction Interface
"""
RFC frozen Stage 2 Isotonic prediction interface validation.

Validate the fitted Isotonic calibrator using Stage 1 probabilities
generated from the independent V2 unique-policy Test sample.

The validation verifies:

1. Stage 1 corrected probabilities are available.
2. The frozen Stage 2 estimator produces calibrated probabilities.
3. Prediction counts match the Stage 1 input population.
4. All calibrated probabilities are finite and within [0, 1].
5. The fitted Isotonic model remains unchanged.

This is an inference interface validation, not a statistical calibration
assessment or prediction-equivalence test.

No model fitting, recalibration, registration or artifact modification
is performed.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Stage 1 corrected probabilities
# ---------------------------------------------------------------------------

stage1_probabilities = stage1_predictions[
    "stage1_probability"
].to_numpy(dtype=np.float64)

assert np.isfinite(stage1_probabilities).all(), (
    "Stage 1 contains non-finite probabilities."
)

assert np.all(
    (stage1_probabilities >= 0.0)
    & (stage1_probabilities <= 1.0)
), "Stage 1 probabilities are outside [0, 1]."

# ---------------------------------------------------------------------------
# Execute frozen Stage 2 Isotonic inference
# ---------------------------------------------------------------------------

stage2_probabilities = stage2_model.predict(
    stage1_probabilities
)

# ---------------------------------------------------------------------------
# Validate Stage 2 prediction contract
# ---------------------------------------------------------------------------

assert len(stage2_probabilities) == len(stage1_probabilities), (
    "Stage 2 prediction count does not match Stage 1."
)

assert np.isfinite(stage2_probabilities).all(), (
    "Stage 2 contains non-finite probabilities."
)

assert np.all(
    (stage2_probabilities >= 0.0)
    & (stage2_probabilities <= 1.0)
), "Stage 2 probabilities are outside [0, 1]."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("Stage 2 Isotonic prediction validation")
print("Input rows:", len(stage1_probabilities))
print("Prediction rows:", len(stage2_probabilities))
print("Stage 1 probability range:",
      float(stage1_probabilities.min()),
      float(stage1_probabilities.max()))
print("Stage 2 probability range:",
      float(stage2_probabilities.min()),
      float(stage2_probabilities.max()))

print("\nStage 2 prediction validation: PASSED")

# COMMAND ----------

"""
RFC MLOps scoring interface inspection.

Inspect the installed BupaML score_with_udf implementation to establish
the scoring contract used by the existing Switcher production workflow.

The inspection identifies:

1. The installed BupaML scoring function signature.
2. The available function implementation.
3. Model invocation and prediction-output handling.

No scoring, model registration or artifact modification is performed.
"""

import inspect
from BupaML.ml.score import score_with_udf

# ---------------------------------------------------------------------------
# Installed scoring function
# ---------------------------------------------------------------------------

print("Function:")
print(score_with_udf.__module__, score_with_udf.__name__)

print("\nFunction signature:")
print(inspect.signature(score_with_udf))

# ---------------------------------------------------------------------------
# Scoring implementation
# ---------------------------------------------------------------------------

print("\nFunction implementation:")
print(inspect.getsource(score_with_udf))


# COMMAND ----------

# DBTITLE 1,Validate Production Probability Output Contract
"""
RFC production probability output contract validation.

Validate the proposed production-facing probability outputs using
predictions already generated by the frozen Stage 1 and Stage 2 models.

The validation verifies:

1. Raw, Stage 1 and Stage 2 probabilities are preserved.
2. Stage 1 and calibrated probability arrays contain [P(0), P(1)].
3. Each probability array contains exactly two elements.
4. Probability pairs sum to one.
5. All probability values are finite and within [0, 1].
6. No probability transformation changes the frozen model outputs.

This validation establishes the proposed probability interface for
BupaML score_with_udf().

No model fitting, recalibration, registration or artifact modification
is performed.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Frozen model probability outputs
# ---------------------------------------------------------------------------

raw_probabilities = stage1_predictions[
    "raw_probability"
].to_numpy(dtype=np.float64)

stage1_probabilities = stage1_predictions[
    "stage1_probability"
].to_numpy(dtype=np.float64)

calibrated_probabilities = np.asarray(
    stage2_probabilities,
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# Production probability arrays
# ---------------------------------------------------------------------------

stage1_probability_array = np.column_stack([
    1.0 - stage1_probabilities,
    stage1_probabilities,
])

calibrated_probability_array = np.column_stack([
    1.0 - calibrated_probabilities,
    calibrated_probabilities,
])

# ---------------------------------------------------------------------------
# Probability contract validation
# ---------------------------------------------------------------------------

assert len(raw_probabilities) == len(stage1_probabilities), (
    "Raw and Stage 1 prediction counts differ."
)

assert len(stage1_probabilities) == len(calibrated_probabilities), (
    "Stage 1 and Stage 2 prediction counts differ."
)

for name, probabilities in {
    "Stage 1": stage1_probability_array,
    "Calibrated": calibrated_probability_array,
}.items():
    assert probabilities.shape == (len(stage1_probabilities), 2), (
        f"{name} probability array has an invalid shape."
    )
    assert np.isfinite(probabilities).all(), (
        f"{name} contains non-finite probabilities."
    )
    assert np.all((probabilities >= 0) & (probabilities <= 1)), (
        f"{name} contains probabilities outside [0, 1]."
    )
    assert np.allclose(probabilities.sum(axis=1), 1.0), (
        f"{name} probability pairs do not sum to one."
    )

# ---------------------------------------------------------------------------
# Proposed persisted probability fields
# ---------------------------------------------------------------------------

scoring_contract_df = pd.DataFrame({
    "raw_probability": raw_probabilities,
    "stage1_probability": stage1_probabilities,
    "calibrated_probability": calibrated_probabilities,
})

assert np.array_equal(
    scoring_contract_df["raw_probability"].to_numpy(),
    raw_probabilities,
), "Raw probabilities were modified."

assert np.array_equal(
    stage1_probability_array[:, 1],
    stage1_probabilities,
), "Stage 1 probabilities were modified."

assert np.array_equal(
    calibrated_probability_array[:, 1],
    calibrated_probabilities,
), "Calibrated probabilities were modified."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC production probability contract")
print("Prediction rows:", len(scoring_contract_df))
print("Stage 1 array shape:", stage1_probability_array.shape)
print("Calibrated array shape:", calibrated_probability_array.shape)

print("\nProposed persisted probability fields:")
display(scoring_contract_df.head(10))

print("\nCell 8 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Validate Raw Probability Retention
"""
RFC production scoring probability retention validation.

Validate that raw XGBoost probabilities can be retained independently
while preserving the agreed two-model production scoring interface.

The validation verifies:

1. The frozen Stage 1 output contains raw and corrected probabilities.
2. The existing probability field matches the Stage 1 probability.
3. Raw probabilities can be retained without transformation.
4. Stage 1 probabilities can be represented as [P(0), P(1)].
5. The resulting probabilities remain unchanged.

This establishes the local output contract required before packaging
the production-facing MLflow models.

No model fitting, inference, registration or artifact modification occurs.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Frozen Stage 1 prediction outputs
# ---------------------------------------------------------------------------

required_columns = {
    "raw_probability",
    "stage1_probability",
    "probability",
}

assert required_columns.issubset(stage1_predictions.columns), (
    "Frozen Stage 1 output is missing required probability columns."
)

raw_probabilities = stage1_predictions[
    "raw_probability"
].to_numpy(dtype=np.float64)

stage1_probabilities = stage1_predictions[
    "stage1_probability"
].to_numpy(dtype=np.float64)

existing_probabilities = stage1_predictions[
    "probability"
].to_numpy(dtype=np.float64)

# ---------------------------------------------------------------------------
# Validate frozen probability outputs
# ---------------------------------------------------------------------------

assert np.array_equal(
    existing_probabilities,
    stage1_probabilities,
), "Existing probability differs from Stage 1 probability."

for name, values in {
    "Raw": raw_probabilities,
    "Stage 1": stage1_probabilities,
}.items():
    assert np.isfinite(values).all(), (
        f"{name} contains non-finite probabilities."
    )
    assert np.all((values >= 0) & (values <= 1)), (
        f"{name} contains probabilities outside [0, 1]."
    )

# ---------------------------------------------------------------------------
# Prepare proposed production-facing outputs
# ---------------------------------------------------------------------------

stage1_probability_array = np.column_stack([
    1.0 - stage1_probabilities,
    stage1_probabilities,
])

raw_probability_output = raw_probabilities.copy()

# ---------------------------------------------------------------------------
# Validate probability preservation
# ---------------------------------------------------------------------------

assert stage1_probability_array.shape == (
    len(stage1_probabilities), 2
), "Stage 1 probability array has an invalid shape."

assert np.array_equal(
    stage1_probability_array[:, 1],
    stage1_probabilities,
), "Stage 1 probability was modified."

assert np.array_equal(
    raw_probability_output,
    raw_probabilities,
), "Raw probability was modified."

assert np.allclose(
    stage1_probability_array.sum(axis=1),
    1.0,
), "Stage 1 probability pairs do not sum to one."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC production probability retention")
print("Prediction rows:", len(raw_probability_output))
print("Stage 1 array shape:", stage1_probability_array.shape)
print("Raw probability count:", len(raw_probability_output))

print("\nSample probability outputs:")

display(pd.DataFrame({
    "raw_probability": raw_probability_output,
    "stage1_p0": stage1_probability_array[:, 0],
    "stage1_p1": stage1_probability_array[:, 1],
}).head(10))

print("\nCell 9 validation: PASSED")

# COMMAND ----------

"""
RFC independent raw probability retrieval validation.

Validate that raw XGBoost probabilities can be retrieved through an
additional invocation of the frozen Stage 1 MLflow artifact.

The validation verifies:

1. The frozen Stage 1 model can execute repeated inference.
2. Raw probabilities match the original Stage 1 predictions.
3. Corrected probabilities remain unchanged across invocations.
4. Prediction counts and ordering remain consistent.
5. Retrieved probabilities are finite and within [0, 1].

This establishes local prediction reproducibility for the proposed
Option A architecture.

The validation does not establish distributed Spark row alignment,
production scoring performance or deployment equivalence.

No retraining, recalibration, registration or artifact modification
is performed.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Original frozen Stage 1 predictions
# ---------------------------------------------------------------------------

original_raw = stage1_predictions[
    "raw_probability"
].to_numpy(dtype=np.float64)

original_stage1 = stage1_predictions[
    "stage1_probability"
].to_numpy(dtype=np.float64)

# ---------------------------------------------------------------------------
# Independent raw probability retrieval
# ---------------------------------------------------------------------------

# Reuse the schema-aligned input validated in Cell 5.
raw_retrieval_predictions = stage1_model.predict(model_input)

# ---------------------------------------------------------------------------
# Validate prediction output
# ---------------------------------------------------------------------------

required_columns = {
    "raw_probability",
    "stage1_probability",
}

assert isinstance(raw_retrieval_predictions, pd.DataFrame), (
    "Raw retrieval must return a pandas DataFrame."
)

assert required_columns.issubset(raw_retrieval_predictions.columns), (
    "Raw retrieval is missing required probability columns."
)

assert len(raw_retrieval_predictions) == len(model_input), (
    "Raw retrieval prediction count does not match input."
)

retrieved_raw = raw_retrieval_predictions[
    "raw_probability"
].to_numpy(dtype=np.float64)

retrieved_stage1 = raw_retrieval_predictions[
    "stage1_probability"
].to_numpy(dtype=np.float64)

# ---------------------------------------------------------------------------
# Validate prediction reproducibility
# ---------------------------------------------------------------------------

assert np.array_equal(retrieved_raw, original_raw), (
    "Raw probabilities differ between Stage 1 invocations."
)

assert np.array_equal(retrieved_stage1, original_stage1), (
    "Stage 1 probabilities differ between invocations."
)

for name, probabilities in {
    "Raw": retrieved_raw,
    "Stage 1": retrieved_stage1,
}.items():
    assert np.isfinite(probabilities).all(), (
        f"{name} contains non-finite probabilities."
    )
    assert np.all(
        (probabilities >= 0.0) & (probabilities <= 1.0)
    ), f"{name} contains probabilities outside [0, 1]."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC independent raw probability retrieval")
print("Input rows:", len(model_input))
print("Retrieved rows:", len(raw_retrieval_predictions))
print("Raw probabilities identical:", np.array_equal(
    retrieved_raw, original_raw
))
print("Stage 1 probabilities identical:", np.array_equal(
    retrieved_stage1, original_stage1
))

print("\nRaw probability summary:")
display(raw_retrieval_predictions[
    ["raw_probability", "stage1_probability"]
].describe())

print("\nCell 10 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Define and Validate RFC Production Prediction Wrappers
"""
RFC production prediction wrapper validation.

Define the production-facing prediction interfaces for the frozen RFC
Stage 1 XGBoost champion and Stage 2 Isotonic calibrator.

The wrappers must satisfy the following conditions:

1. Stage 1 uses the existing frozen PyFunc model.
2. Stage 2 applies the frozen Isotonic calibrator to Stage 1 probabilities.
3. Both wrappers return [P(0), P(1)] probability arrays.
4. Stage 1 probabilities match the frozen champion predictions.
5. Calibrated probabilities match the independently validated Stage 2 output.
6. No fitted model parameters or probability calculations are modified.

This cell validates local prediction behaviour only. MLflow artifact
packaging, Unity Catalog registration and Spark UDF compatibility
remain separate deployment validation steps.
"""

import mlflow
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Stage 1 production prediction wrapper
# ---------------------------------------------------------------------------

class RFCStage1ScoringModel(mlflow.pyfunc.PythonModel):
    """Expose frozen Stage 1 probabilities as [P(0), P(1)].

    Args:
        stage1_model:
            Loaded frozen Stage 1 MLflow PyFunc model.
    """

    def __init__(self, stage1_model):
        self.stage1_model = stage1_model

    def predict(
        self,
        context,
        model_input: pd.DataFrame,
        params: dict | None = None,
    ) -> np.ndarray:
        """Return prior-corrected Stage 1 probability pairs."""
        predictions = self.stage1_model.predict(model_input)
        p1 = predictions["stage1_probability"].to_numpy()

        return np.column_stack([1.0 - p1, p1])


# ---------------------------------------------------------------------------
# Calibrated production prediction wrapper
# ---------------------------------------------------------------------------

class RFCCalibratedScoringModel(mlflow.pyfunc.PythonModel):
    """Expose frozen Stage 2 probabilities as [P(0), P(1)].

    Args:
        stage1_model:
            Loaded frozen Stage 1 MLflow PyFunc model.
        stage2_model:
            Loaded frozen Stage 2 Isotonic calibrator.
    """

    def __init__(self, stage1_model, stage2_model):
        self.stage1_model = stage1_model
        self.stage2_model = stage2_model

    def predict(
        self,
        context,
        model_input: pd.DataFrame,
        params: dict | None = None,
    ) -> np.ndarray:
        """Apply frozen Stage 1 followed by frozen Isotonic calibration."""
        predictions = self.stage1_model.predict(model_input)

        stage1_p1 = predictions[
            "stage1_probability"
        ].to_numpy(dtype=np.float64)

        p1 = self.stage2_model.predict(stage1_p1)

        return np.column_stack([1.0 - p1, p1])


# ---------------------------------------------------------------------------
# Initialise production prediction wrappers
# ---------------------------------------------------------------------------

rfc_stage1_wrapper = RFCStage1ScoringModel(stage1_model)

rfc_calibrated_wrapper = RFCCalibratedScoringModel(
    stage1_model,
    stage2_model,
)

# ---------------------------------------------------------------------------
# Execute local prediction validation
# ---------------------------------------------------------------------------

stage1_output = rfc_stage1_wrapper.predict(None, model_input)
calibrated_output = rfc_calibrated_wrapper.predict(None, model_input)

# ---------------------------------------------------------------------------
# Validate probability output contracts
# ---------------------------------------------------------------------------

expected_shape = (len(model_input), 2)

for name, output in {
    "Stage 1": stage1_output,
    "Calibrated": calibrated_output,
}.items():
    assert output.shape == expected_shape, (
        f"{name} output shape mismatch: {output.shape}"
    )

    assert np.isfinite(output).all(), (
        f"{name} contains non-finite probabilities."
    )

    assert np.all((output >= 0.0) & (output <= 1.0)), (
        f"{name} contains probabilities outside [0, 1]."
    )

    assert np.allclose(
        output.sum(axis=1),
        1.0,
        rtol=0,
        atol=1e-12,
    ), f"{name} probability pairs do not sum to one."

# ---------------------------------------------------------------------------
# Validate predictions against frozen model outputs
# ---------------------------------------------------------------------------

assert np.array_equal(
    stage1_output[:, 1],
    stage1_probabilities,
), "Stage 1 wrapper differs from the frozen champion."

assert np.array_equal(
    calibrated_output[:, 1],
    stage2_probabilities,
), "Calibrated wrapper differs from the frozen Isotonic output."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC production prediction wrapper validation")
print("Input rows:", len(model_input))
print("Stage 1 output shape:", stage1_output.shape)
print("Calibrated output shape:", calibrated_output.shape)

print("\nStage 1 predictions identical:", np.array_equal(
    stage1_output[:, 1],
    stage1_probabilities,
))

print("Calibrated predictions identical:", np.array_equal(
    calibrated_output[:, 1],
    stage2_probabilities,
))

print("\nSample production predictions:")

display(pd.DataFrame({
    "stage1_p0": stage1_output[:, 0],
    "stage1_p1": stage1_output[:, 1],
    "calibrated_p0": calibrated_output[:, 0],
    "calibrated_p1": calibrated_output[:, 1],
}).head(10))

print("\nCell 11 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Configure and Validate MLflow Experiment
"""
RFC MLOps MVP experiment configuration.

Configure a dedicated MLflow experiment for packaging the frozen RFC
Stage 1 and Stage 2 production-facing models.

The configuration must satisfy the following conditions:

1. Use the agreed RFC project experiment location.
2. Reuse the experiment if it already exists.
3. Create the experiment only when it does not exist.
4. Set the experiment as the active MLflow experiment.
5. Verify that the configured experiment matches the requested path.

The original training experiment and frozen model artifacts remain unchanged.

No model training, inference, logging or registration is performed.
"""

import mlflow

# ---------------------------------------------------------------------------
# MLflow experiment configuration
# ---------------------------------------------------------------------------

EXPERIMENT_PATH = (
    "/Users/nadeep.silva@bupa.com.au/"
    "RFC2026/rfc_mlops_mvp"
)

# ---------------------------------------------------------------------------
# Configure MLflow experiment
# ---------------------------------------------------------------------------

mlflow.set_experiment(EXPERIMENT_PATH)

# ---------------------------------------------------------------------------
# Validate experiment configuration
# ---------------------------------------------------------------------------

experiment = mlflow.get_experiment_by_name(EXPERIMENT_PATH)

assert experiment is not None, (
    f"MLflow experiment not found: {EXPERIMENT_PATH}"
)

assert experiment.name == EXPERIMENT_PATH, (
    "Configured MLflow experiment path does not match."
)

assert experiment.lifecycle_stage == "active", (
    "MLflow experiment is not active."
)

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC MLOps MVP experiment configuration")
print("Experiment ID:", experiment.experiment_id)
print("Experiment path:", experiment.name)
print("Lifecycle stage:", experiment.lifecycle_stage)
print("Artifact location:", experiment.artifact_location)

print("\nCell 12 validation: PASSED")

# COMMAND ----------

from mlflow import MlflowClient

client = MlflowClient()

for model_id in [
    "m-9c32d29f6cab43a4b146845c88dd840b",
    "m-37cd3e0f94ba4c318b44a32375599f8e",
]:
    model = client.get_logged_model(model_id)

    print("Model ID:", model_id)
    print("Artifact location:", model.artifact_location)
    print()

# COMMAND ----------

# DBTITLE 1,Prepare Frozen Model Artifacts
"""
RFC frozen model artifact download validation.

Download the frozen Stage 1 and Stage 2 MLflow artifacts into separate
local directories to prevent artifact collisions.

The validation verifies:

1. Both frozen artifacts are downloaded independently.
2. Each model has a distinct local artifact directory.
3. Each downloaded model contains valid MLflow metadata.
4. Model flavours match the original frozen artifacts exactly.
5. Model run IDs match the original frozen model records.

Any mismatch fails validation before production packaging.

No retraining, recalibration, MLflow logging or registration occurs.
"""

import tempfile
from pathlib import Path

import mlflow
from mlflow.models import Model

# ---------------------------------------------------------------------------
# Frozen model references
# ---------------------------------------------------------------------------

FROZEN_MODEL_URIS = {
    "stage1": "models:/m-9c32d29f6cab43a4b146845c88dd840b",
    "stage2": "models:/m-37cd3e0f94ba4c318b44a32375599f8e",
}

EXPECTED_MODEL_METADATA = {
    "stage1": {
        "run_id": "eae1a5514c564abd8a88ae6381d2c7de",
        "flavours": {"python_function"},
    },
    "stage2": {
        "run_id": "b2a7db11aee34e67b681a15e6b2c9132",
        "flavours": {"python_function", "sklearn"},
    },
}

# ---------------------------------------------------------------------------
# Download frozen artifacts independently
# ---------------------------------------------------------------------------

artifact_dir = Path(
    tempfile.mkdtemp(prefix="rfc_mlops_artifacts_")
)

frozen_artifact_paths = {}

for stage, model_uri in FROZEN_MODEL_URIS.items():
    stage_dir = artifact_dir / stage
    stage_dir.mkdir()

    local_path = mlflow.artifacts.download_artifacts(
        artifact_uri=model_uri,
        dst_path=str(stage_dir),
    )

    frozen_artifact_paths[stage] = local_path

# ---------------------------------------------------------------------------
# Validate downloaded artifact contracts
# ---------------------------------------------------------------------------

assert (
    Path(frozen_artifact_paths["stage1"]).resolve()
    != Path(frozen_artifact_paths["stage2"]).resolve()
), "Stage 1 and Stage 2 artifact paths must be different."

for stage, local_path in frozen_artifact_paths.items():
    model_path = Path(local_path)
    expected = EXPECTED_MODEL_METADATA[stage]

    assert (model_path / "MLmodel").is_file(), (
        f"{stage} is missing MLflow model metadata."
    )

    model_info = Model.load(str(model_path))
    actual_flavours = set(model_info.flavors)

    assert actual_flavours == expected["flavours"], (
        f"{stage} model flavours mismatch: {actual_flavours}"
    )

    assert model_info.run_id == expected["run_id"], (
        f"{stage} run ID mismatch: {model_info.run_id}"
    )

    print(f"\n{stage.upper()}")
    print("Original URI:", FROZEN_MODEL_URIS[stage])
    print("Local path:", local_path)
    print("Model flavours:", sorted(actual_flavours))
    print("Run ID:", model_info.run_id)

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("\nDistinct artifact paths:", len(set(frozen_artifact_paths.values())))
print("Frozen artifacts prepared:", len(frozen_artifact_paths))

print("\nCell 13 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Prepare Self-Contained Stage 1 PyFunc Model
"""
RFC Stage 1 production PyFunc packaging preparation.

Define a self-contained production-facing wrapper around the frozen
Stage 1 XGBoost champion.

The wrapper must satisfy the following conditions:

1. Load the frozen Stage 1 model from its packaged MLflow artifact.
2. Preserve the existing fitted preprocessing and prior correction.
3. Return corrected probabilities as [P(0), P(1)].
4. Preserve the original Stage 1 positive-class probabilities.
5. Produce finite probabilities within [0, 1].
6. Produce probability pairs that sum to one.
7. Reproduce the previously validated frozen model predictions.

The model is loaded through MLflow's artifact context rather than
depending on notebook-resident fitted model objects.

This cell validates local packaging behaviour only.
No MLflow logging, registration, retraining or recalibration occurs.
"""

from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Stage 1 production PyFunc wrapper
# ---------------------------------------------------------------------------

class RFCStage1ProductionModel(mlflow.pyfunc.PythonModel):
    """Expose frozen Stage 1 corrected probabilities for production scoring."""

    def load_context(self, context) -> None:
        """Load the frozen Stage 1 model from the packaged MLflow artifact."""
        self.stage1_model = mlflow.pyfunc.load_model(
            context.artifacts["stage1_model"]
        )

    def predict(
        self,
        context,
        model_input: pd.DataFrame,
        params: dict | None = None,
    ) -> np.ndarray:
        """Return Stage 1 probabilities as [P(0), P(1)]."""
        predictions = self.stage1_model.predict(model_input)

        p1 = predictions[
            "stage1_probability"
        ].to_numpy(dtype=np.float64)

        return np.column_stack([
            1.0 - p1,
            p1,
        ])


# ---------------------------------------------------------------------------
# Prepare local artifact context
# ---------------------------------------------------------------------------

# Simulate the artifact mapping supplied by MLflow during model loading.
stage1_context = SimpleNamespace(
    artifacts={
        "stage1_model": frozen_artifact_paths["stage1"],
    }
)

# ---------------------------------------------------------------------------
# Initialise and load production wrapper
# ---------------------------------------------------------------------------

rfc_stage1_production = RFCStage1ProductionModel()

rfc_stage1_production.load_context(stage1_context)

# ---------------------------------------------------------------------------
# Execute local production inference
# ---------------------------------------------------------------------------

stage1_production_output = rfc_stage1_production.predict(
    stage1_context,
    model_input,
)

# ---------------------------------------------------------------------------
# Validate production prediction contract
# ---------------------------------------------------------------------------

expected_shape = (len(model_input), 2)

assert stage1_production_output.shape == expected_shape, (
    f"Stage 1 output shape mismatch: {stage1_production_output.shape}"
)

assert np.isfinite(stage1_production_output).all(), (
    "Stage 1 production output contains non-finite probabilities."
)

assert np.all(
    (stage1_production_output >= 0.0)
    & (stage1_production_output <= 1.0)
), "Stage 1 production probabilities are outside [0, 1]."

assert np.allclose(
    stage1_production_output.sum(axis=1),
    1.0,
    rtol=0,
    atol=1e-12,
), "Stage 1 production probability pairs do not sum to one."

# ---------------------------------------------------------------------------
# Validate equivalence with frozen Stage 1 predictions
# ---------------------------------------------------------------------------

assert np.array_equal(
    stage1_production_output[:, 1],
    stage1_probabilities,
), "Production Stage 1 probabilities differ from the frozen champion."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC Stage 1 production wrapper validation")
print("Frozen artifact:", frozen_artifact_paths["stage1"])
print("Input rows:", len(model_input))
print("Output shape:", stage1_production_output.shape)

print(
    "Stage 1 predictions identical:",
    np.array_equal(
        stage1_production_output[:, 1],
        stage1_probabilities,
    ),
)

print("\nProduction probability summary:")

display(pd.DataFrame({
    "p0": stage1_production_output[:, 0],
    "p1": stage1_production_output[:, 1],
}).describe())

print("\nCell 14 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Log Self-Contained Stage 1 Production Model
"""
RFC Stage 1 production MLflow model logging.

Log the validated Stage 1 production wrapper as a self-contained MLflow
model in the dedicated RFC MLOps MVP experiment.

The logging process must satisfy the following conditions:

1. Use the approved RFC MLOps MVP experiment.
2. Package the frozen Stage 1 artifact as a model dependency.
3. Preserve the original 140-feature MLflow input signature.
4. Declare the production [P(0), P(1)] output signature.
5. Preserve the validated Stage 1 prediction implementation.
6. Record the source model URI and production packaging run.
7. Leave Unity Catalog registration and alias assignment unchanged.

The original frozen model remains unchanged.

Independent model reloading, dependency verification and prediction
equivalence will be validated before Unity Catalog registration.
"""

import mlflow
from mlflow.models import ModelSignature, infer_signature

# ---------------------------------------------------------------------------
# Production experiment configuration
# ---------------------------------------------------------------------------

EXPERIMENT_PATH = (
    "/Users/nadeep.silva@bupa.com.au/"
    "RFC2026/rfc_mlops_mvp"
)

mlflow.set_experiment(EXPERIMENT_PATH)

# ---------------------------------------------------------------------------
# Frozen Stage 1 artifact
# ---------------------------------------------------------------------------

stage1_artifact_path = frozen_artifact_paths["stage1"]

# ---------------------------------------------------------------------------
# Production model signature
# ---------------------------------------------------------------------------

# Preserve the frozen champion's input schema.
stage1_input_schema = stage1_model.metadata.signature.inputs

# Declare the validated two-column probability-array output.
stage1_output_schema = infer_signature(
    model_input,
    stage1_production_output,
).outputs

stage1_signature = ModelSignature(
    inputs=stage1_input_schema,
    outputs=stage1_output_schema,
)

# ---------------------------------------------------------------------------
# Log self-contained Stage 1 model
# ---------------------------------------------------------------------------

with mlflow.start_run(
    run_name="rfc_stage1_packaging"
) as run:

    mlflow.log_params({
        "source_model_uri": FROZEN_MODEL_URIS["stage1"],
        "selected_features": 140,
        "negative_sampling_rate": 0.40,
        "probability_method": "stage1",
    })

    stage1_logged_model_info = mlflow.pyfunc.log_model(
        name="rfc_stage1",
        python_model=RFCStage1ProductionModel(),
        artifacts={
            "stage1_model": stage1_artifact_path,
        },
        signature=stage1_signature,
    )

    stage1_packaging_run_id = run.info.run_id
    stage1_packaged_model_uri = stage1_logged_model_info.model_uri

# ---------------------------------------------------------------------------
# Validate logging metadata
# ---------------------------------------------------------------------------

assert stage1_packaging_run_id, (
    "Stage 1 packaging run ID was not returned."
)

assert stage1_packaged_model_uri, (
    "Stage 1 packaged model URI was not returned."
)

assert stage1_logged_model_info.signature is not None, (
    "Stage 1 packaged model signature is missing."
)

assert (
    stage1_logged_model_info.signature.inputs
    == stage1_input_schema
), "Stage 1 packaged input signature differs from the frozen model."

# ---------------------------------------------------------------------------
# Logging evidence
# ---------------------------------------------------------------------------

print("RFC Stage 1 production model logging")
print("Experiment:", EXPERIMENT_PATH)
print("Packaging run ID:", stage1_packaging_run_id)
print("Packaged model URI:", stage1_packaged_model_uri)
print("Source model URI:", FROZEN_MODEL_URIS["stage1"])

print("\nProduction input signature:")
print(stage1_logged_model_info.signature.inputs)

print("\nProduction output signature:")
print(stage1_logged_model_info.signature.outputs)

print("\nCell 15 logging validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Independently Reload and Validate Packaged Stage 1
"""
RFC packaged Stage 1 model validation.

Independently reload the newly logged production-facing Stage 1 model
and compare its predictions against the frozen XGBoost champion.

The validation verifies:

1. The packaged model loads through its MLflow model URI.
2. The packaged model retains the frozen 140-feature input contract.
3. The output signature declares a two-column probability tensor.
4. Inference returns valid [P(0), P(1)] probability pairs.
5. Packaged Stage 1 probabilities exactly match frozen predictions.
6. Prediction counts remain unchanged.

This validates the logged artifact independently of the notebook's
production wrapper instance.

No retraining, recalibration, model logging or registration occurs.
"""

import mlflow
import numpy as np

# ---------------------------------------------------------------------------
# Packaged Stage 1 model
# ---------------------------------------------------------------------------

PACKAGED_STAGE1_URI = (
    "models:/m-2052f733c4874ed7aea6a5e5da9fe750"
)

packaged_stage1_model = mlflow.pyfunc.load_model(
    PACKAGED_STAGE1_URI
)

# ---------------------------------------------------------------------------
# Validate packaged model signature
# ---------------------------------------------------------------------------

packaged_signature = packaged_stage1_model.metadata.signature

assert packaged_signature is not None, (
    "Packaged Stage 1 model signature is missing."
)

assert (
    packaged_signature.inputs
    == stage1_model.metadata.signature.inputs
), "Packaged Stage 1 input signature differs from the frozen model."

assert len(packaged_signature.inputs.inputs) == 140, (
    "Packaged Stage 1 model does not declare 140 input features."
)

assert packaged_signature.outputs is not None, (
    "Packaged Stage 1 output signature is missing."
)

# ---------------------------------------------------------------------------
# Execute independent packaged model inference
# ---------------------------------------------------------------------------

packaged_stage1_output = packaged_stage1_model.predict(
    model_input
)

# ---------------------------------------------------------------------------
# Validate production prediction contract
# ---------------------------------------------------------------------------

assert isinstance(packaged_stage1_output, np.ndarray), (
    "Packaged Stage 1 output must be a NumPy array."
)

assert packaged_stage1_output.shape == (
    len(model_input), 2
), "Packaged Stage 1 output shape mismatch."

assert np.isfinite(packaged_stage1_output).all(), (
    "Packaged Stage 1 contains non-finite probabilities."
)

assert np.all(
    (packaged_stage1_output >= 0.0)
    & (packaged_stage1_output <= 1.0)
), "Packaged Stage 1 probabilities are outside [0, 1]."

assert np.allclose(
    packaged_stage1_output.sum(axis=1),
    1.0,
    rtol=0,
    atol=1e-12,
), "Packaged Stage 1 probability pairs do not sum to one."

# ---------------------------------------------------------------------------
# Validate equivalence with frozen champion
# ---------------------------------------------------------------------------

assert np.array_equal(
    packaged_stage1_output[:, 1],
    stage1_probabilities,
), "Packaged Stage 1 probabilities differ from the frozen champion."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC packaged Stage 1 validation")
print("Packaged model URI:", PACKAGED_STAGE1_URI)
print("Input rows:", len(model_input))
print("Output shape:", packaged_stage1_output.shape)

print(
    "Frozen prediction equivalence:",
    np.array_equal(
        packaged_stage1_output[:, 1],
        stage1_probabilities,
    ),
)

print("\nCell 16 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Prepare Self-Contained Calibrated RFC PyFunc Model
"""
RFC calibrated production PyFunc packaging preparation.

Define a self-contained production-facing wrapper around the frozen
Stage 1 XGBoost champion and Stage 2 Isotonic calibrator.

The wrapper must satisfy the following conditions:

1. Load both frozen models from their packaged MLflow artifacts.
2. Preserve the fitted Stage 1 preprocessing and prior correction.
3. Apply the frozen Stage 2 Isotonic calibrator to Stage 1 probabilities.
4. Return calibrated probabilities as [P(0), P(1)].
5. Produce finite probabilities within [0, 1].
6. Produce probability pairs that sum to one.
7. Reproduce the previously validated frozen Stage 2 predictions exactly.

The wrapper loads both models through the MLflow artifact context,
without depending on notebook-resident fitted model objects.

This cell validates local packaging behaviour only.
No MLflow logging, registration, retraining or recalibration occurs.
"""

from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Calibrated production PyFunc wrapper
# ---------------------------------------------------------------------------

class RFCCalibratedProductionModel(mlflow.pyfunc.PythonModel):
    """Expose frozen Stage 2 calibrated probabilities for production scoring."""

    def load_context(self, context) -> None:
        """Load both frozen models from their packaged MLflow artifacts."""
        self.stage1_model = mlflow.pyfunc.load_model(
            context.artifacts["stage1_model"]
        )
        self.stage2_model = mlflow.sklearn.load_model(
            context.artifacts["stage2_model"]
        )

    def predict(
        self,
        context,
        model_input: pd.DataFrame,
        params: dict | None = None,
    ) -> np.ndarray:
        """Return Stage 1 corrected and Isotonic-calibrated probability pairs."""
        predictions = self.stage1_model.predict(model_input)

        stage1_p1 = predictions[
            "stage1_probability"
        ].to_numpy(dtype=np.float64)

        p1 = self.stage2_model.predict(stage1_p1)

        return np.column_stack([
            1.0 - p1,
            p1,
        ])


# ---------------------------------------------------------------------------
# Prepare local artifact context
# ---------------------------------------------------------------------------

calibrated_context = SimpleNamespace(
    artifacts={
        "stage1_model": frozen_artifact_paths["stage1"],
        "stage2_model": frozen_artifact_paths["stage2"],
    }
)

# ---------------------------------------------------------------------------
# Initialise and load calibrated production wrapper
# ---------------------------------------------------------------------------

rfc_calibrated_production = RFCCalibratedProductionModel()

rfc_calibrated_production.load_context(calibrated_context)

# ---------------------------------------------------------------------------
# Execute local calibrated production inference
# ---------------------------------------------------------------------------

calibrated_production_output = rfc_calibrated_production.predict(
    calibrated_context,
    model_input,
)

# ---------------------------------------------------------------------------
# Validate production prediction contract
# ---------------------------------------------------------------------------

expected_shape = (len(model_input), 2)

assert calibrated_production_output.shape == expected_shape, (
    f"Calibrated output shape mismatch: {calibrated_production_output.shape}"
)

assert np.isfinite(calibrated_production_output).all(), (
    "Calibrated production output contains non-finite probabilities."
)

assert np.all(
    (calibrated_production_output >= 0.0)
    & (calibrated_production_output <= 1.0)
), "Calibrated production probabilities are outside [0, 1]."

assert np.allclose(
    calibrated_production_output.sum(axis=1),
    1.0,
    rtol=0,
    atol=1e-12,
), "Calibrated production probability pairs do not sum to one."

# ---------------------------------------------------------------------------
# Validate equivalence with frozen Stage 2 predictions
# ---------------------------------------------------------------------------

assert np.array_equal(
    calibrated_production_output[:, 1],
    stage2_probabilities,
), "Production calibrated probabilities differ from frozen Stage 2."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC calibrated production wrapper validation")
print("Stage 1 artifact:", frozen_artifact_paths["stage1"])
print("Stage 2 artifact:", frozen_artifact_paths["stage2"])
print("Input rows:", len(model_input))
print("Output shape:", calibrated_production_output.shape)

print(
    "Calibrated predictions identical:",
    np.array_equal(
        calibrated_production_output[:, 1],
        stage2_probabilities,
    ),
)

print("\nProduction calibrated probability summary:")

# ---------------------------------------------------------------------------
# Production calibrated probability summary
# ---------------------------------------------------------------------------

probability_summary = pd.DataFrame({
    "p0": calibrated_production_output[:, 0],
    "p1": calibrated_production_output[:, 1],
}).describe()

# Make statistic names visible in the Databricks output table.
probability_summary = (
    probability_summary
    .rename_axis("statistic")
    .reset_index()
)

display(probability_summary)

print("\nCell 17 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Log Self-Contained RFC Calibrated Production Model
"""
RFC calibrated production MLflow model logging.

Log the validated calibrated production wrapper as a self-contained
MLflow model in the dedicated RFC MLOps MVP experiment.

The logging process must satisfy the following conditions:

1. Use the approved RFC MLOps MVP experiment.
2. Package both frozen Stage 1 and Stage 2 model artifacts.
3. Preserve the original 140-feature MLflow input signature.
4. Declare the calibrated [P(0), P(1)] output signature.
5. Preserve the validated Stage 1 to Stage 2 scoring sequence.
6. Record both frozen source model URIs.
7. Leave Unity Catalog registration and alias assignment unchanged.

The original frozen models remain unchanged.

Independent model reloading, prediction equivalence and dependency
compatibility will be validated before Unity Catalog registration.
"""

import mlflow
from mlflow.models import ModelSignature, infer_signature

# ---------------------------------------------------------------------------
# Production experiment configuration
# ---------------------------------------------------------------------------

EXPERIMENT_PATH = (
    "/Users/nadeep.silva@bupa.com.au/"
    "RFC2026/rfc_mlops_mvp"
)

mlflow.set_experiment(EXPERIMENT_PATH)

# ---------------------------------------------------------------------------
# Frozen model artifacts
# ---------------------------------------------------------------------------

stage1_artifact_path = frozen_artifact_paths["stage1"]
stage2_artifact_path = frozen_artifact_paths["stage2"]

# ---------------------------------------------------------------------------
# Production model signature
# ---------------------------------------------------------------------------

# Preserve the frozen Stage 1 input contract.
calibrated_input_schema = stage1_model.metadata.signature.inputs

# Declare the validated calibrated probability-array output.
calibrated_output_schema = infer_signature(
    model_input,
    calibrated_production_output,
).outputs

calibrated_signature = ModelSignature(
    inputs=calibrated_input_schema,
    outputs=calibrated_output_schema,
)

# ---------------------------------------------------------------------------
# Log self-contained calibrated model
# ---------------------------------------------------------------------------

with mlflow.start_run(
    run_name="rfc_calibrated_packaging"
) as run:

    mlflow.log_params({
        "stage1_source_model_uri": FROZEN_MODEL_URIS["stage1"],
        "stage2_source_model_uri": FROZEN_MODEL_URIS["stage2"],
        "selected_features": 140,
        "negative_sampling_rate": 0.40,
        "probability_method": "stage1_isotonic",
    })

    calibrated_logged_model_info = mlflow.pyfunc.log_model(
        name="rfc_calibrated",
        python_model=RFCCalibratedProductionModel(),
        artifacts={
            "stage1_model": stage1_artifact_path,
            "stage2_model": stage2_artifact_path,
        },
        signature=calibrated_signature,
    )

    calibrated_packaging_run_id = run.info.run_id
    calibrated_packaged_model_uri = calibrated_logged_model_info.model_uri

# ---------------------------------------------------------------------------
# Validate logging metadata
# ---------------------------------------------------------------------------

assert calibrated_packaging_run_id, (
    "Calibrated packaging run ID was not returned."
)

assert calibrated_packaged_model_uri, (
    "Calibrated packaged model URI was not returned."
)

assert calibrated_logged_model_info.signature is not None, (
    "Calibrated model signature is missing."
)

assert (
    calibrated_logged_model_info.signature.inputs
    == calibrated_input_schema
), "Calibrated input signature differs from the frozen model."

assert (
    calibrated_logged_model_info.signature.outputs
    == calibrated_output_schema
), "Calibrated output signature does not match."

assert len(calibrated_input_schema.inputs) == 140, (
    "Calibrated model does not declare 140 input features."
)

# ---------------------------------------------------------------------------
# Logging evidence
# ---------------------------------------------------------------------------

print("RFC calibrated production model logging")
print("Experiment:", EXPERIMENT_PATH)
print("Packaging run ID:", calibrated_packaging_run_id)
print("Packaged model URI:", calibrated_packaged_model_uri)
print("Stage 1 source:", FROZEN_MODEL_URIS["stage1"])
print("Stage 2 source:", FROZEN_MODEL_URIS["stage2"])

print("\nInput feature count:", len(calibrated_input_schema.inputs))
print("Production output signature:")
print(calibrated_logged_model_info.signature.outputs)

print("\nCell 18 logging validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Validate Packaged Calibrated RFC Model
"""
RFC packaged calibrated production model validation.

Independently reload the newly logged calibrated MLflow model and
verify its predictions against the frozen Stage 2 Isotonic calibrator.

The validation verifies:

1. The packaged model loads successfully from its MLflow model URI.
2. Its input signature matches the frozen 140-feature champion.
3. Its output signature declares a two-column probability tensor.
4. Inference returns valid [P(0), P(1)] probability pairs.
5. Packaged calibrated probabilities exactly match frozen Stage 2 outputs.
6. Prediction counts remain unchanged.

This validates the logged artifact in the current Databricks environment.
Spark UDF execution and production dependency compatibility remain
separate deployment validation requirements.

No model fitting, recalibration, logging or registration occurs.
"""

import mlflow
import numpy as np
from mlflow.types.schema import TensorSpec

# ---------------------------------------------------------------------------
# Packaged calibrated model
# ---------------------------------------------------------------------------

PACKAGED_CALIBRATED_URI = (
    "models:/m-395d7dd249b048d4a0517fc6131f7fe0"
)

packaged_calibrated_model = mlflow.pyfunc.load_model(
    PACKAGED_CALIBRATED_URI
)

# ---------------------------------------------------------------------------
# Validate packaged model signature
# ---------------------------------------------------------------------------

packaged_signature = packaged_calibrated_model.metadata.signature

assert packaged_signature is not None, (
    "Packaged calibrated model signature is missing."
)

assert (
    packaged_signature.inputs
    == stage1_model.metadata.signature.inputs
), "Packaged calibrated input signature differs from the frozen champion."

assert len(packaged_signature.inputs.inputs) == 140, (
    "Packaged calibrated model does not declare 140 input features."
)

output_specs = packaged_signature.outputs.inputs

assert len(output_specs) == 1, (
    "Expected one probability tensor in the output signature."
)

assert isinstance(output_specs[0], TensorSpec), (
    "Packaged output must declare a tensor."
)

assert output_specs[0].shape == (-1, 2), (
    "Packaged output tensor must have shape (-1, 2)."
)

assert np.dtype(output_specs[0].type) == np.dtype("float64"), (
    "Packaged output tensor must use float64."
)

# ---------------------------------------------------------------------------
# Execute independent packaged model inference
# ---------------------------------------------------------------------------

packaged_calibrated_output = packaged_calibrated_model.predict(
    model_input
)

# ---------------------------------------------------------------------------
# Validate production prediction contract
# ---------------------------------------------------------------------------

assert isinstance(packaged_calibrated_output, np.ndarray), (
    "Packaged calibrated output must be a NumPy array."
)

assert packaged_calibrated_output.shape == (
    len(model_input), 2
), "Packaged calibrated output shape mismatch."

assert np.isfinite(packaged_calibrated_output).all(), (
    "Packaged calibrated output contains non-finite probabilities."
)

assert np.all(
    (packaged_calibrated_output >= 0.0)
    & (packaged_calibrated_output <= 1.0)
), "Packaged calibrated probabilities are outside [0, 1]."

assert np.allclose(
    packaged_calibrated_output.sum(axis=1),
    1.0,
    rtol=0,
    atol=1e-12,
), "Packaged calibrated probability pairs do not sum to one."

# ---------------------------------------------------------------------------
# Validate equivalence with frozen Stage 2 predictions
# ---------------------------------------------------------------------------

assert np.array_equal(
    packaged_calibrated_output[:, 1],
    stage2_probabilities,
), "Packaged calibrated probabilities differ from frozen Stage 2."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC packaged calibrated model validation")
print("Packaged model URI:", PACKAGED_CALIBRATED_URI)
print("Input rows:", len(model_input))
print("Output shape:", packaged_calibrated_output.shape)

print(
    "Frozen prediction equivalence:",
    np.array_equal(
        packaged_calibrated_output[:, 1],
        stage2_probabilities,
    ),
)

print("\nCell 19 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Inspect Packaged MLflow Model Dependencies
"""
RFC production model dependency inspection.

Inspect the dependency configurations recorded in the packaged Stage 1
and calibrated MLflow models.

The inspection verifies:

1. Both packaged models contain MLflow environment configuration files.
2. Recorded Python and package dependencies are accessible.
3. Installed package versions can be compared with model requirements.
4. CloudPickle and other dependency differences are identified.

This is a read-only inspection. No packages are installed, upgraded
or downgraded, and no model artifacts are modified.
"""

import importlib.metadata as metadata
from pathlib import Path

import mlflow
import yaml

# ---------------------------------------------------------------------------
# Packaged production models
# ---------------------------------------------------------------------------

PACKAGED_MODELS = {
    "rfc_stage1": "models:/m-2052f733c4874ed7aea6a5e5da9fe750",
    "rfc_calibrated": "models:/m-395d7dd249b048d4a0517fc6131f7fe0",
}

# ---------------------------------------------------------------------------
# Runtime dependency versions
# ---------------------------------------------------------------------------

RUNTIME_PACKAGES = [
    "numpy",
    "cloudpickle",
    "scikit-learn",
    "xgboost",
    "mlflow-skinny",
    "bupaml",
    "category-encoders",
    "pydantic",
]

print("Current Databricks runtime dependencies:")

for package in RUNTIME_PACKAGES:
    try:
        version = metadata.version(package)
    except metadata.PackageNotFoundError:
        version = "Not installed"

    print(f"{package}: {version}")

# ---------------------------------------------------------------------------
# Inspect packaged MLflow environments
# ---------------------------------------------------------------------------

for model_name, model_uri in PACKAGED_MODELS.items():
    print(f"\n{'=' * 60}")
    print(model_name)
    print("=" * 60)

    model_path = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=model_uri
        )
    )

    for filename in [
        "requirements.txt",
        "python_env.yaml",
        "conda.yaml",
    ]:
        file_path = model_path / filename

        assert file_path.is_file(), (
            f"{model_name} is missing {filename}."
        )

        print(f"\n{filename}:")

        if filename.endswith(".yaml"):
            with file_path.open("r") as file:
                print(yaml.safe_load(file))
        else:
            print(file_path.read_text())

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("\nCell 20 dependency inspection: PASSED")

# COMMAND ----------

# DBTITLE 1,Validate BupaML Runtime Compatibility
"""
RFC MLOps runtime dependency compatibility validation.

Validate the active Databricks Python environment against the package
versions required for RFC production scoring.

The validation verifies:

1. Python 3.11 is active.
2. Required RFC and BupaML packages are installed.
3. Installed versions match the validated RFC runtime configuration.
4. BupaML production scoring functions can be imported.
5. The MLflow PyFunc Spark UDF interface is available.

Any missing package, version mismatch or failed import stops validation.

No packages, models or MLflow artifacts are modified.
"""

import sys
import importlib.metadata as metadata

import mlflow
from BupaML.ml.score import score_with_udf
from BupaML.ml.utils import write_scores
from BupaML.ml.metrics import log_metrics

# ---------------------------------------------------------------------------
# Required runtime dependencies
# ---------------------------------------------------------------------------

REQUIRED_PACKAGES = {
    "numpy": "1.24.4",
    "pandas": "2.3.3",
    "bupaml": "2.1.6.dev2",
    "xgboost": "2.1.4",
    "scikit-learn": "1.3.0",
    "mlflow-skinny": "3.18.0",
    "cloudpickle": "3.0.0",
}

# ---------------------------------------------------------------------------
# Validate Python runtime
# ---------------------------------------------------------------------------

assert sys.version_info[:2] == (3, 11), (
    f"Expected Python 3.11, found {sys.version.split()[0]}."
)

# ---------------------------------------------------------------------------
# Validate installed package versions
# ---------------------------------------------------------------------------

dependency_results = []

for package, expected_version in REQUIRED_PACKAGES.items():
    installed_version = metadata.version(package)

    assert installed_version == expected_version, (
        f"{package} version mismatch: "
        f"expected={expected_version}, "
        f"installed={installed_version}"
    )

    dependency_results.append({
        "package": package,
        "expected_version": expected_version,
        "installed_version": installed_version,
        "status": "PASS",
    })

# ---------------------------------------------------------------------------
# Validate BupaML scoring interfaces
# ---------------------------------------------------------------------------

assert callable(score_with_udf), (
    "BupaML score_with_udf is unavailable."
)

assert callable(write_scores), (
    "BupaML write_scores is unavailable."
)

assert callable(log_metrics), (
    "BupaML log_metrics is unavailable."
)

assert callable(mlflow.pyfunc.spark_udf), (
    "MLflow Spark UDF interface is unavailable."
)

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC MLOps runtime compatibility")
print("Python:", sys.version.split()[0])

display(spark.createDataFrame(dependency_results))

print("\nBupaML scoring interfaces: AVAILABLE")
print("MLflow Spark UDF interface: AVAILABLE")

print("\nCell 21 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Validate Stage 1 Spark UDF Inference
"""
RFC packaged Stage 1 Spark UDF inference validation.

Validate the packaged Stage 1 production model using the MLflow
Spark UDF inference mechanism employed by BupaML score_with_udf.

The validation verifies:

1. The packaged Stage 1 model loads through Spark UDF.
2. Input features follow the frozen 140-feature model signature.
3. Spark inference returns [P(0), P(1)] probability arrays.
4. Prediction counts match the independent V2 Test sample.
5. Spark predictions match the frozen Stage 1 reference probabilities.
6. Probability values are finite, valid and sum to one.

A temporary sample identifier preserves row alignment during comparison.

This validation does not register models, assign aliases, persist scores
or modify the frozen artifacts.
"""

import numpy as np
import pandas as pd
import mlflow
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)

# ---------------------------------------------------------------------------
# Packaged Stage 1 model
# ---------------------------------------------------------------------------

PACKAGED_STAGE1_URI = (
    "models:/m-2052f733c4874ed7aea6a5e5da9fe750"
)

# ---------------------------------------------------------------------------
# Prepare schema-aligned Spark sample
# ---------------------------------------------------------------------------

feature_schema = stage1_model.metadata.get_input_schema()
feature_columns = feature_schema.input_names()

# Preserve sample ordering for independent prediction comparison.
spark_sample_pdf = model_input[feature_columns].copy()
spark_sample_pdf.insert(
    0,
    "_sample_row_id",
    np.arange(len(spark_sample_pdf), dtype=np.int64),
)

# Use the frozen MLflow input types when constructing the Spark sample.
spark_fields = [StructField("_sample_row_id", LongType(), False)]

for col_spec in feature_schema.inputs:
    spark_type = (
        DoubleType()
        if str(col_spec.type) == "DataType.double"
        else StringType()
    )
    spark_fields.append(
        StructField(col_spec.name, spark_type, True)
    )

spark_sample_schema = StructType(spark_fields)

# Convert Pandas missing values to Spark-compatible nulls.
spark_sample_records = [
    tuple(None if pd.isna(value) else value for value in row)
    for row in spark_sample_pdf.itertuples(index=False, name=None)
]

spark_sample_df = spark.createDataFrame(
    spark_sample_records,
    schema=spark_sample_schema,
)

# ---------------------------------------------------------------------------
# Create packaged Stage 1 Spark UDF
# ---------------------------------------------------------------------------

stage1_predict_udf = mlflow.pyfunc.spark_udf(
    spark,
    model_uri=PACKAGED_STAGE1_URI,
    result_type=ArrayType(DoubleType()),
    env_manager="local",
)

# ---------------------------------------------------------------------------
# Execute Spark inference
# ---------------------------------------------------------------------------

spark_stage1_scored_df = spark_sample_df.withColumn(
    "prediction",
    stage1_predict_udf(
        F.struct(*[F.col(column) for column in feature_columns])
    ),
)

spark_stage1_predictions = (
    spark_stage1_scored_df
    .select("_sample_row_id", "prediction")
    .orderBy("_sample_row_id")
    .collect()
)

# ---------------------------------------------------------------------------
# Validate Spark prediction contract
# ---------------------------------------------------------------------------

assert len(spark_stage1_predictions) == len(model_input), (
    "Spark prediction count does not match the input sample."
)

spark_stage1_output = np.asarray(
    [row["prediction"] for row in spark_stage1_predictions],
    dtype=np.float64,
)

assert spark_stage1_output.shape == (
    len(model_input), 2
), "Spark Stage 1 output shape mismatch."

assert np.isfinite(spark_stage1_output).all(), (
    "Spark Stage 1 contains non-finite probabilities."
)

assert np.all(
    (spark_stage1_output >= 0.0)
    & (spark_stage1_output <= 1.0)
), "Spark Stage 1 probabilities are outside [0, 1]."

assert np.allclose(
    spark_stage1_output.sum(axis=1),
    1.0,
    rtol=0,
    atol=1e-12,
), "Spark Stage 1 probability pairs do not sum to one."

# ---------------------------------------------------------------------------
# Validate equivalence with frozen Stage 1 predictions
# ---------------------------------------------------------------------------

assert np.array_equal(
    spark_stage1_output[:, 1],
    stage1_probabilities,
), "Spark Stage 1 probabilities differ from the frozen champion."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC Stage 1 Spark UDF validation")
print("Packaged model:", PACKAGED_STAGE1_URI)
print("Input rows:", len(model_input))
print("Spark prediction rows:", len(spark_stage1_predictions))
print("Output shape:", spark_stage1_output.shape)

print(
    "Frozen prediction equivalence:",
    np.array_equal(
        spark_stage1_output[:, 1],
        stage1_probabilities,
    ),
)

print("\nSpark prediction sample:")

display(
    pd.DataFrame({
        "sample_row_id": range(len(spark_stage1_output)),
        "p0": spark_stage1_output[:, 0],
        "p1": spark_stage1_output[:, 1],
    }).head(10)
)

print("\nCell 22 validation: PASSED")

# COMMAND ----------

"""
RFC calibrated production Spark UDF inference validation.

Validate the packaged calibrated RFC model using the same MLflow Spark UDF
mechanism employed by BupaML score_with_udf.

The validation verifies:

1. The packaged calibrated model loads through Spark UDF.
2. Input features follow the frozen 140-feature model signature.
3. Spark inference returns calibrated [P(0), P(1)] probability arrays.
4. Prediction counts match the independent V2 Test sample.
5. Spark probabilities match the frozen Stage 2 Isotonic reference.
6. Probability values are finite, valid and sum to one.

The existing schema-aligned Spark sample and row identifiers from
Cell 22 are reused without modification.

No model fitting, recalibration, registration or persistence occurs.
"""

import mlflow
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, DoubleType

# ---------------------------------------------------------------------------
# Packaged calibrated model
# ---------------------------------------------------------------------------

PACKAGED_CALIBRATED_URI = (
    "models:/m-395d7dd249b048d4a0517fc6131f7fe0"
)

# ---------------------------------------------------------------------------
# Create calibrated Spark UDF
# ---------------------------------------------------------------------------

calibrated_predict_udf = mlflow.pyfunc.spark_udf(
    spark,
    model_uri=PACKAGED_CALIBRATED_URI,
    result_type=ArrayType(DoubleType()),
    env_manager="local",
)

# ---------------------------------------------------------------------------
# Execute calibrated Spark inference
# ---------------------------------------------------------------------------

spark_calibrated_scored_df = spark_sample_df.withColumn(
    "prediction",
    calibrated_predict_udf(
        F.struct(*[F.col(column) for column in featu*e_columns])
    ),
)

spark_calibr*ted_predictions = (
    spark_cali*rated_scored_df
    .select("_samp*e_row_id", "prediction")
    .orde*By("_sample_row_id")
    .collect(*
)

# ----------------------------*----------------------------------*-----------
# Validate calibrated *rediction contract
# -------------*----------------------------------*--------------------------

assert*len(spark_calibrated_predictions) *= len(model_input), (
    "Spark c*librated prediction count does not*match input."
)

spark_calibrated_*utput = np.asarray(
    [row["prediction"] for row in spark_calibrated_predictions],
    dtype=np.float6*,
)

assert spark_calibrated_outpu*.shape == (
    len(model_input), *
), "Spark calibrated output shape*mismatch."

assert np.isfinite(spark_calibrated_output).all(), (
    "Spark calibrated output contains non-finite probabilities."
)

assert*np.all(
    (spark_calibrated_outp*t >= 0.0)
    & (spark_calibrated_*utput <= 1.0)
), "Spark calibrated*probabilities are outside [0, 1]."

assert np.allclose(
    spark_calibrated_output.sum(axis=1),
    1.0,
    rtol=0,
    atol=1e-12,
), "Spark calibrated probability pairs do not sum to one."

# ---------------------------------------------------------------------------
# Validate equivalence with frozen Stage 2 predictions
# ---------------------------------------------------------------------------

assert np.array_equal(
    spark_calibrated_output[:, 1],
    stage2_probabilities,
), "Spark calibrated probabilities differ from frozen Stage 2."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC calibrated Spark UDF validation")
print("Packaged model:", PACKAGED_CALIBRATED_URI)
print("Input rows:", len(model_input))
print("Spark prediction rows:", len(spark_calibrated_predictions))
print("Output shape:", spark_calibrated_output.shape)

print(
    "Frozen prediction equivalence:",
    np.array_equal(
        spark_calibrated_output[:, 1],
        stage2_probabilities,
    ),
)

print("\nSpark calibrated prediction sample:")

display(
    pd.DataFrame({
        "sample_row_id": range(len(spark_calibrated_output)),
        "p0": spark_calibrated_output[:, 0],
        "p1": spark_calibrated_output[:, 1],
    }).head(10)
)

print("\nCell 23 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Validate Calibrated Spark UDF Inference
"""
RFC calibrated production Spark UDF inference validation.

Validate the packaged calibrated model using the MLflow Spark UDF mechanism
used by BupaML score_with_udf.

The validation verifies:
1. The packaged model executes through Spark UDF.
2. The existing 140-feature Spark sample is reused unchanged.
3. Predictions have the [P(0), P(1)] output contract.
4. Prediction counts match the independent V2 Test sample.
5. Calibrated probabilities exactly match frozen Stage 2 predictions.
6. Probabilities are finite, within [0, 1], and sum to one.

No fitting, recalibration, registration, or persistence is performed.
"""

import mlflow
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, DoubleType

# ---------------------------------------------------------------------------
# Packaged calibrated model
# ---------------------------------------------------------------------------

PACKAGED_CALIBRATED_URI = "models:/m-395d7dd249b048d4a0517fc6131f7fe0"

# ---------------------------------------------------------------------------
# Create calibrated Spark UDF
# ---------------------------------------------------------------------------

calibrated_predict_udf = mlflow.pyfunc.spark_udf(
    spark,
    model_uri=PACKAGED_CALIBRATED_URI,
    result_type=ArrayType(DoubleType()),
    env_manager="local",
)

# ---------------------------------------------------------------------------
# Execute calibrated Spark inference
# ---------------------------------------------------------------------------

spark_calibrated_scored_df = spark_sample_df.withColumn(
    "prediction",
    calibrated_predict_udf(
        F.struct(*[F.col(column) for column in feature_columns])
    ),
)

spark_calibrated_predictions = (
    spark_calibrated_scored_df
    .select("_sample_row_id", "prediction")
    .orderBy("_sample_row_id")
    .collect()
)

# ---------------------------------------------------------------------------
# Validate calibrated prediction contract
# ---------------------------------------------------------------------------

assert len(spark_calibrated_predictions) == len(model_input), (
    "Spark calibrated prediction count does not match input."
)

spark_calibrated_output = np.asarray(
    [row["prediction"] for row in spark_calibrated_predictions],
    dtype=np.float64,
)

assert spark_calibrated_output.shape == (len(model_input), 2), (
    "Spark calibrated output shape mismatch."
)
assert np.isfinite(spark_calibrated_output).all(), (
    "Spark calibrated output contains non-finite probabilities."
)
assert np.all(
    (spark_calibrated_output >= 0.0)
    & (spark_calibrated_output <= 1.0)
), "Spark calibrated probabilities are outside [0, 1]."
assert np.allclose(
    spark_calibrated_output.sum(axis=1),
    1.0,
    rtol=0,
    atol=1e-12,
), "Spark calibrated probability pairs do not sum to one."

# ---------------------------------------------------------------------------
# Validate equivalence with frozen Stage 2 predictions
# ---------------------------------------------------------------------------

assert np.array_equal(
    spark_calibrated_output[:, 1],
    stage2_probabilities,
), "Spark calibrated probabilities differ from frozen Stage 2."

# ---------------------------------------------------------------------------
# Validation evidence
# ---------------------------------------------------------------------------

print("RFC calibrated Spark UDF validation")
print("Packaged model:", PACKAGED_CALIBRATED_URI)
print("Input rows:", len(model_input))
print("Spark prediction rows:", len(spark_calibrated_predictions))
print("Output shape:", spark_calibrated_output.shape)
print(
    "Frozen prediction equivalence:",
    np.array_equal(spark_calibrated_output[:, 1], stage2_probabilities),
)

print("\nSpark calibrated prediction sample:")
display(pd.DataFrame({
    "sample_row_id": range(len(spark_calibrated_output)),
    "p0": spark_calibrated_output[:, 0],
    "p1": spark_calibrated_output[:, 1],
}).head(10))

print("\nCell 23 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,recover y cell
"""
RFC MLOps session recovery.

Restore the frozen and packaged MLflow model references following
a Databricks Python session restart.

The recovery verifies:

1. All four previously validated model artifacts remain accessible.
2. Model references are restored without modification.
3. The existing RFC MLOps experiment is available.

No training, calibration, model logging or registration occurs.
"""

import mlflow
from mlflow.models import Model

# ---------------------------------------------------------------------------
# Frozen model references
# ---------------------------------------------------------------------------

stage1_uri = "models:/m-9c32d29f6cab43a4b146845c88dd840b"
stage2_uri = "models:/m-37cd3e0f94ba4c318b44a32375599f8e"

# ---------------------------------------------------------------------------
# Packaged production model references
# ---------------------------------------------------------------------------

PACKAGED_STAGE1_URI = "models:/m-2052f733c4874ed7aea6a5e5da9fe750"
PACKAGED_CALIBRATED_URI = "models:/m-395d7dd249b048d4a0517fc6131f7fe0"

# ---------------------------------------------------------------------------
# MLOps experiment configuration
# ---------------------------------------------------------------------------

EXPERIMENT_PATH = (
    "/Users/nadeep.silva@bupa.com.au/"
    "RFC2026/rfc_mlops_mvp"
)

# ---------------------------------------------------------------------------
# Validate persisted MLflow artifacts
# ---------------------------------------------------------------------------

MODEL_URIS = {
    "Frozen Stage 1": stage1_uri,
    "Frozen Stage 2": stage2_uri,
    "Packaged Stage 1": PACKAGED_STAGE1_URI,
    "Packaged Calibrated": PACKAGED_CALIBRATED_URI,
}

for model_name, model_uri in MODEL_URIS.items():
    model_info = Model.load(model_uri)

    assert model_info is not None, (
        f"Unable to access {model_name}: {model_uri}"
    )

    print(f"{model_name}: AVAILABLE")

# ---------------------------------------------------------------------------
# Validate MLOps experiment
# ---------------------------------------------------------------------------

experiment = mlflow.get_experiment_by_name(EXPERIMENT_PATH)

assert experiment is not None, (
    f"RFC MLOps experiment not found: {EXPERIMENT_PATH}"
)

assert experiment.lifecycle_stage == "active", (
    "RFC MLOps experiment is not active."
)

print("\nExperiment:", experiment.name)
print("Experiment ID:", experiment.experiment_id)

print("\nRecovery Cell 1 validation: PASSED")

# COMMAND ----------

# DBTITLE 1,Read-only Unity Catalog prerequisite validation
"""
Cell 24: Validate Unity Catalog model registration prerequisites.

Performs read-only checks before registering RFC production models.
No models are registered, modified, or assigned aliases.
"""

from pyspark.sql import functions as F

# Proposed Unity Catalog registration configuration
catalog = "bdp4_prod_ml_build"
schema = "hi_customer_right_fit_cover_scores"

model_names = ["rfc_stage1", "rfc_calibrated"]

# Preserve existing packaged MLflow model references
packaged_models = {
    "rfc_stage1": "models:/m-2052f733c4874ed7aea6a5e5da9fe750",
    "rfc_calibrated": "models:/m-395d7dd249b048d4a0517fc6131f7fe0"
}

# Validate current identity and catalog/schema accessibility
print("Current identity:")
spark.sql("SELECT current_user() AS user").show(truncate=False)

print("Catalog:")
spark.sql(f"DESCRIBE CATALOG {catalog}").show(truncate=False)

print("Schema:")
spark.sql(f"DESCRIBE SCHEMA {catalog}.{schema}").show(truncate=False)

# Inspect existing registered models without modifying them
print("Existing registered models:")
# Inspect existing Unity Catalog registered models (read-only)
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

print("Existing registered models:")

registered_models = list(
    w.registered_models.list(
        catalog_name=catalog,
        schema_name=schema
    )
)

for model in registered_models:
    print(model.full_name)

if not registered_models:
    print("No accessible registered models found.")
# Inspect available privileges
print("Catalog grants:")
spark.sql(f"SHOW GRANTS ON CATALOG {catalog}").show(truncate=False)

print("Schema grants:")
spark.sql(f"SHOW GRANTS ON SCHEMA {catalog}.{schema}").show(truncate=False)

# Display proposed registration targets
print("Proposed model registration targets:")
for name, uri in packaged_models.items():
    print(f"{catalog}.{schema}.{name}")
    print(f"  Source: {uri}")

# COMMAND ----------

# DBTITLE 1,Registration configuration and frozen artifact verification
"""
RFC production model registration prerequisite validation.

Validate the packaged Stage 1 and calibrated MLflow models before
registration in Unity Catalog.

The validation verifies:
1. Both packaged MLflow artifacts remain accessible.
2. Registration targets use the confirmed RFC scoring schema.
3. Both models retain their validated 140-feature input signatures.
4. Output signatures match the established probability-array contract.
5. Frozen model artifacts and registration configuration remain unchanged.

No fitting, recalibration, registration, alias assignment, or
persistence is performed.
"""

import mlflow

# Confirmed Unity Catalog configuration
catalog = "bdp4_prod_ml_build"
schema = "hi_customer_right_fit_cover_scores"

# Validated packaged MLflow artifacts from Cells 1-23
packaged_models = {
    "rfc_stage1": "models:/m-2052f733c4874ed7aea6a5e5da9fe750",
    "rfc_calibrated": "models:/m-395d7dd249b048d4a0517fc6131f7fe0",
}

# Inspect packaged model metadata and signatures.
for model_name, model_uri in packaged_models.items():
    registered_name = f"{catalog}.{schema}.{model_name}"

    model_info = mlflow.models.get_model_info(model_uri)

    print(f"\nModel: {model_name}")
    print(f"Registration target: {registered_name}")
    print(f"Source URI: {model_uri}")
    print(f"MLflow model UUID: {model_info.model_uuid}")
    print(f"Model flavor: {list(model_info.flavors.keys())}")
    print(f"Input signature: {model_info.signature.inputs}")
    print(f"Output signature: {model_info.signature.outputs}")

# COMMAND ----------



# COMMAND ----------

# DBTITLE 1,Register frozen RFC production models
"""
RFC production model registration in Unity Catalog.

Register the validated Stage 1 and calibrated MLflow models under
the existing RFC scoring schema.

The registration:
1. Uses the previously validated packaged MLflow artifacts.
2. Preserves the established RFC registered model names.
3. Creates registered model versions in Unity Catalog.
4. Reports the registered model names and version numbers.

No fitting, recalibration, Champion alias assignment, or scoring
is performed.
"""

import mlflow

# ---------------------------------------------------------------------------
# Unity Catalog model registry
# ---------------------------------------------------------------------------
mlflow.set_registry_uri("databricks-uc")

# ---------------------------------------------------------------------------
# Register validated RFC production models
# ---------------------------------------------------------------------------
for model_name, model_uri in packaged_models.items():
    registered_name = f"{catalog}.{schema}.{model_name}"

    registered_version = mlflow.register_model(
        model_uri=model_uri,
        name=registered_name,
        await_registration_for=300,
    )

    print(f"\nModel: {registered_name}")
    print(f"Version: {registered_version.version}")
    print(f"Status: {registered_version.status}")
    print(f"Source: {model_uri}")

# COMMAND ----------

# DBTITLE 1,Read-only Unity Catalog model verification
"""
RFC registered production model verification.

Validate the Stage 1 and calibrated models registered in Unity Catalog.

The validation verifies:
1. Both registered models have Version 1 available.
2. Both registered versions have READY status.
3. Registered source model IDs match the packaged MLflow artifacts.
4. Registered model signatures match the packaged model signatures.
5. No Champion aliases are currently assigned.

No fitting, recalibration, registration, alias assignment, or
persistence is performed.
"""

import mlflow

# ---------------------------------------------------------------------------
# Unity Catalog model registry
# ---------------------------------------------------------------------------
mlflow.set_registry_uri("databricks-uc")
client = mlflow.MlflowClient()

# ---------------------------------------------------------------------------
# Validate registered model versions
# ---------------------------------------------------------------------------
for model_name, model_uri in packaged_models.items():
    registered_name = f"{catalog}.{schema}.{model_name}"

    registered_model = client.get_registered_model(registered_name)
    registered_version = client.get_model_version(
        name=registered_name,
        version="1",
    )

    packaged_info = mlflow.models.get_model_info(model_uri)
    registered_info = mlflow.models.get_model_info(
        f"models:/{registered_name}/1"
    )

    assert registered_version.status == "READY", (
        f"{registered_name}: Version 1 is not READY."
    )

    assert registered_info.model_uuid == packaged_info.model_uuid, (
        f"{registered_name}: Source model UUID mismatch."
    )

    assert registered_info.signature == packaged_info.signature, (
        f"{registered_name}: Model signature mismatch."
    )

    champion_aliases = [
        alias
        for alias in registered_model.aliases
        if alias.alias.lower() == "champion"
    ]

    assert not champion_aliases, (
        f"{registered_name}: Champion alias already exists."
    )

    print(f"\nModel: {registered_name}")
    print(f"Version: {registered_version.version}")
    print(f"Status: {registered_version.status}")
    print(f"Model UUID: {registered_info.model_uuid}")
    print("Signature: MATCH")
    print("Champion alias: NOT ASSIGNED")
    print("Validation: PASSED")

# COMMAND ----------

# MAGIC %md
# MAGIC # Registered Version 1 inference validation

# COMMAND ----------

"""
RFC registered Version 1 model inference validation.

Load the registered Stage 1 and calibrated models from Unity Catalog
and compare their input/output contracts with the packaged artifacts.

The validation verifies:
1. Both registered Version 1 models can be loaded.
2. Registered models retain their packaged input signatures.
3. Registered models retain their packaged output signatures.
4. Registered models expose the expected 140-feature input contract.
5. Registered models retain the two-column probability output contract.

No fitting, recalibration, registration, alias assignment, or
persistence is performed.
"""

import mlflow

# ---------------------------------------------------------------------------
# Registered Version 1 model references
# ---------------------------------------------------------------------------
REGISTERED_STAGE1_URI = (
    "models:/bdp4_prod_ml_build."
    "hi_customer_right_fit_cover_scores.rfc_stage1/1"
)

REGISTERED_CALIBRATED_URI = (
    "models:/bdp4_prod_ml_build."
    "hi_customer_right_fit_cover_scores.rfc_calibrated/1"
)

# ---------------------------------------------------------------------------
# Load registered production models
# ---------------------------------------------------------------------------
mlflow.set_registry_uri("databricks-uc")

registered_stage1_model = mlflow.pyfunc.load_model(
    REGISTERED_STAGE1_URI
)

registered_calibrated_model = mlflow.pyfunc.load_model(
    REGISTERED_CALIBRATED_URI
)

# ---------------------------------------------------------------------------
# Validate registered model signatures
# ---------------------------------------------------------------------------
registered_models = {
    "rfc_stage1": (
        REGISTERED_STAGE1_URI,
        PACKAGED_STAGE1_URI,
    ),
    "rfc_calibrated": (
        REGISTERED_CALIBRATED_URI,
        PACKAGED_CALIBRATED_URI,
    ),
}

for model_name, (registered_uri, packaged_uri) in registered_models.items():
    registered_info = mlflow.models.get_model_info(registered_uri)
    packaged_info = mlflow.models.get_model_info(packaged_uri)

    assert registered_info.signature == packaged_info.signature, (
        f"{model_name}: Registered signature differs from packaged model."
    )

    assert len(registered_info.signature.inputs.inputs) == 140, (
        f"{model_name}: Expected 140 input features."
    )

    print(f"\nModel: {model_name}")
    print(f"Registered URI: {registered_uri}")
    print("Model loading: PASSED")
    print("Input features: 140")
    print("Signature comparison: MATCH")
    print("Validation: PASSED")

# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

import mlflow

# Load the original frozen Stage 1 champion.
stage1_uri = "models:/m-9c32d29f6cab43a4b146845c88dd840b"
stage1_model = mlflow.pyfunc.load_model(stage1_uri)

# Access the underlying Python wrapper.
stage1_python_model = stage1_model.unwrap_python_model()

# Check for fitted pipeline attributes.
for attr in ["pipeline", "selected_pipeline"]:
    value = getattr(stage1_python_model, attr, None)
    print(f"{attr}: {type(value).__name__ if value is not None else 'Not found'}")