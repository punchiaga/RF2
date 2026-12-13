# Databricks notebook source
"""RFC model evaluation and MLflow inference utilities.

The functions preserve the existing RFC Stage 1 probability and metric logic.
"""
from typing import Any
import mlflow.pyfunc
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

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

        final_probability = stage1_probability

        return pd.DataFrame({
            "raw_probability": raw_probability,
            "stage1_probability": stage1_probability,
            "probability": final_probability,
        })

