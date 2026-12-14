# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | Production Train, HPO and Final Model Packaging
# MAGIC
# MAGIC ## Execution purpose
# MAGIC Build one traceable RFC model lineage from the persisted unique-policy Train, Validation and Test populations.
# MAGIC
# MAGIC ## Probability architecture
# MAGIC `Raw XGBoost probability -> Stage 1 negative-sampling correction`
# MAGIC
# MAGIC Stage 1 is mandatory because Train retains all positives and a configured share of negatives. Stage 2 calibration is handled by the separate calibration workflow.
# MAGIC
# MAGIC ## Governance boundary
# MAGIC All training and Stage 1 probability decisions are frozen before Test is collected. No fitting, tuning or selection occurs after Test results become visible. Monthly policy-snapshot calibration is outside this notebook.

# COMMAND ----------

# MAGIC %md
# MAGIC # 1. Environment configuration
# MAGIC
# MAGIC Install the approved RFC package versions, restart Python once, validate the runtime, and define the complete execution contract in one immutable configuration object.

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

# dbutils.widgets.remove("mlflow_experiment")

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import time
import mlflow

# COMMAND ----------

# MAGIC %run "./rfc_functions"

# COMMAND ----------

# DBTITLE 1,Resolve the job configuration
PACKAGE_VERSIONS = validate_package_versions(EXPECTED_PACKAGE_VERSIONS)
model = load_rfc_model(dbutils.widgets)
CONFIG = load_training_config(dbutils.widgets, model)
print("Training input schema", CONFIG.ml_catalog, CONFIG.ml_schema)
print("Stage 1 registration", CONFIG.registered_model_name)
configure_training_mlflow(CONFIG)
print(json.dumps(CONFIG.model_dump(), indent=2))

# COMMAND ----------

# DBTITLE 1,Load and validate all populations before fitting
data = load_populations(spark, CONFIG)
audit = validate_populations(data)
features = resolve_features(data.train, CONFIG)
trainer = RFCTrainer(CONFIG, features)

# COMMAND ----------

# DBTITLE 1,Sample Train and collect development data
sampled_train, sampling = sample_train(data.train, CONFIG)
dev = trainer.collect_development(sampled_train, data.validation)

# COMMAND ----------

# DBTITLE 1,Train, freeze, evaluate and register Stage 1
if mlflow.active_run() is not None:
    raise RuntimeError("End the active MLflow run before starting RFC training.")

run_name = f"rfc_full_prod_train_{CONFIG.negative_sample_pct:g}pc"
with mlflow.start_run(run_name=run_name) as run:
    started = time.perf_counter()
    trainer.log_lineage(data.tables, audit, sampling, dev.evidence, PACKAGE_VERSIONS)
    baseline = trainer.fit_baseline(dev)
    selected = trainer.tune_and_refit(dev)
    top_features = trainer.explain(selected)

    # No fitting or selection after this point.
    trainer.freeze_contract(selected)
    test_metrics = trainer.evaluate_test(selected.pipeline, data.test)
    uri, error = trainer.package_and_verify(selected.pipeline, dev.X_validation)

    FINAL_SUMMARY = training_summary(
        run.info.run_id, started, baseline, selected, top_features,
        test_metrics, uri, error,
    )
    version_info = mlflow.register_model(model_uri=uri, name=CONFIG.registered_model_name)
    FINAL_SUMMARY.update(
        registered_model_name=version_info.name,
        registered_model_version=str(version_info.version),
    )
    mlflow.log_dict(FINAL_SUMMARY, "summary/final_training_summary.json")

print(json.dumps(FINAL_SUMMARY, indent=2))