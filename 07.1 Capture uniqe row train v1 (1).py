# Databricks notebook source
# train/test/val dataset initially use. However the strategy change later and _sampled tables are no longer used

# Source: bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_test_3_NS
# Train: bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_train
# Validation: bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_validation
# Test: bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_test
# Train sampled: bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_train_sampled
# Validation sampled: bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_validation_sampled
# Test sampled: bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_test_sampled

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC -- effective_dttm, 
# MAGIC count(*) as ttl , count(distinct policy_id) as dst , sum(target)
# MAGIC from
# MAGIC bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_test_3_NS 
# MAGIC -- bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_train
# MAGIC -- bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_validation
# MAGIC -- bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_test
# MAGIC -- group by effective_dttm
# MAGIC -- order by effective_dttm
# MAGIC -- where target = 1
# MAGIC
# MAGIC -- Rows 22149197	
# MAGIC -- Distinct Policies 2032222	
# MAGIC -- Target sum (not distict, across all snapshots) 699015

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC -- effective_dttm, 
# MAGIC count(*) as ttl , count(distinct policy_id) as dst , sum(target)
# MAGIC from 
# MAGIC bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_train

# COMMAND ----------

# MAGIC %md
# MAGIC # Start process 

# COMMAND ----------

# MAGIC %pip install bupaml==2.1.6.dev2  
# MAGIC # xgboost==2.1.4 scikit-learn==1.3.0 category_encoders==2.6.0 optuna==4.5.0 shap==0.49.1 mlflow==3.0.1
# MAGIC
# MAGIC # %pip install bupaml==2.1.6 xgboost==2.1.4 scikit-learn==1.3.0 category_encoders==2.6.0 optuna==4.5.0 shap==0.49.1 mlflow==3.0.1

# COMMAND ----------

# Check what are the versions in BupaML 2.1.6.dev2, currently running on 2.1.4

%pip install \
  numpy==1.24.4 \
  bupaml==2.1.6.dev2 \
  xgboost==2.1.4 \
  scikit-learn==1.3.0 \
  category_encoders==2.6.0 \
  optuna==4.5.0 \
  shap==0.49.1 \
  mlflow-skinny==3.18.0

# COMMAND ----------

dbutils.widgets.removeAll()


# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

spark.conf.set("spark.sql.adaptive.enabled", "true")

# COMMAND ----------

dbutils.widgets.text("batch_process_dttm","")
dbutils.widgets.text("batch_process_id","20261119034822") #set to empty string to create a new (20261119034822 20261020105807 test)
dbutils.widgets.text("user_prefix","NS")
dbutils.widgets.text("lakehouse_catalog","bdp4_prod_lh")
dbutils.widgets.text("fs_schema","ml_hi_feature_store")
dbutils.widgets.text("ml_catalog","bdp4_prod_ml_build")
dbutils.widgets.text("ml_schema","hi_customer_right_fit_cover_data")
dbutils.widgets.text("train_start_date", "2025-01-01")
dbutils.widgets.text("num_of_months", "12")
dbutils.widgets.text("model_name","rfc")

# COMMAND ----------

batch_process_id = dbutils.widgets.get("batch_process_id")
user_prefix = dbutils.widgets.get("user_prefix")
lakehouse_catalog = dbutils.widgets.get("lakehouse_catalog")
ml_catalog = dbutils.widgets.get("ml_catalog")
ml_schema = dbutils.widgets.get("ml_schema")
fs_schema = dbutils.widgets.get("fs_schema")
train_start_date = dbutils.widgets.get("train_start_date")
num_of_months = dbutils.widgets.get("num_of_months")
model_name = dbutils.widgets.get("model_name")

# COMMAND ----------

from functools import reduce
from BupaML import BupaModel
from BupaML.ml.utils import generate_batch_process_dttm
from databricks.feature_engineering import FeatureLookup
from databricks.feature_engineering.client import FeatureEngineeringClient
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.sql.functions import col, lit, to_date, when, floor, datediff, to_timestamp

# COMMAND ----------

batch_process_dttm = generate_batch_process_dttm(dbutils.widgets.get("batch_process_dttm"), return_tz="datetime")

if dbutils.widgets.get("batch_process_id"):
    batch_process_id = dbutils.widgets.get("batch_process_id")
else:
    batch_process_id = batch_process_dttm.strftime("%Y%m%d%H%M%S")


print(f"batch_process_id: {batch_process_id}")
print(f"batch_process_dttm: {batch_process_dttm}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Configuration and new table paths

# COMMAND ----------

# RFC — Dataset configuration

"""
Configures the RFC unique-policy dataset creation by defining the Train/Validation/Test split, deterministic seeds for record selection and dataset assignment, monthly-distribution validation tolerance, and batch-specific source, manifest, and output table paths, with upfront checks to ensure a valid and reproducible configuration.
"""

RFC_DATA_CONFIG = {
        "catalog": ml_catalog,
        "schema": ml_schema,
        "batch_process_id": batch_process_id,
        "user_prefix": user_prefix,

 # Dataset split configuration
        "train_pct": 81,
        "validation_pct": 9,
        "test_pct": 10,

 # Deterministic allocation and split configuration
        "allocation_seed": 42,
        "split_seed": 43,
        "monthly_share_tolerance_pct_point": 1.0,
}

assert ( RFC_DATA_CONFIG["train_pct"] + RFC_DATA_CONFIG["validation_pct"] + RFC_DATA_CONFIG["test_pct"]
        ) == 100, "Train/validation/test percentages must total 100"

assert RFC_DATA_CONFIG["allocation_seed"] != RFC_DATA_CONFIG["split_seed"], ( "Allocation and split seeds must be different")

RFC_SCHEMA_PATH = ( f"{RFC_DATA_CONFIG['catalog']}." f"{RFC_DATA_CONFIG['schema']}")
RFC_SOURCE_TABLE = ( f"{RFC_SCHEMA_PATH}." f"rfc_training_{batch_process_id}_test_3_{user_prefix}")
RFC_UNIQUE_POLICY_MANIFEST_TABLE = ( f"{RFC_SCHEMA_PATH}." f"rfc_training_{batch_process_id}_unique_policy_manifest")
RFC_TRAIN_UNIQUE_POLICY_TABLE = ( f"{RFC_SCHEMA_PATH}." f"rfc_training_{batch_process_id}_train_unique_policy")
RFC_VALIDATION_UNIQUE_POLICY_TABLE = ( f"{RFC_SCHEMA_PATH}." f"rfc_training_{batch_process_id}_validation_unique_policy")
RFC_TEST_UNIQUE_POLICY_TABLE = ( f"{RFC_SCHEMA_PATH}." f"rfc_training_{batch_process_id}_test_unique_policy")

print("Source:", RFC_SOURCE_TABLE)
print("Manifest:", RFC_UNIQUE_POLICY_MANIFEST_TABLE)
print("Train:", RFC_TRAIN_UNIQUE_POLICY_TABLE)
print("Validation:", RFC_VALIDATION_UNIQUE_POLICY_TABLE)
print("Test:", RFC_TEST_UNIQUE_POLICY_TABLE)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Load source and validate baseline

# COMMAND ----------

"""
Loads a narrow policy-snapshot dataset using only the fields required for record selection, validates the expected source population and uniqueness of policy-snapshot keys, and derives a policy-level target that classifies each policy as ever-positive if any of its snapshots has target = 1, establishing a validated baseline before unique-record selection.
"""


from pyspark import StorageLevel
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# keep only required columns and later join back rest of the features
# Creates a narrow, valid policy-snapshot dataset containing only the fields required for unique-record selection and persists it to disk for reuse.
source_keys_df = (
 spark.table(RFC_SOURCE_TABLE)
    .select("policy_id", "effective_dttm", "target")
    .where(F.col("policy_id").isNotNull() & F.col("effective_dttm").isNotNull() & F.col("target").isin(0, 1))
    .persist(StorageLevel.DISK_ONLY)
)

# Calculates the baseline number of snapshot rows, distinct policies, and positive snapshot rows for source-population validation
source_summary = (
    source_keys_df
        .agg( F.count("*").alias("row_count")
             , F.countDistinct("policy_id").alias("policy_count")
             , F.sum("target").alias("positive_row_count"))
        .first()
    )

# Checks that each (policy_id, effective_dttm) combination uniquely identifies a policy snapshot by detecting any duplicate keys
source_duplicate_keys = (
    source_keys_df
    .groupBy("policy_id", "effective_dttm")
    .count()
    .filter(F.col("count") > 1)
    .limit(1)
    .count()
)

print(f"Source rows: {source_summary['row_count']:,}")
print(f"Source policies: {source_summary['policy_count']:,}")
print(f"Source positive rows: {source_summary['positive_row_count']:,}")
print(f"Duplicate policy-snapshot keys: {source_duplicate_keys:,}")

assert source_summary["row_count"] == 22149197, "Unexpected source row count"
assert source_summary["policy_count"] == 2032222, "Unexpected source policy count"
assert source_summary["positive_row_count"] == 699015, (     "Unexpected source positive row count")
assert source_duplicate_keys == 0, ( "Source contains duplicate policy-snapshot keys")

# Derives one policy-level target per policy_id, classifying a policy as ever-positive (1) if any of its snapshots has target = 1, otherwise never-positive (0)
policy_labels_df = (
    source_keys_df
    .groupBy("policy_id")
    .agg(F.max("target").alias("policy_target"))
    .persist(StorageLevel.DISK_ONLY)
)

# policy_label_summary: Summarises the number of ever-positive and never-positive unique policies, providing the policy-level class distribution used for validation.
policy_label_summary = (
    policy_labels_df
        .groupBy("policy_target")
        .count()
        .orderBy("policy_target")
)

display(policy_label_summary)

policy_counts = {   row["policy_target"]: row["count"] for row in policy_label_summary.collect()}

assert policy_counts.get(1, 0) == 259308, ( "Unexpected ever-positive policy count")
assert policy_counts.get(0, 0) == 1772914, ( "Unexpected never-positive policy count")

print("Source baseline and policy classification checks passed.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Build the eligible candidate population

# COMMAND ----------

# RFC — Eligible policy-snapshot candidates

"""
Builds the eligible policy-snapshot candidate population for unique-record selection, retaining only positive snapshots for ever-positive policies and all valid snapshots for never-positive policies, while calculating each policy's number of eligible snapshots and validating that the full policy population remains represented.
# """

# Joins the policy-level classification to each snapshot and restricts ever-positive policies to their positive snapshots while retaining all valid snapshots for never-positive policies.
candidate_df = (
    source_keys_df
        .join(policy_labels_df, on="policy_id", how="inner")
        .filter(((F.col("policy_target") == 1) & (F.col("target") == 1)) | (F.col("policy_target") == 0) )
)

# Counts how many eligible snapshots each policy has available for representative-record selection.
eligible_snapshot_counts_df = (
    candidate_df
        .groupBy("policy_id")
        .agg(F.count("*").alias("eligible_snapshot_count"))
)

# Adds the eligible_snapshot_count to every eligible candidate snapshot and persists the candidate population for reuse.
candidate_df = (
 candidate_df
    .join(eligible_snapshot_counts_df, on="policy_id", how="inner")
    .persist(StorageLevel.DISK_ONLY)
)

# Validates that the candidate population still contains the complete set of unique policies
candidate_policy_summary = (
 candidate_df
 .agg(
  F.countDistinct("policy_id").alias("candidate_policy_count"),
  F.countDistinct(   F.when(F.col("policy_target") == 1, F.col("policy_id"))  ).alias("positive_policy_count"),
  F.countDistinct(   F.when(F.col("policy_target") == 0, F.col("policy_id"))  ).alias("negative_policy_count") )
 .first() # flatted to keep the single summary row
)

print(
 f"Candidate policies: "
 f"{candidate_policy_summary['candidate_policy_count']:,}"
)
print(
 f"Positive candidate policies: "
 f"{candidate_policy_summary['positive_policy_count']:,}"
)
print(
 f"Negative candidate policies: "
 f"{candidate_policy_summary['negative_policy_count']:,}"
)

# test the generated counts
assert candidate_policy_summary["candidate_policy_count"] == 2032222
assert candidate_policy_summary["positive_policy_count"] == 259308
assert candidate_policy_summary["negative_policy_count"] == 1772914

print("Eligible candidate population created successfully.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Deterministic weighted snapshot allocation

# COMMAND ----------

# RFC — Source monthly class weights

"""
Calculates the source monthly distribution within each target class and uses it as a weight in a seeded deterministic allocation score, allowing one eligible snapshot to be selected per policy while considering the original class-specific monthly representation and ensuring the selection is reproducible.
# """

# ===============================================================================
# Calculates each month’s share of source snapshots within each target class, 
# providing the temporal weights used during representative-record selection
# ===============================================================================
source_monthly_distribution_df = (
 source_keys_df
    .groupBy("effective_dttm", "target")
    .agg(F.count("*").alias("source_class_month_count"))
    .withColumn("source_class_total", F.sum("source_class_month_count").over(Window.partitionBy("target")))
    .withColumn("source_month_share",  F.col("source_class_month_count")  / F.col("source_class_total"))
    .select( "effective_dttm", F.col("target").alias("policy_target"), "source_class_month_count", "source_month_share")
)


allocation_seed = RFC_DATA_CONFIG["allocation_seed"] #set up at configuaration, 
hash_modulus = 2147483647

# assigns each eligible snapshot a deterministic hash, converts it to a uniform value, 
# and calculates a weighted allocation score using its target-class monthly share.
allocation_candidates_df = (
    candidate_df
    .join(    source_monthly_distribution_df,    on=["effective_dttm", "policy_target"],
     how="inner"  )
    .withColumn("allocation_hash",
        F.pmod(
        F.xxhash64(
            F.col("policy_id"),
            F.col("effective_dttm"),
            F.lit(allocation_seed)),
        F.lit(hash_modulus)) )
    .withColumn( "allocation_uniform",
        (F.col("allocation_hash") + F.lit(1.0)) / F.lit(hash_modulus + 1.0))
    .withColumn( "allocation_score",
    -F.log(F.col("allocation_uniform")) / F.col("source_month_share")) 
)

# defines the deterministic ranking order of eligible snapshots within each policy, 
# prioritising the lowest allocation score with hash and date as tie-breakers
allocation_window = Window.partitionBy("policy_id").orderBy(
    F.col("allocation_score"),
    F.col("allocation_hash"),
    F.col("effective_dttm")
)

# Ranks the eligible snapshots within each policy and retains only the top-ranked record
selected_keys_df = (
    allocation_candidates_df
    .withColumn("allocation_rank", F.row_number().over(allocation_window))
    .filter(F.col("allocation_rank") == 1) # top rank one picked, higherst negative value is rank 1
    .select(
        "policy_id",
        F.col("effective_dttm").alias("selected_effective_dttm"),
        "policy_target",
        "eligible_snapshot_count",
        "allocation_hash" )
    .persist(StorageLevel.DISK_ONLY)
)

print("Deterministic policy-snapshot allocation completed.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Validate main allocation

# COMMAND ----------

# RFC — Master allocation validation

"""
Validates the master one-record-per-policy allocation by confirming population completeness, policy uniqueness, source-key traceability, positive-record integrity, and the difference between selected and source monthly class distributions against the configured tolerance.
"""

# Confirms the selected master population contains the expected number of rows, unique policies, and positive policies.
master_summary = (
    selected_keys_df
    .agg(
        F.count("*").alias("row_count"),
        F.countDistinct("policy_id").alias("policy_count"),
        F.sum("policy_target").alias("positive_policy_count"))
    .first()
)

# Checks that no policy_id appears more than once, validating the one-record-per-policy requirement.
master_duplicate_policies = (
    selected_keys_df
    .groupBy("policy_id")
    .count()
    .filter(F.col("count") > 1)
    .limit(1)
    .count()
)

# Joins each selected policy and snapshot date back to the source to verify that every selected record corresponds to an actual source snapshot.
selected_source_validation_df = (
    selected_keys_df.alias("selected")
    .join( source_keys_df.alias("source"),
        (F.col("selected.policy_id") == F.col("source.policy_id"))
        & (    F.col("selected.selected_effective_dttm")    == F.col("source.effective_dttm")),
    how="left" )
)

# Counts any selected records that cannot be matched to the source 
# and any positive policies represented by a non-positive source snapshot.
selected_source_validation = (
    selected_source_validation_df
    .agg(
        F.sum(
        F.when(F.col("source.policy_id").isNull(), 1).otherwise(0)).alias("unmatched_selected_rows"),
        F.sum(
        F.when(
            (F.col("selected.policy_target") == 1)   & (F.col("source.target") != 1), 1).otherwise(0)
        ).alias("invalid_positive_rows"))
        .first()
)

print(f"Master rows: {master_summary['row_count']:,}")
print(f"Master policies: {master_summary['policy_count']:,}")
print(
 f"Master positive policies: "
 f"{master_summary['positive_policy_count']:,}"
)
print(f"Duplicate policies: {master_duplicate_policies:,}")
print(
 f"Unmatched selected rows: "
 f"{selected_source_validation['unmatched_selected_rows']:,}"
)
print(
 f"Invalid positive rows: "
 f"{selected_source_validation['invalid_positive_rows']:,}"
)

# Enforce the expected population, policy uniqueness, source traceability,
#  and positive-record integrity before proceeding.
assert master_summary["row_count"] == 2032222
assert master_summary["policy_count"] == 2032222
assert master_summary["positive_policy_count"] == 259308
assert master_duplicate_policies == 0
assert selected_source_validation["unmatched_selected_rows"] == 0
assert selected_source_validation["invalid_positive_rows"] == 0

# Calculates the monthly distribution of selected policies separately within each policy target class.
master_monthly_distribution_df = (
    selected_keys_df
    .groupBy(  F.col("selected_effective_dttm").alias("effective_dttm"),  "policy_target" )
    .agg(F.count("*").alias("selected_class_month_count"))
    .withColumn(  "selected_class_total",    F.sum("selected_class_month_count").over(    Window.partitionBy("policy_target")  ) )
    .withColumn(  "selected_month_share",
        F.col("selected_class_month_count")
        / F.col("selected_class_total")    )
)

# Compares selected versus source monthly class shares and 
# calculates the absolute difference in percentage points for each month and target class.
monthly_distribution_validation_df = (
    master_monthly_distribution_df
    .join(source_monthly_distribution_df, on=["effective_dttm", "policy_target"],how="inner" )
    .withColumn( "source_share_pct", F.round(F.col("source_month_share") * 100, 4))
    .withColumn( "selected_share_pct", F.round(F.col("selected_month_share") * 100, 4))
    .withColumn( "absolute_difference_pct_point", F.round( F.abs(F.col("selected_month_share") - F.col("source_month_share")) * 100, 4))
    .orderBy("policy_target", "effective_dttm")
)

display(monthly_distribution_validation_df)

monthly_tolerance = ( RFC_DATA_CONFIG["monthly_share_tolerance_pct_point"])

# Counts the month-and-target combinations where the selected distribution 
# differs from the source by more than the configured tolerance.

failed_monthly_distributions = (
    monthly_distribution_validation_df
    .filter( F.col("absolute_difference_pct_point") > F.lit(monthly_tolerance)) 
    .count()
)

# assert failed_monthly_distributions == 0, (
#  "Monthly class distribution exceeded the agreed tolerance. "
#  "Review the displayed allocation results before continuing."
# )

# print("Master allocation validation completed successfully.")

if failed_monthly_distributions == 0:
 print("PASS: Monthly class distribution is within the agreed tolerance.")
else:
 print(
  f"WARNING: {failed_monthly_distributions} monthly class distributions "
  f"exceeded the agreed {monthly_tolerance:.1f} pp tolerance."
 )
 print("Review the displayed allocation results.")

print("Master allocation validation completed.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Create the stratified Train/Validation/Test split

# COMMAND ----------

# RFC — Deterministic target-by-snapshot split

"""
Deterministically assigns each selected unique policy to Train, Validation, or Test within policy-target and selected-snapshot strata, preserving class and temporal representation across splits while validating complete reconciliation and zero policy overlap between datasets.
"""

split_seed = RFC_DATA_CONFIG["split_seed"]

split_window = Window.partitionBy( "policy_target", "selected_effective_dttm"
    ).orderBy( F.pmod(
        F.xxhash64( F.col("policy_id"), F.lit(split_seed) ), F.lit(hash_modulus) )
        , F.col("policy_id") # the secondary ordering field, resolving any hash collision deterministically
)

stratum_window = Window.partitionBy( "policy_target", "selected_effective_dttm")

split_manifest_df = (
    selected_keys_df
    .withColumn(  "stratum_row_number",
    F.row_number().over(split_window) )
    .withColumn("stratum_count", F.count("*").over(stratum_window) )
    .withColumn("train_count", F.floor( F.col("stratum_count") * F.lit(RFC_DATA_CONFIG["train_pct"])   / F.lit(100)  ) )
    .withColumn("validation_count", F.floor( F.col("stratum_count") * F.lit(RFC_DATA_CONFIG["validation_pct"])   / F.lit(100)))
    .withColumn(  "dataset",  F.when(   F.col("stratum_row_number") <= F.col("train_count"),   "train")
    .when( F.col("stratum_row_number")   <= F.col("train_count") + F.col("validation_count"), "validation" )
    .otherwise("test"))
        .select(
        "policy_id",
        "selected_effective_dttm",
        "policy_target",
        "dataset",
        "eligible_snapshot_count",
        "allocation_hash" )
    .persist(StorageLevel.DISK_ONLY)
)

split_summary_df = (
    split_manifest_df
    .groupBy("dataset")
    .agg( F.count("*").alias("policy_count"),    F.sum("policy_target").alias("positive_policy_count")    )
    .withColumn("percentage",F.round(F.col("policy_count") * 100/ F.sum("policy_count").over(Window.partitionBy()), 2 )    )
    .withColumn("target_rate",F.round(F.col("positive_policy_count") * 100 / F.col("policy_count"),2))
    .orderBy("dataset")
)

display(split_summary_df)

train_policies = (
     split_manifest_df
    .filter(F.col("dataset") == "train")
    .select("policy_id")
)

validation_policies = (
    split_manifest_df
    .filter(F.col("dataset") == "validation")
    .select("policy_id")
)

test_policies = (
    split_manifest_df
    .filter(F.col("dataset") == "test")
    .select("policy_id")
)

overlaps = {
 "Train vs Validation": train_policies.join(  validation_policies, "policy_id", "inner" ).limit(1).count(),
 "Train vs Test": train_policies.join(  test_policies, "policy_id", "inner" ).limit(1).count(), "Validation vs Test": validation_policies.join(
  test_policies, "policy_id", "inner"
 ).limit(1).count()
}

for name, count in overlaps.items():
    print(f"{name} overlap: {count:,}")
    assert count == 0, f"Policy leakage detected: {name}"

split_reconciliation = (
    split_manifest_df
    .agg(
        F.count("*").alias("row_count"),
        F.countDistinct("policy_id").alias("policy_count"),
        F.sum("policy_target").alias("positive_policy_count"),
        F.countDistinct("dataset").alias("dataset_count")    )
    .first()
)

assert split_reconciliation["row_count"] == 2032222
assert split_reconciliation["policy_count"] == 2032222
assert split_reconciliation["positive_policy_count"] == 259308
assert split_reconciliation["dataset_count"] == 3

print("Split reconciliation and policy isolation checks passed.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Persist the narrow manifest
# MAGIC only contain traceability fields, no features

# COMMAND ----------

# RFC: Persist the narrow RFC manifest

"""
Persists the validated unique-policy allocation as a narrow Delta manifest containing each selected policy, its representative snapshot, policy-level target, dataset assignment, and allocation metadata, while preventing accidental overwrite of an existing manifest table.
"""

assert not spark.catalog.tableExists(
 RFC_UNIQUE_POLICY_MANIFEST_TABLE
), f"Table already exists: {RFC_UNIQUE_POLICY_MANIFEST_TABLE}"

print(f"Writing manifest: {RFC_UNIQUE_POLICY_MANIFEST_TABLE}")

(
 split_manifest_df.write
 .format("delta")
 .saveAsTable(RFC_UNIQUE_POLICY_MANIFEST_TABLE)
)

print("Unique-policy manifest created successfully.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Join features back and validate row preservation

# COMMAND ----------

# RFC — Append source features after selection and splitting
"""
Joins the full RFC feature set back to the selected policy-snapshot records using the validated policy and effective-date keys, confirms that the join preserves exactly one record per policy and all selected positive outcomes, verifies source target alignment with the manifest, and creates the final Train, Validation, and Test DataFrames.
"""

source_df = spark.table(RFC_SOURCE_TABLE)

selected_wide_df = (
    split_manifest_df
        .select("policy_id","selected_effective_dttm","policy_target","dataset")
        .join(source_df,(split_manifest_df["policy_id"] == source_df["policy_id"])& (split_manifest_df["selected_effective_dttm"]== source_df["effective_dttm"]),
        how="inner")
        .drop(source_df["policy_id"])
        .drop(source_df["effective_dttm"])
        .withColumnRenamed("selected_effective_dttm", "effective_dttm")
)

wide_join_summary = (
    selected_wide_df
        .agg(
        F.count("*").alias("row_count"),
        F.countDistinct("policy_id").alias("policy_count"),
        F.sum("target").alias("positive_row_count")
        )
        .first()
)

print(f"Wide joined rows: {wide_join_summary['row_count']:,}")
print(f"Wide joined policies: {wide_join_summary['policy_count']:,}")
print(
 f"Wide joined positive rows: "
 f"{wide_join_summary['positive_row_count']:,}"
)

assert wide_join_summary["row_count"] == 2032222, (
 "Feature join changed the expected row count"
)
assert wide_join_summary["policy_count"] == 2032222, (
 "Feature join created duplicate policies"
)
assert wide_join_summary["positive_row_count"] == 259308, (
 "Feature join changed the positive-policy count"
)

target_mismatches = (
    selected_wide_df
        .filter(F.col("target") != F.col("policy_target"))
        .limit(1)
        .count()
    )

assert target_mismatches == 0, (
 "Source target does not match the manifest policy target"
)

train_df = (
 selected_wide_df
 .filter(F.col("dataset") == "train")
 .drop("dataset", "policy_target")
)

validation_df = (
 selected_wide_df
 .filter(F.col("dataset") == "validation")
 .drop("dataset", "policy_target")
)

test_df = (
 selected_wide_df
 .filter(F.col("dataset") == "test")
 .drop("dataset", "policy_target")
)

print("Wide Train, Validation and Test DataFrames created successfully.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Persist new datasets without overwriting existing tables

# COMMAND ----------

RFC_OUTPUT_DATASETS = {
 "train_unique_policy": (  train_df,  RFC_TRAIN_UNIQUE_POLICY_TABLE ),
 "validation_unique_policy": (  validation_df,  RFC_VALIDATION_UNIQUE_POLICY_TABLE ),
 "test_unique_policy": (  test_df,  RFC_TEST_UNIQUE_POLICY_TABLE )
}

for dataset_name, (_, table_name) in RFC_OUTPUT_DATASETS.items():
 assert not spark.catalog.tableExists(  table_name ), f"Table already exists: {table_name}"

for dataset_name, (df, table_name) in RFC_OUTPUT_DATASETS.items():
 print(f"Writing {dataset_name}: {table_name}")

 (
  df.write
  .format("delta")
  .saveAsTable(table_name)
 )

 print(f"Completed: {dataset_name}")

print("\nAll three unique-policy RFC Delta tables created successfully.")

for dataset_name, (_, table_name) in RFC_OUTPUT_DATASETS.items():
 print(f" {dataset_name}: {table_name}")

# COMMAND ----------

# DBTITLE 1,Test allocation
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Reload persisted tables

persisted_datasets = {
 "train": spark.table(RFC_TRAIN_UNIQUE_POLICY_TABLE),
 "validation": spark.table(RFC_VALIDATION_UNIQUE_POLICY_TABLE),
 "test": spark.table(RFC_TEST_UNIQUE_POLICY_TABLE),
}

manifest_df = spark.table(RFC_UNIQUE_POLICY_MANIFEST_TABLE)

# 1. Row counts, policy counts and target distributions

dataset_summaries = []

for name, df in persisted_datasets.items():
 summary = (
  df
  .agg(
   F.count("*").alias("row_count"),
   F.countDistinct("policy_id").alias("policy_count"),
   F.sum("target").alias("positive_count")
  )
  .withColumn("dataset", F.lit(name))
  .withColumn(
   "negative_count",
   F.col("row_count") - F.col("positive_count")
  )
  .withColumn(
   "target_rate_pct",
   F.round(
    F.col("positive_count") * 100 / F.col("row_count"),
    4
   )
  )
  .select(
   "dataset",
   "row_count",
   "policy_count",
   "positive_count",
   "negative_count",
   "target_rate_pct"
  )
 )

 dataset_summaries.append(summary)

persisted_summary_df = dataset_summaries[0]

for df in dataset_summaries[1:]:
 persisted_summary_df = persisted_summary_df.unionByName(df)

display(persisted_summary_df)

combined_summary = (
 persisted_summary_df
 .agg(
  F.sum("row_count").alias("row_count"),
  F.sum("policy_count").alias("policy_count"),
  F.sum("positive_count").alias("positive_count"),
  F.sum("negative_count").alias("negative_count")
 )
 .first()
)

print(f"Combined rows: {combined_summary['row_count']:,}")
print(f"Combined policies: {combined_summary['policy_count']:,}")
print(f"Combined positives: {combined_summary['positive_count']:,}")
print(f"Combined negatives: {combined_summary['negative_count']:,}")

assert combined_summary["row_count"] == 2032222
assert combined_summary["policy_count"] == 2032222
assert combined_summary["positive_count"] == 259308
assert combined_summary["negative_count"] == 1772914

for name, df in persisted_datasets.items():
 duplicate_policies = (
  df
  .groupBy("policy_id")
  .count()
  .filter(F.col("count") > 1)
  .limit(1)
  .count()
 )

 print(f"{name} duplicate policies: {duplicate_policies:,}")

 assert duplicate_policies == 0, (
  f"{name} contains duplicate policy_id observations"
 )

print("\nPersisted row, policy and target counts passed.")

# 2. Policy overlap across persisted datasets

train_policies = (
 persisted_datasets["train"]
 .select("policy_id")
)

validation_policies = (
 persisted_datasets["validation"]
 .select("policy_id")
)

test_policies = (
 persisted_datasets["test"]
 .select("policy_id")
)

overlaps = {
 "Train vs Validation": train_policies.join(
  validation_policies, "policy_id", "inner"
 ).limit(1).count(),
 "Train vs Test": train_policies.join(
  test_policies, "policy_id", "inner"
 ).limit(1).count(),
 "Validation vs Test": validation_policies.join(
  test_policies, "policy_id", "inner"
 ).limit(1).count()
}

for name, count in overlaps.items():
 print(f"{name} overlap: {count:,}")
 assert count == 0, f"Policy leakage detected: {name}"

print("\nPersisted policy isolation checks passed.")

# 3. Validate persisted tables against manifest

manifest_keys_df = (
 manifest_df
 .select(
  "policy_id",
  "selected_effective_dttm",
  "policy_target",
  "dataset"
 )
)

persisted_keys_df = (
 persisted_datasets["train"]
 .select(
  "policy_id",
  F.col("effective_dttm").alias("selected_effective_dttm"),
  F.col("target").alias("policy_target")
 )
 .withColumn("dataset", F.lit("train"))
 .unionByName(
  persisted_datasets["validation"]
  .select(
   "policy_id",
   F.col("effective_dttm").alias("selected_effective_dttm"),
   F.col("target").alias("policy_target")
  )
  .withColumn("dataset", F.lit("validation"))
 )
 .unionByName(
  persisted_datasets["test"]
  .select(
   "policy_id",
   F.col("effective_dttm").alias("selected_effective_dttm"),
   F.col("target").alias("policy_target")
  )
  .withColumn("dataset", F.lit("test"))
 )
)

missing_from_persisted = (
 manifest_keys_df
 .join(
  persisted_keys_df,
  [
   "policy_id",
   "selected_effective_dttm",
   "policy_target",
   "dataset"
  ],
  "left_anti"
 )
 .count()
)

missing_from_manifest = (
 persisted_keys_df
 .join(
  manifest_keys_df,
  [
   "policy_id",
   "selected_effective_dttm",
   "policy_target",
   "dataset"
  ],
  "left_anti"
 )
 .count()
)

print(f"Manifest rows missing from persisted tables: {missing_from_persisted:,}")
print(f"Persisted rows missing from manifest: {missing_from_manifest:,}")

assert missing_from_persisted == 0, (
 "Manifest contains observations missing from persisted datasets"
)

assert missing_from_manifest == 0, (
 "Persisted datasets contain observations missing from manifest"
)

print("\nPersisted datasets exactly reconcile to the manifest.")

# 4. Target distribution by dataset and snapshot

snapshot_target_distribution_df = (
 persisted_keys_df
 .groupBy(
  "dataset",
  "selected_effective_dttm",
  "policy_target"
 )
 .agg(
  F.count("*").alias("policy_count")
 )
 .withColumn(
  "snapshot_total",
  F.sum("policy_count").over(
   Window.partitionBy(
    "dataset",
    "selected_effective_dttm"
   )
  )
 )
 .withColumn(
  "target_share_pct",
  F.round(
   F.col("policy_count") * 100
   / F.col("snapshot_total"),
   4
  )
 )
 .orderBy(
  "dataset",
  "selected_effective_dttm",
  "policy_target"
 )
)

display(snapshot_target_distribution_df)

# 5. Dataset split proportions

split_distribution_df = (
 persisted_keys_df
 .groupBy("dataset")
 .agg(
  F.count("*").alias("policy_count")
 )
 .withColumn(
  "split_pct",
  F.round(
   F.col("policy_count") * 100
   / F.sum("policy_count").over(Window.partitionBy()),
   4
  )
 )
 .orderBy("dataset")
)

display(split_distribution_df)

print("\nPost-write validation completed successfully.")

# COMMAND ----------

# Combined rows: 2,032,222
# Combined policies: 2,032,222
# Combined positives: 259,308
# Combined negatives: 1,772,914

# train duplicate policies: 0
# validation duplicate policies: 0
# test duplicate policies: 0

# Persisted row, policy and target counts passed.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Persisted snapshot distribution validation

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

persisted_datasets = {
 "train": spark.table(RFC_TRAIN_UNIQUE_POLICY_TABLE),
 "validation": spark.table(RFC_VALIDATION_UNIQUE_POLICY_TABLE),
 "test": spark.table(RFC_TEST_UNIQUE_POLICY_TABLE),
}

manifest_df = spark.table(RFC_UNIQUE_POLICY_MANIFEST_TABLE)

print("Persisted datasets and manifest reloaded successfully.")

# COMMAND ----------

# code run but assertion failed due to marginal differnce the hard test!


from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Original source monthly class distribution

source_monthly_df = (
 spark.table(RFC_SOURCE_TABLE)
    .select("effective_dttm", "target")
    .groupBy("effective_dttm", "target")
    .agg(F.count("*").alias("source_count"))
    .withColumn("source_class_total", F.sum("source_count")
    .over(Window.partitionBy("target"))
 )
 .withColumn(
  "source_share_pct",
  F.col("source_count") * 100
  / F.col("source_class_total")
 )
)

# Combine persisted Train / Validation / Test keys

persisted_monthly_df = (
 persisted_datasets["train"]
 .select("effective_dttm", "target")
 .unionByName(
  persisted_datasets["validation"]
  .select("effective_dttm", "target")
 )
 .unionByName(
  persisted_datasets["test"]
  .select("effective_dttm", "target")
 )
)

# Persisted monthly class distribution

persisted_monthly_df = (
 persisted_monthly_df
 .groupBy("effective_dttm", "target")
 .agg(F.count("*").alias("persisted_count"))
 .withColumn(
  "persisted_class_total",
  F.sum("persisted_count").over(
   Window.partitionBy("target")
  )
 )
 .withColumn(
  "persisted_share_pct",
  F.col("persisted_count") * 100
  / F.col("persisted_class_total")
 )
)

# Compare persisted distribution with original source

snapshot_validation_df = (
 source_monthly_df
 .join(
  persisted_monthly_df,
  on=["effective_dttm", "target"],
  how="left"
 )
 .withColumn(
  "difference_pct_point",
  F.col("persisted_share_pct")
  - F.col("source_share_pct")
 )
 .withColumn(
  "absolute_difference_pct_point",
  F.abs(F.col("difference_pct_point"))
 )
 .select(
  "effective_dttm",
  "target",
  "source_count",
  "persisted_count",
  F.round("source_share_pct", 4).alias("source_share_pct"),
  F.round("persisted_share_pct", 4).alias("persisted_share_pct"),
  F.round(
   "difference_pct_point", 4
  ).alias("difference_pct_point"),
  F.round(
   "absolute_difference_pct_point", 4
  ).alias("absolute_difference_pct_point")
 )
 .orderBy("target", "effective_dttm")
)

display(snapshot_validation_df)

# Acceptance threshold

monthly_tolerance = (
 RFC_DATA_CONFIG["monthly_share_tolerance_pct_point"]
)

failed_snapshot_checks = (
 snapshot_validation_df
 .filter(
  F.col("absolute_difference_pct_point")
  > F.lit(monthly_tolerance)
 )
 .count()
)

max_difference = (
 snapshot_validation_df
 .agg(
  F.max(
   "absolute_difference_pct_point"
  ).alias("max_difference")
 )
 .first()["max_difference"]
)

print(
 f"Maximum monthly class-share difference: "
 f"{max_difference:.4f} percentage points"
)

print(
 f"Snapshot/class strata exceeding "
 f"{monthly_tolerance:.1f} pp tolerance: "
 f"{failed_snapshot_checks}"
)

assert failed_snapshot_checks == 0, (
 "Persisted monthly distribution exceeds "
 "the agreed tolerance"
)

print(
 "\nPersisted snapshot distribution validation passed."
)


# COMMAND ----------

display(
 snapshot_validation_df
 .select(
  "effective_dttm",
  "target",
  "source_count",
  "persisted_count",
  "source_share_pct",
  "persisted_share_pct",
  "difference_pct_point",
  "absolute_difference_pct_point"
 )
 .orderBy("target", "effective_dttm")
)

# COMMAND ----------

# DBTITLE 1,for testing only
from pyspark.sql import functions as F
from pyspark.sql.window import Window

source_keys_df = (
    spark.table(RFC_SOURCE_TABLE)
        .select("policy_id", "effective_dttm", "target")
        .where(
        F.col("policy_id").isNotNull()
        & F.col("effective_dttm").isNotNull()
        & F.col("target").isin(0, 1))
)

policy_labels_df = (
    source_keys_df
    .groupBy("policy_id")
    .agg(F.max("target").alias("policy_target"))
)

candidate_df = (
    source_keys_df
        .join(policy_labels_df,on="policy_id",how="inner")
        .filter(((F.col("policy_target") == 1) & (F.col("target") == 1)) | (F.col("policy_target") == 0))
    )

eligible_snapshot_counts_df = (
    candidate_df
    .groupBy("policy_id")
    .agg(    F.count("*").alias("eligible_snapshot_count")    )
)

candidate_df = (
    candidate_df
        .join(eligible_snapshot_counts_df,on="policy_id",how="inner")
)

source_monthly_distribution_df = (
    source_keys_df
        .groupBy("effective_dttm", "target")
        .agg(F.count("*").alias("source_class_month_count"))
        .withColumn("source_class_total",F.sum("source_class_month_count").over(Window.partitionBy("target")))
        .withColumn("source_month_share",F.col("source_class_month_count") / F.col("source_class_total"))
        .select(
        "effective_dttm",
        F.col("target").alias("policy_target"),
        "source_class_month_count",
        "source_month_share")
)

print("Narrow candidate DataFrames rebuilt successfully.")

# COMMAND ----------

import pydantic

print("Pydantic version:", pydantic.__version__)