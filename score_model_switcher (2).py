# Databricks notebook source
# This is from the train script pip

# COMMAND ----------

# MAGIC %pip install -q hyperopt==0.2.7 xgboost==1.7.6 lightgbm==4.6.0 catboost==1.2.8 optuna==4.5.0 bupaml==2.1.4 shap==0.49.1 scikit-learn==1.6.0 category_encoders==2.6 fairlearn==0.9.0 pygam

# COMMAND ----------

dbutils.widgets.removeAll()
dbutils.library.restartPython()

# COMMAND ----------

# Import BupaML pkgs and switcher function
import mlflow
from mlflow import MlflowClient
from BupaML import BupaModel
from BupaML.utils import generate_batch_process_dttm
from BupaML.ml.score import score_with_udf
from BupaML.ml.utils import write_scores
from BupaML.ml.metrics import log_metrics

#from databricks.feature_engineering.client import FeatureEngineeringClient
from pyspark.sql import functions as F, types as T
from pyspark.sql.functions import col, expr, lit, month, when, to_date, round, sum as spark_sum, isnan
from pyspark.sql.types import ArrayType, DoubleType, FloatType

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

# COMMAND ----------

# MAGIC %run "../train/switcher_functions"

# COMMAND ----------

#casting to expected schema
from pyspark.sql.types import (StringType, DoubleType, LongType, IntegerType)

MLFLOW_TO_SPARK = {    "string": StringType(),    "double": DoubleType(),    "float": DoubleType(),      
                   # sklearn floats → Spark Double    
                   "long": LongType(),    "integer": IntegerType(),    "int": IntegerType(),}

def normalize_mlflow_type(mlflow_type):    
    """    Converts MLflow DataType to a clean string key    e.g. DataType.string -> 'string'    """    
    return str(mlflow_type).split(".")[-1]

def cast_df_to_model_signature(df, signature):    
    for inp in signature.inputs:        
        col_name = inp.name        
        mlflow_type = normalize_mlflow_type(inp.type)

        if mlflow_type not in MLFLOW_TO_SPARK:            
            raise ValueError(f"Unsupported MLflow type: {mlflow_type}")

        spark_type = MLFLOW_TO_SPARK[mlflow_type]

        if mlflow_type in ["long", "integer", "int"]:            
            df = df.withColumn(col_name, F.when(F.col(col_name).isNull(), 0).otherwise(F.col(col_name).cast(spark_type)))        
        else:            
            df = df.withColumn(col_name, F.col(col_name).cast(spark_type))

    return df

# COMMAND ----------

batch_process_dttm = generate_batch_process_dttm(dbutils.widgets.get("batch_process_dttm"), return_tz="datetime")

if dbutils.widgets.get("batch_process_id"):
    batch_process_id = dbutils.widgets.get("batch_process_id")
else:
    batch_process_id = batch_process_dttm.strftime("%Y%m%d%H%M%S")
assert batch_process_id, "batch_process_id is required"
assert batch_process_dttm, "batch_process_dttm is required"

print("batch_process_dttm", batch_process_dttm)
print("batch_process_id", batch_process_id)

# COMMAND ----------

ml_catalog = dbutils.widgets.get("ml_catalog")
ml_schema = dbutils.widgets.get("ml_schema")
ml_output_schema = dbutils.widgets.get("model_output_schema")
model_name_calibrated = dbutils.widgets.get("switcher_uncalibrated_model_name")
model_name_uncalibrated = dbutils.widgets.get("switcher_calibrated_model_name")
model_alias = dbutils.widgets.get("model_alias")
user_prefix = dbutils.widgets.get("user_prefix")

# COMMAND ----------

target = "Switch_Target"

# COMMAND ----------

# thres = 0.405}
logging_prefix = "S_" # scoring prefix
model_meta_calibrated = BupaModel(model_name=model_name_calibrated)
model_meta_uncalibrated = BupaModel(model_name=model_name_uncalibrated)
print(model_meta_calibrated.model_location)

# COMMAND ----------

model_uri_calibrated = f'models:/{model_meta_calibrated.model_location}@{model_alias}'
print(f"Will be using {model_uri_calibrated}")

model_uri_uncalibrated = f'models:/{model_meta_uncalibrated.model_location}@{model_alias}'
print(f"Will be using {model_uri_uncalibrated}")

# COMMAND ----------

client = MlflowClient()
uc_model_name_calibrated= model_meta_calibrated.model_location
uc_model_name_uncalibrated = model_meta_uncalibrated.model_location

model_version_calibrated_info = client.get_model_version_by_alias(uc_model_name_calibrated, model_alias)
model_version_uncalibrated_info = client.get_model_version_by_alias(uc_model_name_uncalibrated, model_alias)

model_version_calibrated = model_version_calibrated_info.version
print("Model version for calibrated scoring is", model_version_calibrated)

uc_model_name_uncalibrated= model_meta_uncalibrated.model_location
model_version_uncalibrated = model_version_uncalibrated_info.version
print("Model version for uncalibrated scoring is", model_version_uncalibrated)

# COMMAND ----------

threshold_calibrated = 0.061
threshold_uncalibrated = 0.38

print(f"Calibrated Threshold for model version {model_version_calibrated}: {threshold_calibrated}")
print(f"Uncalibrated Threshold for model version {model_version_uncalibrated}: {threshold_uncalibrated}")

# COMMAND ----------

resolved_user_prefix = "" if user_prefix is None or user_prefix == "" else user_prefix + "_"
input_table_name = f"{resolved_user_prefix}dropper_switcher_churn_score_input"
full_input_table_name = f"{ml_catalog}.{ml_schema}.{input_table_name}"
print(f"Input table name: {full_input_table_name}")

# COMMAND ----------

scoring_df = transform_data(spark.table(full_input_table_name)
                            .where(F.col("batch_process_id") == F.lit(batch_process_id))
                            )
scoring_df.display()

# COMMAND ----------

# Null counts for all columns
null_counts_expr = [spark_sum(col(c).isNull().cast("int")).alias(f"{c}_nulls") for c in scoring_df.columns]
null_counts_df = scoring_df.select(null_counts_expr)
null_counts_df.display()

# NaN counts (only for Float/Double columns)
float_double_cols = [field.name for field in scoring_df.schema.fields if isinstance(field.dataType, (FloatType, DoubleType))]
nan_counts_expr = [spark_sum(isnan(col(c)).cast("int")).alias(f"{c}_nans") for c in float_double_cols]
nan_counts_df = scoring_df.select(nan_counts_expr)
nan_counts_df.display()

# COMMAND ----------

schema_info = [(field.name, field.dataType.simpleString()) for field in scoring_df.schema]

# Display schema info
display(spark.createDataFrame(schema_info, ["Column", "DataType"]))

# COMMAND ----------

scoring_row_count = scoring_df.count()
log_metrics(
    model_name=model_name_calibrated,
    metric_name=f"{logging_prefix.rstrip('_')}_scoring_df_record_count",
    metric_value=scoring_row_count,
    batch_process_id=batch_process_id
)
log_metrics(
    model_name=model_name_uncalibrated,
    metric_name=f"{logging_prefix.rstrip('_')}_scoring_df_record_count",
    metric_value=scoring_row_count,
    batch_process_id=batch_process_id
)
print(f"{logging_prefix.rstrip('_')}_scoring_df_record_count:", scoring_row_count)
assert scoring_df.count() > 0, "No rows returned, aborting"

# COMMAND ----------

# DBTITLE 1,Model
model = mlflow.pyfunc.load_model(model_uri_calibrated)
input_schema = model.metadata.get_input_schema()

# COMMAND ----------

# DBTITLE 1,Signature
signature = model.metadata.signature

# COMMAND ----------

scoring_df_casted = cast_df_to_model_signature(scoring_df, signature)


# COMMAND ----------

# DBTITLE 1,Score with UDF
#score UDF
scored_df = score_with_udf(bupamodel=model_meta_calibrated,    
                           model_alias=model_alias,    
                           df=scoring_df_casted,    
                           batch_process_id=batch_process_id,    
                           batch_process_dttm=batch_process_dttm,    
                           id_column="policy_id",    
                           result_type=ArrayType(DoubleType()))

scored_df.orderBy("policy_id").display()

# COMMAND ----------
#score UDF
scored_df_uncalibrated = score_with_udf(bupamodel=model_meta_uncalibrated,    
                           model_alias=model_alias,    
                           df=scoring_df_casted,    
                           batch_process_id=batch_process_id,    
                           batch_process_dttm=batch_process_dttm,    
                           id_column="policy_id",    
                           result_type=ArrayType(DoubleType()))

scored_df_uncalibrated.orderBy("policy_id").display()

# COMMAND ----------

# DBTITLE 1,Scored dataframe
from pyspark.sql import Window

decile_window = Window.orderBy(F.col("p1").asc())

scored_fmt_df = scored_df\
    .withColumnRenamed("prediction", "prediction_raw")\
    .withColumn("p0", col("prediction_raw").getItem(0))\
    .withColumn("p1", col("prediction_raw").getItem(1))\
    .withColumn("prediction", expr(f"case when p1 >= {threshold_calibrated} then 1 else 0 END"))\
    .withColumn(
        "decile_20",
        F.when(
            F.col("p1").isNull(),
            None
        ).otherwise(
            F.ntile(20).over(decile_window)
        )
    )\
    .withColumn("model_version",lit(model_version_calibrated))\
    .drop("prediction_raw")

scored_fmt_df.printSchema()
scored_fmt_df.orderBy("policy_id").display()

# COMMAND ----------

from pyspark.sql import Window

decile_window = Window.orderBy(F.col("p1").asc())

scored_fmt_df_uncalibrated = scored_df_uncalibrated\
    .withColumnRenamed("prediction", "prediction_raw")\
    .withColumn("p0", col("prediction_raw").getItem(0))\
    .withColumn("p1", col("prediction_raw").getItem(1))\
    .withColumn("prediction", expr(f"case when p1 >= {threshold_uncalibrated} then 1 else 0 END"))\
    .withColumn(
        "decile_20",
        F.when(
            F.col("p1").isNull(),
            None
        ).otherwise(
            F.ntile(20).over(decile_window)
        )
    )\
    .withColumn("model_version",lit(model_version_uncalibrated))\
    .drop("prediction_raw")

scored_fmt_df_uncalibrated.printSchema()
scored_fmt_df_uncalibrated.orderBy("policy_id").display()

# COMMAND ----------

scored_fmt_df.printSchema()
scored_fmt_df.orderBy("policy_id").display()

scored_fmt_df_uncalibrated.printSchema()
scored_fmt_df_uncalibrated.orderBy("policy_id").display()

# COMMAND ----------

scored_table_name = write_scores(
    bupamodel=model_meta_calibrated,
    df=scored_fmt_df,
    batch_process_id=batch_process_id,
    batch_process_dttm=batch_process_dttm,
    catalog=model_meta_calibrated.catalog,
    id_column="policy_id"
)

scored_table_name_uncalibrated = write_scores(
    bupamodel=model_meta_uncalibrated,
    df=scored_fmt_df_uncalibrated,
    batch_process_id=batch_process_id,
    batch_process_dttm=batch_process_dttm,
    catalog=model_meta_uncalibrated.catalog,
    id_column="policy_id"
)

# COMMAND ----------

# DBTITLE 1,Log Metrics
log_metrics(
    model_name=model_name_calibrated,
    metric_name=logging_prefix+"scoring_rowcount",
    metric_value=scored_fmt_df.count(),
    batch_process_id=batch_process_id
)

print("scored_fmt_df count()", scored_fmt_df.count())
pred_counts = scored_fmt_df.groupBy("prediction").count().collect()
print("pred_counts", pred_counts)
for row in pred_counts:
    log_metrics(
        model_name=model_name_calibrated,
        metric_name=f"{logging_prefix.rstrip('_')}_scoring_prediction_count_{row['prediction']}",
        metric_value=row["count"],
        batch_process_id=batch_process_id
    )
row_count = scored_fmt_df.count()
missing_p1 = scored_fmt_df.filter(F.col("p1").isNull()).count()
missing_pct_p1 = (missing_p1 / row_count) * 100 if row_count else 0

print(f"{logging_prefix.rstrip('_')}_scoring_missing_pct_p1", missing_pct_p1)

log_metrics(
    model_name=model_name_calibrated,
    metric_name=f"{logging_prefix.rstrip('_')}_scoring_missing_pct_p1",
    metric_value=missing_pct_p1,
    batch_process_id=batch_process_id
)

# COMMAND ----------
cal = spark.table(f"{ml_catalog}.{ml_output_schema}.{model_name_calibrated}_scores")
uncal = spark.table(f"{ml_catalog}.{ml_output_schema}.{model_name_uncalibrated}_scores")

# COMMAND ----------

from pyspark.sql.functions import col

joined_df = cal.alias("cal").join(
    uncal.alias("uncal"),
    on=[
        col("cal.policy_id") == col("uncal.policy_id"),
        col("cal.effective_dttm") == col("uncal.effective_dttm"),
        col("cal.batch_process_id") == col("uncal.batch_process_id")
    ],
    how="inner"
).select(
    col("cal.policy_id"),
    col("cal.effective_dttm"),
    col("cal.batch_process_id"),
    col("cal.p1").alias("p1_cal"),
    col("uncal.p1").alias("p1_uncal")
)

display(joined_df)

# COMMAND ----------
