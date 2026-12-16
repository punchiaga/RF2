# Databricks notebook source
# MAGIC %pip install bupaml==2.1.3

# COMMAND ----------

dbutils.widgets.removeAll()
dbutils.library.restartPython()

# COMMAND ----------

spark.conf.set("spark.sql.adaptive.enabled", "true")

# COMMAND ----------

# dbutils.widgets.text("batch_process_id","")
# dbutils.widgets.text("user_prefix","")
# dbutils.widgets.text("lakehouse_catalog","")
# dbutils.widgets.text("fs_schema","")
# dbutils.widgets.text("ml_catalog","")
# dbutils.widgets.text("ml_schema","")
# dbutils.widgets.text("train_start_date", "2024-01-01")
# dbutils.widgets.text("num_of_months", "")

# COMMAND ----------

batch_process_id = dbutils.widgets.get("batch_process_id")
user_prefix = dbutils.widgets.get("user_prefix")
lakehouse_catalog = dbutils.widgets.get("lakehouse_catalog")
ml_catalog = dbutils.widgets.get("ml_catalog")
ml_schema = dbutils.widgets.get("ml_schema")
train_start_date = dbutils.widgets.get("train_start_date")
num_of_months = dbutils.widgets.get("num_of_months")
model_name = dbutils.widgets.get("model_name")

print(f"Lakehouse Catalog: {lakehouse_catalog}, ML Catalog: {ml_catalog}, ML Schema: {ml_schema}")

# COMMAND ----------
import sys
import os

src_path = os.path.abspath(os.path.join(os.getcwd(), ".."))
print(f"src_path: {src_path}")
sys.path.append(src_path)

from utils.validate_schema import *

# COMMAND ----------

from BupaML import BupaModel
from BupaML.ml.utils import generate_batch_process_dttm
from databricks.feature_engineering import FeatureLookup
from databricks.feature_engineering.client import FeatureEngineeringClient
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.sql.functions import col, lit, to_date, when, floor, datediff, to_timestamp

# COMMAND ----------

client = FeatureEngineeringClient()

# COMMAND ----------

# model_name = "hi_dropper"
logging_prefix = "PT_" #prepare training
model_meta = BupaModel(model_name=model_name)  # This loads with default location and config
model_meta.print_model_summary(include_bus_meta=True)

# COMMAND ----------

batch_process_dttm = generate_batch_process_dttm(dbutils.widgets.get("batch_process_dttm"), return_tz="datetime")

if dbutils.widgets.get("batch_process_id"):
    batch_process_id = dbutils.widgets.get("batch_process_id")
else:
    batch_process_id = batch_process_dttm.strftime("%Y%m%d%H%M%S")

# COMMAND ----------

# MAGIC %md
# MAGIC # Entity table with premium

# COMMAND ----------

from datetime import datetime, timedelta

def create_policy_product_hist(effective_date):
    """Create a filtered snapshot of policy product history as of a given effective date.

    Parameters
    ----------
    effective_date : str
        The effective date in the format "YYYY-MM-DD". Records are filtered such that
        'Business_Effective_Dttm' is less than or equal to this date and
        'Business_Expiry_Dttm' is greater than or equal to this date.

    Returns
    -------
    DataFrame
        A Spark DataFrame containing distinct policy product records.

    Notes
    -----
    - Only policies with status 'active' or 'suspended' are included.
    - Portfolio description must be either null or start with 'Domestic'.
    - The function ensures distinct records are returned.
    - Left join with hi_package_standard_base_rate to get Annual_Base_Rate_Amt.
    """
    base_df = (
        spark.table(f"{lakehouse_catalog}.gld_policy_vw.dim_hi_policy_product_hist")
            .filter(F.to_date(F.date_format("Business_Effective_Dttm", "yyyy-MM-dd")) <= effective_date)
            .filter(F.to_date(F.date_format("Business_Expiry_Dttm", "yyyy-MM-dd")) >= effective_date)
            .filter("Policy_Status_Cd in ('active', 'suspended')")
            .filter("(Portfolio_Dsc is null or Portfolio_Dsc like 'Domestic%')")
            .selectExpr(
                f"CAST('{effective_date}' AS DATE) as effective_date", # cast inline
                "CAST(Policy_Id AS INT) as policy_id",          # cast inline
                "to_date(date_format(Business_Effective_Dttm, 'yyyy-MM-dd')) as Business_Effective_Dttm",
                "to_date(date_format(Business_Expiry_Dttm, 'yyyy-MM-dd')) as Business_Expiry_Dttm",
                "Policy_Start_Dt",
                "Policy_End_Dt",
                "Policy_Status_Cd",
                "case when Portfolio_Dsc is null then 'Ambulance Only' else Portfolio_Dsc end as Portfolio_Dsc",
                "Package_Dsc",
                "Hospital_Product_Id",
                "Hospital_Product_Rank",
                "Extras_Product_Id",
                "Extras_Product_Rank",
                "Pharmacy_Product_Id",
                "Pharmacy_Product_Rank",
                "Ambulance_Product_Id",
                "Ambulance_Product_Rank",
                "Cover_Type",
                "Family_Type",
                # add Family_Type_Code mapping inline
                """CASE
                     WHEN Family_Type = 'Single Parent' THEN 'U'
                     WHEN Family_Type = 'Family Plus' THEN 'Z'
                     WHEN Family_Type = 'Couple' THEN 'C'
                     WHEN Family_Type = 'Single Parent Plus' THEN 'R'
                     WHEN Family_Type = 'Family' THEN 'F'
                     WHEN Family_Type = 'Single' THEN 'S'
                     WHEN Family_Type = 'Not specified' THEN 'NS'
                     ELSE NULL
                   END AS Family_Type_Code""",
                "Fund_No",
                "Package_Cd"
            )
    )

    base_rate_df = (
        spark.table(f"{lakehouse_catalog}.slv_product.hi_package_standard_base_rate")
            .filter("edp_is_current = true")
            .filter("edp_record_type <> 'D'")
            .select(
                "Fund_No",
                "Package_Cd",
                "Family_Type_Cd",
                "Business_Effective_Dttm",
                "Business_Expiry_Dttm",
                "Annual_Base_Rate_Amt"
            )
    )

    joined_df = base_df.alias("a").join(
        base_rate_df.alias("b"),
        (F.col("a.Fund_No") == F.col("b.Fund_No")) &
        (F.col("a.Package_Cd") == F.col("b.Package_Cd")) &
        (F.col("a.Family_Type_Code") == F.col("b.Family_Type_Cd")) &
        (F.col("a.effective_date").between(F.col("b.Business_Effective_Dttm"), F.col("b.Business_Expiry_Dttm"))),
        how="left"
    ).select(
        "a.*",
        "b.Annual_Base_Rate_Amt"
    ).distinct()

    return joined_df

# COMMAND ----------

from datetime import datetime, timedelta

def generate_period_end_dates(start_date, num_months):
    """
    Generate period end dates for a given number of months starting from a start date.

    Parameters
    ----------
    start_date : str
        The start date in the format "YYYY-MM-DD".
    num_months : int
        The number of months for which to generate period end dates.

    Returns
    -------
    list of str
        A list of strings representing the last day of each month
        for the specified number of months, formatted as "YYYY-MM-DD".

    Notes
    -----
    - The function calculates the last day of each month starting from
      the month of `start_date`.
    - It iterates for `num_months` months and appends each month's end date
      to the result list.

    Examples
    --------
    >>> generate_period_end_dates("2025-01-15", 6)
    ['2025-01-31', '2025-02-28', '2025-03-31',
     '2025-04-30', '2025-05-31', '2025-06-30']
    """
    start = current = datetime.strptime(start_date, "%Y-%m-%d")
    dates, count = [], 0

    while count < num_months:
        # Calculate next month
        year = current.year + (current.month // 12)
        month = current.month % 12 + 1
        next_month = datetime(year, month, 1)

        # Get last day of current month
        last_day = next_month - timedelta(days=1)
        dates.append(last_day.strftime("%Y-%m-%d"))

        # Move to next month
        current = next_month
        count += 1

    return dates

# COMMAND ----------

effective_dates = generate_period_end_dates(train_start_date, int(num_of_months))
print(effective_dates)

# COMMAND ----------

from functools import reduce

# Collect all snapshots into a list of DataFrames with effective_dttm added
dfs = [
    create_policy_product_hist(as_of_date)
    .withColumn("effective_dttm", to_timestamp(col("effective_date")))
    for as_of_date in effective_dates
]

entity_policy_churn_df = reduce(lambda df1, df2: df1.unionByName(df2), dfs)

entity_policy_churn_df.createOrReplaceTempView("entity_policy_churn")

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from entity_policy_churn limit 5

# COMMAND ----------

# MAGIC %sql
# MAGIC select effective_dttm, count(*) as cnt 
# MAGIC from entity_policy_churn
# MAGIC group by effective_dttm
# MAGIC order by effective_dttm;

# COMMAND ----------

# MAGIC %md
# MAGIC # Roll person level features into policy level

# COMMAND ----------

# MAGIC %md
# MAGIC ## LHC features @ policy level

# COMMAND ----------

print(f"Creating work table {ml_catalog}.{ml_schema}.churn_train_policy_lhc_{batch_process_id}_wrk")

# COMMAND ----------

spark.sql(f"""create or replace table {ml_catalog}.{ml_schema}.churn_train_policy_lhc_{batch_process_id}_wrk as
with tab_1 as (
select
    a.effective_dttm,
    a.policy_member_id,
    cast(split(a.policy_member_id, '-')[0] as int) as policy_id,
    cast(split(a.policy_member_id, '-')[1] as int) as person_id,
    a.policy_person_lhc_person_effective_age,
    a.policy_person_lhc_person_per,
    a.policy_person_lhc_membership_avg_per,
    to_date(a.policy_person_lhc_person_expiry_date, 'yyyyMMdd') as policy_person_lhc_person_expiry_date,
    to_date(a.policy_person_lhc_membership_expiry_date, 'yyyyMMdd') as policy_person_lhc_membership_expiry_date
from {ml_catalog}.{ml_schema}.policy_member_membershiplifetimehealthcover  a
inner join entity_policy_churn b
on to_date(a.effective_dttm) = to_date(b.effective_dttm)
and  cast(split(a.policy_member_id, '-')[0] as int) = b.Policy_Id
where a.policy_person_lhc_person_effective_age is not null 
  and a.policy_person_lhc_person_effective_age > 0
),
tab_2 as (
  select
    effective_dttm,
    policy_id,
    count(distinct person_id) as lhc_persons_cnt,
    min(policy_person_lhc_person_effective_age) as min_lhc_person_age,
    max(policy_person_lhc_person_effective_age) as max_lhc_person_age,
    avg(policy_person_lhc_person_effective_age) as avg_lhc_person_age,
    min(policy_person_lhc_person_per) as min_lhc_person,
    max(policy_person_lhc_person_per) as max_lhc_person,
    avg(policy_person_lhc_person_per) as avg_lhc_person, 
    min(policy_person_lhc_person_expiry_date) as min_policy_person_lhc_person_expiry_date,
    max(policy_person_lhc_person_expiry_date) as max_policy_person_lhc_person_expiry_date,
    min(policy_person_lhc_membership_expiry_date) as policy_person_lhc_membership_expiry_date
  from tab_1
  group by effective_dttm, policy_id
),
ranked as (
  select *,
    row_number() over (partition by effective_dttm, policy_id order by policy_id) as rn
  from tab_2
)
select *,
  datediff(min_policy_person_lhc_person_expiry_date, to_date(effective_dttm)) as days_to_min_lhc_person_expiry_date,
  datediff(max_policy_person_lhc_person_expiry_date, to_date(effective_dttm)) as days_to_max_lhc_person_expiry_date, 
  datediff(policy_person_lhc_membership_expiry_date, to_date(effective_dttm)) as days_to_lhc_membership_expiry_date
from ranked
where rn = 1
order by policy_id""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Age features @ policy level

# COMMAND ----------

print(f"Creating work table {ml_catalog}.{ml_schema}.churn_train_policy_age_{batch_process_id}_wrk")

# COMMAND ----------

spark.sql(f"""create or replace table {ml_catalog}.{ml_schema}.churn_train_policy_age_{batch_process_id}_wrk as
with tab_1 as (
  select
    a.effective_dttm as effective_dttm,
    cast(split(a.policy_member_id, '-')[0] as int) as policy_id,
    cast(split(a.policy_member_id, '-')[1] as int) as person_id,
    a.policy_person_adult_child,
    a.policy_person_is_female,
    a.policy_person_contributor_age,
    a.policy_person_min_age,
    a.policy_person_max_age,
    a.policy_person_without_contributor_adult_age_max,   
    a.policy_person_without_contributor_adult_age_min,  
    a.policy_person_avg_age,
    a.policy_person_adult_age_min,
    a.policy_person_adult_age_max,
    a.policy_person_female_child_age_max,
    a.policy_person_female_adult_age_max,
    a.policy_person_female_adult_age_min,
    a.policy_person_female_child_age_min,
    a.policy_person_male_child_age_max,
    a.policy_person_male_adult_age_max,
    a.policy_person_male_adult_age_min,
    a.policy_person_male_child_age_min,
    a.policy_person_child_age_min,
    a.policy_person_child_age_max
  from {ml_catalog}.{ml_schema}.policy_member_personalattributes a
  inner join entity_policy_churn b
    on date(a.effective_dttm) = date(b.effective_dttm)
    and cast(split(a.policy_member_id, '-')[0] as int) = b.policy_id
),
tab_2 as (
  select effective_dttm, policy_id,
    max(policy_person_contributor_age) as contributor_age,
    max(policy_person_min_age) as min_age,
    max(policy_person_max_age) as max_age,
    max(policy_person_avg_age) as avg_age,
    max(policy_person_without_contributor_adult_age_max) as without_contributor_adult_age_max,
    max(policy_person_without_contributor_adult_age_min) as without_contributor_adult_age_min,
    max(policy_person_adult_age_min) as adult_age_min,
    max(policy_person_adult_age_max) as adult_age_max,
    max(policy_person_female_child_age_max) as female_child_age_max,
    max(policy_person_female_adult_age_max) as female_adult_age_max,
    max(policy_person_female_adult_age_min) as female_adult_age_min,
    max(policy_person_female_child_age_min) as female_child_age_min,
    max(policy_person_male_child_age_max) as male_child_age_max,
    max(policy_person_male_adult_age_max) as male_adult_age_max,
    max(policy_person_male_adult_age_min) as male_adult_age_min,
    max(policy_person_male_child_age_min) as male_child_age_min,
    max(policy_person_child_age_min) as child_age_min,
    max(policy_person_child_age_max) as child_age_max
  from tab_1
  where policy_person_contributor_age is not null
  group by effective_dttm, policy_id
),
tab_3 as (
  select effective_dttm, policy_id,
    count(case when policy_person_adult_child = 'adult' and policy_person_is_female = 'Y' then 1 end) as female_adult_cnt
  from tab_1
  group by effective_dttm, policy_id
),
tab_4 as (
  select t2.*, coalesce(t3.female_adult_cnt, 0) as female_adult_cnt
  from tab_2 t2
  left join tab_3 t3
    on t2.effective_dttm = t3.effective_dttm and t2.policy_id = t3.policy_id
),
ranked as (
  select *,
    row_number() over (partition by effective_dttm, policy_id order by effective_dttm desc) as rn
  from tab_4
)
select effective_dttm, policy_id,
  contributor_age, min_age, max_age, avg_age,
  without_contributor_adult_age_max, without_contributor_adult_age_min,
  adult_age_min, adult_age_max,
  female_child_age_max, female_adult_age_max, female_adult_age_min, female_child_age_min,
  male_child_age_max, male_adult_age_max, male_adult_age_min, male_child_age_min,
  child_age_min, child_age_max,
  female_adult_cnt
from ranked
where rn = 1""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sales channel @ policy level

# COMMAND ----------

print(f"Creating work table {ml_catalog}.{ml_schema}.churn_train_policy_sales_channel_{batch_process_id}_wrk")

# COMMAND ----------

spark.sql(f"""create or replace table {ml_catalog}.{ml_schema}.churn_train_policy_sales_channel_{batch_process_id}_wrk as
with base as (
  select
    a.effective_dttm as effective_dttm,
    cast(split(a.policy_member_id, '-')[0] as int) as policy_id,
    a.policy_person_sales_channel_name as sales_channel_name 
  from {ml_catalog}.{ml_schema}.policy_member_saleschannel a
  inner join entity_policy_churn b
    on date(a.effective_dttm) = date(b.effective_dttm)
    and cast(split(a.policy_member_id, '-')[0] as int) = b.policy_id
  where a.policy_person_sales_channel_name is not null
),
agg as (
  select
    effective_dttm,
    policy_id,
    first(sales_channel_name, true) as sales_channel_name
  from base
  group by effective_dttm, policy_id
),
ranked as (
  select *,
    row_number() over (partition by effective_dttm, policy_id order by effective_dttm desc) as rn
  from agg
)
select effective_dttm, policy_id, sales_channel_name
from ranked
where rn = 1""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Hugo Inbound Interactions @ policy level

# COMMAND ----------

print(f"Creating work table {ml_catalog}.{ml_schema}.churn_train_policy_hugo_interactions_{batch_process_id}_wrk")

# COMMAND ----------

spark.sql(f"""create or replace table {ml_catalog}.{ml_schema}.churn_train_policy_hugo_interactions_{batch_process_id}_wrk as
with tab_1 as (
  select distinct
    CAST(PERSON_ID AS INT) AS person_id,
    CAST(MEMBER_NO AS INT) AS policy_id,
    START_DATE,
    END_DATE
  from {lakehouse_catalog}.brz_hugo.person_membership
  where edp_is_current = true and edp_record_type <> 'D'  -- sw: added
),
tab_2 as (
  select distinct
    t1.effective_dttm,
    t2.policy_id,
    t1.person_id,
    coalesce(t1.person_call_customer_service_cnt_1_month, 0) as call_customer_service_cnt_1_month,
    coalesce(t1.person_call_customer_service_cnt_3_month, 0) as call_customer_service_cnt_3_month,
    coalesce(t1.person_call_customer_service_cnt_6_month, 0) as call_customer_service_cnt_6_month,
    coalesce(t1.person_call_customer_service_cnt_9_month, 0) as call_customer_service_cnt_9_month,
    coalesce(t1.person_call_customer_service_cnt_12_month, 0) as call_customer_service_cnt_12_month,
    coalesce(t1.person_call_cover_review_cnt_1_month, 0) as call_cover_review_cnt_1_month,
    coalesce(t1.person_call_cover_review_cnt_3_month, 0) as call_cover_review_cnt_3_month,
    coalesce(t1.person_call_cover_review_cnt_6_month, 0) as call_cover_review_cnt_6_month,
    coalesce(t1.person_call_cover_review_cnt_9_month, 0) as call_cover_review_cnt_9_month,
    coalesce(t1.person_call_cover_review_cnt_12_month, 0) as call_cover_review_cnt_12_month,
    coalesce(t1.person_call_retention_cnt_1_month, 0) as call_retention_cnt_1_month,
    coalesce(t1.person_call_retention_cnt_3_month, 0) as call_retention_cnt_3_month,
    coalesce(t1.person_call_retention_cnt_6_month, 0) as call_retention_cnt_6_month,
    coalesce(t1.person_call_retention_cnt_9_month, 0) as call_retention_cnt_9_month,
    coalesce(t1.person_call_retention_cnt_12_month, 0) as call_retention_cnt_12_month,
    coalesce(t1.person_call_sales_cnt_1_month, 0) as call_sales_cnt_1_month,
    coalesce(t1.person_call_sales_cnt_3_month, 0) as call_sales_cnt_3_month,
    coalesce(t1.person_call_sales_cnt_6_month, 0) as call_sales_cnt_6_month,
    coalesce(t1.person_call_sales_cnt_9_month, 0) as call_sales_cnt_9_month,
    coalesce(t1.person_call_sales_cnt_12_month, 0) as call_sales_cnt_12_month,
    coalesce(t1.person_call_other_cnt_1_month, 0) as call_other_cnt_1_month,
    coalesce(t1.person_call_other_cnt_3_month, 0) as call_other_cnt_3_month,
    coalesce(t1.person_call_other_cnt_6_month, 0) as call_other_cnt_6_month,
    coalesce(t1.person_call_other_cnt_9_month, 0) as call_other_cnt_9_month,
    coalesce(t1.person_call_other_cnt_12_month, 0) as call_other_cnt_12_month,
    coalesce(t1.person_messaging_cnt_1_month, 0) as messaging_cnt_1_month,
    coalesce(t1.person_messaging_cnt_3_month, 0) as messaging_cnt_3_month,
    coalesce(t1.person_messaging_cnt_6_month, 0) as messaging_cnt_6_month,
    coalesce(t1.person_messaging_cnt_9_month, 0) as messaging_cnt_9_month,
    coalesce(t1.person_messaging_cnt_12_month, 0) as messaging_cnt_12_month,
    coalesce(t1.person_email_cnt_1_month, 0) as email_cnt_1_month,
    coalesce(t1.person_email_cnt_3_month, 0) as email_cnt_3_month,
    coalesce(t1.person_email_cnt_6_month, 0) as email_cnt_6_month,
    coalesce(t1.person_email_cnt_9_month, 0) as email_cnt_9_month,
    coalesce(t1.person_email_cnt_12_month, 0) as email_cnt_12_month,
    coalesce(t1.person_retail_visit_cnt_1_month, 0) as retail_visit_cnt_1_month,
    coalesce(t1.person_retail_visit_cnt_3_month, 0) as retail_visit_cnt_3_month,
    coalesce(t1.person_retail_visit_cnt_6_month, 0) as retail_visit_cnt_6_month,
    coalesce(t1.person_retail_visit_cnt_9_month, 0) as retail_visit_cnt_9_month,
    coalesce(t1.person_retail_visit_cnt_12_month, 0) as retail_visit_cnt_12_month,
    coalesce(t1.person_mybupa_login_cnt_1_month, 0) as mybupa_login_cnt_1_month,
    coalesce(t1.person_mybupa_login_cnt_3_month, 0) as mybupa_login_cnt_3_month,
    coalesce(t1.person_mybupa_login_cnt_6_month, 0) as mybupa_login_cnt_6_month,
    coalesce(t1.person_mybupa_login_cnt_9_month, 0) as mybupa_login_cnt_9_month,
    coalesce(t1.person_mybupa_login_cnt_12_month, 0) as mybupa_login_cnt_12_month,
    coalesce(t1.person_web_cnt_1_month, 0) as web_cnt_1_month,
    coalesce(t1.person_web_cnt_3_month, 0) as web_cnt_3_month,
    coalesce(t1.person_web_cnt_6_month, 0) as web_cnt_6_month,
    coalesce(t1.person_web_cnt_9_month, 0) as web_cnt_9_month,
    coalesce(t1.person_web_cnt_12_month, 0) as web_cnt_12_month
  from {ml_catalog}.{ml_schema}.person_hugoinboundinteractions t1
  left join tab_1 t2
  on t1.person_id = t2.person_id
  and to_date(t2.START_DATE) <= to_date(t1.effective_dttm)
  and (to_date(t2.END_DATE) >= to_date(t1.effective_dttm) or t2.END_DATE is null)
),
agg as (
select distinct a.effective_dttm,
  a.policy_id,
  sum(a.call_customer_service_cnt_1_month) as call_customer_service_cnt_1_month,
  sum(a.call_customer_service_cnt_3_month) as call_customer_service_cnt_3_month,
  sum(a.call_customer_service_cnt_6_month) as call_customer_service_cnt_6_month,
  sum(a.call_customer_service_cnt_9_month) as call_customer_service_cnt_9_month,
  sum(a.call_customer_service_cnt_12_month) as call_customer_service_cnt_12_month,
  sum(a.call_cover_review_cnt_1_month) as call_cover_review_cnt_1_month,
  sum(a.call_cover_review_cnt_3_month) as call_cover_review_cnt_3_month,
  sum(a.call_cover_review_cnt_6_month) as call_cover_review_cnt_6_month,
  sum(a.call_cover_review_cnt_9_month) as call_cover_review_cnt_9_month,
  sum(a.call_cover_review_cnt_12_month) as call_cover_review_cnt_12_month,
  sum(a.call_retention_cnt_1_month) as call_retention_cnt_1_month,
  sum(a.call_retention_cnt_3_month) as call_retention_cnt_3_month,
  sum(a.call_retention_cnt_6_month) as call_retention_cnt_6_month,
  sum(a.call_retention_cnt_9_month) as call_retention_cnt_9_month,
  sum(a.call_retention_cnt_12_month) as call_retention_cnt_12_month,
  sum(a.call_sales_cnt_1_month) as call_sales_cnt_1_month,
  sum(a.call_sales_cnt_3_month) as call_sales_cnt_3_month,
  sum(a.call_sales_cnt_6_month) as call_sales_cnt_6_month,
  sum(a.call_sales_cnt_9_month) as call_sales_cnt_9_month,
  sum(a.call_sales_cnt_12_month) as call_sales_cnt_12_month,
  sum(a.call_other_cnt_1_month) as call_other_cnt_1_month,
  sum(a.call_other_cnt_3_month) as call_other_cnt_3_month,
  sum(a.call_other_cnt_6_month) as call_other_cnt_6_month,
  sum(a.call_other_cnt_9_month) as call_other_cnt_9_month,
  sum(a.call_other_cnt_12_month) as call_other_cnt_12_month,
  sum(a.messaging_cnt_1_month) as messaging_cnt_1_month,
  sum(a.messaging_cnt_3_month) as messaging_cnt_3_month,
  sum(a.messaging_cnt_6_month) as messaging_cnt_6_month,
  sum(a.messaging_cnt_9_month) as messaging_cnt_9_month,
  sum(a.messaging_cnt_12_month) as messaging_cnt_12_month,
  sum(a.email_cnt_1_month) as email_cnt_1_month,
  sum(a.email_cnt_3_month) as email_cnt_3_month,
  sum(a.email_cnt_6_month) as email_cnt_6_month,
  sum(a.email_cnt_9_month) as email_cnt_9_month,
  sum(a.email_cnt_12_month) as email_cnt_12_month,
  sum(a.retail_visit_cnt_1_month) as retail_visit_cnt_1_month,
  sum(a.retail_visit_cnt_3_month) as retail_visit_cnt_3_month,
  sum(a.retail_visit_cnt_6_month) as retail_visit_cnt_6_month,
  sum(a.retail_visit_cnt_9_month) as retail_visit_cnt_9_month,
  sum(a.retail_visit_cnt_12_month) as retail_visit_cnt_12_month,
  sum(a.mybupa_login_cnt_1_month) as mybupa_login_cnt_1_month,
  sum(a.mybupa_login_cnt_3_month) as mybupa_login_cnt_3_month,
  sum(a.mybupa_login_cnt_6_month) as mybupa_login_cnt_6_month,
  sum(a.mybupa_login_cnt_9_month) as mybupa_login_cnt_9_month,
  sum(a.mybupa_login_cnt_12_month) as mybupa_login_cnt_12_month,
  sum(a.web_cnt_1_month) as web_cnt_1_month,
  sum(a.web_cnt_3_month) as web_cnt_3_month,
  sum(a.web_cnt_6_month) as web_cnt_6_month,
  sum(a.web_cnt_9_month) as web_cnt_9_month,
  sum(a.web_cnt_12_month) as web_cnt_12_month
from tab_2 a
inner join entity_policy_churn b
on to_date(a.effective_dttm) = to_date(b.effective_dttm)
and a.policy_id = b.policy_id
where a.policy_id is not null
group by a.effective_dttm, a.policy_id
),
ranked as (
  select *,
    row_number() over (partition by effective_dttm, policy_id order by effective_dttm desc) as rn
  from agg
)
select * from ranked 
where rn = 1""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## SEIFA @ policy level

# COMMAND ----------

print(f"Creating work table {ml_catalog}.{ml_schema}.churn_train_policy_seifa_{batch_process_id}_wrk")

# COMMAND ----------

spark.sql(f"""create or replace table {ml_catalog}.{ml_schema}.churn_train_policy_seifa_{batch_process_id}_wrk as
with tab_1 as (
  select distinct
    a.effective_dttm,
    CAST(a.policy_person_membership_details_member_no as INT) as policy_id,
    a.policy_person_membership_details_person_id,
    a.policy_person_membership_details_membership_status,
    a.policy_person_membership_details_is_ceased,
    a.policy_person_membership_details_relationship,
    to_date(a.policy_person_membership_details_start_date, 'yyyyMMdd') as policy_person_membership_details_start_date, 
    to_date(a.policy_person_membership_details_end_date, 'yyyyMMdd') as policy_person_membership_details_end_date
  from {ml_catalog}.{ml_schema}.policy_member_personmembershipdetails a
  inner join entity_policy_churn b
  on to_date(a.effective_dttm) = to_date(b.effective_dttm)
  and CAST(a.policy_person_membership_details_member_no as INT) = b.policy_id
  where a.policy_person_membership_details_is_ceased = 'N'
    and a.policy_person_membership_details_relationship = 'Contributor'
    and (
      (a.effective_dttm between to_date(a.policy_person_membership_details_start_date, 'yyyyMMdd') and to_date(a.policy_person_membership_details_end_date, 'yyyyMMdd'))
      or (a.effective_dttm >= to_date(a.policy_person_membership_details_start_date, 'yyyyMMdd') and to_date(a.policy_person_membership_details_end_date, 'yyyyMMdd') is null)
    )
),
joined as (
  select distinct
    t1.effective_dttm,
    t2.policy_id,
    t1.person_id,
    t2.policy_person_membership_details_relationship,
    t1.person_location_state,
    t1.person_irsd_score_2021 as irsd_score_2021,
    t1.person_irsd_decile_2021 as irsd_decile_2021,
    t1.person_irsad_score_2021 as irsad_score_2021,
    t1.person_irsad_decile_2021 as irsad_decile_2021,
    t1.person_ier_score_2021 as ier_score_2021,
    t1.person_ier_decile_2021 as ier_decile_2021,
    t1.person_ieo_score_2021 as ieo_score_2021,
    t1.person_ieo_decile_2021 as ieo_decile_2021
  from {ml_catalog}.{ml_schema}.person_seifasa1sa2 t1
  inner join tab_1 t2
  on t1.person_id = t2.policy_person_membership_details_person_id 
    and t1.effective_dttm = t2.effective_dttm
  where t1.person_location_state is not null
),
final as (
  select *,
    row_number() over (partition by effective_dttm, policy_id order by policy_id) as rn
  from joined
)
select * from final
where rn = 1""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create primary key for newly created feature tables

# COMMAND ----------

import textwrap

tables = [
    f"churn_train_policy_age_{batch_process_id}_wrk",
    f"churn_train_policy_lhc_{batch_process_id}_wrk",
    f"churn_train_policy_sales_channel_{batch_process_id}_wrk",
    f"churn_train_policy_hugo_interactions_{batch_process_id}_wrk",
    f"churn_train_policy_seifa_{batch_process_id}_wrk"
]

table_names = [f"{ml_catalog}.{ml_schema}.{t}" for t in tables]

sql_template = textwrap.dedent("""
    ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {pk_name};
    ALTER TABLE {table} ALTER COLUMN policy_id SET NOT NULL;
    ALTER TABLE {table} ALTER COLUMN effective_dttm SET NOT NULL;
    ALTER TABLE {table} ADD CONSTRAINT {pk_name} PRIMARY KEY (policy_id, effective_dttm TIMESERIES) NOT ENFORCED;
""")

def apply_constraints(table):
    pk_name = table.split('.')[-1] + "_pk"
    sql_commands = sql_template.format(table=table, pk_name=pk_name)
    for stmt in sql_commands.strip().split(";"):
        if stmt.strip():
            spark.sql(stmt)

for table in table_names:
    apply_constraints(table)

# COMMAND ----------

# MAGIC %md
# MAGIC # Add features from lookups

# COMMAND ----------

feature_lookups_policy = [
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.policy_membershiporgprofile",
        feature_names=['policy_org_type', 'policy_org_sub_type', 'policy_org_bupa_staff', 'policy_org_corp_voluntary', 'policy_org_corp_subsidised', 'policy_org_corp_split_bill', 'policy_org_google', 'policy_org_defence'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.policy_memberfinancialstatus",
        feature_names=['policy_member_financial_status'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.policy_hicoverattributes",
        feature_names=[
          'policy_hosp_prod_desc', 'policy_ancillary_product_id', 'policy_national_pharmacy_product_id', 'policy_is_hosp_prod_rank', 'policy_is_hosp_prod_tier', 'policy_is_hosp_prod_excess_amt', 
          'policy_is_hosp_prod_copay', 'policy_is_hosp_prod_corp', 'policy_is_hosp_prod_off_sale', 'policy_is_ancl_prod_desc', 'policy_is_ancl_prod_rank', 'policy_is_ancl_prod_tier', 'policy_is_ancl_prod_corp', 'policy_is_ancl_prod_off_sale', 
          'policy_is_ancl_prod_srv_sel', 'policy_is_ancl_prod_gap_free', 'policy_overseas_type'
          ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.policy_paymentdetails",
        feature_names=['policy_payment_arrangement'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.policy_paymentfrequency",
        feature_names=['policy_payment_frequency'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.policy_lifestagesegment",
        feature_names=['policy_lifestage_segment', 'policy_lifestage_segment_group'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.policy_suspensionactivity",
        feature_names=['policy_is_hi_suspension_fh_start_date', 'policy_is_hi_suspension_fh_end_date'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.policy_ancclaims",
        feature_names=[
            'policy_num_prev_anc_claims_12_month', 'policy_total_prev_anc_benefit_3_month', 'policy_total_prev_anc_benefit_6_month', 'policy_total_prev_anc_benefit_12_month', 'policy_total_prev_anc_benefit_24_month',
            'policy_max_prev_anc_benefit_3_month', 'policy_max_prev_anc_benefit_6_month', 'policy_max_prev_anc_benefit_12_month', 'policy_max_prev_anc_benefit_24_month',
            'policy_min_prev_anc_benefit_3_month', 'policy_min_prev_anc_benefit_6_month', 'policy_min_prev_anc_benefit_12_month', 'policy_min_prev_anc_benefit_24_month',
            'policy_avg_prev_anc_benefit_3_month', 'policy_avg_prev_anc_benefit_6_month', 'policy_avg_prev_anc_benefit_12_month', 'policy_avg_prev_anc_benefit_24_month',
            'policy_total_prev_anc_service_3_month', 'policy_total_prev_anc_service_6_month', 'policy_total_prev_anc_service_12_month', 'policy_total_prev_anc_service_24_month',
            'policy_max_prev_anc_service_3_month', 'policy_max_prev_anc_service_6_month', 'policy_max_prev_anc_service_12_month', 'policy_max_prev_anc_service_24_month',
            'policy_min_prev_anc_service_3_month', 'policy_min_prev_anc_service_6_month', 'policy_min_prev_anc_service_12_month', 'policy_min_prev_anc_service_24_month',
            'policy_avg_prev_anc_service_3_month', 'policy_avg_prev_anc_service_6_month', 'policy_avg_prev_anc_service_12_month', 'policy_avg_prev_anc_service_24_month',
            'policy_total_prev_anc_outofpocket_3_month', 'policy_total_prev_anc_outofpocket_6_month', 'policy_total_prev_anc_outofpocket_12_month', 'policy_total_prev_anc_outofpocket_24_month',
            'policy_max_prev_anc_outofpocket_3_month', 'policy_max_prev_anc_outofpocket_6_month', 'policy_max_prev_anc_outofpocket_12_month', 'policy_max_prev_anc_outofpocket_24_month',
            'policy_min_prev_anc_outofpocket_3_month', 'policy_min_prev_anc_outofpocket_6_month', 'policy_min_prev_anc_outofpocket_12_month', 'policy_min_prev_anc_outofpocket_24_month',
            'policy_avg_prev_anc_outofpocket_3_month', 'policy_avg_prev_anc_outofpocket_6_month', 'policy_avg_prev_anc_outofpocket_12_month', 'policy_avg_prev_anc_outofpocket_24_month'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.policy_med_claims",
        feature_names=[
            'policy_total_prev_med_episodes_12_month', 'policy_total_prev_med_episodes_24_month', 'policy_total_prev_med_benefit_12_month', 'policy_total_prev_med_benefit_24_month', 'policy_max_prev_med_benefit_12_month', 'policy_max_prev_med_benefit_24_month', 'policy_min_prev_med_benefit_12_month', 'policy_min_prev_med_benefit_24_month', 'policy_avg_prev_med_benefit_12_month', 'policy_avg_prev_med_benefit_24_month', 'policy_total_prev_med_service_12_month', 'policy_total_prev_med_service_24_month', 'policy_max_prev_med_service_12_month', 'policy_max_prev_med_service_24_month', 'policy_min_prev_med_service_12_month', 'policy_min_prev_med_service_24_month', 'policy_avg_prev_med_service_12_month', 'policy_avg_prev_med_service_24_month', 'policy_total_prev_med_outofpocket_12_month', 'policy_total_prev_med_outofpocket_24_month', 'policy_max_prev_med_outofpocket_12_month', 'policy_max_prev_med_outofpocket_24_month', 'policy_min_prev_med_outofpocket_12_month', 'policy_min_prev_med_outofpocket_24_month', 'policy_avg_prev_med_outofpocket_12_month', 'policy_avg_prev_med_outofpocket_24_month'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(     
        table_name=f"{ml_catalog}.{ml_schema}.policy_hos_claims",
        feature_names=[
            'policy_num_prev_hos_claims_12_month', 'policy_total_prev_hos_benefit_12_month', 'policy_total_prev_hos_benefit_24_month', 'policy_max_prev_hos_benefit_12_month', 'policy_max_prev_hos_benefit_24_month', 'policy_min_prev_hos_benefit_12_month', 'policy_min_prev_hos_benefit_24_month', 'policy_avg_prev_hos_benefit_12_month', 'policy_avg_prev_hos_benefit_24_month', 'policy_total_prev_hos_days_12_month', 'policy_total_prev_hos_days_24_month', 'policy_max_prev_hos_days_12_month', 'policy_max_prev_hos_days_24_month', 'policy_min_prev_hos_days_12_month', 'policy_min_prev_hos_days_24_month', 'policy_avg_prev_hos_days_12_month', 'policy_avg_prev_hos_days_24_month', 'policy_total_prev_hos_outofpocket_12_month', 'policy_total_prev_hos_outofpocket_24_month', 'policy_max_prev_hos_outofpocket_12_month', 'policy_max_prev_hos_outofpocket_24_month', 'policy_min_prev_hos_outofpocket_12_month', 'policy_min_prev_hos_outofpocket_24_month', 'policy_avg_prev_hos_outofpocket_12_month', 'policy_avg_prev_hos_outofpocket_24_month'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.policy_countadultsdependents",
        feature_names=[
            'policy_count_of_adults',
            'policy_count_of_dependents',
            'policy_count_of_dependents_over_18',
            'policy_count_of_persons_covered'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.churn_train_policy_lhc_{batch_process_id}_wrk",
        feature_names=[
            'lhc_persons_cnt', 'min_lhc_person_age', 'max_lhc_person_age', 'avg_lhc_person_age', 'min_lhc_person', 'max_lhc_person', 'avg_lhc_person', 'min_policy_person_lhc_person_expiry_date', 'max_policy_person_lhc_person_expiry_date', 
            'policy_person_lhc_membership_expiry_date', 'days_to_min_lhc_person_expiry_date', 'days_to_max_lhc_person_expiry_date', 'days_to_lhc_membership_expiry_date'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.churn_train_policy_age_{batch_process_id}_wrk",
        feature_names=[ 
            'contributor_age', 'min_age', 'max_age', 'without_contributor_adult_age_max', 'without_contributor_adult_age_min', 'avg_age', 'adult_age_min', 'adult_age_max', 'female_child_age_max', 'female_adult_age_max', 'female_adult_age_min', 'female_child_age_min', 
            'male_child_age_max', 'male_adult_age_max', 'male_adult_age_min', 'male_child_age_min', 'child_age_min', 'child_age_max', 'female_adult_cnt'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.churn_train_policy_sales_channel_{batch_process_id}_wrk",
        feature_names=['sales_channel_name'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.churn_train_policy_hugo_interactions_{batch_process_id}_wrk",
        feature_names=[
            'call_customer_service_cnt_1_month', 'call_customer_service_cnt_3_month', 'call_customer_service_cnt_6_month', 'call_customer_service_cnt_9_month', 'call_customer_service_cnt_12_month',
            'call_cover_review_cnt_1_month', 'call_cover_review_cnt_3_month', 'call_cover_review_cnt_6_month', 'call_cover_review_cnt_9_month', 'call_cover_review_cnt_12_month',
            'call_retention_cnt_1_month', 'call_retention_cnt_3_month', 'call_retention_cnt_6_month', 'call_retention_cnt_9_month', 'call_retention_cnt_12_month',
            'call_sales_cnt_1_month', 'call_sales_cnt_3_month', 'call_sales_cnt_6_month', 'call_sales_cnt_9_month', 'call_sales_cnt_12_month',
            'call_other_cnt_1_month', 'call_other_cnt_3_month', 'call_other_cnt_6_month', 'call_other_cnt_9_month', 'call_other_cnt_12_month',
            'messaging_cnt_1_month', 'messaging_cnt_3_month', 'messaging_cnt_6_month', 'messaging_cnt_9_month', 'messaging_cnt_12_month',
            'email_cnt_1_month', 'email_cnt_3_month', 'email_cnt_6_month', 'email_cnt_9_month', 'email_cnt_12_month',
            'retail_visit_cnt_1_month', 'retail_visit_cnt_3_month', 'retail_visit_cnt_6_month', 'retail_visit_cnt_9_month', 'retail_visit_cnt_12_month',
            'mybupa_login_cnt_1_month', 'mybupa_login_cnt_3_month', 'mybupa_login_cnt_6_month', 'mybupa_login_cnt_9_month', 'mybupa_login_cnt_12_month',
            'web_cnt_1_month', 'web_cnt_3_month', 'web_cnt_6_month', 'web_cnt_9_month', 'web_cnt_12_month'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.churn_train_policy_seifa_{batch_process_id}_wrk",
        feature_names=[
            'policy_person_membership_details_relationship', 'person_location_state', 'irsd_score_2021', 'irsd_decile_2021', 'irsad_score_2021', 'irsad_decile_2021', 'ier_score_2021', 'ier_decile_2021', 'ieo_score_2021', 'ieo_decile_2021'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    )
]

# COMMAND ----------

training_set = client.create_training_set(
    df=spark.table("entity_policy_churn"),
    feature_lookups=feature_lookups_policy,
    label=None,
    exclude=[]
)

# COMMAND ----------

from pyspark import StorageLevel

features_df = training_set.load_df().persist(StorageLevel.MEMORY_AND_DISK)

# COMMAND ----------

# MAGIC %md
# MAGIC # Further data manipulation

# COMMAND ----------

# DBTITLE 1,Data manipulations
tenure_days = datediff(to_date(col("effective_dttm")), to_date(col("Policy_Start_Dt")))
tenure_years = floor(tenure_days / 365)
tenure_months = floor(tenure_days / 30.42)

propensity_df = (
  features_df
  .withColumn("TENURE_DAYS", tenure_days)
  .withColumn("TENURE_YEARS", tenure_years)
  .withColumn("TENURE_MONTHS", tenure_months)
  .withColumn("Ancl_group_CorporateAncillaryOffsale",
              when((col("policy_is_ancl_prod_off_sale") == "Y") & (col("policy_is_ancl_prod_corp") == "Y"), lit("Y"))
              )
  .withColumn("Ancl_group_CorporateAncillaryOnsale",
              when(col("policy_is_ancl_prod_off_sale").isNull() & (col("policy_is_ancl_prod_corp") == "Y"), lit("Y"))
              )
  .withColumn("Ancl_group_NoAncillary",
              when(col("policy_ancillary_product_id").isNull(), lit("Y"))
              )
  .withColumn("Ancl_group_RetailAncillaryOffsale",
              when((col("policy_is_ancl_prod_off_sale") == "Y") & col("policy_is_ancl_prod_corp").isNull(), lit("Y"))
              )
  .withColumn("Ancl_group_RetailAncillaryOnsale",
              when(col("policy_is_ancl_prod_off_sale").isNull() & col("policy_is_ancl_prod_corp").isNull(), lit("Y"))
              )
  .withColumn("Hosp_group_CorporateHospitalOffsale",
              when((col("policy_is_hosp_prod_off_sale") == "Y") & (col("policy_is_hosp_prod_corp") == "Y"), lit("Y"))
              )
  .withColumn("Hosp_group_CorporateHospitalOnsale",
              when(col("policy_is_hosp_prod_off_sale").isNull() & (col("policy_is_hosp_prod_corp") == "Y"), lit("Y"))
              )
  .withColumn("Hosp_group_NoHospital",
              when(col("Hospital_Product_Id").isNull(), lit("Y"))
              )
  .withColumn("Hosp_group_OverseasHospitalOnsale",
              when(col("policy_is_hosp_prod_off_sale").isNull() & (col("policy_overseas_type") == "Y"), lit("Y"))
              )
  .withColumn("Hosp_group_RetailHospitalOffsale",
              when((col("policy_is_hosp_prod_off_sale") == "Y") & col("policy_is_hosp_prod_corp").isNull(), lit("Y"))
              )
  .withColumn("Hosp_group_RetailHospitalOnsale",
              when(col("policy_is_hosp_prod_off_sale").isNull() & col("policy_is_hosp_prod_corp").isNull(), lit("Y"))
              )
  .withColumn("MEMBERSHIP_STATUS_SUSPENDED",
              when(col("policy_member_financial_status") == "S", lit("Y"))
              )
    # New suspension duration columns
  .withColumn(
    "DAYS_FinSusp",
    datediff(
      to_date(col("policy_is_hi_suspension_fh_end_date"), "yyyyMMdd"),
      to_date(col("policy_is_hi_suspension_fh_start_date"), "yyyyMMdd")
      )
    )
  .withColumn(
    "NUM_DAYS_Since_Latest_FinSusp",
    datediff(
      to_date(col("effective_dttm")),
      to_date(col("policy_is_hi_suspension_fh_start_date"), "yyyyMMdd")
      )
    )
)


# Renaming Columns 
rename_map = {
    **{c: c.replace("policy_", "") for c in propensity_df.columns
       if c.startswith("policy_") and "_prev_" in c},
}

# Apply it using withColumnRenamed
for old_col, new_col in rename_map.items():
    propensity_df = propensity_df.withColumnRenamed(old_col, new_col)

propensity_df = propensity_df.select("*")

# COMMAND ----------

unique_records_df = propensity_df.dropDuplicates(['policy_id', 'effective_dttm'])

# COMMAND ----------

# DBTITLE 1,Target Variable - Cancelled
spark.sql(f"""
CREATE OR REPLACE TEMPORARY VIEW CANCELLED AS
WITH ceased AS (
    SELECT
        MEMBERSHIP_NO,
        CAST(START_DATE AS DATE) AS MEMBERSHIP_END_DATE,  -- Effective Date of cessation
        REASON_ID,
        AUDIT_ID,
        CAST(AUDIT_TIMESTAMP AS DATE) AS CANCEL_PROC_DATE -- Process Date of cessation
    FROM {lakehouse_catalog}.brz_hugo.membership_cessation
    WHERE edp_Record_Type <> 'D'
      AND edp_Is_Current = TRUE
      AND end_date IS NULL -- It means the cessation is not reversed
),
ceased_reason AS (
    SELECT
        REF_DATA_ITEM_ID, -- equivalent to REASON_ID in bdp4_prod_lh.brz_hugo.membership_cessation
        GROUP_ID,
        LONG_DESCRIPTION
    FROM {lakehouse_catalog}.brz_hugo.ref_data_item_tab
    WHERE edp_Record_Type <> 'D'
      AND edp_Is_Current = TRUE
      AND GROUP_ID = 10
)
SELECT
    t1.MEMBERSHIP_NO,
    t1.MEMBERSHIP_END_DATE,
    t1.CANCEL_PROC_DATE,
    t2.LONG_DESCRIPTION AS CANCEL_REASON,
    CASE
        WHEN t2.LONG_DESCRIPTION IN (
            'Contributor Deceased',
            'Internal Transfers',
            'Moving Overseas',
            'Veterans Gold Card',
            'Duplicate Enrolment'
        ) THEN 0
        ELSE 1
    END AS RETAINABLE,
    CASE
        WHEN t1.CANCEL_PROC_DATE <= t1.MEMBERSHIP_END_DATE THEN t1.CANCEL_PROC_DATE
        ELSE t1.MEMBERSHIP_END_DATE
    END AS DROP_DATE
FROM ceased t1
LEFT JOIN ceased_reason t2
    ON t1.REASON_ID = t2.REF_DATA_ITEM_ID
""")

# COMMAND ----------

# DBTITLE 1,Target Variable - Switch_tab
spark.sql(f"""
CREATE OR REPLACE TEMPORARY VIEW switch_tab AS

WITH task_identifier_fields AS (
    SELECT
        VisionTaskId,
        Value,
        IdentifierFieldId
    FROM {lakehouse_catalog}.brz_vision.taskidentifierfields
    WHERE Edp_Is_Current = TRUE
      AND Edp_Record_Type <> 'D'
),

vision_tasks AS (
    SELECT
        Created_Aet,
        TaskStatusId,
        TaskId,
        VisionTaskId,
        TaskTypeId
    FROM {lakehouse_catalog}.brz_vision.visiontasks
    WHERE Edp_Is_Current = TRUE
      AND Edp_Record_Type <> 'D'
),

hugo_customer_info AS (
    SELECT
        Create_Date,
        Category_Id,
        Policy_Id,
        Description_Text_Id
    FROM {lakehouse_catalog}.brz_hugo.customer_info
    WHERE Edp_Is_Current = TRUE
      AND Edp_Record_Type <> 'D'
),

-- Extract Member Number
task_identifier_fields_member_no AS (
    SELECT
        VisionTaskId,
        Value AS Member_No
    FROM task_identifier_fields
    WHERE IdentifierFieldId IN (141)
),

-- Extract Other Fund
task_identifier_fields_other_fund AS (
    SELECT
        VisionTaskId,
        Value AS Other_Fund
    FROM task_identifier_fields
    WHERE IdentifierFieldId IN (6)
),

-- Combine Member No and Other Fund
task_identifier_fields_final AS (
    SELECT
        tif_mem.VisionTaskId,
        tif_mem.Member_No,
        tif_of.Other_Fund
    FROM task_identifier_fields_member_no tif_mem
    LEFT JOIN task_identifier_fields_other_fund tif_of
        ON tif_mem.VisionTaskId = tif_of.VisionTaskId
),

-- Consolidated Cancellations
cancellations AS (
    -- Vision cancellations
    SELECT
        DATE_FORMAT(TO_DATE(vt.Created_Aet), "yyyyMMdd") AS Cancel_Request_Received_Date,
        TO_TIMESTAMP(vt.Created_Aet) AS Create_Date_Time,
        'Vision' AS Cancel_Request_Category,
        1 AS Cancel_Request_Category_Rank,
        LTRIM('0', tif.Member_No) AS Cancel_Request_Member_No,
        UPPER(tif.Other_Fund) AS Cancel_Request_Other_Fund,
        CASE
            WHEN vt.TaskStatusId = 1 THEN 'Open'
            WHEN vt.TaskStatusId = 2 THEN 'Closed'
        END AS Cancel_Request_Status,
        vt.TaskId AS Cancel_Request_Task_Id,
        vt.VisionTaskId AS Id
    FROM vision_tasks vt
    INNER JOIN task_identifier_fields_final tif
        ON vt.VisionTaskId = tif.VisionTaskId
       AND vt.TaskTypeId = 379  -- Unique ID for Vision Task

    UNION ALL

    -- CS / Retail cancellations
    SELECT
        DATE_FORMAT(TO_DATE(ci.Create_Date), "yyyyMMdd") AS Cancel_Request_Received_Date,
        TO_TIMESTAMP(ci.Create_Date) AS Create_Date_Time,
        CASE
            WHEN ci.Category_Id = 1843 THEN 'CS'
            WHEN ci.Category_Id = 1790 THEN 'Retail'
        END AS Cancel_Request_Category,
        CASE
            WHEN ci.Category_Id = 1843 THEN 2
            WHEN ci.Category_Id = 1790 THEN 3
        END AS Cancel_Request_Category_Rank,
        LTRIM('0', ci.Policy_Id) AS Cancel_Request_Member_No,
        NULL AS Cancel_Request_Other_Fund,
        NULL AS Cancel_Request_Status,
        NULL AS Cancel_Request_Task_Id,
        INT(ci.Description_Text_Id) AS Id
    FROM hugo_customer_info ci
    WHERE ci.Category_Id IN (1843, 1790)
)

SELECT *
FROM cancellations""")


# COMMAND ----------
# # DBTITLE 1,Further manipulation: Cash Rate, HLR & Target Variable
from pyspark.sql import Window as W

cash_rate_df = (
    unique_records_df.select("effective_date").distinct()
    .alias("dates")
    .join(
        spark.table(f"{lakehouse_catalog}.brz_rdm.financial_interest_rate_money_market")
        .withColumn("Series_ID", F.to_date("Series_ID"))
        .alias("cash"),
        F.col("cash.Series_ID") <= F.col("dates.effective_date"),
        how="left"
    )
    .withColumn("rn", F.row_number().over(W.partitionBy("dates.effective_date").orderBy(F.col("cash.Series_ID").desc())))
    .filter(F.col("rn") == 1)
    .select(F.col("dates.effective_date").alias("cash_effective_date"), 
            F.col("cash.FIRMMCRTD").alias("cash_rate_target"))
)

housing_rate_df = (
    spark.table(f"{lakehouse_catalog}.brz_rdm.financial_lending_rate_housing")
    .withColumn("Series_ID", F.to_date("Series_ID"))
    .select(
        F.last_day(F.add_months(F.col("Series_ID"), -2)).alias("date_HLR_2m_prior"),
        F.col("FLRHOOTL").alias("housing_lending_rate")
    )
)

# COMMAND ----------
cols_to_exclude = [
    "Hospital_Product_Id", "Hospital_Product_Rank",
    "Extras_Product_Id", "Extras_Product_Rank",
    "Pharmacy_Product_Id", "Pharmacy_Product_Rank",
    "person_location_state", "Family_Type"
]

features_df = (
    unique_records_df.alias("u")
    .join(cash_rate_df.alias("c"), 
          F.col("u.effective_date") == F.col("c.cash_effective_date"), "left")
    .join(housing_rate_df.alias("h"), 
          F.col("u.effective_date") == F.col("h.date_HLR_2m_prior"), "left")
    .select(
        *[c for c in unique_records_df.columns if c not in cols_to_exclude],
        F.col("Hospital_Product_Id").cast("int").alias("Hospital_Product_Id"),
        F.col("Hospital_Product_Rank").cast("int").alias("Hospital_Product_Rank"),
        F.col("Extras_Product_Id").cast("int").alias("Extras_Product_Id"),
        F.col("Extras_Product_Rank").cast("int").alias("Extras_Product_Rank"),
        F.col("Pharmacy_Product_Id").cast("int").alias("Pharmacy_Product_Id"),
        F.col("Pharmacy_Product_Rank").cast("int").alias("Pharmacy_Product_Rank"),
        F.when(F.col("person_location_state").isNull() | (F.col("person_location_state") == "OT"), "NSW")
         .when(F.col("person_location_state") == "ACT", "NSW")
         .otherwise(F.col("person_location_state")).alias("state"),
        F.when(F.col("Family_Type").isNull(), "Single").otherwise(F.col("Family_Type")).alias("Family_Type"),
        F.col("cash_rate_target"),
        F.col("housing_lending_rate")
    )
    .withColumn("effective_date", F.to_date(F.col("u.effective_date")))
)

# COMMAND ----------

dropper_df = (
    features_df.alias("f")
    .join(
        spark.table("CANCELLED")
        .withColumn("DROP_DATE", F.to_date(F.col("DROP_DATE")))
        .alias("c"),
        F.col("f.policy_id") == F.col("c.MEMBERSHIP_NO"),
        how="left"
    )
    .withColumn(
        "Dropper_Target",
        F.when(
            (F.col("c.DROP_DATE").between(F.col("f.effective_date"), F.date_add(F.col("f.effective_date"), 90))) &
            (F.col("c.RETAINABLE") == 1) &
            (F.col("c.CANCEL_REASON") != "Joining Another Fund"),
            1
        ).otherwise(0)
    )
)

# Sub: cancel requests within next 90 days of effective_date
switch_agg_df = (
    dropper_df.alias("d")
    .join(
        spark.table("switch_tab")
        .withColumn("Cancel_Request_Received_Date", F.to_date("Cancel_Request_Received_Date", "yyyyMMdd"))
        .alias("s"),
        (F.col("d.policy_id") == F.col("s.Cancel_Request_Member_No")) &
        (F.col("s.Cancel_Request_Received_Date").between(F.col("d.effective_date"), F.date_add(F.col("d.effective_date"), 90))),
        how="left"
    )
    .where(F.col("s.Cancel_Request_Received_Date").isNotNull())
    .groupBy(F.col("s.Cancel_Request_Member_No"), F.col("d.effective_date"))
    .agg(F.count(F.lit(1)).alias("cnt_cancel_requests"))
)

final_target_df = (
    dropper_df.alias("d")
    .join(
        switch_agg_df.alias("s"),
        (F.col("d.policy_id") == F.col("s.Cancel_Request_Member_No")) &
        (F.col("d.effective_date") == F.col("s.effective_date")),
        how="left"
    )
    .select(
        "d.*",
        F.coalesce(F.col("s.cnt_cancel_requests"), F.lit(0)).alias("cancel_requests_next_90d_cnt"),
        F.when(F.col("s.cnt_cancel_requests") > 0, 1).otherwise(0).alias("Switch_Target")
    )
)

# COMMAND ----------
# Compute first day of start month and last day of end month
start_date_first = F.trunc(F.to_date(F.lit(train_start_date)), "month")  # first day of month
end_date_last = F.last_day(
    F.add_months(F.trunc(F.to_date(F.lit(train_start_date)), "month"), int(num_of_months))
)  # last day of target month

# Apply filter
final_target_df = final_target_df.filter(
    (F.col("effective_date") >= start_date_first) &
    (F.col("effective_date") <= end_date_last)
)

# COMMAND ----------

final_df = validate_schema_and_reorder(final_target_df)
final_df = final_df \
              .withColumn("effective_date", F.to_date(F.col("effective_dttm"))) \
              .dropDuplicates(['policy_id','effective_date'])

# COMMAND ----------
final_df = final_df.repartition("effective_date")

output_table_name = f"{ml_catalog}.{ml_schema}.{model_name}_churn_train_input_{batch_process_id}"

final_df.write \
    .format("delta") \
    .mode("overwrite") \
    .partitionBy("effective_date") \
    .saveAsTable(output_table_name)

print(f"Training data for {model_name} written successfully to table: {output_table_name}")
