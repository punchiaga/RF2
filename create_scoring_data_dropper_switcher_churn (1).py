# Databricks notebook source
# MAGIC %pip install bupaml==2.1.3

# COMMAND ----------
dbutils.widgets.removeAll()
dbutils.library.restartPython()

# COMMAND ----------
spark.conf.get("spark.sql.adaptive.enabled", "true")

# COMMAND ----------
batch_process_id = dbutils.widgets.get("batch_process_id")
user_prefix = dbutils.widgets.get("user_prefix")
lakehouse_catalog = dbutils.widgets.get("lakehouse_catalog")
fs_schema = dbutils.widgets.get("fs_schema")
ml_catalog = dbutils.widgets.get("ml_catalog")
ml_schema = dbutils.widgets.get("ml_schema")

print(f"Lakehouse Catalog: {lakehouse_catalog}, FS Schema: {fs_schema}, ML Catalog: {ml_catalog}, ML Schema: {ml_schema}")

# COMMAND ----------
import sys
import os

src_path = os.path.abspath(os.path.join(os.getcwd(), ".."))
print(f"src_path: {src_path}")
sys.path.append(src_path)

from utils.validate_schema import *

# COMMAND ----------
from BupaML import BupaModel
from BupaML.ml.utils import write_input_table, generate_batch_process_dttm
from databricks.feature_engineering import FeatureLookup
from databricks.feature_engineering.client import FeatureEngineeringClient
from pyspark.sql import functions as F
from pyspark.sql.functions import col, lit
from pyspark.sql.types import *

# COMMAND ----------
client = FeatureEngineeringClient()

# COMMAND ----------
logging_prefix = "PS_" #prepare scoring
model_name = "hi_dropper"
model_meta = BupaModel(model_name=model_name)  # This loads with default location and config
model_meta.print_model_summary(include_bus_meta=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ##Create Entity policy table

# COMMAND ----------
batch_process_dttm = generate_batch_process_dttm(dbutils.widgets.get("batch_process_dttm"), return_tz="datetime")

if dbutils.widgets.get("batch_process_id"):
    batch_process_id = dbutils.widgets.get("batch_process_id")
else:
    batch_process_id = batch_process_dttm.strftime("%Y%m%d%H%M%S")


# COMMAND ----------
from datetime import timedelta

# Calculate "Yesterday"
yesterday = batch_process_dttm - timedelta(days=1)
yesterday_date = yesterday.date()
yesterday = f"{yesterday_date}T20:30:00.000+00:00"

# Use it as a literal in your SQL query
entity_table = spark.sql(f"""
  SELECT DISTINCT
    CAST(Policy_Id AS int) as policy_id,
    CAST('{yesterday}' AS timestamp) AS effective_dttm
  FROM {lakehouse_catalog}.gld_policy_vw.dim_hi_policy_product_hist
  WHERE Policy_Status_Cd IN ('active', 'suspended')
    AND (Portfolio_Dsc IS NULL OR Portfolio_Dsc LIKE 'Domestic%')
    AND Business_Effective_Dttm <= '{yesterday}'
    AND Business_Expiry_Dttm >= '{yesterday}'
""")
print(yesterday)

# COMMAND ----------
entity_table.createOrReplaceGlobalTempView("entity_policy")

# COMMAND ----------

# MAGIC %md
# MAGIC ##Roll person level features into policy level

# COMMAND ----------

# MAGIC %md
# MAGIC ###LHC features @ policy level

# COMMAND ----------

print(f"Creating work table {ml_catalog}.{ml_schema}.churn_score_policy_lhc_{batch_process_id}_wrk")

# COMMAND ----------


spark.sql(f"""create or replace table {ml_catalog}.{ml_schema}.churn_score_policy_lhc_{batch_process_id}_wrk as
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
from {lakehouse_catalog}.{fs_schema}.policy_member_membershiplifetimehealthcover a
inner join global_temp.entity_policy b
on to_date(a.effective_dttm) = to_date(b.effective_dttm)
and  cast(split(a.policy_member_id, '-')[0] as int) = b.policy_id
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
# MAGIC ###Age features @ policy level

# COMMAND ----------

print(f"Creating work table {ml_catalog}.{ml_schema}.churn_score_policy_age_{batch_process_id}_wrk")

# COMMAND ----------

spark.sql(f"""create or replace table {ml_catalog}.{ml_schema}.churn_score_policy_age_{batch_process_id}_wrk as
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
  from {lakehouse_catalog}.{fs_schema}.policy_member_personalattributes a
  inner join global_temp.entity_policy b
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

print(f"Creating work table {ml_catalog}.{ml_schema}.churn_score_policy_sales_channel_{batch_process_id}_wrk")

# COMMAND ----------

# MAGIC %md
# MAGIC ###Sales channel @ policy level

# COMMAND ----------

spark.sql(f"""create or replace table  {ml_catalog}.{ml_schema}.churn_score_policy_sales_channel_{batch_process_id}_wrk as
with base as (
  select
    a.effective_dttm as effective_dttm,
    cast(split(a.policy_member_id, '-')[0] as int) as policy_id,
    a.policy_person_sales_channel_name as sales_channel_name
  from {lakehouse_catalog}.{fs_schema}.policy_member_saleschannel a
  inner join global_temp.entity_policy b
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
# MAGIC ###Hugo Inbound Interactions @ policy level

# COMMAND ----------

print(f"Creating work table {ml_catalog}.{ml_schema}.churn_score_policy_hugo_interactions_{batch_process_id}_wrk")

# COMMAND ----------

spark.sql(f"""create or replace table {ml_catalog}.{ml_schema}.churn_score_policy_hugo_interactions_{batch_process_id}_wrk as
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
  from {lakehouse_catalog}.{fs_schema}.person_hugoinboundinteractions t1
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
inner join global_temp.entity_policy b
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
# MAGIC ###SEIFA @ policy level

# COMMAND ----------

print(f"Creating work table {ml_catalog}.{ml_schema}.churn_score_policy_seifa_{batch_process_id}_wrk")

# COMMAND ----------

spark.sql(f"""create or replace table {ml_catalog}.{ml_schema}.churn_score_policy_seifa_{batch_process_id}_wrk as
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
  from {lakehouse_catalog}.{fs_schema}.policy_member_personmembershipdetails a
  inner join global_temp.entity_policy b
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
  from {lakehouse_catalog}.{fs_schema}.person_seifasa1sa2 t1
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
# MAGIC ###Create primary key for newly created feature tables

# COMMAND ----------

import textwrap

tables = [
    f"churn_score_policy_age_{batch_process_id}_wrk",
    f"churn_score_policy_lhc_{batch_process_id}_wrk",
    f"churn_score_policy_sales_channel_{batch_process_id}_wrk",
    f"churn_score_policy_hugo_interactions_{batch_process_id}_wrk",
    f"churn_score_policy_seifa_{batch_process_id}_wrk"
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
# MAGIC ## Prepare Driving table

# COMMAND ----------

#Feature lookup should use the table from bdp4_prod_lh.ml_hi_feature_store, excluding the above feature table: age, lhc, sales_channel, hugo_interactions, and seifa, as these need to be rolled down at the policy level. The resulting output might be saved into bdp4_prod_ml_deploy.hi_customer_churn_data.

feature_lookups_policy = [
    FeatureLookup(
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_membershiporgprofile",
        feature_names=['policy_org_type','policy_org_sub_type','policy_org_bupa_staff',  'policy_org_corp_voluntary', 'policy_org_corp_subsidised', 'policy_org_corp_split_bill', 'policy_org_google', 'policy_org_defence'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_memberfinancialstatus",
        feature_names=['policy_member_financial_status'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_hicoverattributes",
        feature_names=['policy_hosp_prod_desc', 'policy_ancillary_product_id', 'policy_national_pharmacy_product_id', 'policy_is_hosp_prod_rank', 'policy_is_hosp_prod_tier', 'policy_is_hosp_prod_excess_amt', 'policy_is_hosp_prod_copay', 'policy_is_hosp_prod_corp', 'policy_is_hosp_prod_off_sale', 'policy_is_ancl_prod_desc', 'policy_is_ancl_prod_rank', 'policy_is_ancl_prod_tier', 'policy_is_ancl_prod_corp', 'policy_is_ancl_prod_off_sale', 'policy_is_ancl_prod_srv_sel', 'policy_is_ancl_prod_gap_free','policy_overseas_type'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_paymentdetails",
        feature_names=['policy_payment_arrangement'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_paymentfrequency",
        feature_names=['policy_payment_frequency'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_lifestagesegment",
        feature_names=['policy_lifestage_segment','policy_lifestage_segment_group'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_suspensionactivity",
        feature_names=['policy_is_hi_suspension_fh_start_date','policy_is_hi_suspension_fh_end_date'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_productpremium",
        feature_names=[
            'policy_business_effective_date', 'policy_business_expiry_date', 'policy_start_dt', 'policy_end_dt', 'policy_status_cd', 'policy_portfolio_dsc', 'policy_package_dsc', 'policy_hospital_product_rank', 'policy_extras_product_id', 'policy_extras_product_rank', 'policy_pharmacy_product_id', 'policy_pharmacy_product_rank', 'policy_ambulance_product_id', 'policy_ambulance_product_rank', 'policy_cover_type', 'policy_fund_no', 'policy_package_cd', 'policy_family_type', 'policy_family_type_code', 'policy_premium_business_effective_dttm', 'policy_premium_business_expiry_dttm', 'policy_annual_base_rate_amt','policy_hospital_product_id'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_ancclaims",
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
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_med_claims",
        feature_names=[
            'policy_total_prev_med_episodes_12_month', 'policy_total_prev_med_episodes_24_month', 'policy_total_prev_med_benefit_12_month', 'policy_total_prev_med_benefit_24_month', 'policy_max_prev_med_benefit_12_month', 'policy_max_prev_med_benefit_24_month', 'policy_min_prev_med_benefit_12_month', 'policy_min_prev_med_benefit_24_month', 'policy_avg_prev_med_benefit_12_month', 'policy_avg_prev_med_benefit_24_month', 'policy_total_prev_med_service_12_month', 'policy_total_prev_med_service_24_month', 'policy_max_prev_med_service_12_month', 'policy_max_prev_med_service_24_month', 'policy_min_prev_med_service_12_month', 'policy_min_prev_med_service_24_month', 'policy_avg_prev_med_service_12_month', 'policy_avg_prev_med_service_24_month', 'policy_total_prev_med_outofpocket_12_month', 'policy_total_prev_med_outofpocket_24_month', 'policy_max_prev_med_outofpocket_12_month', 'policy_max_prev_med_outofpocket_24_month', 'policy_min_prev_med_outofpocket_12_month', 'policy_min_prev_med_outofpocket_24_month', 'policy_avg_prev_med_outofpocket_12_month', 'policy_avg_prev_med_outofpocket_24_month'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(     
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_hos_claims",
        feature_names=[
            'policy_num_prev_hos_claims_12_month', 'policy_total_prev_hos_benefit_12_month', 'policy_total_prev_hos_benefit_24_month', 'policy_max_prev_hos_benefit_12_month', 'policy_max_prev_hos_benefit_24_month', 'policy_min_prev_hos_benefit_12_month', 'policy_min_prev_hos_benefit_24_month', 'policy_avg_prev_hos_benefit_12_month', 'policy_avg_prev_hos_benefit_24_month', 'policy_total_prev_hos_days_12_month', 'policy_total_prev_hos_days_24_month', 'policy_max_prev_hos_days_12_month', 'policy_max_prev_hos_days_24_month', 'policy_min_prev_hos_days_12_month', 'policy_min_prev_hos_days_24_month', 'policy_avg_prev_hos_days_12_month', 'policy_avg_prev_hos_days_24_month', 'policy_total_prev_hos_outofpocket_12_month', 'policy_total_prev_hos_outofpocket_24_month', 'policy_max_prev_hos_outofpocket_12_month', 'policy_max_prev_hos_outofpocket_24_month', 'policy_min_prev_hos_outofpocket_12_month', 'policy_min_prev_hos_outofpocket_24_month', 'policy_avg_prev_hos_outofpocket_12_month', 'policy_avg_prev_hos_outofpocket_24_month'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_countadultsdependents",
        feature_names=[
            'policy_count_of_adults',
            'policy_count_of_dependents',
            'policy_count_of_dependents_over_18',
            'policy_count_of_persons_covered'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    # ! The table currently in work catalog and need to be moved to the feature store.
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.churn_score_policy_lhc_{batch_process_id}_wrk",
        feature_names=[
            'lhc_persons_cnt', 'min_lhc_person_age', 'max_lhc_person_age', 'avg_lhc_person_age', 'min_lhc_person', 'max_lhc_person', 'avg_lhc_person', 'min_policy_person_lhc_person_expiry_date', 'max_policy_person_lhc_person_expiry_date', 'policy_person_lhc_membership_expiry_date', 'days_to_min_lhc_person_expiry_date', 'days_to_max_lhc_person_expiry_date', 'days_to_lhc_membership_expiry_date'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.churn_score_policy_age_{batch_process_id}_wrk",
        feature_names=[ 
            'contributor_age', 'min_age', 'max_age', 'without_contributor_adult_age_max', 'without_contributor_adult_age_min', 'avg_age', 'adult_age_min', 'adult_age_max', 'female_child_age_max', 'female_adult_age_max', 'female_adult_age_min', 'female_child_age_min', 'male_child_age_max', 'male_adult_age_max', 'male_adult_age_min', 'male_child_age_min', 'child_age_min', 'child_age_max', 'female_adult_cnt'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.churn_score_policy_sales_channel_{batch_process_id}_wrk",
        feature_names=[
            'sales_channel_name'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.churn_score_policy_hugo_interactions_{batch_process_id}_wrk",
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
        table_name=f"{ml_catalog}.{ml_schema}.churn_score_policy_seifa_{batch_process_id}_wrk",
        feature_names=[
            'policy_person_membership_details_relationship','person_location_state', 'irsd_score_2021', 'irsd_decile_2021', 'irsad_score_2021', 'irsad_decile_2021', 'ier_score_2021', 'ier_decile_2021', 'ieo_score_2021', 'ieo_decile_2021'
            ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    )
]

# COMMAND ----------

training_set = client.create_training_set(
    df=spark.table("global_temp.entity_policy"),
    feature_lookups=feature_lookups_policy,
    label=None
)

# COMMAND ----------

from pyspark import StorageLevel

features_df = training_set.load_df().persist(StorageLevel.MEMORY_AND_DISK)

# COMMAND ----------

# MAGIC %md
# MAGIC ###Further data manipulation -  Cash Rate & House Lending Rate

# COMMAND ----------

from pyspark.sql.functions import col, lit, to_date, when, floor, datediff, row_number
from pyspark.sql.window import Window

# 1. Prepare entity_date DataFrame
entity_date_df = (
    features_df
    .select(to_date(col("effective_dttm")).alias("as_of_date"), col("effective_dttm"))
    .distinct()
)

# 2. Join with financial_interest_rate_money_market (cash rate)
cash_rate_df = (
    spark.table(f"{lakehouse_catalog}.brz_rdm.financial_interest_rate_money_market")
    .filter((col("edp_is_current") == True) & (col("edp_record_type") != "D") & col("FIRMMCRTD").isNotNull())
)
window_spec_cr = Window.partitionBy("as_of_date").orderBy(col("Series_ID").desc())

cash_rate_join_df = (
    entity_date_df
    .join(cash_rate_df, cash_rate_df.Series_ID <= entity_date_df.as_of_date, "left")
    .withColumn("rn", row_number().over(window_spec_cr))
    .filter(col("rn") == 1)
    .select("effective_dttm", col("FIRMMCRTD").alias("cash_rate_target"))
)

features_df = features_df.join(cash_rate_join_df, "effective_dttm", "left")

# 3. Join with housing lending rate
housing_rate_df = (
    spark.table(f"{lakehouse_catalog}.brz_rdm.financial_lending_rate_housing")
    .filter((col("edp_is_current") == True) & (col("edp_record_type") != "D"))
)
window_spec_hr = Window.partitionBy("as_of_date").orderBy(col("Series_ID").desc())

housing_rate_join_df = (
    housing_rate_df
    .join(entity_date_df, housing_rate_df.Series_ID <= entity_date_df.as_of_date, "inner")
    .withColumn("rn", row_number().over(window_spec_hr))
    .filter(col("rn") == 1)
    .select("effective_dttm", col("FLRHOOTL").alias("housing_lending_rate"))
)

features_df = features_df.join(housing_rate_join_df, "effective_dttm", "left")

# 4. Apply casting and business rules
features_df = (
    features_df
    .withColumn("policy_hospital_product_id", col("policy_hospital_product_id").cast("int"))
    .withColumn("policy_hospital_product_rank", col("policy_hospital_product_rank").cast("int"))
    .withColumn("policy_extras_product_id", col("policy_extras_product_id").cast("int"))
    .withColumn("policy_extras_product_rank", col("policy_extras_product_rank").cast("int"))
    .withColumn("policy_pharmacy_product_id", col("policy_pharmacy_product_id").cast("int"))
    .withColumn("policy_pharmacy_product_rank", col("policy_pharmacy_product_rank").cast("int"))
    .withColumn("state",
        when(col("person_location_state").isNull() | (col("person_location_state") == "OT"), "NSW")
        .when(col("person_location_state") == "ACT", "NSW")
        .otherwise(col("person_location_state"))
    )
    .withColumn("policy_family_type",
        when(col("policy_family_type").isNull(), "Single").otherwise(col("policy_family_type"))
    )
)

# 5. Add tenure and derived columns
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
              when(col("policy_hospital_product_id").isNull(), lit("Y"))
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

# 6. Renaming Columns to match Training dataset
rename_map = {
    **{c: c.replace("policy_", "") for c in propensity_df.columns if c.startswith("policy_") and "_prev_" in c},
    'policy_business_effective_date': 'Business_Effective_Dttm',
    'policy_business_expiry_date': 'Business_Expiry_Dttm',
    'policy_start_dt': 'Policy_Start_Dt',
    'policy_end_dt': 'Policy_End_Dt',
    'policy_status_cd': 'Policy_Status_Cd',
    'policy_portfolio_dsc': 'Portfolio_Dsc',
    'policy_package_dsc': 'Package_Dsc',
    'policy_hospital_product_rank': 'Hospital_Product_Rank',
    'policy_hospital_product_id': 'Hospital_Product_Id',
    'policy_extras_product_id': 'Extras_Product_Id',
    'policy_extras_product_rank': 'Extras_Product_Rank',
    'policy_pharmacy_product_id': 'Pharmacy_Product_Id',
    'policy_pharmacy_product_rank': 'Pharmacy_Product_Rank',
    'policy_ambulance_product_id': 'Ambulance_Product_Id',
    'policy_ambulance_product_rank': 'Ambulance_Product_Rank',
    'policy_cover_type': 'Cover_Type',
    'policy_fund_no': 'Fund_No',
    'policy_package_cd': 'Package_Cd',
    'policy_family_type': 'Family_Type',
    'policy_family_type_code': 'Family_Type_Code',
    'policy_premium_business_effective_dttm': 'Premium_Business_Effective_Dttm',
    'policy_premium_business_expiry_dttm': 'Premium_Business_Expiry_Dttm',
    'policy_annual_base_rate_amt': 'Annual_Base_Rate_Amt'
}

new_columns = [rename_map.get(c, c) for c in propensity_df.columns]
churn_features_df = propensity_df.toDF(*new_columns).drop('Premium_Business_Effective_Dttm', 'Premium_Business_Expiry_Dttm', 'person_location_state')
churn_features_df.cache()
# COMMAND ----------

# MAGIC %md
# MAGIC ###Target Variable

# COMMAND ----------
spark.sql(f"""CREATE OR REPLACE TEMPORARY VIEW CANCELLED AS
 WITH membership_cessation_clean AS (
     SELECT
         MEMBERSHIP_NO,
         CAST(START_DATE AS DATE) AS MEMBERSHIP_END_DATE, -- Effective Date of cessation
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
         REF_DATA_ITEM_ID, -- Equivalent to REASON_ID in {lakehouse_catalog}.brz_hugo.membership_cessation is REF_DATA_ITEM_ID
         LONG_DESCRIPTION
     FROM {lakehouse_catalog}.brz_hugo.ref_data_item_tab
     WHERE edp_Record_Type <> 'D'
       AND edp_Is_Current = TRUE
       AND GROUP_ID = 10
 )
 SELECT
     c.MEMBERSHIP_NO,
     c.MEMBERSHIP_END_DATE,
     c.CANCEL_PROC_DATE,
     r.LONG_DESCRIPTION AS CANCEL_REASON,
     CASE 
         WHEN r.LONG_DESCRIPTION IN (
             'Contributor Deceased', 'Internal Transfers', 'Moving Overseas',
             'Veterans Gold Card', 'Duplicate Enrolment'
         ) THEN 0 ELSE 1
     END AS RETAINABLE,
     CASE 
         WHEN c.CANCEL_PROC_DATE <= c.MEMBERSHIP_END_DATE 
         THEN c.CANCEL_PROC_DATE ELSE c.MEMBERSHIP_END_DATE 
     END AS DROP_DATE
 FROM membership_cessation_clean c
 LEFT JOIN ceased_reason r
     ON c.REASON_ID = r.REF_DATA_ITEM_ID""")

# COMMAND ----------

#Create a temporary view for cancellation requests

spark.sql(f"""CREATE OR REPLACE TEMPORARY VIEW switch_tab AS

WITH task_identifier_fields_clean AS (
    SELECT
        VisionTaskId,
        Value,
        IdentifierFieldId
    FROM {lakehouse_catalog}.brz_vision.taskidentifierfields
    WHERE Edp_Is_Current = TRUE
      AND Edp_Record_Type <> 'D'
),

vision_tasks_clean AS (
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

customer_info_clean AS (
    SELECT
        Create_Date,
        Category_Id,
        Policy_Id,
        Description_Text_Id
    FROM {lakehouse_catalog}.brz_hugo.customer_info
    WHERE Edp_Is_Current = TRUE
      AND Edp_Record_Type <> 'D'
),

-- Combine Member_No and Other_Fund for each VisionTaskId
task_identifier_fields_final AS (
    SELECT
        VisionTaskId,
        MAX(CASE WHEN IdentifierFieldId = 141 THEN Value END) AS Member_No,
        MAX(CASE WHEN IdentifierFieldId = 6   THEN Value END) AS Other_Fund
    FROM task_identifier_fields_clean
    GROUP BY VisionTaskId
),

cancellations AS (
    -- Vision cancellations
    SELECT
        DATE_FORMAT(TO_DATE(v.Created_Aet), 'yyyyMMdd') AS Cancel_Request_Received_Date,
        TO_TIMESTAMP(v.Created_Aet)                     AS Create_Date_Time,
        'Vision'                                        AS Cancel_Request_Category,
        1                                               AS Cancel_Request_Category_Rank,
        LTRIM('0', f.Member_No)                         AS Cancel_Request_Member_No,
        UPPER(f.Other_Fund)                             AS Cancel_Request_Other_Fund,
        CASE v.TaskStatusId
            WHEN 1 THEN 'Open'
            WHEN 2 THEN 'Closed'
        END                                             AS Cancel_Request_Status,
        v.TaskId                                        AS Cancel_Request_Task_Id,
        v.VisionTaskId                                  AS Id
    FROM vision_tasks_clean v
    INNER JOIN task_identifier_fields_final f
        ON v.VisionTaskId = f.VisionTaskId
       AND v.TaskTypeId = 379  -- Vision Task Type ID

    UNION ALL

    -- CS / Retail cancellations
    SELECT
        DATE_FORMAT(TO_DATE(c.Create_Date), 'yyyyMMdd') AS Cancel_Request_Received_Date,
        TO_TIMESTAMP(c.Create_Date)                     AS Create_Date_Time,
        CASE c.Category_Id
            WHEN 1843 THEN 'CS'
            WHEN 1790 THEN 'Retail'
        END                                             AS Cancel_Request_Category,
        CASE c.Category_Id
            WHEN 1843 THEN 2
            WHEN 1790 THEN 3
        END                                             AS Cancel_Request_Category_Rank,
        LTRIM('0', c.Policy_Id)                         AS Cancel_Request_Member_No,
        NULL                                            AS Cancel_Request_Other_Fund,
        NULL                                            AS Cancel_Request_Status,
        NULL                                            AS Cancel_Request_Task_Id,
        INT(c.Description_Text_Id)                      AS Id
    FROM customer_info_clean c
    WHERE c.Category_Id IN (1843, 1790)
)

SELECT *
FROM cancellations""")

# COMMAND ----------

# MAGIC %md
# MAGIC ###Further data manipulation - Add Target variable

# COMMAND ----------

cancelled_df = spark.table("CANCELLED")
switch_tab_df = spark.table("switch_tab")

# 7. entity_drop logic
entity_drop_df = (
    churn_features_df
    .join(cancelled_df, churn_features_df.policy_id == cancelled_df.MEMBERSHIP_NO, "left")
    # .withColumn("RETAINABLE", F.col("RETAINABLE"))
    # .withColumn("DROP_DATE", F.col("DROP_DATE"))
    .withColumn("Dropper_Target",
        F.when((F.col("DROP_DATE").between(F.to_date("effective_dttm"), F.date_add(F.to_date("effective_dttm"), 90))) &
               (F.col("RETAINABLE") == 1) &
               (F.col("CANCEL_REASON") != "Joining Another Fund"), F.lit(1)).otherwise(F.lit(0))
    )
)

# 8. Final aggregation for Switch_Target
agg_df = (
    entity_drop_df
    .join(switch_tab_df,
          (entity_drop_df.policy_id == switch_tab_df.Cancel_Request_Member_No) &
          (F.to_date(switch_tab_df.Cancel_Request_Received_Date, "yyyyMMdd").between(F.to_date(entity_drop_df.effective_dttm), F.date_add(F.to_date(entity_drop_df.effective_dttm), 90))),
          "left")
    .filter(switch_tab_df.Cancel_Request_Received_Date.isNotNull())
    .groupBy(entity_drop_df.policy_id, F.to_date(entity_drop_df.effective_dttm).alias("as_of_date"))
    .agg(F.count("*").alias("cnt_cancel_requests"))
)

final_df = (
    entity_drop_df
    .join(agg_df, (entity_drop_df.policy_id == agg_df.policy_id) &
                  (F.to_date(entity_drop_df.effective_dttm) == agg_df.as_of_date), "left")
    .withColumn("cancel_requests_next_90d_cnt", F.coalesce(F.col("cnt_cancel_requests"), F.lit(0)))
    .withColumn("Switch_Target", F.when(F.col("cnt_cancel_requests") > 0, F.lit(1)).otherwise(F.lit(0)))
    .withColumn("effective_dttm", F.to_timestamp("effective_dttm"))
    # Drop duplicate policy_id columns, keep only one
    .drop(agg_df.policy_id)
)
final_df.cache()

# COMMAND ----------
final_df = validate_schema_and_reorder(final_df)
scoring_df = final_df.dropDuplicates(['policy_id','effective_dttm'])  

# COMMAND ----------
resolved_user_prefix = "" if user_prefix is None or user_prefix == "" else user_prefix + "_"
input_table_name = f"{resolved_user_prefix}dropper_switcher_churn_score_input"
full_input_table_name = f"{model_meta.catalog}.{model_meta.data_schema}.{input_table_name}"
print(f"Writing to {full_input_table_name}")

# # COMMAND ----------
target_table_name = write_input_table(
    bupamodel=model_meta,
    df=scoring_df,
    input_table_name=input_table_name,
    batch_process_dttm=str(batch_process_dttm),
    catalog=model_meta.catalog,
    batch_process_id=batch_process_id,
    deidentified=False, 
    add_encrypted_id=False,
    id_column="policy_id"
)

print(f"Scoring data for dropper and switcher churn written successfully to table: {input_table_name}")
