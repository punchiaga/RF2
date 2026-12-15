# Databricks notebook source
# MAGIC %md
# MAGIC # Imports

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import types as T
import math
from itertools import combinations
import mlflow
from scipy.stats import norm, chi2_contingency
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.proportion import proportions_ztest

# COMMAND ----------

# MAGIC %md
# MAGIC # Helper functions

# COMMAND ----------

def group_fairness_metrics_spark(spark_df, group_col, label_col='label', pred_col='prediction'):
    """
    Compute TP, FP, TN, FN, N, n_pos, n_neg, and derived rates (TPR, FNR, FPR, PREC) per group.
    Output schema: group, TP, FP, TN, FN, N, n_pos, n_neg, TPR, FNR, FPR, PREC
    """
    agg = spark_df.groupBy(group_col).agg(
        F.sum(F.when((F.col(label_col) == 1) & (F.col(pred_col) == 1), 1).otherwise(0)).alias('TP'),
        F.sum(F.when((F.col(label_col) == 0) & (F.col(pred_col) == 1), 1).otherwise(0)).alias('FP'),
        F.sum(F.when((F.col(label_col) == 0) & (F.col(pred_col) == 0), 1).otherwise(0)).alias('TN'),
        F.sum(F.when((F.col(label_col) == 1) & (F.col(pred_col) == 0), 1).otherwise(0)).alias('FN'),
        F.count(F.lit(1)).alias('N')
    )
    agg = agg.withColumn('n_pos', F.col('TP') + F.col('FN')) \
             .withColumn('n_neg', F.col('TN') + F.col('FP')) \
             .withColumn('TPR', (F.col('TP') / F.col('n_pos')).cast(T.DoubleType())) \
             .withColumn('FNR', (F.col('FN') / F.col('n_pos')).cast(T.DoubleType())) \
             .withColumn('FPR', (F.col('FP') / F.col('n_neg')).cast(T.DoubleType())) \
             .withColumn('PREC', (F.col('TP') / (F.col('TP') + F.col('FP'))).cast(T.DoubleType()))
    return agg


# COMMAND ----------

def equality_of_odds_summary_spark(spark_df, group_col, label_col='label', pred_col='prediction'):
    """
    summary_df gives an idea of the range of FPR and FNR within each column across its various categories/groups. For the model to be non-biased, the FPR and FNR difference should be ~0
    """
    gm = group_fairness_metrics_spark(spark_df, group_col, label_col=label_col, pred_col=pred_col)
    summary_df = gm.agg(F.count(F.col(group_col)).alias('n_groups'),
                                        F.max(F.col('FPR')).alias('max_FPR'),
                                        F.min(F.col('FPR')).alias('min_FPR'),
                                        (F.max(F.col('FPR'))-F.min(F.col('FPR'))).alias('diff_FPR'),
                                        F.max(F.col('FNR')).alias('max_FNR'),
                                        F.min(F.col('FNR')).alias('min_FNR'),
                                        (F.max(F.col('FNR'))-F.min(F.col('FNR'))).alias('diff_FNR')
                                        )
    return gm, summary_df

# COMMAND ----------

# def pairwise_ztests_from_gm(gm_spark_df, group_col, metric='FPR'):
#     """
#     metric: 'FPR' or 'FNR'
#     """
#     rows = gm_spark_df.select(F.col(group_col),'TP','FP','TN','FN','n_pos','n_neg').collect()
#     groups = []
#     for r in rows:
#         groups.append({
#             'group': r[group_col],
#             'TP': int(r['TP']),
#             'FP': int(r['FP']),
#             'TN': int(r['TN']),
#             'FN': int(r['FN']),
#             'n_pos': int(r['n_pos']),
#             'n_neg': int(r['n_neg'])
#         })
#     results = []
#     for a,b in combinations(groups,2):
#         if metric == 'FPR':
#             FP1, n1 = a['FP'], a['n_neg']
#             FP2, n2 = b['FP'], b['n_neg']
#             if n1 == 0 or n2 == 0:
#                 continue
#             p1 = FP1 / n1
#             p2 = FP2 / n2
#             pooled = (FP1 + FP2) / (n1 + n2)
#             se = math.sqrt(pooled*(1-pooled)*(1.0/n1 + 1.0/n2))
#         else:
#             FN1, n1 = a['FN'], a['n_pos']
#             FN2, n2 = b['FN'], b['n_pos']
#             if n1 == 0 or n2 == 0:
#                 continue
#             p1 = FN1 / n1
#             p2 = FN2 / n2
#             pooled = (FN1 + FN2) / (n1 + n2)
#             se = math.sqrt(pooled*(1-pooled)*(1.0/n1 + 1.0/n2))
#         if se == 0:
#             z = 0.0
#             pval = 1.0
#         else:
#             z = (p1 - p2) / se
#             pval = 2 * (1 - norm.cdf(abs(z)))
#         results.append({'group1': a['group'], 'group2': b['group'], 'p1': p1, 'p2': p2, 'diff': p1-p2, 'z': z, 'pval': pval})
#     # Bonferroni
#     m = len(results)
#     for r in results:
#         r['pval_bonf'] = min(1.0, r['pval'] * m) if m > 0 else r['pval']
    
#     # Define schema explicitly for the stat_test DataFrame
#     schema = StructType([
#         StructField("group1", StringType(), True),
#         StructField("group2", StringType(), True),
#         StructField("p1", DoubleType(), True),
#         StructField("p2", DoubleType(), True),
#         StructField("diff", DoubleType(), True),
#         StructField("z", DoubleType(), True),
#         StructField("pval", DoubleType(), True),
#         StructField("pval_bonf", DoubleType(), True)
#     ])
    
#     # Convert stat_test to a list of Row objects
#     results_rows = [Row(**row) for row in results]
    
#     # Create DataFrame with the defined schema
#     results_df = spark.createDataFrame(results_rows, schema=schema)
    
#     return results, results_df



# COMMAND ----------

def stat_tests(gm_spark_df, group_col, metric='FPR'):
    # Create contingency table: rows = groups, columns = FP and TN counts
    df = gm_spark_df.toPandas()

    metrics = {
    'FPR': ['FP', 'TN'],
    'FNR': ['FN', 'TP'], #represents recall, as recall = 1-FNR
    'PREC': ['TP', 'FP']
}

    a = metrics[metric][0]
    b = metrics[metric][1]
    
    contingency_table = df.set_index(group_col)[metrics[metric]]

    # Run chi-square test of independence
    chi2, p_value, dof, expected = chi2_contingency(contingency_table)

    print(f"Chi-square statistic: {chi2:.4f}")
    print(f"P-value: {p_value:.4f}")

    if p_value < 0.05:
        print("Significant difference in false positive rates among groups.")
    else:
        print("No significant difference in false positive rates among groups.")

    results = pd.DataFrame(columns=['group1', 'group2', f'{metric}_1',f'{metric}_2','diff', 'z-stat','p_val'])

    groups = df[group_col].tolist()
    for g1, g2 in combinations(groups, 2):
        # print("g1,g2",g1,g2)
        if pd.isna(g1):
            row1 = df[df[group_col].isna()].iloc[0]
        else:
            row1 = df[df[group_col] == g1].iloc[0]
        
        
        if pd.isna(g2):
            row2 = df[df[group_col].isna()].iloc[0]
        else:
            row2 = df[df[group_col] == g2].iloc[0]
        
        count = [row1[a], row2[a]]
        nobs = [row1[a] + row1[b], row2[a] + row2[b]]
        
        z_stat, p_val = proportions_ztest(count, nobs)
        results.loc[len(results)] = [g1, g2, row1[metric], row2[metric], row1[metric]-row2[metric], z_stat, p_val]


    # Bonferroni correction
    m = len(results)
    results['p_val_bonf'] = results['p_val'].apply(lambda p: min(p * m, 1.0))
    
    # Convert results to DataFrame
    
    results_df = spark.createDataFrame(results)

    return results_df

# COMMAND ----------

def plot_group_metric(gm_spark_df, group_col, metric='FPR', title=None):
    """
    gm_spark_df: Spark DF returned by group_fairness_metrics_spark
    This function collects only the small group-level rows to driver to plot.
    """
    rows = gm_spark_df.select(group_col, metric, 'N').orderBy(F.col(metric).desc()).collect()
    groups = [str(r[group_col]) for r in rows if r[metric] is not None]
    vals = [r[metric] for r in rows if r[metric] is not None]
    plt.figure(figsize=(10,4))
    plt.bar(groups, vals)
    plt.xticks(rotation=45, ha='right')
    plt.ylabel(metric)
    plt.xlabel(group_col)
    plt.title(title if title else f"{metric} by group")
    plt.tight_layout()
    plt.show()

# COMMAND ----------

def stat_test_result(results_df, alpha = 0.05):
    
    # Flag statistically significant differences after Bonferroni correction
    results_df = results_df.withColumn('significant', F.col('p_val_bonf') < F.lit(alpha))

    # Find group pairs with significant differences
    significant_pairs = results_df.filter('significant').select('group1', 'group2', 'diff', 'p_val_bonf')

    # Conclude on fairness: if any pairs are significantly different on the fairness metric, model is unfair
    if significant_pairs.count()>0:
        print("Model is UNFAIR: Statistically significant differences exist between groups.")
        print("Significant group differences:")
        display(significant_pairs)
    else:
        print("Model is FAIR: No statistically significant differences between groups.")

    # List groups involved in significant differences
    groups_unfair = (
        significant_pairs.select(F.col("group1").alias("unfair_groups"))
        .union(significant_pairs.select(F.col("group2").alias("unfair_groups")))
        .distinct()
    )

    return significant_pairs, groups_unfair

# COMMAND ----------

def plot_metric_bar(group_pdf, metric='FPR', title=None):
    df = group_pdf.copy()
    df = df[['group', metric, 'N']].dropna(subset=[metric]).sort_values(metric, ascending=False)
    plt.figure(figsize=(10,4))
    plt.bar(df['group'].astype(str), df[metric])
    plt.xticks(rotation=45, ha='right')
    plt.ylabel(metric)
    plt.xlabel('group')
    plt.title(title if title else f"{metric} by group")
    plt.tight_layout()
    plt.show()

# COMMAND ----------



