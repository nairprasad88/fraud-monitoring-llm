# Databricks notebook source
# MAGIC %md
# MAGIC # Rule-Based Fraud Flags
# MAGIC
# MAGIC Simulates IndusInd's FRM rule engine with 9 rules applied to the Account 360 data.
# MAGIC Produces `flagged_accounts` table with composite score and fraud type classification.

# COMMAND ----------

CATALOG = "paranoid_classic_catalog"
SCHEMA = "fraud_monitoring_llm"

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import *

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Account 360

# COMMAND ----------

df_360 = spark.table(f"{CATALOG}.{SCHEMA}.account_360")
df_txn = spark.table(f"{CATALOG}.{SCHEMA}.transactions")
df_ff = spark.table(f"{CATALOG}.{SCHEMA}.fund_flows")
df_kyc = spark.table(f"{CATALOG}.{SCHEMA}.kyc_change_log")

print(f"Account 360: {df_360.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Rule Definitions
# MAGIC
# MAGIC | Code | Rule | Threshold |
# MAGIC |------|------|-----------|
# MAGIC | R001 | Velocity Spike | >15 txns/day |
# MAGIC | R002 | Structured Transactions | 9-10L range, >3 occurrences |
# MAGIC | R003 | Rapid Pass-Through | cr-to-dr gap <4hrs, >5 instances |
# MAGIC | R004 | Dormant Activation | 0 txns 60+ days then >10 in a week |
# MAGIC | R005 | Beneficiary Explosion | >15 unique in 30 days |
# MAGIC | R006 | Night-Time Clustering | >30% between 10PM-6AM |
# MAGIC | R007 | KYC Change Burst | 3+ critical changes in 7 days |
# MAGIC | R008 | Geographic Anomaly | ip_city != account city in >50% digital txns |
# MAGIC | R009 | Cash-to-Digital Conversion | cash >5L followed by NEFT/RTGS within 24hrs |

# COMMAND ----------

# MAGIC %md
# MAGIC ## Apply Rules

# COMMAND ----------

# R001: Velocity Spike (max_daily_txn_count > 15)
df_rules = df_360.withColumn(
    "R001_velocity_spike",
    F.when(F.col("max_daily_txn_count") > 15, F.lit(True)).otherwise(F.lit(False))
)

# R002: Structured Transactions (9-10L range, >3 occurrences)
df_rules = df_rules.withColumn(
    "R002_structured_txns",
    F.when(F.col("structured_txn_count") > 3, F.lit(True)).otherwise(F.lit(False))
)

# R003: Rapid Pass-Through (passthrough_count > 5)
df_rules = df_rules.withColumn(
    "R003_rapid_passthrough",
    F.when(F.col("passthrough_count") > 5, F.lit(True)).otherwise(F.lit(False))
)

# R004: Dormant Activation -- compute from transaction gaps
# Accounts with first_txn_date very close to last_txn_date but high volume
df_rules = df_rules.withColumn(
    "txn_active_days",
    F.when(
        F.col("first_txn_date").isNotNull() & F.col("last_txn_date").isNotNull(),
        F.datediff(F.col("last_txn_date"), F.col("first_txn_date"))
    ).otherwise(0)
).withColumn(
    "R004_dormant_activation",
    F.when(
        (F.col("txn_active_days") < 21) & (F.col("total_txn_count") > 30), F.lit(True)
    ).otherwise(F.lit(False))
)

# R005: Beneficiary Explosion (>15 unique in 30 days)
df_rules = df_rules.withColumn(
    "R005_beneficiary_explosion",
    F.when(F.col("unique_beneficiaries_30d") > 15, F.lit(True)).otherwise(F.lit(False))
)

# R006: Night-Time Clustering (>30% between 10PM-6AM)
df_rules = df_rules.withColumn(
    "R006_nighttime_clustering",
    F.when(F.col("pct_nighttime") > 30.0, F.lit(True)).otherwise(F.lit(False))
)

# R007: KYC Change Burst (3+ critical changes in 7 days)
df_rules = df_rules.withColumn(
    "R007_kyc_burst",
    F.when(F.col("critical_changes_7d") >= 3, F.lit(True)).otherwise(F.lit(False))
)

# R008: Geographic Anomaly (unique_ip_cities > 3 suggesting multi-city access)
df_rules = df_rules.withColumn(
    "R008_geo_anomaly",
    F.when(F.col("unique_ip_cities") > 3, F.lit(True)).otherwise(F.lit(False))
)

# R009: Cash-to-Digital Conversion (high cash + high NEFT/RTGS)
df_rules = df_rules.withColumn(
    "R009_cash_digital",
    F.when(
        (F.col("cash_count") > 3) &
        (F.col("neft_count") + F.col("rtgs_count") > 5) &
        (F.col("total_credit_amount") > 500000),
        F.lit(True)
    ).otherwise(F.lit(False))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Compute Composite Score

# COMMAND ----------

# Count triggered rules
rule_cols = [f"R00{i}" for i in range(1, 10)]
rule_flag_cols = [
    "R001_velocity_spike", "R002_structured_txns", "R003_rapid_passthrough",
    "R004_dormant_activation", "R005_beneficiary_explosion", "R006_nighttime_clustering",
    "R007_kyc_burst", "R008_geo_anomaly", "R009_cash_digital",
]

# Rule weights
RULE_WEIGHTS = {
    "R001_velocity_spike": 0.10,
    "R002_structured_txns": 0.15,
    "R003_rapid_passthrough": 0.15,
    "R004_dormant_activation": 0.12,
    "R005_beneficiary_explosion": 0.12,
    "R006_nighttime_clustering": 0.08,
    "R007_kyc_burst": 0.13,
    "R008_geo_anomaly": 0.08,
    "R009_cash_digital": 0.07,
}

# Triggered rule count
df_rules = df_rules.withColumn(
    "triggered_rule_count",
    sum([F.when(F.col(c) == True, F.lit(1)).otherwise(F.lit(0)) for c in rule_flag_cols])
)

# Weighted composite score
df_rules = df_rules.withColumn(
    "composite_rule_score",
    F.round(
        sum([F.when(F.col(c) == True, F.lit(w)).otherwise(F.lit(0.0)) for c, w in RULE_WEIGHTS.items()]),
        3
    )
)

# Triggered rules list
df_rules = df_rules.withColumn(
    "triggered_rules",
    F.array(*[F.when(F.col(c) == True, F.lit(c.split("_")[0])) for c in rule_flag_cols])
).withColumn(
    "triggered_rules",
    F.expr("filter(triggered_rules, x -> x is not null)")
).withColumn(
    "triggered_rules_str",
    F.array_join("triggered_rules", ", ")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Classify Fraud Type

# COMMAND ----------

# Classification based on which rules fired
df_rules = df_rules.withColumn(
    "classified_fraud_type",
    F.when(
        F.col("R007_kyc_burst") & (F.col("R001_velocity_spike") | F.col("R008_geo_anomaly")),
        F.lit("ACCOUNT_TAKEOVER")
    ).when(
        F.col("R002_structured_txns") | F.col("R003_rapid_passthrough") | F.col("R005_beneficiary_explosion"),
        F.lit("MONEY_MULE")
    ).when(
        F.col("R001_velocity_spike") | F.col("R006_nighttime_clustering") | F.col("R008_geo_anomaly"),
        F.lit("TRANSACTION_FRAUD")
    ).when(
        F.col("triggered_rule_count") > 0,
        F.lit("SUSPICIOUS")
    ).otherwise(F.lit("NORMAL"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Flagged Accounts Table

# COMMAND ----------

# Filter to accounts with at least 1 rule triggered
df_flagged = df_rules.filter(F.col("triggered_rule_count") > 0)

df_flagged_output = df_flagged.select(
    "account_id", "customer_name", "age", "gender", "city", "state",
    "account_type", "segment", "occupation", "annual_income_band",
    "total_txn_count", "total_credit_amount", "total_debit_amount",
    "credit_debit_ratio", "structured_txn_count", "pct_nighttime",
    "unique_beneficiaries_30d", "unique_beneficiaries_90d",
    "passthrough_count", "funnel_in_count", "split_out_count",
    "critical_changes_7d", "kyc_changes_30d",
    "max_risk_score",
    *rule_flag_cols,
    "triggered_rule_count", "composite_rule_score", "triggered_rules_str",
    "classified_fraud_type",
)

df_flagged_output.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.{SCHEMA}.flagged_accounts")

print(f"flagged_accounts: {df_flagged_output.count()} rows written")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary Statistics

# COMMAND ----------

print("=== Flagged Accounts by Fraud Type ===")
df_flagged_output.groupBy("classified_fraud_type").count().orderBy(F.desc("count")).show()

print("\n=== Rule Hit Counts ===")
for col_name in rule_flag_cols:
    rule_code = col_name.split("_")[0]
    hit_count = df_flagged_output.filter(F.col(col_name) == True).count()
    print(f"  {rule_code}: {hit_count} hits")

print(f"\n=== Composite Score Distribution ===")
df_flagged_output.select(
    F.min("composite_rule_score").alias("min"),
    F.avg("composite_rule_score").alias("avg"),
    F.max("composite_rule_score").alias("max"),
    F.percentile_approx("composite_rule_score", 0.5).alias("median"),
).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Validate Seed Personas

# COMMAND ----------

for acc_id in ["ACC-10001", "ACC-10004", "ACC-10006", "ACC-10009"]:
    row = df_flagged_output.filter(F.col("account_id") == acc_id).first()
    if row:
        print(f"\n{acc_id} ({row['customer_name']})")
        print(f"  Type: {row['classified_fraud_type']} | Rules: {row['triggered_rules_str']}")
        print(f"  Score: {row['composite_rule_score']} | Rule Count: {row['triggered_rule_count']}")
    else:
        print(f"\n{acc_id}: Not flagged (may be expected for false positives)")

# COMMAND ----------

# MAGIC %md
# MAGIC Rule engine complete. Proceed to `04_llm_narrative_generation.py`.
