# Databricks notebook source
# MAGIC %md
# MAGIC # Account 360 View
# MAGIC
# MAGIC Joins all 6 source tables into:
# MAGIC - `account_360` -- structured feature table with computed metrics
# MAGIC - `account_360_text` -- formatted text context blocks for LLM prompts

# COMMAND ----------

CATALOG = "paranoid_classic_catalog"
SCHEMA = "fraud_monitoring_llm"

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import *
from datetime import date

REFERENCE_DATE = date(2026, 4, 30)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Source Tables

# COMMAND ----------

df_accounts = spark.table(f"{CATALOG}.{SCHEMA}.accounts")
df_txn = spark.table(f"{CATALOG}.{SCHEMA}.transactions")
df_ff = spark.table(f"{CATALOG}.{SCHEMA}.fund_flows")
df_kyc = spark.table(f"{CATALOG}.{SCHEMA}.kyc_change_log")
df_alerts = spark.table(f"{CATALOG}.{SCHEMA}.alerts")
df_inv = spark.table(f"{CATALOG}.{SCHEMA}.investigation_queue")

print(f"accounts: {df_accounts.count()}, transactions: {df_txn.count()}, fund_flows: {df_ff.count()}")
print(f"kyc_changes: {df_kyc.count()}, alerts: {df_alerts.count()}, investigations: {df_inv.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Transaction Features

# COMMAND ----------

ref_date = F.lit(REFERENCE_DATE)

# Basic aggregations
txn_agg = df_txn.groupBy("account_id").agg(
    # Volume
    F.count("*").alias("total_txn_count"),
    F.sum(F.when(F.col("txn_type") == "CREDIT", F.col("amount")).otherwise(0)).alias("total_credit_amount"),
    F.sum(F.when(F.col("txn_type") == "DEBIT", F.col("amount")).otherwise(0)).alias("total_debit_amount"),
    F.avg("amount").alias("avg_txn_amount"),
    F.max("amount").alias("max_txn_amount"),

    # Nighttime (10PM-6AM)
    F.sum(F.when(
        (F.hour("txn_date") >= 22) | (F.hour("txn_date") < 6), 1
    ).otherwise(0)).alias("nighttime_txn_count"),

    # Unique beneficiaries (all time)
    F.countDistinct("counterparty_account").alias("unique_beneficiaries_total"),

    # Structured transactions (9L-10L range)
    F.sum(F.when(
        (F.col("amount") >= 900000) & (F.col("amount") < 1000000), 1
    ).otherwise(0)).alias("structured_txn_count"),

    # International
    F.sum(F.when(F.col("is_international") == True, 1).otherwise(0)).alias("international_txn_count"),

    # Channel breakdown
    F.sum(F.when(F.col("channel") == "UPI", 1).otherwise(0)).alias("upi_count"),
    F.sum(F.when(F.col("channel") == "NEFT", 1).otherwise(0)).alias("neft_count"),
    F.sum(F.when(F.col("channel") == "RTGS", 1).otherwise(0)).alias("rtgs_count"),
    F.sum(F.when(F.col("channel") == "IMPS", 1).otherwise(0)).alias("imps_count"),
    F.sum(F.when(F.col("channel") == "Cash", 1).otherwise(0)).alias("cash_count"),
    F.sum(F.when(F.col("channel") == "ATM", 1).otherwise(0)).alias("atm_count"),
    F.sum(F.when(F.col("channel") == "POS", 1).otherwise(0)).alias("pos_count"),
    F.sum(F.when(F.col("channel") == "Net Banking", 1).otherwise(0)).alias("netbank_count"),

    # Geo anomaly
    F.countDistinct("ip_city").alias("unique_ip_cities"),
    F.countDistinct("device_fingerprint").alias("unique_devices"),

    # Date range
    F.min("txn_date").alias("first_txn_date"),
    F.max("txn_date").alias("last_txn_date"),
)

# Credit-debit ratio
txn_agg = txn_agg.withColumn(
    "credit_debit_ratio",
    F.when(F.col("total_debit_amount") > 0,
           F.round(F.col("total_credit_amount") / F.col("total_debit_amount"), 3)
    ).otherwise(F.lit(None))
).withColumn(
    "pct_nighttime",
    F.when(F.col("total_txn_count") > 0,
           F.round(F.col("nighttime_txn_count") / F.col("total_txn_count") * 100, 1)
    ).otherwise(0.0)
)

# Daily transaction stats
daily_txn = df_txn.withColumn("txn_day", F.to_date("txn_date")).groupBy("account_id", "txn_day").agg(
    F.count("*").alias("daily_count"),
    F.sum("amount").alias("daily_amount"),
)
daily_stats = daily_txn.groupBy("account_id").agg(
    F.avg("daily_count").alias("avg_daily_txn_count"),
    F.max("daily_count").alias("max_daily_txn_count"),
)

# 30-day unique beneficiaries
date_30d = date(2026, 3, 31)
ben_30d = df_txn.filter(F.col("txn_date") >= F.lit(date_30d)).groupBy("account_id").agg(
    F.countDistinct("counterparty_account").alias("unique_beneficiaries_30d"),
)

# 90-day unique beneficiaries
date_90d = date(2026, 1, 30)
ben_90d = df_txn.filter(F.col("txn_date") >= F.lit(date_90d)).groupBy("account_id").agg(
    F.countDistinct("counterparty_account").alias("unique_beneficiaries_90d"),
)

txn_features = txn_agg.join(daily_stats, "account_id", "left") \
    .join(ben_30d, "account_id", "left") \
    .join(ben_90d, "account_id", "left")

print(f"Transaction features: {txn_features.count()} accounts")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fund Flow Features

# COMMAND ----------

# Inbound flows (as destination)
ff_inbound = df_ff.groupBy(F.col("destination_account_id").alias("account_id")).agg(
    F.count("*").alias("inbound_flow_count"),
    F.sum("amount").alias("inbound_flow_amount"),
    F.countDistinct("source_account_id").alias("inbound_sources"),
    F.sum(F.when(F.col("flow_pattern") == "FUNNEL_IN", 1).otherwise(0)).alias("funnel_in_count"),
    F.avg("time_gap_hours").alias("avg_inbound_time_gap"),
)

# Outbound flows (as source)
ff_outbound = df_ff.groupBy(F.col("source_account_id").alias("account_id")).agg(
    F.count("*").alias("outbound_flow_count"),
    F.sum("amount").alias("outbound_flow_amount"),
    F.countDistinct("destination_account_id").alias("outbound_destinations"),
    F.sum(F.when(F.col("flow_pattern") == "SPLIT_OUT", 1).otherwise(0)).alias("split_out_count"),
    F.sum(F.when(F.col("flow_pattern") == "RAPID_PASSTHROUGH", 1).otherwise(0)).alias("passthrough_count"),
    F.sum(F.when(F.col("flow_pattern") == "LAYERED", 1).otherwise(0)).alias("layered_count"),
    F.avg("hop_count").alias("avg_hop_count"),
)

ff_features = ff_inbound.join(ff_outbound, "account_id", "outer")

# Funnel and split ratios
ff_features = ff_features.withColumn(
    "funnel_ratio",
    F.when(F.col("inbound_flow_count") > 0,
           F.round(F.col("funnel_in_count") / F.col("inbound_flow_count"), 3)
    ).otherwise(0.0)
).withColumn(
    "split_ratio",
    F.when(F.col("outbound_flow_count") > 0,
           F.round(F.col("split_out_count") / F.col("outbound_flow_count"), 3)
    ).otherwise(0.0)
)

print(f"Fund flow features: {ff_features.count()} accounts")

# COMMAND ----------

# MAGIC %md
# MAGIC ## KYC Features

# COMMAND ----------

CRITICAL_FIELDS = ["mobile", "password", "device"]

kyc_agg = df_kyc.groupBy("account_id").agg(
    F.count("*").alias("total_kyc_changes"),
    F.sum(F.when(F.col("field_changed").isin(CRITICAL_FIELDS), 1).otherwise(0)).alias("critical_kyc_changes"),
)

# 7-day changes
kyc_7d = df_kyc.filter(F.col("change_date") >= F.lit(date(2026, 4, 23))).groupBy("account_id").agg(
    F.count("*").alias("kyc_changes_7d"),
    F.sum(F.when(F.col("field_changed").isin(CRITICAL_FIELDS), 1).otherwise(0)).alias("critical_changes_7d"),
)

# 30-day changes
kyc_30d = df_kyc.filter(F.col("change_date") >= F.lit(date(2026, 3, 31))).groupBy("account_id").agg(
    F.count("*").alias("kyc_changes_30d"),
)

# 90-day changes
kyc_90d = df_kyc.filter(F.col("change_date") >= F.lit(date(2026, 1, 30))).groupBy("account_id").agg(
    F.count("*").alias("kyc_changes_90d"),
)

kyc_features = kyc_agg.join(kyc_7d, "account_id", "left") \
    .join(kyc_30d, "account_id", "left") \
    .join(kyc_90d, "account_id", "left")

print(f"KYC features: {kyc_features.count()} accounts")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Alert Features

# COMMAND ----------

alert_features = df_alerts.groupBy("account_id").agg(
    F.count("*").alias("total_alerts"),
    F.sum(F.when(F.col("alert_status").isin(["NEW", "IN_REVIEW", "ESCALATED"]), 1).otherwise(0)).alias("active_alerts"),
    F.max("risk_score").alias("max_risk_score"),
    F.avg("risk_score").alias("avg_risk_score"),
    F.first(F.when(F.col("risk_score") == F.col("risk_score"), F.col("fraud_type"))).alias("primary_fraud_type"),
    F.collect_set("rule_code").alias("triggered_rules"),
)

# Convert triggered_rules array to comma-separated string
alert_features = alert_features.withColumn(
    "triggered_rules_str",
    F.array_join("triggered_rules", ", ")
).drop("triggered_rules")

print(f"Alert features: {alert_features.count()} accounts")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Join into Account 360

# COMMAND ----------

df_360 = df_accounts \
    .join(txn_features, "account_id", "left") \
    .join(ff_features, "account_id", "left") \
    .join(kyc_features, "account_id", "left") \
    .join(alert_features, "account_id", "left")

# Fill nulls for accounts with no activity
fill_cols = {
    "total_txn_count": 0, "total_credit_amount": 0.0, "total_debit_amount": 0.0,
    "nighttime_txn_count": 0, "unique_beneficiaries_total": 0, "structured_txn_count": 0,
    "international_txn_count": 0, "pct_nighttime": 0.0,
    "avg_daily_txn_count": 0.0, "max_daily_txn_count": 0,
    "unique_beneficiaries_30d": 0, "unique_beneficiaries_90d": 0,
    "inbound_flow_count": 0, "outbound_flow_count": 0, "passthrough_count": 0,
    "funnel_in_count": 0, "split_out_count": 0, "layered_count": 0,
    "total_kyc_changes": 0, "critical_kyc_changes": 0,
    "kyc_changes_7d": 0, "critical_changes_7d": 0,
    "kyc_changes_30d": 0, "kyc_changes_90d": 0,
    "total_alerts": 0, "active_alerts": 0, "max_risk_score": 0.0,
}
df_360 = df_360.fillna(fill_cols)

df_360.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.account_360")
print(f"account_360: {df_360.count()} rows written")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build Text Context Blocks for LLM

# COMMAND ----------

# Only build text for flagged accounts (those with alerts)
df_flagged = df_360.filter(F.col("total_alerts") > 0)
rows = df_flagged.collect()

print(f"Building text context for {len(rows)} flagged accounts...")

def fmt_lakhs(val):
    if val is None:
        return "0"
    return f"{val/100000:.1f}L" if val >= 100000 else f"Rs {val:,.0f}"

def safe(val, default="N/A"):
    return val if val is not None else default

def safe_num(val, default=0):
    return val if val is not None else default

def rget(row, col, default=None):
    """Safe get for PySpark Row (no .get() method)."""
    try:
        v = row[col]
        return v if v is not None else default
    except Exception:
        return default

text_rows = []

for r in rows:
    rd = r.asDict()
    lines = []

    # Profile
    lines.append("=== ACCOUNT PROFILE ===")
    lines.append(f"Account ID: {rd['account_id']}")
    lines.append(f"Customer: {rd['customer_name']} | Age: {rd['age']} | Gender: {rd['gender']}")
    lines.append(f"City: {rd['city']}, {rd['state']}")
    lines.append(f"Account Type: {rd['account_type']} | Segment: {rd['segment']}")
    lines.append(f"Onboarding: {rd['onboarding_channel']} | Opened: {rd['account_open_date']}")
    lines.append(f"Occupation: {rd['occupation']} | Income: {rd['annual_income_band']}")
    lines.append(f"KYC: {rd['kyc_status']} | PAN: {rd['pan_verified']} | Aadhaar: {rd['aadhaar_linked']}")
    lines.append(f"PEP: {rd['is_pep']} | Risk Category: {rd['risk_category']}")
    lines.append("")

    # Transaction summary
    lines.append("=== TRANSACTION SUMMARY ===")
    lines.append(f"Total Transactions: {safe_num(rd.get('total_txn_count'))}")
    lines.append(f"Total Credits: {fmt_lakhs(rd.get('total_credit_amount'))} | Total Debits: {fmt_lakhs(rd.get('total_debit_amount'))}")
    lines.append(f"Credit-Debit Ratio: {safe(rd.get('credit_debit_ratio'))}")
    lines.append(f"Avg Transaction: {fmt_lakhs(rd.get('avg_txn_amount'))} | Max: {fmt_lakhs(rd.get('max_txn_amount'))}")
    lines.append(f"Avg Daily Txns: {safe_num(rd.get('avg_daily_txn_count')):.1f} | Max Daily: {safe_num(rd.get('max_daily_txn_count'))}")
    lines.append(f"Structured Txns (9-10L): {safe_num(rd.get('structured_txn_count'))}")
    lines.append(f"International Txns: {safe_num(rd.get('international_txn_count'))}")
    lines.append("")

    # Channel breakdown
    lines.append("=== CHANNEL BREAKDOWN ===")
    lines.append(f"UPI: {safe_num(rd.get('upi_count'))} | NEFT: {safe_num(rd.get('neft_count'))} | RTGS: {safe_num(rd.get('rtgs_count'))} | IMPS: {safe_num(rd.get('imps_count'))}")
    lines.append(f"Cash: {safe_num(rd.get('cash_count'))} | ATM: {safe_num(rd.get('atm_count'))} | POS: {safe_num(rd.get('pos_count'))} | Net Banking: {safe_num(rd.get('netbank_count'))}")
    lines.append("")

    # Beneficiary analysis
    lines.append("=== BENEFICIARY ANALYSIS ===")
    lines.append(f"Unique Beneficiaries (Total): {safe_num(rd.get('unique_beneficiaries_total'))}")
    lines.append(f"Unique Beneficiaries (30d): {safe_num(rd.get('unique_beneficiaries_30d'))} | (90d): {safe_num(rd.get('unique_beneficiaries_90d'))}")
    lines.append("")

    # Nighttime activity
    lines.append("=== TEMPORAL PATTERN ===")
    lines.append(f"Nighttime Txns (10PM-6AM): {safe_num(rd.get('nighttime_txn_count'))} ({safe_num(rd.get('pct_nighttime')):.1f}%)")
    lines.append("")

    # Fund flow
    lines.append("=== FUND FLOW PATTERNS ===")
    lines.append(f"Inbound Flows: {safe_num(rd.get('inbound_flow_count'))} from {safe_num(rd.get('inbound_sources'))} sources | Amount: {fmt_lakhs(rd.get('inbound_flow_amount'))}")
    lines.append(f"Outbound Flows: {safe_num(rd.get('outbound_flow_count'))} to {safe_num(rd.get('outbound_destinations'))} destinations | Amount: {fmt_lakhs(rd.get('outbound_flow_amount'))}")
    lines.append(f"Passthrough: {safe_num(rd.get('passthrough_count'))} | Funnel In: {safe_num(rd.get('funnel_in_count'))} | Split Out: {safe_num(rd.get('split_out_count'))} | Layered: {safe_num(rd.get('layered_count'))}")
    lines.append(f"Avg Hop Count: {safe_num(rd.get('avg_hop_count')):.1f} | Avg Inbound Time Gap: {safe_num(rd.get('avg_inbound_time_gap')):.1f} hrs")
    lines.append("")

    # KYC
    lines.append("=== KYC CHANGE HISTORY ===")
    lines.append(f"Total Changes: {safe_num(rd.get('total_kyc_changes'))} | Critical (mobile/password/device): {safe_num(rd.get('critical_kyc_changes'))}")
    lines.append(f"Last 7 days: {safe_num(rd.get('kyc_changes_7d'))} (critical: {safe_num(rd.get('critical_changes_7d'))})")
    lines.append(f"Last 30 days: {safe_num(rd.get('kyc_changes_30d'))} | Last 90 days: {safe_num(rd.get('kyc_changes_90d'))}")
    lines.append("")

    # Alerts
    lines.append("=== ALERT INFORMATION ===")
    lines.append(f"Total Alerts: {safe_num(rd.get('total_alerts'))} | Active: {safe_num(rd.get('active_alerts'))}")
    lines.append(f"Max Risk Score: {safe_num(rd.get('max_risk_score')):.3f} | Avg: {safe_num(rd.get('avg_risk_score')):.3f}")
    lines.append(f"Primary Fraud Type: {safe(rd.get('primary_fraud_type'))}")
    lines.append(f"Triggered Rules: {safe(rd.get('triggered_rules_str'))}")

    # Geo
    lines.append("")
    lines.append("=== GEOGRAPHIC & DEVICE ===")
    lines.append(f"Unique IP Cities: {safe_num(rd.get('unique_ip_cities'))} | Unique Devices: {safe_num(rd.get('unique_devices'))}")

    context_text = "\n".join(lines)
    text_rows.append((
        rd["account_id"], rd["customer_name"], rd["segment"],
        safe(rd.get("primary_fraud_type")),
        float(safe_num(rd.get("max_risk_score"))),
        context_text,
    ))

# COMMAND ----------

text_schema = StructType([
    StructField("account_id", StringType()),
    StructField("customer_name", StringType()),
    StructField("segment", StringType()),
    StructField("fraud_type", StringType()),
    StructField("risk_score", DoubleType()),
    StructField("account_context", StringType()),
])

df_text = spark.createDataFrame(text_rows, schema=text_schema)
df_text.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.account_360_text")
print(f"account_360_text: {df_text.count()} rows written")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Preview: Seed Persona Context

# COMMAND ----------

for acc_id in ["ACC-10001", "ACC-10006", "ACC-10009"]:
    row = df_text.filter(F.col("account_id") == acc_id).first()
    if row:
        print(f"\n{'='*60}")
        print(f"  {acc_id} - {row['customer_name']} ({row['fraud_type']})")
        print(f"{'='*60}")
        print(row["account_context"][:500])
        print("...")

# COMMAND ----------

# MAGIC %md
# MAGIC Account 360 complete. Proceed to `03_rule_based_flags.py`.
