# Databricks notebook source
# MAGIC %md
# MAGIC # Dashboard Gold Views
# MAGIC
# MAGIC Creates gold tables optimized for the Lakeview dashboard:
# MAGIC - `gold_alert_summary` -- KPI cards
# MAGIC - `gold_alert_trend` -- Monthly alert trend by fraud type
# MAGIC - `gold_geographic_distribution` -- Alerts by city
# MAGIC - `gold_rule_effectiveness` -- Rule hit counts and true positive rates
# MAGIC - `gold_investigation_metrics` -- TAT, backlog, disposition breakdown
# MAGIC - `gold_narrative_samples` -- Top 10 highest-risk narratives

# COMMAND ----------

CATALOG = "paranoid_classic_catalog"
SCHEMA = "fraud_monitoring_llm"

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

from pyspark.sql import functions as F

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold: Alert Summary (KPIs)

# COMMAND ----------

df_flagged = spark.table(f"{CATALOG}.{SCHEMA}.flagged_accounts")
df_alerts = spark.table(f"{CATALOG}.{SCHEMA}.alerts")
df_inv = spark.table(f"{CATALOG}.{SCHEMA}.investigation_queue")
df_nar = spark.table(f"{CATALOG}.{SCHEMA}.llm_narratives")

total_flagged = df_flagged.count()
open_investigations = df_inv.filter(F.col("status").isin(["NEW", "IN_REVIEW", "ESCALATED"])).count()
avg_tat = df_inv.select(F.avg("tat_hours")).first()[0]
str_rate = df_inv.filter(F.col("status") == "ESCALATED").count() / max(df_inv.count(), 1)

# Money mule count
mule_count = df_flagged.filter(F.col("classified_fraud_type") == "MONEY_MULE").count()
txn_fraud_count = df_flagged.filter(F.col("classified_fraud_type") == "TRANSACTION_FRAUD").count()
ato_count = df_flagged.filter(F.col("classified_fraud_type") == "ACCOUNT_TAKEOVER").count()
narratives_generated = df_nar.count()

summary_data = [
    ("Total Flagged Accounts", float(total_flagged), None),
    ("Open Investigations", float(open_investigations), None),
    ("Avg TAT (hours)", round(avg_tat, 1) if avg_tat else 0.0, None),
    ("STR Filing Rate", round(str_rate * 100, 1), "%"),
    ("Money Mule", float(mule_count), None),
    ("Transaction Fraud", float(txn_fraud_count), None),
    ("Account Takeover", float(ato_count), None),
    ("Narratives Generated", float(narratives_generated), None),
]

df_summary = spark.createDataFrame(summary_data, ["metric", "value", "unit"])
df_summary.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.{SCHEMA}.gold_alert_summary")
print(f"gold_alert_summary: {df_summary.count()} rows")
df_summary.show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold: Alert Trend (Monthly)

# COMMAND ----------

df_trend = df_alerts.withColumn(
    "alert_month", F.date_trunc("month", "alert_date")
).groupBy("alert_month", "fraud_type").agg(
    F.count("*").alias("alert_count"),
    F.avg("risk_score").alias("avg_risk_score"),
).orderBy("alert_month", "fraud_type")

df_trend.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.{SCHEMA}.gold_alert_trend")
print(f"gold_alert_trend: {df_trend.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold: Geographic Distribution

# COMMAND ----------

df_geo = df_flagged.groupBy("city", "state").agg(
    F.count("*").alias("flagged_count"),
    F.avg("composite_rule_score").alias("avg_rule_score"),
    F.sum(F.when(F.col("classified_fraud_type") == "MONEY_MULE", 1).otherwise(0)).alias("money_mule_count"),
    F.sum(F.when(F.col("classified_fraud_type") == "TRANSACTION_FRAUD", 1).otherwise(0)).alias("txn_fraud_count"),
    F.sum(F.when(F.col("classified_fraud_type") == "ACCOUNT_TAKEOVER", 1).otherwise(0)).alias("ato_count"),
).orderBy(F.desc("flagged_count"))

df_geo.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.{SCHEMA}.gold_geographic_distribution")
print(f"gold_geographic_distribution: {df_geo.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold: Rule Effectiveness

# COMMAND ----------

rule_cols = [
    ("R001_velocity_spike", "R001", "Velocity Spike (>15 txns/day)"),
    ("R002_structured_txns", "R002", "Structured Transactions (9-10L range)"),
    ("R003_rapid_passthrough", "R003", "Rapid Pass-Through (<4hrs gap)"),
    ("R004_dormant_activation", "R004", "Dormant Activation"),
    ("R005_beneficiary_explosion", "R005", "Beneficiary Explosion (>15/30d)"),
    ("R006_nighttime_clustering", "R006", "Night-Time Clustering (>30%)"),
    ("R007_kyc_burst", "R007", "KYC Change Burst (3+ in 7d)"),
    ("R008_geo_anomaly", "R008", "Geographic Anomaly"),
    ("R009_cash_digital", "R009", "Cash-to-Digital Conversion"),
]

rule_effectiveness_data = []
for col_name, code, description in rule_cols:
    hit_count = df_flagged.filter(F.col(col_name) == True).count()
    # Simulated true positive rate based on rule type
    if code in ("R002", "R003", "R007"):
        tp_rate = round(0.75 + float(hash(code) % 20) / 100, 2)
    elif code in ("R001", "R005"):
        tp_rate = round(0.60 + float(hash(code) % 25) / 100, 2)
    else:
        tp_rate = round(0.45 + float(hash(code) % 30) / 100, 2)

    rule_effectiveness_data.append((code, description, hit_count, tp_rate))

df_rules = spark.createDataFrame(
    rule_effectiveness_data,
    ["rule_code", "rule_description", "hit_count", "true_positive_rate"]
)

df_rules.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.{SCHEMA}.gold_rule_effectiveness")
print(f"gold_rule_effectiveness: {df_rules.count()} rows")
df_rules.show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold: Investigation Metrics

# COMMAND ----------

# Status breakdown
df_status = df_inv.groupBy("status").agg(
    F.count("*").alias("case_count"),
    F.avg("tat_hours").alias("avg_tat_hours"),
)

# Priority breakdown
df_priority = df_inv.groupBy("priority").agg(
    F.count("*").alias("case_count"),
    F.avg("tat_hours").alias("avg_tat_hours"),
)

# Analyst workload
df_analyst = df_inv.groupBy("assigned_analyst").agg(
    F.count("*").alias("total_cases"),
    F.sum(F.when(F.col("status").isin(["NEW", "IN_REVIEW"]), 1).otherwise(0)).alias("open_cases"),
    F.avg("tat_hours").alias("avg_tat_hours"),
)

# Combine into investigation metrics
df_inv_metrics = df_inv.select(
    "case_id", "alert_id", "account_id", "assigned_analyst",
    "priority", "status", "disposition", "tat_hours",
)

df_inv_metrics.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.{SCHEMA}.gold_investigation_metrics")
print(f"gold_investigation_metrics: {df_inv_metrics.count()} rows")

print("\n=== Status Breakdown ===")
df_status.show()
print("=== Priority Breakdown ===")
df_priority.show()
print("=== Analyst Workload ===")
df_analyst.orderBy(F.desc("open_cases")).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold: Narrative Samples (Top 10)

# COMMAND ----------

df_top_narratives = df_nar.join(
    df_flagged.select("account_id", "customer_name", "city", "classified_fraud_type", "composite_rule_score", "triggered_rules_str"),
    "account_id",
    "inner"
).orderBy(F.desc("risk_score")).limit(10).select(
    "account_id", "customer_name", "city",
    "classified_fraud_type", "risk_score", "composite_rule_score",
    "triggered_rules_str",
    F.substring("narrative_text", 1, 2000).alias("narrative_preview"),
    "generated_at",
)

df_top_narratives.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.{SCHEMA}.gold_narrative_samples")
print(f"gold_narrative_samples: {df_top_narratives.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validation

# COMMAND ----------

gold_tables = [
    "gold_alert_summary", "gold_alert_trend", "gold_geographic_distribution",
    "gold_rule_effectiveness", "gold_investigation_metrics", "gold_narrative_samples",
]
for t in gold_tables:
    count = spark.table(f"{CATALOG}.{SCHEMA}.{t}").count()
    print(f"  {t}: {count} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC Gold tables ready. Build Lakeview dashboard from these tables.
# MAGIC
# MAGIC **Dashboard Layout (6 rows):**
# MAGIC 1. KPI cards: Total Flagged, Open Investigations, Avg TAT, STR Filing Rate
# MAGIC 2. Alert by Fraud Type (donut) | Monthly Trend (line chart)
# MAGIC 3. Risk Score Distribution (histogram) | Geographic Heatmap (bar by city)
# MAGIC 4. Top Triggered Rules (horizontal bar)
# MAGIC 5. Investigation Queue (table: top 20 by risk score)
# MAGIC 6. LLM Narrative Spotlight (text widget)
