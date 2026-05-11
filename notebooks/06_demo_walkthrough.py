# Databricks notebook source
# MAGIC %md
# MAGIC # Fraud Monitoring LLM -- Live Demo Walkthrough
# MAGIC
# MAGIC **Duration:** 15-20 minutes (narrative portion of the 45-min demo)
# MAGIC
# MAGIC This notebook walks through 3 representative cases:
# MAGIC 1. **ACC-10001 (Vikram Yadav)** -- Money Mule: pass-through with structured deposits
# MAGIC 2. **ACC-10006 (Kavya Reddy)** -- Account Takeover: KYC burst + RTGS drain
# MAGIC 3. **ACC-10009 (Meera Joshi)** -- False Positive: legitimate high-volume SME
# MAGIC
# MAGIC No heavy computation -- queries pre-built tables and renders narratives.

# COMMAND ----------

CATALOG = "paranoid_classic_catalog"
SCHEMA = "fraud_monitoring_llm"

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

from pyspark.sql import functions as F

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## The Problem: 45 Minutes Per Case
# MAGIC
# MAGIC > An FRM investigator at IndusInd Bank receives an alert for a suspicious account.
# MAGIC > They spend **70% of their time** gathering data from 6+ systems and writing a narrative.
# MAGIC > Only 30% is actual investigation and judgment.
# MAGIC >
# MAGIC > With **1.9 crore STRs filed** across the industry last year, this is not sustainable.
# MAGIC >
# MAGIC > **What if AI could flip that ratio?**

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data Foundation: What We Built
# MAGIC
# MAGIC | Table | Rows | Purpose |
# MAGIC |-------|------|---------|
# MAGIC | accounts | 10,000 | Customer profiles |
# MAGIC | transactions | 500,000 | 10 months of activity |
# MAGIC | fund_flows | 80,000 | Account-to-account flows |
# MAGIC | kyc_change_log | 15,000 | KYC modification history |
# MAGIC | alerts | 2,500 | ML + rule engine alerts |
# MAGIC | investigation_queue | 550 | Active case backlog |
# MAGIC | llm_narratives | 850 | AI-generated investigation briefs |

# COMMAND ----------

tables = ["accounts", "transactions", "fund_flows", "kyc_change_log", "alerts", "investigation_queue", "llm_narratives"]
for t in tables:
    count = spark.table(f"{CATALOG}.{SCHEMA}.{t}").count()
    print(f"  {t}: {count:,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Case 1: Money Mule -- ACC-10001 (Vikram Yadav)
# MAGIC
# MAGIC **Profile:** 28M, Mumbai, Savings, Retail, Salaried (3L-5L income)
# MAGIC
# MAGIC **Pattern:** Classic pass-through mule -- receives from many, sends to many, structured deposits just below 10L reporting threshold.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Account Profile

# COMMAND ----------

display(
    spark.table(f"{CATALOG}.{SCHEMA}.accounts")
    .filter(F.col("account_id") == "ACC-10001")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Transaction Pattern -- Notice the Volume

# COMMAND ----------

df_txn_10001 = spark.table(f"{CATALOG}.{SCHEMA}.transactions").filter(F.col("account_id") == "ACC-10001")

print(f"Total transactions: {df_txn_10001.count()}")
print(f"Total credits: Rs {df_txn_10001.filter(F.col('txn_type')=='CREDIT').agg(F.sum('amount')).first()[0]:,.0f}")
print(f"Total debits: Rs {df_txn_10001.filter(F.col('txn_type')=='DEBIT').agg(F.sum('amount')).first()[0]:,.0f}")
print(f"Unique beneficiaries: {df_txn_10001.select(F.countDistinct('counterparty_account')).first()[0]}")

# Structured transactions (9L-10L)
structured = df_txn_10001.filter((F.col("amount") >= 900000) & (F.col("amount") < 1000000))
print(f"Structured transactions (9-10L): {structured.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Fund Flow Analysis -- The Pass-Through Pattern

# COMMAND ----------

display(
    spark.table(f"{CATALOG}.{SCHEMA}.fund_flows")
    .filter(
        (F.col("source_account_id") == "ACC-10001") |
        (F.col("destination_account_id") == "ACC-10001")
    )
    .groupBy("flow_pattern").agg(
        F.count("*").alias("count"),
        F.sum("amount").alias("total_amount"),
        F.avg("time_gap_hours").alias("avg_time_gap_hrs"),
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### What the Rules Caught

# COMMAND ----------

display(
    spark.table(f"{CATALOG}.{SCHEMA}.flagged_accounts")
    .filter(F.col("account_id") == "ACC-10001")
    .select("account_id", "customer_name", "classified_fraud_type",
            "composite_rule_score", "triggered_rules_str", "structured_txn_count",
            "unique_beneficiaries_30d", "passthrough_count")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### THE REVEAL: AI-Generated Investigation Narrative
# MAGIC
# MAGIC > This is what took an investigator 45 minutes to write manually.
# MAGIC > The LLM generated it in **under 15 seconds** using the same data.

# COMMAND ----------

narrative = spark.table(f"{CATALOG}.{SCHEMA}.llm_narratives").filter(F.col("account_id") == "ACC-10001").first()
if narrative:
    print(narrative["narrative_text"])

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Case 2: Account Takeover -- ACC-10006 (Kavya Reddy)
# MAGIC
# MAGIC **Profile:** 29F, Hyderabad, Savings, Retail, Salaried (5L-10L income)
# MAGIC
# MAGIC **Pattern:** Classic ATO -- mobile + email + password changed within 6 hours, followed by 3 large RTGS transfers draining the account.

# COMMAND ----------

# MAGIC %md
# MAGIC ### KYC Change Burst -- The Smoking Gun

# COMMAND ----------

display(
    spark.table(f"{CATALOG}.{SCHEMA}.kyc_change_log")
    .filter(F.col("account_id") == "ACC-10006")
    .orderBy("change_date")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Post-Takeover Transactions

# COMMAND ----------

display(
    spark.table(f"{CATALOG}.{SCHEMA}.transactions")
    .filter(F.col("account_id") == "ACC-10006")
    .filter(F.col("channel") == "RTGS")
    .orderBy(F.desc("amount"))
    .limit(10)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### AI Narrative -- ATO Pattern

# COMMAND ----------

narrative = spark.table(f"{CATALOG}.{SCHEMA}.llm_narratives").filter(F.col("account_id") == "ACC-10006").first()
if narrative:
    print(narrative["narrative_text"])

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Case 3: False Positive -- ACC-10009 (Meera Joshi)
# MAGIC
# MAGIC **Profile:** 40F, Pune, Current, SME, Business Owner (25L-50L income)
# MAGIC
# MAGIC **Pattern:** Legitimate high-volume SME flagged by velocity rules. The LLM should identify mitigating factors and recommend lower priority.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Why She Was Flagged

# COMMAND ----------

display(
    spark.table(f"{CATALOG}.{SCHEMA}.flagged_accounts")
    .filter(F.col("account_id") == "ACC-10009")
    .select("account_id", "customer_name", "classified_fraud_type",
            "composite_rule_score", "triggered_rules_str",
            "segment", "account_type", "occupation")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### AI Narrative -- Correctly Identifying Mitigating Factors

# COMMAND ----------

narrative = spark.table(f"{CATALOG}.{SCHEMA}.llm_narratives").filter(F.col("account_id") == "ACC-10009").first()
if narrative:
    print(narrative["narrative_text"])

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## The Before vs After
# MAGIC
# MAGIC | Metric | Before (Manual) | After (AI-Assisted) |
# MAGIC |--------|-----------------|---------------------|
# MAGIC | Time per case | 45 minutes | 10 minutes |
# MAGIC | Data gathering | 70% of time | Automated |
# MAGIC | Narrative quality | Varies by analyst | Consistent, structured |
# MAGIC | Peer benchmarking | Rarely done | Every narrative |
# MAGIC | Regulatory citations | Sometimes missed | Always included |
# MAGIC | False positive ID | Slow | Immediate with mitigating factors |
# MAGIC
# MAGIC > **"AI does the gathering, humans do the judging."**

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Architecture: How It Works
# MAGIC
# MAGIC ```
# MAGIC  Core Banking     ML Models      Rule Engine
# MAGIC       |               |               |
# MAGIC       v               v               v
# MAGIC  +-----------+  +-----------+  +------------+
# MAGIC  | Accounts  |  | Alerts    |  | Flagged    |
# MAGIC  | Txns      |  | (scores)  |  | Accounts   |
# MAGIC  | KYC       |  |           |  | (9 rules)  |
# MAGIC  | Fund Flows|  |           |  |            |
# MAGIC  +-----------+  +-----------+  +------------+
# MAGIC        \              |              /
# MAGIC         \             |             /
# MAGIC          v            v            v
# MAGIC       +-----------------------------+
# MAGIC       |     Account 360 View        |
# MAGIC       |  (Unified Feature Table)    |
# MAGIC       +-----------------------------+
# MAGIC                    |
# MAGIC                    v
# MAGIC       +-----------------------------+
# MAGIC       | ai_query() + Claude Sonnet  |
# MAGIC       |  Foundation Model APIs      |
# MAGIC       |  (within Azure tenant)      |
# MAGIC       +-----------------------------+
# MAGIC                    |
# MAGIC                    v
# MAGIC       +-----------------------------+
# MAGIC       | LLM Investigation Narrative |
# MAGIC       | (structured, auditable)     |
# MAGIC       +-----------------------------+
# MAGIC              /            \
# MAGIC             v              v
# MAGIC    +-------------+  +-----------+
# MAGIC    | Lakeview    |  | Streamlit |
# MAGIC    | Dashboard   |  | App       |
# MAGIC    +-------------+  +-----------+
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Key Governance Points
# MAGIC
# MAGIC 1. **Unity Catalog:** All data governed, lineage tracked from raw to narrative
# MAGIC 2. **Foundation Model APIs:** LLM runs within Azure tenant -- no data leaves the boundary
# MAGIC 3. **Human-in-the-Loop:** AI generates the narrative, investigator validates and decides
# MAGIC 4. **Audit Trail:** Every narrative stored with model endpoint, timestamp, prompt metadata
# MAGIC 5. **No PII in Prompts:** Account context uses hashed values for sensitive fields
