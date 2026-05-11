# Databricks notebook source
# MAGIC %md
# MAGIC # LLM Narrative Generation -- Core Value Prop
# MAGIC
# MAGIC Uses `ai_query()` with `databricks-claude-sonnet-4` to generate structured investigation
# MAGIC narratives for flagged accounts. This is the **core demo notebook** showing how Foundation
# MAGIC Model APIs transform raw signals into actionable intelligence.

# COMMAND ----------

CATALOG = "paranoid_classic_catalog"
SCHEMA = "fraud_monitoring_llm"
LLM_ENDPOINT = "databricks-claude-sonnet-4"

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import *

# COMMAND ----------

# MAGIC %md
# MAGIC ## System Prompt

# COMMAND ----------

SYSTEM_PROMPT = """You are a senior fraud analyst at IndusInd Bank performing multi-signal correlation analysis on flagged accounts. Your role is to produce structured investigation narratives that help FRM investigators make faster, more informed decisions.

You will receive account data including: profile information, transaction patterns, fund flow analysis, KYC change history, and alert details. Analyze all signals holistically and produce a narrative following this exact structure:

## 1. Executive Summary
Write 2-3 sentences suitable for a Chief Risk Officer briefing. State the account, the primary concern, and the recommended urgency level.

## 2. Account Risk Profile
Summarize: who is this customer, account vintage, segment, and why they appeared on the radar.

## 3. Evidence Analysis

### Primary Indicators
Number each indicator. For each one:
- State the data point
- Explain why it is suspicious
- Compare to peer benchmarks (e.g., "average Savings account in Mumbai has 3 unique beneficiaries per month; this account has 22")

### Secondary Indicators
Supporting signals that strengthen or weaken the case.

### Mitigating Factors
Any data points that suggest this could be legitimate activity.

## 4. Regulatory Implications
- STR (Suspicious Transaction Report) filing recommendation with reasoning
- CTR (Cash Transaction Report) threshold analysis
- Relevant RBI/PMLA guidelines

## 5. Pattern Classification
- Fraud typology (Money Mule / Transaction Fraud / Account Takeover / Mixed)
- Confidence level (High / Medium / Low) with reasoning
- Known typology match (e.g., "Classic pass-through mule pattern per FATF guidelines")

## 6. Recommended Actions
- Immediate actions (account restrictions, hold amounts)
- Investigation steps (specific queries to run, documents to gather)
- Documentation requirements
- Escalation path (L1/L2/L3 and timeline)

## 7. Investigation Questions
List 3-5 specific questions the investigator should answer during their review. These should be questions that require human judgment or access to information not in the data.

IMPORTANT GUIDELINES:
- Use specific numbers from the data, never generalize
- Always compare to peer benchmarks
- Flag structured transactions just below 10L as potential CTR avoidance
- Note any PMLA Section 12 implications
- If the evidence is weak, say so clearly -- do not overstate risk
- Format amounts in Indian notation (Lakhs/Crores)"""

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Context Data

# COMMAND ----------

df_text = spark.table(f"{CATALOG}.{SCHEMA}.account_360_text")
print(f"Accounts with context: {df_text.count()}")

# Preview one account
sample = df_text.filter(F.col("account_id") == "ACC-10001").first()
if sample:
    print(f"\nSample context for {sample['account_id']} ({sample['customer_name']}):")
    print(sample["account_context"][:400])
    print("...")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build Prompts and Run ai_query()

# COMMAND ----------

# Escape single quotes for SQL embedding
system_prompt_escaped = SYSTEM_PROMPT.replace("'", "''")

# Build full prompt column
df_with_prompt = df_text.withColumn(
    "full_prompt",
    F.concat(
        F.lit(system_prompt_escaped),
        F.lit("\n\n--- ACCOUNT DATA ---\n\n"),
        F.col("account_context"),
        F.lit("\n\n--- END ACCOUNT DATA ---\n\nGenerate the investigation narrative now.")
    )
)

print(f"Prompts built for {df_with_prompt.count()} accounts")
print(f"Sample prompt length: {len(df_with_prompt.first()['full_prompt'])} chars")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Run Batch Inference
# MAGIC
# MAGIC This cell runs `ai_query()` across all flagged accounts. On a serverless warehouse
# MAGIC this takes approximately 10-15 minutes for 850 accounts.

# COMMAND ----------

result_df = df_with_prompt.withColumn(
    "narrative_text",
    F.expr(f"""
        ai_query(
            '{LLM_ENDPOINT}',
            full_prompt
        )
    """)
)

# Select output columns
output_df = result_df.select(
    F.concat(F.lit("NAR-"), F.monotonically_increasing_id()).alias("narrative_id"),
    "account_id",
    "fraud_type",
    "risk_score",
    "narrative_text",
    F.current_timestamp().alias("generated_at"),
    F.lit(LLM_ENDPOINT).alias("model_endpoint"),
    F.length("full_prompt").alias("prompt_tokens"),
    F.length("narrative_text").alias("completion_tokens"),
)

output_df.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.{SCHEMA}.llm_narratives")

narrative_count = spark.table(f"{CATALOG}.{SCHEMA}.llm_narratives").count()
print(f"llm_narratives: {narrative_count} rows written")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Preview Generated Narratives

# COMMAND ----------

# Show narratives for key seed personas
for acc_id, label in [("ACC-10001", "Money Mule"), ("ACC-10006", "ATO"), ("ACC-10009", "False Positive")]:
    row = spark.table(f"{CATALOG}.{SCHEMA}.llm_narratives").filter(F.col("account_id") == acc_id).first()
    if row:
        print(f"\n{'='*80}")
        print(f"  {acc_id} -- {label}")
        print(f"  Risk Score: {row['risk_score']} | Fraud Type: {row['fraud_type']}")
        print(f"  Narrative Length: {len(row['narrative_text'])} chars")
        print(f"{'='*80}")
        print(row["narrative_text"][:1500])
        print("\n... [truncated for display]")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quality Metrics

# COMMAND ----------

df_nar = spark.table(f"{CATALOG}.{SCHEMA}.llm_narratives")

print("=== Narrative Generation Summary ===")
df_nar.select(
    F.count("*").alias("total_narratives"),
    F.avg(F.length("narrative_text")).alias("avg_length_chars"),
    F.min(F.length("narrative_text")).alias("min_length"),
    F.max(F.length("narrative_text")).alias("max_length"),
).show()

print("=== By Fraud Type ===")
df_nar.groupBy("fraud_type").agg(
    F.count("*").alias("count"),
    F.avg(F.length("narrative_text")).alias("avg_narrative_length"),
    F.avg("risk_score").alias("avg_risk_score"),
).orderBy(F.desc("count")).show()

# COMMAND ----------

# MAGIC %md
# MAGIC Narrative generation complete. Proceed to `05_dashboard_views.py`.
