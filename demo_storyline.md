# Fraud Monitoring LLM Explainability Demo -- Presenter Script

**Client:** IndusInd Bank
**Audience:** CDO/Head of Risk + FRM/AML Ops Team
**Duration:** 45-60 minutes
**Format:** Live demo with 6 Databricks notebooks + AI/BI Dashboard + Streamlit App

---

## Pre-Demo Setup Checklist

- Notebooks 01-05 run successfully on `fevm-paranoid-classic`
- All 7 tables populated in `paranoid_classic_catalog.fraud_monitoring_llm`
- `llm_narratives` table has 850 rows with generated narratives
- Lakeview dashboard built from gold tables
- Streamlit app running: `streamlit run app/streamlit_app.py`
- SQL warehouse active and warmed upapp

---

## Act 1: The Hook (0-3 min)

**[SLIDE or VERBAL]**

> "Let me share a number that should concern every risk leader in Indian banking: **1.9 crore Suspicious Transaction Reports** were filed across the industry last year.
>
> Now, your FRM team tells me each investigation takes roughly **45 minutes**. Of that, investigators spend **70% of their time** -- about 30 minutes -- just gathering data from different systems and writing the narrative. Only 30% is actual investigation and judgment.
>
> What if we could flip that ratio? What if AI could do the data gathering and narrative drafting, and your investigators could focus on what they do best -- making decisions?
>
> That is exactly what we built. Let me show you."

---

## Act 2: The Data Landscape (3-8 min)

**[Open Notebook 01 -- show the validation cell at the bottom]**

> "We start with a realistic simulation of your operational data. Seven tables, mirroring what your core banking and FRM systems produce."

Show the table counts:

- 10,000 accounts
- 500,000 transactions (10 months of history)
- 80,000 fund flow records
- 15,000 KYC changes
- 2,500 alerts
- 550 active investigations

> "This is the data landscape your investigators navigate every day. Multiple tables, multiple systems. The first 30 minutes of every investigation is spent just pulling this together."

**Key talking point for CDO:** "All of this sits in Unity Catalog. Every table, every column, every access is governed and auditable."

---

## Act 3: The Rules Engine (8-13 min)

**[Open Notebook 03 -- show rule definitions and summary]**

> "Your existing FRM engine runs rules like these."

Walk through 3-4 rules:

- **R002 (Structured Transactions):** "Deposits between 9 and 10 lakhs. Just below the CTR reporting threshold. Classic structuring."
- **R005 (Beneficiary Explosion):** "More than 15 unique beneficiaries in 30 days. Normal Savings accounts have 3-5."
- **R007 (KYC Change Burst):** "Three or more critical KYC changes -- mobile, password, device -- in 7 days. This screams account takeover."

Show the summary statistics:

- How many accounts flagged
- Distribution by fraud type

> "Rules are great at detection. But they give you a score and a rule code. They do not tell you the story. That is where the LLM comes in."

---

## Act 4: THE REVEAL -- LLM Narratives (13-25 min)

**This is the core of the demo. Take your time here.**

### 4a: How It Works (13-15 min)

**[Open Notebook 04 -- show the system prompt]**

> "We take the Account 360 view -- all the data from those 7 tables unified into one context block per account -- and pass it to Claude Sonnet via Databricks Foundation Model APIs."

Show the system prompt structure:

- Acts as a senior fraud analyst
- 7-section structured output
- Includes regulatory implications, peer comparison, recommended actions

> "Notice what we are asking the LLM to do: not just summarize, but **correlate signals across multiple data sources**. Transaction velocity PLUS fund flow patterns PLUS KYC changes. This is exactly the multi-signal analysis your investigators do manually."

**Technical aside for the data team:** "This runs as a distributed Spark operation using `ai_query()`. 850 accounts processed in batch. No external API calls -- Foundation Model APIs run within your Azure tenant."

### 4b: Case 1 -- Money Mule (15-19 min)

**[Open Notebook 06 -- ACC-10001 section]**

> "Meet Vikram Yadav. 28 years old, Savings account, Mumbai. Salaried with 3-5 lakh income. Sounds normal."

Show the data:

- Transaction count (high volume)
- Unique beneficiaries (15+)
- Structured deposits (9.8-9.9L, just below 10L threshold)
- Fund flow pattern (RAPID_PASSTHROUGH)

> "Now here is what took your investigator 45 minutes to write."

**[Display the LLM narrative]**

Walk through:

1. **Executive Summary** -- "Notice it leads with the key concern and urgency level"
2. **Evidence Analysis** -- "It is citing specific numbers from the data. 'X structured deposits averaging 9.85L.' And comparing to peers: 'Average Savings account in Mumbai has 3 unique beneficiaries; this account has 22.'"
3. **Regulatory Implications** -- "It flags CTR avoidance and PMLA Section 12. Your investigators sometimes miss these."
4. **Recommended Actions** -- "Specific next steps: restrict account, file STR, investigate the beneficiary network."

### 4c: Case 2 -- Account Takeover (19-22 min)

**[Show ACC-10006 section]**

> "Kavya Reddy. 29, Hyderabad, Salaried. A very different pattern."

Show KYC changes: mobile + email + password changed in hours.
Show post-takeover RTGS transfers.

**[Display narrative]**

> "The LLM connects the KYC change burst to the subsequent RTGS transfers. It identifies this as a classic account takeover pattern and recommends immediate account freeze."

### 4d: Case 3 -- False Positive (22-25 min)

**[Show ACC-10009 section]**

> "This is equally important. Meera Joshi. 40, Pune, Current account, SME, Business Owner."

> "She was flagged by velocity rules -- high transaction volume. But look at what the LLM says."

**[Display narrative]**

> "The LLM identifies strong mitigating factors: Current account, SME segment, Business Owner occupation. Consistent pattern over months, not a sudden spike. It recommends closing this as a false positive."

> "This is where AI saves the most time. Your investigators spend hours on false positives. The LLM can triage these in seconds."

---

## Act 5: Executive Dashboard (25-32 min)

**[Open Lakeview Dashboard]**

Walk through each row:

1. **KPI Cards:** Total flagged (850), open investigations (550), avg TAT, STR rate
2. **Fraud Type Breakdown:** Donut chart showing Money Mule (35%), Txn Fraud (41%), ATO (24%)
3. **Monthly Trend:** Rising alert volume (this is the problem getting worse)
4. **Geographic Distribution:** Mumbai and Delhi lead (metro bias)
5. **Rule Effectiveness:** Which rules catch the most, which have highest true positive rate
6. **Investigation Queue:** Top 20 by risk score

> "For the CDO: this is your single-pane view. You can see the backlog, the distribution, the trends. All from the same governed data."

---

## Act 6: Investigator App (32-42 min)

**[Open Streamlit App]**

### 6a: Pre-Generated Narrative (32-35 min)

- Select ACC-10001 from the queue
- Show the "AI Narrative" tab
- Point out the structured format

> "When an investigator opens a case, the narrative is already waiting. No 30 minutes of data gathering."

### 6b: Interactive Chat (35-42 min)

- Switch to "Investigation Chat" tab
- Ask: "What are the top 5 beneficiaries by volume for this account?"
- Ask: "Is the structured deposit pattern consistent across all months or concentrated?"
- Ask: "Compare this account's transaction velocity to peer accounts in the same segment and city."

> "The investigator can ask follow-up questions. The AI agent has access to all the data tables and can run custom SQL queries in real time."

**Demo tip:** Let the audience suggest a question. This shows the system is not scripted.

---

## Act 7: Governance and Production Architecture (42-48 min)

**[Back to Notebook 06 -- Architecture diagram]**

> "Let me address the elephant in the room: can you trust an LLM for regulatory filings?"

Key points:

1. **Human-in-the-Loop:** "The LLM writes the draft. The investigator reviews, edits, and approves. The LLM never files an STR autonomously."
2. **Audit Trail:** "Every narrative is stored with the model endpoint, timestamp, and prompt metadata. Full reproducibility."
3. **Data Governance:** "Unity Catalog provides lineage from raw transaction to final narrative. You can trace exactly which data influenced each conclusion."
4. **Data Privacy:** "Foundation Model APIs run within your Azure tenant. No transaction data leaves your boundary."
5. **Consistency:** "Unlike human analysts who vary in quality, the LLM produces the same structured format every time."

---

## Act 8: The Close (48-52 min)

> "Let me bring this back to where we started.
>
> Your investigators spend 70% of their time gathering and 30% investigating.
>
> With this system, **AI does the gathering, humans do the judging**.
>
> The result:
>
> - **45 minutes to 10 minutes** per case
> - **Consistent, structured narratives** with regulatory citations
> - **Immediate false positive triage** saving hours
> - **Multi-signal correlation** that would take a human 30 minutes
>
> This is not replacing your investigators. It is giving them superpowers."

---

## Act 9: Q&A and Objection Handling (52-60 min)

### Objection: "Can we trust LLM output for regulatory filings?"

> "Great question. Three safeguards:
>
> 1. **Human-in-the-loop:** The LLM drafts, the human decides. No autonomous filing.
> 2. **Grounded in data:** The LLM only sees structured account data. It cannot hallucinate transactions that do not exist.
> 3. **Audit trail:** Every narrative is stored with full provenance. RBI auditors can trace from narrative to source data."

### Objection: "What about hallucination?"

> "Three layers of protection:
>
> 1. **Structured input:** The LLM receives pre-computed features, not raw text. It cannot miscount transactions.
> 2. **Structured output:** The 7-section format forces the LLM to cite specific data points. Vague statements get caught in review.
> 3. **Peer benchmarks:** We pre-compute the benchmarks. The LLM references actual numbers, not made-up comparisons."

### Objection: "What about data privacy?"

> "Foundation Model APIs are a managed service within your Azure tenant. The model runs inside the Databricks control plane on your infrastructure. No data is sent to external APIs. No data is used for model training."

### Objection: "Will this scale to our full volume?"

> "`ai_query()` is a distributed Spark operation. It parallelizes across your cluster. We processed 850 accounts in batch. At production scale, you would run this as a nightly Lakeflow pipeline processing new alerts. Incremental, not full-refresh."

### Objection: "Our regulators will not accept AI-generated narratives."

> "The narrative is a draft for the investigator. The investigator reviews, modifies, and signs off. What goes to the regulator is the investigator's approved document. The AI is an assistant, not a decision-maker. This is the same model used in legal discovery, medical documentation, and audit preparation globally."

---

## Appendix: Technical Details for Data Team

### Data Pipeline Architecture

```
Source Systems -> Bronze (raw ingest) -> Silver (Account 360) -> Gold (Dashboard views)
                                              |
                                              v
                                     ai_query() batch inference
                                              |
                                              v
                                     llm_narratives (Delta table)
```

### Key Databricks Features Used


| Feature               | Usage                             |
| --------------------- | --------------------------------- |
| Unity Catalog         | Data governance, lineage tracking |
| Foundation Model APIs | Claude Sonnet via ai_query()      |
| ai_query()            | Distributed batch LLM inference   |
| Lakeview Dashboard    | Executive monitoring              |
| Serverless SQL        | Query execution                   |
| Streamlit             | Investigator workbench            |


### Production Deployment Path

1. **Phase 1 (4 weeks):** Connect to real core banking extracts, replace synthetic data
2. **Phase 2 (4 weeks):** Integrate with existing FRM rule engine output
3. **Phase 3 (4 weeks):** Pilot with 5 investigators, measure TAT reduction
4. **Phase 4 (4 weeks):** Production deployment with Lakeflow pipeline for daily batch processing

