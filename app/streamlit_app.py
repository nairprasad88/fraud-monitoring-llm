"""
Fraud Monitoring LLM -- Investigator Workbench
Streamlit app for IndusInd Bank fraud investigation demo.

Layout:
- Sidebar: Filters (fraud type, risk score, status), sort options
- Left: Investigation queue table
- Right (tabs): AI Narrative | Account 360 | Transaction Detail | Investigation Chat
"""

import os
import json
import time
import logging
from datetime import date, datetime
from decimal import Decimal

import streamlit as st
import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CATALOG = "paranoid_classic_catalog"
SCHEMA = "fraud_monitoring_llm"
LLM_ENDPOINT = os.environ.get("SERVING_ENDPOINT", "databricks-claude-sonnet-4")
WAREHOUSE_ID = os.environ.get("SQL_WAREHOUSE_ID", "")

logger = logging.getLogger(__name__)


def _get_auth():
    """Get workspace host and OAuth token via Databricks SDK."""
    try:
        from databricks.sdk import WorkspaceClient

        is_app = bool(os.environ.get("DATABRICKS_APP_NAME"))
        if is_app:
            w = WorkspaceClient()
        else:
            profile = os.environ.get("DATABRICKS_PROFILE", "fe-vm-paranoid-classic")
            w = WorkspaceClient(profile=profile)

        host = w.config.host
        if host and not host.startswith("http"):
            host = f"https://{host}"
        headers = w.config.authenticate()
        token = headers.get("Authorization", "").replace("Bearer ", "") if headers else ""
        return host, token
    except Exception as e:
        st.error(f"Authentication failed: {e}")
        st.stop()


# ---------------------------------------------------------------------------
# SQL Client (Statement Execution API)
# ---------------------------------------------------------------------------

def _parse_value(val, type_name):
    if val is None:
        return None
    if type_name in ("INT", "LONG", "SHORT"):
        return int(val)
    if type_name in ("DOUBLE", "FLOAT", "DECIMAL"):
        return float(val)
    if type_name == "BOOLEAN":
        return val.lower() == "true"
    if type_name == "ARRAY":
        try:
            return json.loads(val)
        except (json.JSONDecodeError, TypeError):
            return val
    return val


def execute_query(query: str) -> list[dict]:
    """Execute SQL via Databricks Statement Execution API."""
    host, token = _get_auth()
    url = f"{host}/api/2.0/sql/statements"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    payload = {
        "warehouse_id": WAREHOUSE_ID,
        "statement": query,
        "wait_timeout": "50s",
        "catalog": CATALOG,
        "schema": SCHEMA,
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"SQL API HTTP {resp.status_code}: {resp.text[:200]}")

    data = resp.json()
    status = data.get("status", {}).get("state", "UNKNOWN")

    if "error_code" in data:
        raise RuntimeError(f"SQL error: {data.get('message', data.get('error_code'))}")
    if status == "FAILED":
        err = data.get("status", {}).get("error", {}).get("message", "Unknown")
        raise RuntimeError(f"SQL error: {err}")

    # Poll if async
    if status in ("PENDING", "RUNNING"):
        stmt_id = data.get("statement_id")
        for _ in range(30):
            time.sleep(2)
            poll = requests.get(f"{url}/{stmt_id}", headers=headers, timeout=30)
            data = poll.json()
            status = data.get("status", {}).get("state", "UNKNOWN")
            if status == "SUCCEEDED":
                break
            if status == "FAILED":
                err = data.get("status", {}).get("error", {}).get("message", "Unknown")
                raise RuntimeError(f"SQL error: {err}")

    if status != "SUCCEEDED":
        raise RuntimeError(f"Query did not complete: {status}")

    manifest = data.get("manifest", {})
    result = data.get("result", {})
    columns = manifest.get("schema", {}).get("columns", [])
    data_array = result.get("data_array", [])

    col_names = [c["name"] for c in columns]
    col_types = [c.get("type_name", "STRING") for c in columns]

    rows = []
    for row in data_array:
        record = {}
        for i, (name, tp) in enumerate(zip(col_names, col_types)):
            record[name] = _parse_value(row[i] if i < len(row) else None, tp)
        rows.append(record)

    return rows


# ---------------------------------------------------------------------------
# Chat Agent Tools
# ---------------------------------------------------------------------------

FQN = f"{CATALOG}.{SCHEMA}"

CHAT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_account_profile",
            "description": "Get full account profile including KYC status, segment, and risk category",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "Account ID (e.g. ACC-10001)"}
                },
                "required": ["account_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_account_transactions",
            "description": "Get recent transactions for an account, optionally filtered by type or channel",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "Account ID"},
                    "limit": {"type": "integer", "description": "Max rows to return (default 50)", "default": 50},
                    "txn_type": {"type": "string", "description": "Filter: CREDIT or DEBIT", "enum": ["CREDIT", "DEBIT"]},
                },
                "required": ["account_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fund_flow_analysis",
            "description": "Get fund flow patterns for an account (inbound and outbound)",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "Account ID"}
                },
                "required": ["account_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_beneficiary_analysis",
            "description": "Get top beneficiaries by transaction volume for an account",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "Account ID"}
                },
                "required": ["account_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_kyc_change_history",
            "description": "Get KYC change history for an account",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "Account ID"}
                },
                "required": ["account_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_peer_comparison",
            "description": "Compare account metrics to peer group averages (same segment, city, account type)",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "Account ID"}
                },
                "required": ["account_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_alert_history",
            "description": "Get all alerts and investigation records for an account",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "Account ID"}
                },
                "required": ["account_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_custom_sql",
            "description": "Run a custom SQL query against the fraud monitoring database. Use this for ad-hoc analysis.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "SQL query to execute"}
                },
                "required": ["query"],
            },
        },
    },
]

CHAT_SYSTEM_PROMPT = f"""You are a senior fraud investigation assistant at IndusInd Bank. You help investigators analyze flagged accounts using data tools.

You have access to the following tables in {CATALOG}.{SCHEMA}:
- accounts: Customer profiles (account_id, customer_name, age, city, segment, etc.)
- transactions: Transaction records (txn_id, account_id, txn_date, amount, channel, etc.)
- fund_flows: Account-to-account fund flow patterns
- kyc_change_log: KYC modification history
- alerts: ML and rule-based alerts with risk scores
- investigation_queue: Active investigation cases
- flagged_accounts: Rule-engine flagged accounts with composite scores
- llm_narratives: Pre-generated AI investigation narratives
- account_360: Unified feature table

When analyzing an account:
1. Always start by getting the account profile
2. Use specific data to support your analysis
3. Compare to peer benchmarks when relevant
4. Flag any regulatory implications (STR/CTR/PMLA)
5. Be precise with amounts (use Indian notation: Lakhs/Crores)

Keep responses focused and actionable. Do not speculate beyond the data."""


def _execute_tool(name: str, args: dict) -> str:
    """Execute a tool call and return JSON result."""
    try:
        if name == "get_account_profile":
            rows = execute_query(
                f"SELECT * FROM {FQN}.accounts WHERE account_id = '{args['account_id']}'"
            )
            return json.dumps(rows, default=str)

        elif name == "get_account_transactions":
            limit = args.get("limit", 50)
            txn_filter = f"AND txn_type = '{args['txn_type']}'" if args.get("txn_type") else ""
            rows = execute_query(
                f"SELECT * FROM {FQN}.transactions WHERE account_id = '{args['account_id']}' "
                f"{txn_filter} ORDER BY txn_date DESC LIMIT {limit}"
            )
            return json.dumps(rows, default=str)

        elif name == "get_fund_flow_analysis":
            rows = execute_query(f"""
                SELECT flow_pattern, count(*) as count, sum(amount) as total_amount,
                       avg(time_gap_hours) as avg_time_gap, avg(hop_count) as avg_hops
                FROM {FQN}.fund_flows
                WHERE source_account_id = '{args['account_id']}'
                   OR destination_account_id = '{args['account_id']}'
                GROUP BY flow_pattern ORDER BY count DESC
            """)
            return json.dumps(rows, default=str)

        elif name == "get_beneficiary_analysis":
            rows = execute_query(f"""
                SELECT counterparty_account, counterparty_name, counterparty_bank,
                       count(*) as txn_count, sum(amount) as total_amount,
                       min(txn_date) as first_txn, max(txn_date) as last_txn
                FROM {FQN}.transactions
                WHERE account_id = '{args['account_id']}'
                GROUP BY counterparty_account, counterparty_name, counterparty_bank
                ORDER BY total_amount DESC LIMIT 20
            """)
            return json.dumps(rows, default=str)

        elif name == "get_kyc_change_history":
            rows = execute_query(
                f"SELECT * FROM {FQN}.kyc_change_log WHERE account_id = '{args['account_id']}' "
                f"ORDER BY change_date DESC"
            )
            return json.dumps(rows, default=str)

        elif name == "get_peer_comparison":
            # Get account's segment and city
            acct = execute_query(
                f"SELECT segment, city, account_type FROM {FQN}.accounts "
                f"WHERE account_id = '{args['account_id']}'"
            )
            if not acct:
                return json.dumps({"error": "Account not found"})
            seg, city, atype = acct[0]["segment"], acct[0]["city"], acct[0]["account_type"]

            rows = execute_query(f"""
                SELECT
                    '{args['account_id']}' as comparison_for,
                    '{seg}' as peer_segment, '{city}' as peer_city,
                    count(distinct a.account_id) as peer_count,
                    avg(total_txn_count) as avg_txn_count,
                    avg(total_credit_amount) as avg_credit,
                    avg(total_debit_amount) as avg_debit,
                    avg(unique_beneficiaries_30d) as avg_beneficiaries_30d,
                    avg(pct_nighttime) as avg_pct_nighttime,
                    avg(total_kyc_changes) as avg_kyc_changes
                FROM {FQN}.account_360 a
                WHERE a.segment = '{seg}' AND a.city = '{city}' AND a.account_type = '{atype}'
            """)
            return json.dumps(rows, default=str)

        elif name == "get_alert_history":
            alerts = execute_query(
                f"SELECT * FROM {FQN}.alerts WHERE account_id = '{args['account_id']}' ORDER BY alert_date DESC"
            )
            investigations = execute_query(
                f"SELECT * FROM {FQN}.investigation_queue WHERE account_id = '{args['account_id']}'"
            )
            return json.dumps({"alerts": alerts, "investigations": investigations}, default=str)

        elif name == "run_custom_sql":
            rows = execute_query(args["query"])
            return json.dumps(rows[:50], default=str)

        return json.dumps({"error": f"Unknown tool: {name}"})
    except Exception as e:
        return json.dumps({"error": str(e)})


def run_chat_agent(account_id: str, user_message: str, history: list[dict]) -> str:
    """Run the investigation chat agent with tool calling."""
    host, token = _get_auth()

    client = OpenAI(
        api_key=token,
        base_url=f"{host}/serving-endpoints",
    )

    # Build context with account pre-loaded
    account_context = f"The investigator is currently reviewing account {account_id}."
    messages = [
        {"role": "system", "content": f"{CHAT_SYSTEM_PROMPT}\n\n{account_context}"},
    ]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    # Agent loop (max 5 turns)
    for _ in range(5):
        response = client.chat.completions.create(
            model=LLM_ENDPOINT,
            messages=messages,
            tools=CHAT_TOOLS,
            max_tokens=4096,
            temperature=0.1,
        )

        message = response.choices[0].message

        if message.tool_calls:
            messages.append(message)
            for tc in message.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments)
                result = _execute_tool(fn_name, fn_args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
        else:
            return message.content

    return message.content if message.content else "Investigation analysis complete."


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Fraud Investigation Workbench", page_icon="🔍", layout="wide")
st.title("Fraud Investigation Workbench")
st.caption("IndusInd Bank -- AI-Powered Fraud Monitoring")

# Initialize session state
if "selected_account" not in st.session_state:
    st.session_state.selected_account = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------------------------------------------------------------------
# Sidebar: Filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Filters")

    fraud_types = ["All", "MONEY_MULE", "TRANSACTION_FRAUD", "ACCOUNT_TAKEOVER", "SUSPICIOUS"]
    selected_fraud_type = st.selectbox("Fraud Type", fraud_types)

    risk_range = st.slider("Risk Score Range", 0.0, 1.0, (0.3, 1.0), step=0.05)

    statuses = ["All", "NEW", "IN_REVIEW", "ESCALATED"]
    selected_status = st.selectbox("Investigation Status", statuses)

    sort_by = st.selectbox("Sort By", ["Risk Score (High to Low)", "Risk Score (Low to High)", "Account ID"])

    st.divider()
    st.markdown("**Quick Stats**")
    try:
        stats = execute_query(f"""
            SELECT
                count(*) as total_flagged,
                sum(CASE WHEN classified_fraud_type = 'MONEY_MULE' THEN 1 ELSE 0 END) as mules,
                sum(CASE WHEN classified_fraud_type = 'ACCOUNT_TAKEOVER' THEN 1 ELSE 0 END) as ato,
                avg(composite_rule_score) as avg_score
            FROM {FQN}.flagged_accounts
        """)
        if stats:
            s = stats[0]
            st.metric("Total Flagged", s.get("total_flagged", 0))
            st.metric("Money Mules", s.get("mules", 0))
            st.metric("Account Takeover", s.get("ato", 0))
            st.metric("Avg Rule Score", f"{s.get('avg_score', 0):.3f}")
    except Exception as e:
        st.warning(f"Could not load stats: {e}")

# ---------------------------------------------------------------------------
# Main Layout: Queue (left) + Detail (right)
# ---------------------------------------------------------------------------
col_queue, col_detail = st.columns([1, 2])

# Build queue query
with col_queue:
    st.subheader("Investigation Queue")

    where_clauses = ["1=1"]
    if selected_fraud_type != "All":
        where_clauses.append(f"f.classified_fraud_type = '{selected_fraud_type}'")
    where_clauses.append(f"f.composite_rule_score BETWEEN {risk_range[0]} AND {risk_range[1]}")
    if selected_status != "All":
        where_clauses.append(f"i.status = '{selected_status}'")

    order = "f.composite_rule_score DESC"
    if sort_by == "Risk Score (Low to High)":
        order = "f.composite_rule_score ASC"
    elif sort_by == "Account ID":
        order = "f.account_id ASC"

    where_sql = " AND ".join(where_clauses)

    try:
        queue = execute_query(f"""
            SELECT f.account_id, f.customer_name, f.classified_fraud_type as fraud_type,
                   f.composite_rule_score as score, f.triggered_rule_count as rules,
                   i.status, i.priority
            FROM {FQN}.flagged_accounts f
            LEFT JOIN {FQN}.investigation_queue i ON f.account_id = i.account_id
            WHERE {where_sql}
            ORDER BY {order}
            LIMIT 50
        """)

        if queue:
            for row in queue:
                acc = row["account_id"]
                label = f"**{acc}** - {row['customer_name']}"
                sub = f"{row['fraud_type']} | Score: {row['score']:.3f} | {row.get('priority', 'N/A')}"
                if st.button(label, key=acc, help=sub, use_container_width=True):
                    st.session_state.selected_account = acc
                    st.session_state.chat_history = []
                    st.rerun()
        else:
            st.info("No accounts match the current filters.")
    except Exception as e:
        st.error(f"Failed to load queue: {e}")

# ---------------------------------------------------------------------------
# Detail Panel
# ---------------------------------------------------------------------------
with col_detail:
    selected = st.session_state.selected_account

    if not selected:
        st.info("Select an account from the investigation queue to view details.")
    else:
        st.subheader(f"Account: {selected}")

        tab_narrative, tab_360, tab_txn, tab_chat = st.tabs([
            "AI Narrative", "Account 360", "Transaction Detail", "Investigation Chat"
        ])

        # --- Tab 1: AI Narrative ---
        with tab_narrative:
            try:
                narratives = execute_query(
                    f"SELECT * FROM {FQN}.llm_narratives WHERE account_id = '{selected}'"
                )
                if narratives:
                    n = narratives[0]
                    st.markdown(f"**Fraud Type:** {n.get('fraud_type', 'N/A')} | "
                                f"**Risk Score:** {n.get('risk_score', 'N/A')} | "
                                f"**Generated:** {n.get('generated_at', 'N/A')}")
                    st.divider()
                    st.markdown(n.get("narrative_text", "No narrative available."))
                else:
                    st.warning("No AI narrative found for this account. Run notebook 04 first.")
            except Exception as e:
                st.error(f"Error loading narrative: {e}")

        # --- Tab 2: Account 360 ---
        with tab_360:
            try:
                profile = execute_query(
                    f"SELECT * FROM {FQN}.accounts WHERE account_id = '{selected}'"
                )
                if profile:
                    p = profile[0]
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.markdown("**Profile**")
                        st.write(f"Name: {p['customer_name']}")
                        st.write(f"Age: {p['age']} | Gender: {p['gender']}")
                        st.write(f"City: {p['city']}, {p['state']}")
                        st.write(f"Occupation: {p['occupation']}")
                    with col_b:
                        st.markdown("**Account**")
                        st.write(f"Type: {p['account_type']}")
                        st.write(f"Segment: {p['segment']}")
                        st.write(f"Income: {p['annual_income_band']}")
                        st.write(f"Risk: {p['risk_category']}")
                    with col_c:
                        st.markdown("**Verification**")
                        st.write(f"KYC: {p['kyc_status']}")
                        st.write(f"PAN: {'Yes' if p['pan_verified'] else 'No'}")
                        st.write(f"Aadhaar: {'Yes' if p['aadhaar_linked'] else 'No'}")
                        st.write(f"PEP: {'Yes' if p['is_pep'] else 'No'}")

                # Transaction summary
                txn_summary = execute_query(f"""
                    SELECT
                        count(*) as total_txns,
                        sum(CASE WHEN txn_type='CREDIT' THEN amount ELSE 0 END) as total_credit,
                        sum(CASE WHEN txn_type='DEBIT' THEN amount ELSE 0 END) as total_debit,
                        count(distinct counterparty_account) as unique_beneficiaries,
                        count(distinct channel) as channels_used
                    FROM {FQN}.transactions WHERE account_id = '{selected}'
                """)
                if txn_summary:
                    ts = txn_summary[0]
                    st.divider()
                    st.markdown("**Transaction Summary**")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Total Txns", ts.get("total_txns", 0))
                    m2.metric("Credits", f"Rs {ts.get('total_credit', 0):,.0f}")
                    m3.metric("Debits", f"Rs {ts.get('total_debit', 0):,.0f}")
                    m4.metric("Unique Beneficiaries", ts.get("unique_beneficiaries", 0))

                # Channel breakdown
                channels = execute_query(f"""
                    SELECT channel, count(*) as count, sum(amount) as total
                    FROM {FQN}.transactions WHERE account_id = '{selected}'
                    GROUP BY channel ORDER BY count DESC
                """)
                if channels:
                    st.divider()
                    st.markdown("**Channel Breakdown**")
                    import pandas as pd
                    df_ch = pd.DataFrame(channels)
                    st.bar_chart(df_ch.set_index("channel")["count"])

            except Exception as e:
                st.error(f"Error loading 360: {e}")

        # --- Tab 3: Transaction Detail ---
        with tab_txn:
            try:
                txn_search = st.text_input("Search transactions (counterparty name, channel, etc.)")

                search_filter = ""
                if txn_search:
                    search_filter = (
                        f"AND (counterparty_name LIKE '%{txn_search}%' "
                        f"OR channel LIKE '%{txn_search}%' "
                        f"OR merchant_category LIKE '%{txn_search}%')"
                    )

                txns = execute_query(f"""
                    SELECT txn_id, txn_date, txn_type, amount, channel,
                           counterparty_name, counterparty_bank, merchant_category,
                           is_international, ip_city
                    FROM {FQN}.transactions
                    WHERE account_id = '{selected}' {search_filter}
                    ORDER BY txn_date DESC LIMIT 100
                """)

                if txns:
                    import pandas as pd
                    df_txns = pd.DataFrame(txns)
                    st.dataframe(df_txns, use_container_width=True, height=400)

                    # Time-of-day distribution
                    hourly = execute_query(f"""
                        SELECT hour(txn_date) as hour, count(*) as count
                        FROM {FQN}.transactions WHERE account_id = '{selected}'
                        GROUP BY hour(txn_date) ORDER BY hour
                    """)
                    if hourly:
                        st.markdown("**Transaction Time-of-Day Distribution**")
                        df_hourly = pd.DataFrame(hourly)
                        st.bar_chart(df_hourly.set_index("hour")["count"])
                else:
                    st.info("No transactions found.")
            except Exception as e:
                st.error(f"Error loading transactions: {e}")

        # --- Tab 4: Investigation Chat ---
        with tab_chat:
            st.markdown("Ask follow-up questions about this account. The AI agent has access to all data tables.")

            # Display chat history
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            # Chat input
            if user_input := st.chat_input("Ask about this account..."):
                st.session_state.chat_history.append({"role": "user", "content": user_input})
                with st.chat_message("user"):
                    st.markdown(user_input)

                with st.chat_message("assistant"):
                    with st.spinner("Analyzing..."):
                        try:
                            # Build history for the agent (only user/assistant messages)
                            agent_history = [
                                {"role": m["role"], "content": m["content"]}
                                for m in st.session_state.chat_history[:-1]
                                if m["role"] in ("user", "assistant")
                            ]
                            response = run_chat_agent(selected, user_input, agent_history)
                            st.markdown(response)
                            st.session_state.chat_history.append({"role": "assistant", "content": response})
                        except Exception as e:
                            error_msg = f"Error: {e}"
                            st.error(error_msg)
                            st.session_state.chat_history.append({"role": "assistant", "content": error_msg})
