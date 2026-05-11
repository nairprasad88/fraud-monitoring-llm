# Databricks notebook source
# MAGIC %md
# MAGIC # Fraud Monitoring LLM -- Synthetic Data Generation
# MAGIC
# MAGIC Generates 7 tables for the IndusInd Bank Fraud Monitoring demo:
# MAGIC - `accounts` (10,000 rows)
# MAGIC - `transactions` (500,000 rows)
# MAGIC - `fund_flows` (80,000 rows)
# MAGIC - `kyc_change_log` (15,000 rows)
# MAGIC - `alerts` (2,500 rows)
# MAGIC - `investigation_queue` (550 rows)
# MAGIC - `llm_narratives` (schema only -- populated in notebook 04)
# MAGIC
# MAGIC Includes 10 seed personas (ACC-10001 to ACC-10010) with deterministic fraud patterns.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

CATALOG = "paranoid_classic_catalog"
SCHEMA = "fraud_monitoring_llm"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

print(f"Using {CATALOG}.{SCHEMA}")

# COMMAND ----------

import numpy as np
import random
from datetime import datetime, date, timedelta
from pyspark.sql import functions as F
from pyspark.sql.types import *

rng = np.random.default_rng(42)
random.seed(42)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Constants and Name Pools

# COMMAND ----------

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Reyansh", "Sai", "Arnav",
    "Dhruv", "Kabir", "Ritvik", "Aniket", "Rohan", "Kunal", "Rahul", "Amit",
    "Suresh", "Rajesh", "Vikram", "Sanjay", "Pradeep", "Manoj", "Nikhil", "Ajay",
    "Deepak", "Anand", "Karthik", "Venkat", "Ganesh", "Ramesh", "Harish", "Mohan",
    "Aisha", "Ananya", "Diya", "Priya", "Kavya", "Isha", "Neha", "Pooja",
    "Shreya", "Riya", "Meera", "Lakshmi", "Sunita", "Rekha", "Swati", "Nandini",
    "Pallavi", "Divya", "Anjali", "Sneha", "Rashmi", "Bhavna", "Tanvi", "Sakshi",
    "Preeti", "Geeta", "Radha", "Padma", "Sarita", "Jyoti", "Komal", "Manisha",
]

LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Singh", "Kumar", "Patel", "Reddy", "Nair",
    "Iyer", "Joshi", "Rao", "Pillai", "Mehta", "Shah", "Desai", "Kulkarni",
    "Mishra", "Pandey", "Tiwari", "Dubey", "Agarwal", "Bansal", "Kapoor", "Malhotra",
    "Bhat", "Shetty", "Hegde", "Menon", "Chopra", "Saxena", "Chauhan", "Yadav",
    "Thakur", "Naidu", "Mukherjee", "Chatterjee", "Bose", "Das", "Sen", "Ghosh",
]

CITIES = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata", "Hyderabad", "Pune", "Jaipur"]
CITY_WEIGHTS = np.array([20, 18, 15, 12, 10, 10, 8, 7], dtype=np.float64)

CITY_TO_STATE = {
    "Mumbai": "Maharashtra", "Delhi": "Delhi", "Bangalore": "Karnataka",
    "Chennai": "Tamil Nadu", "Kolkata": "West Bengal", "Hyderabad": "Telangana",
    "Pune": "Maharashtra", "Jaipur": "Rajasthan",
}

ACCOUNT_TYPES = ["Savings", "Current", "Salary"]
ACCOUNT_TYPE_WEIGHTS = np.array([55, 25, 20], dtype=np.float64)

SEGMENTS = ["Retail", "SME", "NRI"]
SEGMENT_WEIGHTS = np.array([70, 20, 10], dtype=np.float64)

CHANNELS_ONBOARD = ["Branch", "Digital", "Agent", "DSA"]
CHANNELS_ONBOARD_WEIGHTS = np.array([30, 40, 15, 15], dtype=np.float64)

OCCUPATIONS = [
    "Salaried", "Self-Employed", "Business Owner", "Professional",
    "Government Employee", "Retired", "Student", "Homemaker", "Farmer",
]

INCOME_BANDS = ["Below 3L", "3L-5L", "5L-10L", "10L-25L", "25L-50L", "Above 50L"]
INCOME_BAND_WEIGHTS = np.array([15, 25, 30, 18, 8, 4], dtype=np.float64)

TXN_CHANNELS = ["UPI", "NEFT", "RTGS", "IMPS", "Cash", "ATM", "POS", "Net Banking"]
TXN_CHANNEL_WEIGHTS = np.array([35, 15, 8, 12, 10, 8, 7, 5], dtype=np.float64)

MERCHANT_CATEGORIES = [
    "Groceries", "Electronics", "Fuel", "Restaurants", "Travel", "Utilities",
    "Healthcare", "Education", "Jewelry", "Real Estate", "Insurance", "Entertainment",
    "Clothing", "Home Improvement", "Telecom",
]

BANKS = [
    "SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "Kotak Mahindra",
    "Bank of Baroda", "PNB", "Yes Bank", "Federal Bank", "IDFC First",
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Seed Personas (ACC-10001 to ACC-10010)

# COMMAND ----------

SEED_PERSONAS = {
    "ACC-10001": {"name": "Vikram Yadav", "age": 28, "gender": "M", "city": "Mumbai", "account_type": "Savings", "segment": "Retail", "channel": "Digital", "occupation": "Salaried", "income_band": "3L-5L", "fraud_type": "MONEY_MULE", "pattern": "pass_through"},
    "ACC-10002": {"name": "Sunita Devi", "age": 35, "gender": "F", "city": "Delhi", "account_type": "Savings", "segment": "Retail", "channel": "Agent", "occupation": "Homemaker", "income_band": "Below 3L", "fraud_type": "MONEY_MULE", "pattern": "funnel"},
    "ACC-10003": {"name": "Rahul Mehta", "age": 24, "gender": "M", "city": "Pune", "account_type": "Savings", "segment": "Retail", "channel": "Digital", "occupation": "Student", "income_band": "Below 3L", "fraud_type": "MONEY_MULE", "pattern": "dormant_to_active"},
    "ACC-10004": {"name": "Priya Nair", "age": 31, "gender": "F", "city": "Mumbai", "account_type": "Current", "segment": "SME", "channel": "Branch", "occupation": "Self-Employed", "income_band": "5L-10L", "fraud_type": "TRANSACTION_FRAUD", "pattern": "nighttime_velocity"},
    "ACC-10005": {"name": "Arjun Kapoor", "age": 42, "gender": "M", "city": "Bangalore", "account_type": "Savings", "segment": "Retail", "channel": "Digital", "occupation": "Professional", "income_band": "10L-25L", "fraud_type": "TRANSACTION_FRAUD", "pattern": "sudden_high_value"},
    "ACC-10006": {"name": "Kavya Reddy", "age": 29, "gender": "F", "city": "Hyderabad", "account_type": "Savings", "segment": "Retail", "channel": "Digital", "occupation": "Salaried", "income_band": "5L-10L", "fraud_type": "ACCOUNT_TAKEOVER", "pattern": "kyc_burst_rtgs"},
    "ACC-10007": {"name": "Ramesh Gupta", "age": 55, "gender": "M", "city": "Chennai", "account_type": "Savings", "segment": "NRI", "channel": "Branch", "occupation": "Retired", "income_band": "25L-50L", "fraud_type": "ACCOUNT_TAKEOVER", "pattern": "device_change_international"},
    "ACC-10008": {"name": "Deepak Sharma", "age": 33, "gender": "M", "city": "Delhi", "account_type": "Current", "segment": "SME", "channel": "DSA", "occupation": "Business Owner", "income_band": "10L-25L", "fraud_type": "HYBRID", "pattern": "kyc_plus_passthrough"},
    "ACC-10009": {"name": "Meera Joshi", "age": 40, "gender": "F", "city": "Pune", "account_type": "Current", "segment": "SME", "channel": "Branch", "occupation": "Business Owner", "income_band": "25L-50L", "fraud_type": "FALSE_POSITIVE", "pattern": "high_volume_sme"},
    "ACC-10010": {"name": "Anand Patel", "age": 50, "gender": "M", "city": "Jaipur", "account_type": "Savings", "segment": "Retail", "channel": "Branch", "occupation": "Self-Employed", "income_band": "10L-25L", "fraud_type": "FALSE_POSITIVE", "pattern": "large_cash_deposit"},
}

NUM_FLAGGED = 850
NUM_MONEY_MULE = 300
NUM_TXN_FRAUD = 350
NUM_ATO = 200

# COMMAND ----------

# MAGIC %md
# MAGIC ## Table 1: Accounts (10,000 rows)

# COMMAND ----------

NUM_ACCOUNTS = 10000

# Generate base accounts
first_arr = np.array(FIRST_NAMES)
last_arr = np.array(LAST_NAMES)

cust_first = first_arr[rng.integers(0, len(first_arr), size=NUM_ACCOUNTS)]
cust_last = last_arr[rng.integers(0, len(last_arr), size=NUM_ACCOUNTS)]
cust_names = np.array([f"{f} {l}" for f, l in zip(cust_first, cust_last)])

ages = rng.integers(18, 70, size=NUM_ACCOUNTS)
genders = rng.choice(["M", "F"], size=NUM_ACCOUNTS, p=[0.55, 0.45])
cities = rng.choice(CITIES, size=NUM_ACCOUNTS, p=CITY_WEIGHTS / CITY_WEIGHTS.sum())
states = np.array([CITY_TO_STATE[c] for c in cities])
account_types = rng.choice(ACCOUNT_TYPES, size=NUM_ACCOUNTS, p=ACCOUNT_TYPE_WEIGHTS / ACCOUNT_TYPE_WEIGHTS.sum())
segments = rng.choice(SEGMENTS, size=NUM_ACCOUNTS, p=SEGMENT_WEIGHTS / SEGMENT_WEIGHTS.sum())
onboard_channels = rng.choice(CHANNELS_ONBOARD, size=NUM_ACCOUNTS, p=CHANNELS_ONBOARD_WEIGHTS / CHANNELS_ONBOARD_WEIGHTS.sum())
occupations = rng.choice(OCCUPATIONS, size=NUM_ACCOUNTS)
income_bands = rng.choice(INCOME_BANDS, size=NUM_ACCOUNTS, p=INCOME_BAND_WEIGHTS / INCOME_BAND_WEIGHTS.sum())

# Account open dates: 2020-01-01 to 2025-12-31
open_start = date(2020, 1, 1)
open_span = (date(2025, 12, 31) - open_start).days
open_offsets = rng.integers(0, open_span + 1, size=NUM_ACCOUNTS)
account_open_dates = [open_start + timedelta(days=int(d)) for d in open_offsets]

# KYC dates
kyc_statuses = rng.choice(["Verified", "Pending", "Expired"], size=NUM_ACCOUNTS, p=[0.85, 0.10, 0.05])
kyc_last_updated = [od + timedelta(days=int(rng.integers(30, 365))) for od in account_open_dates]

# Verification flags
pan_verified = rng.choice([True, False], size=NUM_ACCOUNTS, p=[0.92, 0.08])
aadhaar_linked = rng.choice([True, False], size=NUM_ACCOUNTS, p=[0.88, 0.12])
mobile_verified = rng.choice([True, False], size=NUM_ACCOUNTS, p=[0.95, 0.05])
email_verified = rng.choice([True, False], size=NUM_ACCOUNTS, p=[0.80, 0.20])

is_pep = rng.choice([True, False], size=NUM_ACCOUNTS, p=[0.02, 0.98])
risk_categories = rng.choice(["Low", "Medium", "High"], size=NUM_ACCOUNTS, p=[0.60, 0.30, 0.10])

account_ids = [f"ACC-{10001 + i}" for i in range(NUM_ACCOUNTS)]

# Override seed personas
for acc_id, persona in SEED_PERSONAS.items():
    idx = int(acc_id.split("-")[1]) - 10001
    cust_names[idx] = persona["name"]
    ages[idx] = persona["age"]
    genders[idx] = persona["gender"]
    cities[idx] = persona["city"]
    states[idx] = CITY_TO_STATE[persona["city"]]
    account_types[idx] = persona["account_type"]
    segments[idx] = persona["segment"]
    onboard_channels[idx] = persona["channel"]
    occupations[idx] = persona["occupation"]
    income_bands[idx] = persona["income_band"]

# Mark flagged accounts for risk_category
flagged_indices = list(range(10))  # seed personas first
remaining_indices = np.arange(10, NUM_ACCOUNTS)
rng.shuffle(remaining_indices)
flagged_indices += remaining_indices[:NUM_FLAGGED - 10].tolist()
flagged_set = set(flagged_indices)

for idx in flagged_indices:
    risk_categories[idx] = "High"

accounts_data = []
for i in range(NUM_ACCOUNTS):
    accounts_data.append((
        account_ids[i], str(cust_names[i]), int(ages[i]), str(genders[i]),
        str(cities[i]), str(states[i]), str(account_types[i]), str(segments[i]),
        str(onboard_channels[i]), account_open_dates[i], str(kyc_statuses[i]),
        kyc_last_updated[i], bool(pan_verified[i]), bool(aadhaar_linked[i]),
        bool(mobile_verified[i]), bool(email_verified[i]), str(income_bands[i]),
        str(occupations[i]), bool(is_pep[i]), str(risk_categories[i]),
    ))

accounts_schema = StructType([
    StructField("account_id", StringType()), StructField("customer_name", StringType()),
    StructField("age", IntegerType()), StructField("gender", StringType()),
    StructField("city", StringType()), StructField("state", StringType()),
    StructField("account_type", StringType()), StructField("segment", StringType()),
    StructField("onboarding_channel", StringType()), StructField("account_open_date", DateType()),
    StructField("kyc_status", StringType()), StructField("kyc_last_updated", DateType()),
    StructField("pan_verified", BooleanType()), StructField("aadhaar_linked", BooleanType()),
    StructField("mobile_verified", BooleanType()), StructField("email_verified", BooleanType()),
    StructField("annual_income_band", StringType()), StructField("occupation", StringType()),
    StructField("is_pep", BooleanType()), StructField("risk_category", StringType()),
])

df_accounts = spark.createDataFrame(accounts_data, schema=accounts_schema)
df_accounts.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.accounts")
print(f"accounts: {df_accounts.count()} rows written")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Table 2: Transactions (500,000 rows)

# COMMAND ----------

NUM_TRANSACTIONS = 500000
TXN_START = date(2025, 7, 1)
TXN_END = date(2026, 4, 30)
TXN_SPAN = (TXN_END - TXN_START).days

# Assign fraud types to flagged accounts
flagged_list = list(flagged_set)
rng.shuffle(flagged_list)

fraud_type_map = {}
for i, acc_idx in enumerate(flagged_list):
    acc_id = account_ids[acc_idx]
    if acc_id in SEED_PERSONAS:
        fraud_type_map[acc_idx] = SEED_PERSONAS[acc_id]["fraud_type"]
    elif i < NUM_MONEY_MULE:
        fraud_type_map[acc_idx] = "MONEY_MULE"
    elif i < NUM_MONEY_MULE + NUM_TXN_FRAUD:
        fraud_type_map[acc_idx] = "TRANSACTION_FRAUD"
    else:
        fraud_type_map[acc_idx] = "ACCOUNT_TAKEOVER"

# Pre-allocate arrays
txn_account_ids = []
txn_dates = []
txn_types = []
txn_amounts = []
txn_channels = []
txn_counterparty_accounts = []
txn_counterparty_names = []
txn_counterparty_banks = []
txn_merchant_categories = []
txn_is_international = []
txn_device_fps = []
txn_ip_cities = []
txn_references = []

def random_timestamp(d):
    h = random.randint(0, 23)
    m = random.randint(0, 59)
    s = random.randint(0, 59)
    return datetime(d.year, d.month, d.day, h, m, s)

def random_night_timestamp(d):
    h = random.choice([1, 2, 3, 4, 22, 23, 0])
    m = random.randint(0, 59)
    s = random.randint(0, 59)
    return datetime(d.year, d.month, d.day, h, m, s)

def gen_device_fp():
    return f"DEV-{random.randint(100000, 999999)}"

def gen_counterparty_acc():
    return f"CP-{random.randint(1000000, 9999999)}"

def gen_counterparty_name():
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"

# Generate normal transactions for non-flagged accounts
normal_accounts = [i for i in range(NUM_ACCOUNTS) if i not in flagged_set]
txns_per_normal = NUM_TRANSACTIONS * 7 // (10 * len(normal_accounts))  # ~38 txns each

txn_counter = 0

for acc_idx in normal_accounts:
    acc_id = account_ids[acc_idx]
    city = str(cities[acc_idx])
    n_txns = max(5, int(rng.normal(txns_per_normal, 10)))
    device = gen_device_fp()

    for _ in range(n_txns):
        d = TXN_START + timedelta(days=int(rng.integers(0, TXN_SPAN)))
        ts = random_timestamp(d)
        txn_type = "CREDIT" if random.random() < 0.45 else "DEBIT"
        amount = round(float(rng.lognormal(8.5, 1.5)), 2)  # median ~5000
        amount = min(amount, 500000.0)
        channel = str(rng.choice(TXN_CHANNELS, p=TXN_CHANNEL_WEIGHTS / TXN_CHANNEL_WEIGHTS.sum()))

        txn_account_ids.append(acc_id)
        txn_dates.append(ts)
        txn_types.append(txn_type)
        txn_amounts.append(amount)
        txn_channels.append(channel)
        txn_counterparty_accounts.append(gen_counterparty_acc())
        txn_counterparty_names.append(gen_counterparty_name())
        txn_counterparty_banks.append(random.choice(BANKS))
        txn_merchant_categories.append(random.choice(MERCHANT_CATEGORIES))
        txn_is_international.append(False)
        txn_device_fps.append(device)
        txn_ip_cities.append(city)
        txn_references.append(f"TXN-{1000001 + txn_counter}")
        txn_counter += 1

print(f"Normal transactions generated: {txn_counter}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Fraud-Injected Transactions

# COMMAND ----------

for acc_idx in flagged_indices:
    acc_id = account_ids[acc_idx]
    city = str(cities[acc_idx])
    fraud_type = fraud_type_map.get(acc_idx, "TRANSACTION_FRAUD")
    persona = SEED_PERSONAS.get(acc_id, {})
    pattern = persona.get("pattern", "")
    device = gen_device_fp()

    if fraud_type == "MONEY_MULE":
        # Higher transaction volume, rapid in-out
        n_txns = int(rng.integers(60, 120))

        # Dormant-to-active pattern for ACC-10003
        if pattern == "dormant_to_active":
            # 0 transactions for first 4 months, then burst
            burst_start = TXN_START + timedelta(days=120)
            burst_span = 14
            for j in range(n_txns):
                d = burst_start + timedelta(days=int(rng.integers(0, burst_span)))
                ts = random_timestamp(d)
                txn_type = "CREDIT" if j % 2 == 0 else "DEBIT"
                amount = round(float(rng.uniform(50000, 200000)), 2)
                channel = random.choice(["NEFT", "IMPS", "UPI"])

                txn_account_ids.append(acc_id)
                txn_dates.append(ts)
                txn_types.append(txn_type)
                txn_amounts.append(amount)
                txn_channels.append(channel)
                txn_counterparty_accounts.append(gen_counterparty_acc())
                txn_counterparty_names.append(gen_counterparty_name())
                txn_counterparty_banks.append(random.choice(BANKS))
                txn_merchant_categories.append(random.choice(["Utilities", "Telecom"]))
                txn_is_international.append(False)
                txn_device_fps.append(device)
                txn_ip_cities.append(city)
                txn_references.append(f"TXN-{1000001 + txn_counter}")
                txn_counter += 1
        else:
            # Pass-through and funnel patterns
            unique_beneficiaries = set()
            num_beneficiaries = 20 if pattern == "pass_through" else 8
            for _ in range(num_beneficiaries):
                unique_beneficiaries.add(gen_counterparty_acc())

            beneficiary_list = list(unique_beneficiaries)
            funnel_target = gen_counterparty_acc() if pattern == "funnel" else None

            for j in range(n_txns):
                d = TXN_START + timedelta(days=int(rng.integers(60, TXN_SPAN)))
                ts = random_timestamp(d)

                if pattern == "funnel":
                    txn_type = "CREDIT" if j < n_txns * 0.7 else "DEBIT"
                    cp_acc = random.choice(beneficiary_list) if txn_type == "CREDIT" else funnel_target
                else:
                    txn_type = "CREDIT" if j % 2 == 0 else "DEBIT"
                    cp_acc = random.choice(beneficiary_list)

                # Structured deposits just below 10L
                if random.random() < 0.3:
                    amount = round(float(rng.uniform(950000, 999000)), 2)
                else:
                    amount = round(float(rng.uniform(50000, 300000)), 2)

                channel = random.choice(["NEFT", "IMPS", "RTGS"])

                txn_account_ids.append(acc_id)
                txn_dates.append(ts)
                txn_types.append(txn_type)
                txn_amounts.append(amount)
                txn_channels.append(channel)
                txn_counterparty_accounts.append(cp_acc)
                txn_counterparty_names.append(gen_counterparty_name())
                txn_counterparty_banks.append(random.choice(BANKS))
                txn_merchant_categories.append(random.choice(["Utilities", "Telecom", "Insurance"]))
                txn_is_international.append(False)
                txn_device_fps.append(device)
                txn_ip_cities.append(city)
                txn_references.append(f"TXN-{1000001 + txn_counter}")
                txn_counter += 1

    elif fraud_type == "TRANSACTION_FRAUD":
        n_txns = int(rng.integers(40, 90))
        for j in range(n_txns):
            d = TXN_START + timedelta(days=int(rng.integers(0, TXN_SPAN)))

            # Night-time clustering for ACC-10004
            if pattern == "nighttime_velocity" or random.random() < 0.35:
                ts = random_night_timestamp(d)
            else:
                ts = random_timestamp(d)

            txn_type = "DEBIT"

            # Sudden high-value for ACC-10005
            if pattern == "sudden_high_value" and j > n_txns - 15:
                amount = round(float(rng.uniform(200000, 500000)), 2)
                merchant = random.choice(["Jewelry", "Electronics"])
            else:
                amount = round(float(rng.lognormal(9.0, 1.2)), 2)
                amount = min(amount, 500000.0)
                merchant = random.choice(MERCHANT_CATEGORIES)

            # Geo anomaly: IP city != account city
            if pattern == "nighttime_velocity" or random.random() < 0.55:
                ip_city = random.choice([c for c in CITIES if c != city])
            else:
                ip_city = city

            channel = random.choice(["UPI", "Net Banking", "POS", "IMPS"])

            txn_account_ids.append(acc_id)
            txn_dates.append(ts)
            txn_types.append(txn_type)
            txn_amounts.append(amount)
            txn_channels.append(channel)
            txn_counterparty_accounts.append(gen_counterparty_acc())
            txn_counterparty_names.append(gen_counterparty_name())
            txn_counterparty_banks.append(random.choice(BANKS))
            txn_merchant_categories.append(merchant)
            txn_is_international.append(random.random() < 0.05)
            txn_device_fps.append(device)
            txn_ip_cities.append(ip_city)
            txn_references.append(f"TXN-{1000001 + txn_counter}")
            txn_counter += 1

    elif fraud_type == "ACCOUNT_TAKEOVER":
        n_txns = int(rng.integers(30, 60))
        new_device = gen_device_fp()  # attacker's device

        for j in range(n_txns):
            d = TXN_START + timedelta(days=int(rng.integers(0, TXN_SPAN)))
            ts = random_timestamp(d)

            # Post-takeover: large RTGS transfers
            if j > n_txns - 8:
                txn_type = "DEBIT"
                amount = round(float(rng.uniform(300000, 700000)), 2)
                channel = "RTGS"
                dev = new_device
                is_intl = pattern == "device_change_international" and random.random() < 0.6
            else:
                txn_type = random.choice(["CREDIT", "DEBIT"])
                amount = round(float(rng.lognormal(8.0, 1.0)), 2)
                channel = str(rng.choice(TXN_CHANNELS, p=TXN_CHANNEL_WEIGHTS / TXN_CHANNEL_WEIGHTS.sum()))
                dev = device
                is_intl = False

            txn_account_ids.append(acc_id)
            txn_dates.append(ts)
            txn_types.append(txn_type)
            txn_amounts.append(amount)
            txn_channels.append(channel)
            txn_counterparty_accounts.append(gen_counterparty_acc())
            txn_counterparty_names.append(gen_counterparty_name())
            txn_counterparty_banks.append(random.choice(BANKS))
            txn_merchant_categories.append(random.choice(MERCHANT_CATEGORIES))
            txn_is_international.append(is_intl)
            txn_device_fps.append(dev)
            txn_ip_cities.append(city if not is_intl else random.choice(["London", "Dubai", "Singapore"]))
            txn_references.append(f"TXN-{1000001 + txn_counter}")
            txn_counter += 1

    elif fraud_type in ("HYBRID", "FALSE_POSITIVE"):
        n_txns = int(rng.integers(40, 100))
        for j in range(n_txns):
            d = TXN_START + timedelta(days=int(rng.integers(0, TXN_SPAN)))
            ts = random_timestamp(d)
            txn_type = random.choice(["CREDIT", "DEBIT"])

            if fraud_type == "FALSE_POSITIVE" and pattern == "high_volume_sme":
                amount = round(float(rng.uniform(10000, 200000)), 2)
                channel = random.choice(["NEFT", "RTGS", "UPI"])
            elif fraud_type == "FALSE_POSITIVE" and pattern == "large_cash_deposit":
                if j < 3:
                    txn_type = "CREDIT"
                    amount = round(float(rng.uniform(800000, 1500000)), 2)
                    channel = "Cash"
                else:
                    amount = round(float(rng.lognormal(8.5, 1.0)), 2)
                    channel = str(rng.choice(TXN_CHANNELS, p=TXN_CHANNEL_WEIGHTS / TXN_CHANNEL_WEIGHTS.sum()))
            else:
                amount = round(float(rng.uniform(50000, 400000)), 2)
                channel = random.choice(["NEFT", "IMPS", "RTGS"])

            txn_account_ids.append(acc_id)
            txn_dates.append(ts)
            txn_types.append(txn_type)
            txn_amounts.append(amount)
            txn_channels.append(channel)
            txn_counterparty_accounts.append(gen_counterparty_acc())
            txn_counterparty_names.append(gen_counterparty_name())
            txn_counterparty_banks.append(random.choice(BANKS))
            txn_merchant_categories.append(random.choice(MERCHANT_CATEGORIES))
            txn_is_international.append(False)
            txn_device_fps.append(device)
            txn_ip_cities.append(city)
            txn_references.append(f"TXN-{1000001 + txn_counter}")
            txn_counter += 1

# Pad to reach 500K total
while txn_counter < NUM_TRANSACTIONS:
    acc_idx = rng.integers(0, NUM_ACCOUNTS)
    acc_id = account_ids[acc_idx]
    city = str(cities[acc_idx])
    d = TXN_START + timedelta(days=int(rng.integers(0, TXN_SPAN)))
    ts = random_timestamp(d)
    txn_type = "CREDIT" if random.random() < 0.45 else "DEBIT"
    amount = round(float(rng.lognormal(8.5, 1.5)), 2)
    amount = min(amount, 500000.0)
    channel = str(rng.choice(TXN_CHANNELS, p=TXN_CHANNEL_WEIGHTS / TXN_CHANNEL_WEIGHTS.sum()))

    txn_account_ids.append(acc_id)
    txn_dates.append(ts)
    txn_types.append(txn_type)
    txn_amounts.append(amount)
    txn_channels.append(channel)
    txn_counterparty_accounts.append(gen_counterparty_acc())
    txn_counterparty_names.append(gen_counterparty_name())
    txn_counterparty_banks.append(random.choice(BANKS))
    txn_merchant_categories.append(random.choice(MERCHANT_CATEGORIES))
    txn_is_international.append(False)
    txn_device_fps.append(gen_device_fp())
    txn_ip_cities.append(city)
    txn_references.append(f"TXN-{1000001 + txn_counter}")
    txn_counter += 1

print(f"Total transactions generated: {txn_counter}")

# COMMAND ----------

txn_ids = [f"TXN-{1000001 + i}" for i in range(len(txn_account_ids))]

txn_data = list(zip(
    txn_ids, txn_account_ids, txn_dates, txn_types, txn_amounts,
    txn_channels, txn_counterparty_accounts, txn_counterparty_names,
    txn_counterparty_banks, txn_merchant_categories, txn_is_international,
    txn_device_fps, txn_ip_cities, txn_references,
))

txn_schema = StructType([
    StructField("txn_id", StringType()), StructField("account_id", StringType()),
    StructField("txn_date", TimestampType()), StructField("txn_type", StringType()),
    StructField("amount", DoubleType()), StructField("channel", StringType()),
    StructField("counterparty_account", StringType()), StructField("counterparty_name", StringType()),
    StructField("counterparty_bank", StringType()), StructField("merchant_category", StringType()),
    StructField("is_international", BooleanType()), StructField("device_fingerprint", StringType()),
    StructField("ip_city", StringType()), StructField("txn_reference", StringType()),
])

df_txn = spark.createDataFrame(txn_data, schema=txn_schema)
df_txn.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.transactions")
print(f"transactions: {df_txn.count()} rows written")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Table 3: Fund Flows (80,000 rows)

# COMMAND ----------

NUM_FUND_FLOWS = 80000
FLOW_PATTERNS = ["NORMAL", "FUNNEL_IN", "SPLIT_OUT", "RAPID_PASSTHROUGH", "LAYERED"]
FLOW_PATTERN_WEIGHTS = np.array([60, 10, 10, 12, 8], dtype=np.float64)

fund_flow_data = []

for i in range(NUM_FUND_FLOWS):
    src_idx = rng.integers(0, NUM_ACCOUNTS)
    dst_idx = rng.integers(0, NUM_ACCOUNTS)
    while dst_idx == src_idx:
        dst_idx = rng.integers(0, NUM_ACCOUNTS)

    src_id = account_ids[src_idx]
    dst_id = account_ids[dst_idx]

    # Bias flagged accounts toward suspicious patterns
    if src_idx in flagged_set or dst_idx in flagged_set:
        pattern = str(rng.choice(FLOW_PATTERNS, p=[0.20, 0.20, 0.20, 0.25, 0.15]))
        hop_count = int(rng.integers(2, 6))
        time_gap = round(float(rng.uniform(0.5, 8.0)), 1)
        amount = round(float(rng.uniform(50000, 500000)), 2)
    else:
        pattern = str(rng.choice(FLOW_PATTERNS, p=FLOW_PATTERN_WEIGHTS / FLOW_PATTERN_WEIGHTS.sum()))
        hop_count = int(rng.integers(1, 3))
        time_gap = round(float(rng.uniform(4.0, 72.0)), 1)
        amount = round(float(rng.lognormal(9.0, 1.5)), 2)
        amount = min(amount, 1000000.0)

    d = TXN_START + timedelta(days=int(rng.integers(0, TXN_SPAN)))
    channel = random.choice(["NEFT", "RTGS", "IMPS", "UPI"])

    fund_flow_data.append((
        f"FF-{100001 + i}", src_id, dst_id, amount, d,
        channel, pattern, hop_count, time_gap,
    ))

ff_schema = StructType([
    StructField("flow_id", StringType()), StructField("source_account_id", StringType()),
    StructField("destination_account_id", StringType()), StructField("amount", DoubleType()),
    StructField("flow_date", DateType()), StructField("channel", StringType()),
    StructField("flow_pattern", StringType()), StructField("hop_count", IntegerType()),
    StructField("time_gap_hours", DoubleType()),
])

df_ff = spark.createDataFrame(fund_flow_data, schema=ff_schema)
df_ff.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.fund_flows")
print(f"fund_flows: {df_ff.count()} rows written")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Table 4: KYC Change Log (15,000 rows)

# COMMAND ----------

NUM_KYC_CHANGES = 15000
KYC_FIELDS = ["mobile", "email", "address", "device", "password"]
KYC_CHANNELS = ["Net Banking", "Mobile App", "Branch", "Call Center"]

kyc_data = []

for i in range(NUM_KYC_CHANGES):
    # Bias toward flagged accounts for ATO patterns
    if random.random() < 0.35:
        acc_idx = random.choice(flagged_indices)
    else:
        acc_idx = rng.integers(0, NUM_ACCOUNTS)

    acc_id = account_ids[acc_idx]
    fraud_type = fraud_type_map.get(acc_idx, None)

    d = TXN_START + timedelta(days=int(rng.integers(0, TXN_SPAN)))

    # ATO accounts: burst of critical changes
    if fraud_type == "ACCOUNT_TAKEOVER" and random.random() < 0.6:
        field = random.choice(["mobile", "password", "device"])
        channel = "Mobile App"
    else:
        field = random.choice(KYC_FIELDS)
        channel = random.choice(KYC_CHANNELS)

    old_hash = f"hash_{random.randint(100000, 999999)}"
    new_hash = f"hash_{random.randint(100000, 999999)}"
    verified = random.choice(["OTP", "Biometric", "Branch_Officer", "Auto"])

    kyc_data.append((
        f"KYC-{200001 + i}", acc_id, d, field,
        old_hash, new_hash, channel, verified,
    ))

kyc_schema = StructType([
    StructField("change_id", StringType()), StructField("account_id", StringType()),
    StructField("change_date", DateType()), StructField("field_changed", StringType()),
    StructField("old_value_hash", StringType()), StructField("new_value_hash", StringType()),
    StructField("change_channel", StringType()), StructField("verified_by", StringType()),
])

df_kyc = spark.createDataFrame(kyc_data, schema=kyc_schema)
df_kyc.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.kyc_change_log")
print(f"kyc_change_log: {df_kyc.count()} rows written")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Table 5: Alerts (2,500 rows)

# COMMAND ----------

NUM_ALERTS = 2500

RULE_CODES = {
    "R001": "Velocity Spike (>15 txns/day)",
    "R002": "Structured Transactions (9-10L range)",
    "R003": "Rapid Pass-Through (cr-to-dr gap <4hrs)",
    "R004": "Dormant Activation (0 txns 60+ days then >10/week)",
    "R005": "Beneficiary Explosion (>15 unique in 30 days)",
    "R006": "Night-Time Clustering (>30% between 10PM-6AM)",
    "R007": "KYC Change Burst (3+ critical changes in 7 days)",
    "R008": "Geographic Anomaly (ip_city != account city >50%)",
    "R009": "Cash-to-Digital Conversion (cash >5L then NEFT/RTGS <24hrs)",
}

FRAUD_TYPES = ["MONEY_MULE", "TRANSACTION_FRAUD", "ACCOUNT_TAKEOVER"]
ALERT_STATUSES = ["NEW", "IN_REVIEW", "ESCALATED", "CLOSED_TRUE_POSITIVE", "CLOSED_FALSE_POSITIVE"]

alert_data = []
alert_idx = 0

# Ensure every flagged account gets at least 1 alert
for acc_idx in flagged_indices:
    acc_id = account_ids[acc_idx]
    fraud_type = fraud_type_map.get(acc_idx, "TRANSACTION_FRAUD")
    persona = SEED_PERSONAS.get(acc_id, {})

    # Pick rules matching fraud type
    if fraud_type == "MONEY_MULE":
        rules = random.sample(["R002", "R003", "R005", "R004"], k=random.randint(1, 3))
    elif fraud_type == "TRANSACTION_FRAUD":
        rules = random.sample(["R001", "R006", "R008", "R009"], k=random.randint(1, 3))
    elif fraud_type == "ACCOUNT_TAKEOVER":
        rules = random.sample(["R007", "R001", "R008"], k=random.randint(1, 2))
    else:
        rules = [random.choice(list(RULE_CODES.keys()))]

    for rule in rules:
        d = TXN_START + timedelta(days=int(rng.integers(30, TXN_SPAN)))
        risk_score = round(float(rng.uniform(0.6, 0.98)), 3)
        confidence = round(float(rng.uniform(0.5, 0.95)), 3)
        source = "ML_MODEL" if random.random() < 0.4 else "RULE_ENGINE"

        if fraud_type == "FALSE_POSITIVE":
            status = "CLOSED_FALSE_POSITIVE"
            risk_score = round(float(rng.uniform(0.3, 0.6)), 3)
        else:
            status = random.choice(["NEW", "IN_REVIEW", "ESCALATED"])

        alert_data.append((
            f"ALT-{300001 + alert_idx}", acc_id, d, source,
            rule, RULE_CODES[rule], fraud_type if fraud_type not in ("HYBRID", "FALSE_POSITIVE") else "TRANSACTION_FRAUD",
            risk_score, confidence, f"TXN-{1000001 + rng.integers(0, txn_counter)}",
            status,
        ))
        alert_idx += 1

# Fill remaining alerts with random flagged accounts
while alert_idx < NUM_ALERTS:
    acc_idx = random.choice(flagged_indices)
    acc_id = account_ids[acc_idx]
    fraud_type = fraud_type_map.get(acc_idx, "TRANSACTION_FRAUD")
    rule = random.choice(list(RULE_CODES.keys()))
    d = TXN_START + timedelta(days=int(rng.integers(30, TXN_SPAN)))
    risk_score = round(float(rng.uniform(0.4, 0.95)), 3)
    confidence = round(float(rng.uniform(0.4, 0.9)), 3)

    alert_data.append((
        f"ALT-{300001 + alert_idx}", acc_id, d,
        random.choice(["ML_MODEL", "RULE_ENGINE"]),
        rule, RULE_CODES[rule],
        fraud_type if fraud_type not in ("HYBRID", "FALSE_POSITIVE") else "TRANSACTION_FRAUD",
        risk_score, confidence,
        f"TXN-{1000001 + rng.integers(0, txn_counter)}",
        random.choice(ALERT_STATUSES),
    ))
    alert_idx += 1

alert_schema = StructType([
    StructField("alert_id", StringType()), StructField("account_id", StringType()),
    StructField("alert_date", DateType()), StructField("alert_source", StringType()),
    StructField("rule_code", StringType()), StructField("rule_description", StringType()),
    StructField("fraud_type", StringType()), StructField("risk_score", DoubleType()),
    StructField("confidence", DoubleType()), StructField("trigger_txn_ids", StringType()),
    StructField("alert_status", StringType()),
])

df_alerts = spark.createDataFrame(alert_data, schema=alert_schema)
df_alerts.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.alerts")
print(f"alerts: {df_alerts.count()} rows written")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Table 6: Investigation Queue (550 rows)

# COMMAND ----------

ANALYSTS = ["Anil Kumar", "Preethi S", "Rajiv Menon", "Sneha Patel", "Mohit Sharma",
            "Anita Desai", "Vikash Jha", "Nidhi Agarwal"]

inv_data = []
inv_idx = 0

# Pick 550 accounts from flagged for investigation
inv_accounts = flagged_indices[:550]

for acc_idx in inv_accounts:
    acc_id = account_ids[acc_idx]
    fraud_type = fraud_type_map.get(acc_idx, "TRANSACTION_FRAUD")

    # Find matching alert
    matching_alerts = [a for a in alert_data if a[1] == acc_id]
    alert_id = matching_alerts[0][0] if matching_alerts else f"ALT-{300001 + inv_idx}"

    assigned_date = TXN_START + timedelta(days=int(rng.integers(30, TXN_SPAN)))
    analyst = random.choice(ANALYSTS)

    if fraud_type == "FALSE_POSITIVE":
        priority = "P3"
        status = random.choice(["CLOSED", "IN_REVIEW"])
        disposition = "FALSE_POSITIVE" if status == "CLOSED" else None
        tat = round(float(rng.uniform(15, 45)), 1)
    elif fraud_type in ("MONEY_MULE", "ACCOUNT_TAKEOVER"):
        priority = random.choice(["P1", "P1", "P2"])
        status = random.choice(["NEW", "IN_REVIEW", "ESCALATED"])
        disposition = None
        tat = round(float(rng.uniform(30, 90)), 1)
    else:
        priority = random.choice(["P2", "P3"])
        status = random.choice(["NEW", "IN_REVIEW"])
        disposition = None
        tat = round(float(rng.uniform(20, 60)), 1)

    inv_data.append((
        f"CASE-{400001 + inv_idx}", alert_id, acc_id, analyst,
        assigned_date, priority, status, disposition, tat,
        f"Auto-assigned from {fraud_type} alert",
    ))
    inv_idx += 1

inv_schema = StructType([
    StructField("case_id", StringType()), StructField("alert_id", StringType()),
    StructField("account_id", StringType()), StructField("assigned_analyst", StringType()),
    StructField("assigned_date", DateType()), StructField("priority", StringType()),
    StructField("status", StringType()), StructField("disposition", StringType()),
    StructField("tat_hours", DoubleType()), StructField("notes", StringType()),
])

df_inv = spark.createDataFrame(inv_data, schema=inv_schema)
df_inv.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.investigation_queue")
print(f"investigation_queue: {df_inv.count()} rows written")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Table 7: LLM Narratives (Schema Only)

# COMMAND ----------

narrative_schema = StructType([
    StructField("narrative_id", StringType()),
    StructField("account_id", StringType()),
    StructField("fraud_type", StringType()),
    StructField("risk_score", DoubleType()),
    StructField("narrative_text", StringType()),
    StructField("generated_at", TimestampType()),
    StructField("model_endpoint", StringType()),
    StructField("prompt_tokens", IntegerType()),
    StructField("completion_tokens", IntegerType()),
])

df_narratives = spark.createDataFrame([], schema=narrative_schema)
df_narratives.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.llm_narratives")
print("llm_narratives: schema created (0 rows -- populated in notebook 04)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validation

# COMMAND ----------

tables = ["accounts", "transactions", "fund_flows", "kyc_change_log", "alerts", "investigation_queue", "llm_narratives"]
for t in tables:
    count = spark.table(f"{CATALOG}.{SCHEMA}.{t}").count()
    print(f"  {t}: {count:,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Validate Seed Personas

# COMMAND ----------

for acc_id in ["ACC-10001", "ACC-10002", "ACC-10003", "ACC-10004", "ACC-10005",
               "ACC-10006", "ACC-10007", "ACC-10008", "ACC-10009", "ACC-10010"]:
    persona = SEED_PERSONAS[acc_id]
    txn_count = spark.table(f"{CATALOG}.{SCHEMA}.transactions").filter(F.col("account_id") == acc_id).count()
    alert_count = spark.table(f"{CATALOG}.{SCHEMA}.alerts").filter(F.col("account_id") == acc_id).count()
    print(f"  {acc_id} ({persona['name']}): {persona['fraud_type']} | {txn_count} txns | {alert_count} alerts")

# COMMAND ----------

# MAGIC %md
# MAGIC Data generation complete. Proceed to `02_account_360_view.py`.
