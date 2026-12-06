import os
import shutil
import sqlite3
import numpy as np
import pandas as pd

os.makedirs("data/clean", exist_ok=True)

subs_raw = pd.read_csv("data/raw/subscribers.csv")
rech_raw = pd.read_csv("data/raw/recharges.csv")

print("=== PART A: AUDIT ===")
print("Subscribers raw shape:", subs_raw.shape)
print("Subscribers dtypes:\n", subs_raw.dtypes)
print("Subscribers missing counts:\n", subs_raw.isna().sum())
print("Subscribers missing %:\n", (subs_raw.isna().mean() * 100).round(2))
print("Subscribers exact duplicates:", subs_raw.duplicated().sum())
print("Subscribers distinct IDs:", subs_raw["subscriber_id"].nunique())
print("Impossible ages (<10 or >100):", ((subs_raw["age"] < 10) | (subs_raw["age"] > 100)).sum())
print("Distinct raw cities:", subs_raw["city"].nunique(dropna=True))
print("Distinct raw auto_renew:", subs_raw["auto_renew"].nunique(dropna=True))

print("\nRecharges raw shape:", rech_raw.shape)
print("Recharges dtypes:\n", rech_raw.dtypes)
print("Recharges missing counts:\n", rech_raw.isna().sum())
print("Recharges exact duplicates:", rech_raw.duplicated().sum())
print("Recharges distinct IDs:", rech_raw["recharge_id"].nunique())
non_numeric_amt = pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna().sum()
print("Recharges non-plain-number amount_inr:", non_numeric_amt)
print("Recharges distinct raw status:", rech_raw["status"].nunique(dropna=True))
orphan_recharges = (~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum()
print("Recharges with unknown subscriber_id:", orphan_recharges)

subs = subs_raw.drop_duplicates().copy()
city_map = {
    "bangalore": "Bengaluru", "bengaluru": "Bengaluru",
    "bombay": "Mumbai", "mumbai": "Mumbai",
    "madras": "Chennai", "chennai": "Chennai",
    "calcutta": "Kolkata", "kolkata": "Kolkata",
    "new delhi": "Delhi", "delhi": "Delhi",
    "hyd": "Hyderabad", "hyderabad": "Hyderabad",
    "pune": "Pune"
}
subs["city"] = subs["city"].str.strip().str.lower().map(city_map)
auto_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
subs["auto_renew"] = subs["auto_renew"].str.strip().str.lower().map(auto_map)
subs.loc[(subs["age"] < 10) | (subs["age"] > 100), "age"] = np.nan
subs.to_csv("data/clean/subscribers.csv", index=False)

print("\n=== PART A: CLEANED SUBSCRIBERS ===")
print("Remaining rows:", len(subs))
print("City counts:\n", subs["city"].value_counts())
print("Auto-renew counts:\n", subs["auto_renew"].value_counts())
print("Missing age:", subs["age"].isna().sum(), "| Missing payment_mode:", subs["payment_mode"].isna().sum())
print(f"Churned: {subs['churned'].sum()} ({subs['churned'].mean()*100:.2f}%)")

rech = rech_raw.drop_duplicates().copy()
rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()
rech["status"] = rech["status"].str.strip().str.lower()

numeric_vals = pd.to_numeric(rech["amount_inr"], errors="coerce")
rebuilt_count = numeric_vals.isna().sum()
sub_price_map = subs.set_index("subscriber_id")["monthly_recharge_inr"]
rech["amount_inr"] = numeric_vals.fillna(rech["subscriber_id"].map(sub_price_map)).astype(float)
rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

rech.to_csv("data/clean/recharges.csv", index=False)
shutil.copyfile("data/raw/plans.csv", "data/clean/plans.csv")
plans = pd.read_csv("data/clean/plans.csv")

print("\n=== PART A: CLEANED RECHARGES ===")
print("Remaining rows:", len(rech), "| Amounts rebuilt:", rebuilt_count)
print("Status counts:\n", rech["status"].value_counts())
print("Total successful recharge INR:", int(rech.loc[rech["status"] == "success", "amount_inr"].sum()))

conn = sqlite3.connect("data/tataplay.db")
subs.to_sql("subscribers", conn, index=False, if_exists="replace")
rech.to_sql("recharges", conn, index=False, if_exists="replace")
plans.to_sql("plans", conn, index=False, if_exists="replace")

with open("sql/queries.sql") as f:
    raw_sql = f.read()

queries = [q.strip() for q in raw_sql.split(";") if q.strip()]
print("\n=== PART A: SQL RESULTS ===")
for idx, q in enumerate(queries, 1):
    res = pd.read_sql_query(q, conn)
    print(f"\n--- Q{idx} ---")
    if idx == 2:
        print(f"Total never recharged: {len(res)}, tenure_months==0: {(res['tenure_months']==0).sum()}")
    elif idx == 3:
        r1 = res[res["rnk"] == 1]["city"].value_counts()
        print("Rank=1 per city:\n", r1)
        print("Kolkata top 4:\n", res[res["city"] == "Kolkata"].head(4))
    else:
        print(res)

merged = rech[rech["status"] == "success"].merge(subs, on="subscriber_id").merge(plans, on="plan_id")
pd_q1 = merged.groupby("plan_name").agg(
    total_revenue=("amount_inr", "sum"),
    avg_revenue=("amount_inr", "mean"),
    distinct_subscribers=("subscriber_id", "nunique")
).sort_values("total_revenue", ascending=False)
print("\nPandas Q1 check:\n", pd_q1.round(2))
conn.close()