import numpy as np
import pandas as pd

NUM_COLS = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m", "recency_days"
]
CAT_COLS = ["city", "plan_id", "payment_mode", "auto_renew"]
ALL_FEATURES = NUM_COLS + CAT_COLS

def build_subscriber_features(subs_df: pd.DataFrame, rech_df: pd.DataFrame) -> pd.DataFrame:
    snap = pd.Timestamp("2026-03-31")
    r = rech_df.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= snap]

    succ = r[r["status"] == "success"].groupby("subscriber_id").agg(
        n_success_6m=("recharge_id", "count"),
        last_succ=("recharge_date", "max")
    )
    fail = r[r["status"] == "failed"].groupby("subscriber_id").agg(
        n_failed_6m=("recharge_id", "count")
    )

    df = subs_df.copy()
    df = df.merge(succ, on="subscriber_id", how="left")
    df = df.merge(fail, on="subscriber_id", how="left")

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    df["recency_days"] = (snap - df["last_succ"]).dt.days
    df.drop(columns=["last_succ"], inplace=True)
    return df