import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

subs = pd.read_csv("data/clean/subscribers.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")

# 1. K-MEANS CLUSTERING
clust_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler()
X_clust = scaler.fit_transform(subs[clust_cols])

print("=== PART C: K-MEANS (K=2..8) ===")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_clust)
    sil = silhouette_score(X_clust, km.labels_)
    print(f"K={k}: inertia={km.inertia_:.1f}, silhouette={sil:.3f}")

# Choose K=4
CHOSEN_K = 4
km4 = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=42).fit(X_clust)
subs["segment_id"] = km4.labels_

profile = subs.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
)
print("\nCluster Profiles (K=4):\n", profile.round(3))

# Assign business names dynamically based on rules
prem_id = profile["mean_recharge"].idxmax()
risk_id = profile["churn_rate"].idxmax()
rem_ids = [i for i in profile.index if i not in (prem_id, risk_id)]
rem_sorted = profile.loc[rem_ids].sort_values("mean_tenure", ascending=False).index.tolist()

seg_names = {
    prem_id: "Premium",
    risk_id: "At-Risk",
    rem_sorted[0]: "Steady Mid-Tier",
    rem_sorted[1]: "Budget Casual"
}
subs["segment_name"] = subs["segment_id"].map(seg_names)
print("Assigned Segment Names:", seg_names)

# Hand distance check for new subscriber (tenure=4, hours=15, recharge=520)
new_sub = pd.DataFrame([[4, 15, 520]], columns=clust_cols)
new_scaled = scaler.transform(new_sub)[0]
dists = [np.linalg.norm(new_scaled - c) for c in km4.cluster_centers_]
hand_cluster = int(np.argmin(dists))
pred_cluster = int(km4.predict(scaler.transform(new_sub))[0])
assert hand_cluster == pred_cluster
print(f"New sub distances: {[round(d, 3) for d in dists]} -> Assigned: {seg_names[hand_cluster]} (agrees with predict)")

subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)

# 2. COLLINEARITY & SPEND MODEL
view_cols = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[view_cols].corr()
print("\n=== PART C: CORRELATION (>0.9) ===")
for i in range(len(view_cols)):
    for j in range(i + 1, len(view_cols)):
        if abs(corr.iloc[i, j]) > 0.9:
            print(f"{view_cols[i]} <-> {view_cols[j]}: {corr.iloc[i, j]:.3f}")

active = subs[subs["churned"] == 0].copy()
spend_feats = [
    "monthly_recharge_inr", "tenure_months", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d"
]
X_sp_tr, X_sp_te, y_sp_tr, y_sp_te = train_test_split(
    active[spend_feats], active["next_cycle_recharge_inr"], test_size=0.2, random_state=42
)

alphas = {"model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]}
ols = Pipeline([("sc", StandardScaler()), ("model", LinearRegression())]).fit(X_sp_tr, y_sp_tr)
ridge_gs = GridSearchCV(Pipeline([("sc", StandardScaler()), ("model", Ridge())]), alphas, cv=5, scoring="r2").fit(X_sp_tr, y_sp_tr)
lasso_gs = GridSearchCV(Pipeline([("sc", StandardScaler()), ("model", Lasso(max_iter=10000))]), alphas, cv=5, scoring="r2").fit(X_sp_tr, y_sp_tr)

for name, mod in [("OLS", ols), ("Ridge", ridge_gs.best_estimator_), ("Lasso", lasso_gs.best_estimator_)]:
    p = mod.predict(X_sp_te)
    rmse = np.sqrt(mean_squared_error(y_sp_te, p))
    print(f"{name:5s} -> Test R2={r2_score(y_sp_te, p):.4f}, MAE={mean_absolute_error(y_sp_te, p):.2f}, RMSE={rmse:.2f}")

print("Ridge best alpha:", ridge_gs.best_params_["model__alpha"], "| CV R2:", round(ridge_gs.best_score_, 4))
print("Lasso best alpha:", lasso_gs.best_params_["model__alpha"], "| CV R2:", round(lasso_gs.best_score_, 4))
lasso_coefs = pd.Series(lasso_gs.best_estimator_.named_steps["model"].coef_, index=spend_feats)
print("Lasso zeroed features:", lasso_coefs[lasso_coefs == 0].index.tolist())

# Stability experiment
ols_h, ridge_h = [], []
idx_h = spend_feats.index("hours_watched_per_week")
for k in range(5):
    sub_idx = X_sp_tr.sample(frac=0.8, random_state=k).index
    m_ols = Pipeline([("sc", StandardScaler()), ("model", LinearRegression())]).fit(X_sp_tr.loc[sub_idx], y_sp_tr.loc[sub_idx])
    m_rdg = Pipeline([("sc", StandardScaler()), ("model", Ridge(alpha=30))]).fit(X_sp_tr.loc[sub_idx], y_sp_tr.loc[sub_idx])
    ols_h.append(m_ols.named_steps["model"].coef_[idx_h])
    ridge_h.append(m_rdg.named_steps["model"].coef_[idx_h])
print(f"Stability std (ddof=0) -> OLS: {np.std(ols_h, ddof=0):.2f} vs Ridge(30): {np.std(ridge_h, ddof=0):.2f}")

# 3. REVENUE AT RISK
test_full = test_scores.merge(subs.drop(columns=["churned"]), on="subscriber_id")
test_full["predicted_next_recharge_inr"] = ridge_gs.best_estimator_.predict(test_full[spend_feats])
test_full["revenue_at_risk_inr"] = test_full["churn_probability"] * test_full["predicted_next_recharge_inr"]

priority = test_full.sort_values("revenue_at_risk_inr", ascending=False).head(15)
cols_out = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]
priority[cols_out].to_csv("outputs/retention_priority.csv", index=False)
print(f"\nTop 15 Revenue at Risk Sum: INR {priority['revenue_at_risk_inr'].sum():.2f} | Actual churned in top 15: {priority['churned'].sum()}/15")