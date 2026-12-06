import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import ALL_FEATURES, CAT_COLS, NUM_COLS, build_subscriber_features

os.makedirs("outputs", exist_ok=True)

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
df = build_subscriber_features(subs, rech)

print("=== PART B: FEATURE & SPLIT CHECK ===")
print("Missing recency_days:", df["recency_days"].isna().sum())

# 3-way split (60% train, 20% val, 20% test)
train_val, test_df = train_test_split(df, test_size=0.20, stratify=df["churned"], random_state=42)
train_df, val_df = train_test_split(train_val, test_size=0.25, stratify=train_val["churned"], random_state=42)
print(f"Split rows: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
print(f"Churners: train={train_df['churned'].sum()}, val={val_df['churned'].sum()}, test={test_df['churned'].sum()}")

# Task 2c: Leakage Demonstration
leaky_num = NUM_COLS + ["next_cycle_recharge_inr"]
leaky_cat = CAT_COLS + ["closure_request_logged"]
leaky_prep = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), leaky_num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), leaky_cat)
])
leaky_rf = Pipeline([("prep", leaky_prep), ("clf", RandomForestClassifier(n_estimators=100, random_state=42))])
leaky_rf.fit(train_df[leaky_num + leaky_cat], train_df["churned"])
leaky_pred = leaky_rf.predict(val_df[leaky_num + leaky_cat])
print(f"WITH LEAKAGE -> Val Acc: {accuracy_score(val_df['churned'], leaky_pred):.3f}, F1: {f1_score(val_df['churned'], leaky_pred):.3f}")

# Clean Preprocessor
def make_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS)
    ])

X_train, y_train = train_df[ALL_FEATURES], train_df["churned"]
X_val, y_val = val_df[ALL_FEATURES], val_df["churned"]
X_test, y_test = test_df[ALL_FEATURES], test_df["churned"]

prep_check = make_preprocessor()
X_tr_trans = prep_check.fit_transform(X_train)
print("Transformed output columns:", X_tr_trans.shape[1])
age_idx = NUM_COLS.index("age")
ten_idx = NUM_COLS.index("tenure_months")
print("Learned median age:", prep_check.named_transformers_["num"].named_steps["imp"].statistics_[age_idx])
print("Scaler mean tenure:", round(prep_check.named_transformers_["num"].named_steps["sc"].mean_[ten_idx], 2),
      "| Full-data mean tenure:", round(df["tenure_months"].mean(), 2))
print("Any NaN after transform:", np.isnan(X_tr_trans.toarray() if hasattr(X_tr_trans, "toarray") else X_tr_trans).any())

# Task 4: Baselines & Overfitting Sweep
maj_pred = np.zeros_like(y_val)
print(f"\nMajority Baseline -> Val Acc: {accuracy_score(y_val, maj_pred):.3f}, F1: {f1_score(y_val, maj_pred):.3f}")

lr_base = Pipeline([("prep", make_preprocessor()), ("clf", LogisticRegression(max_iter=1000))])
lr_base.fit(X_train, y_train)
p_lr = lr_base.predict(X_val)
print(f"LR Baseline -> Acc: {accuracy_score(y_val, p_lr):.3f}, Prec: {precision_score(y_val, p_lr):.3f}, Rec: {recall_score(y_val, p_lr):.3f}, F1: {f1_score(y_val, p_lr):.3f}")

for name, clf in [("Unrestricted DT", DecisionTreeClassifier(random_state=42)),
                  ("Default RF", RandomForestClassifier(n_estimators=100, random_state=42))]:
    pipe = Pipeline([("prep", make_preprocessor()), ("clf", clf)])
    pipe.fit(X_train, y_train)
    print(f"{name} -> Train Acc: {accuracy_score(y_train, pipe.predict(X_train)):.3f}, Val F1: {f1_score(y_val, pipe.predict(X_val)):.3f}")

print("\nDT Depth Sweep:")
for d in range(1, 11):
    dt = Pipeline([("prep", make_preprocessor()), ("clf", DecisionTreeClassifier(max_depth=d, random_state=42))])
    dt.fit(X_train, y_train)
    print(f"Depth {d:2d}: Train Acc={accuracy_score(y_train, dt.predict(X_train)):.3f}, Val F1={f1_score(y_val, dt.predict(X_val)):.3f}")

# Task 5: Cross-Validation Tuning
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

gs_lr = GridSearchCV(
    Pipeline([("prep", make_preprocessor()), ("clf", LogisticRegression(max_iter=1000))]),
    {"clf__C": [0.01, 0.1, 1, 10, 100]}, cv=cv, scoring="f1"
).fit(X_train, y_train)

gs_rf = GridSearchCV(
    Pipeline([("prep", make_preprocessor()), ("clf", RandomForestClassifier(random_state=42))]),
    {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8], "clf__max_features": [3, 4, 5]},
    cv=cv, scoring="f1", n_jobs=-1
).fit(X_train, y_train)

print(f"\nLR Best: {gs_lr.best_params_}, CV F1: {gs_lr.best_score_:.3f} (std {gs_lr.cv_results_['std_test_score'][gs_lr.best_index_]:.3f})")
print(f"RF Best: {gs_rf.best_params_}, CV F1: {gs_rf.best_score_:.3f} (std {gs_rf.cv_results_['std_test_score'][gs_rf.best_index_]:.3f})")

# Task 6: Threshold Tuning on Validation
def best_threshold(model, X_v, y_v):
    probs = model.predict_proba(X_v)[:, 1]
    best_t, best_cost = 0.5, float("inf")
    for t in np.round(np.arange(0.10, 0.91, 0.05), 2):
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_v, preds).ravel()
        cost = 1200 * fn + 300 * fp
        if cost < best_cost:
            best_cost, best_t = cost, t
    return best_t, best_cost

t_rf, cost_rf = best_threshold(gs_rf.best_estimator_, X_val, y_val)
t_lr, cost_lr = best_threshold(gs_lr.best_estimator_, X_val, y_val)
print(f"\nVal Thresholds -> RF: t={t_rf} (cost {cost_rf}), LR: t={t_lr} (cost {cost_lr})")

# Evaluate on Test ONCE
for name, mod, t in [("Random Forest", gs_rf.best_estimator_, t_rf), ("Logistic Regression", gs_lr.best_estimator_, t_lr)]:
    probs = mod.predict_proba(X_test)[:, 1]
    preds = (probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    cost = 1200 * fn + 300 * fp
    print(f"TEST {name} (t={t}) -> TN={tn}, FP={fp}, FN={fn}, TP={tp} | Prec={precision_score(y_test, preds):.3f}, Rec={recall_score(y_test, preds):.3f}, F1={f1_score(y_test, preds):.3f}, Cost={cost}")

print(f"Reference Policies -> No Action Cost: {1200 * y_test.sum()}, Offer All Cost: {300 * len(y_test)}")

# Select Random Forest
selected_model = gs_rf.best_estimator_
feat_names = selected_model.named_steps["prep"].get_feature_names_out()
importances = pd.Series(selected_model.named_steps["clf"].feature_importances_, index=feat_names).sort_values(ascending=False)
print("\nTop 5 RF Importances:\n", importances.head(5).round(4))

lr_coefs = pd.Series(gs_lr.best_estimator_.named_steps["clf"].coef_[0], index=feat_names)
print("Sample LR Coefs:\n", lr_coefs[["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]].round(3))

# Persist & Score
joblib.dump(selected_model, "outputs/churn_model.joblib")
reloaded = joblib.load("outputs/churn_model.joblib")
test_probs = reloaded.predict_proba(X_test)[:, 1]
assert np.allclose(test_probs, selected_model.predict_proba(X_test)[:, 1])

out_scores = pd.DataFrame({
    "subscriber_id": test_df["subscriber_id"].values,
    "churn_probability": test_probs,
    "churned": y_test.values
})
out_scores.to_csv("outputs/test_scores.csv", index=False)
print("Saved outputs/churn_model.joblib and outputs/test_scores.csv")