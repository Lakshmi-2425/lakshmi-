import glob
import json
import os
import sqlite3
from typing import Literal

import chromadb
from chromadb.utils import embedding_functions
import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import mock_llm
from features import ALL_FEATURES, build_subscriber_features
from llm_client import call_llm

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str

model = joblib.load("outputs/churn_model.joblib")
segments_df = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")
priority_df = pd.read_csv("outputs/retention_priority.csv")

chroma_client = chromadb.Client()
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
policy_col = chroma_client.create_collection(name="copilot_policies", metadata={"hnsw:space": "cosine"}, embedding_function=ef)

ids, docs, metas = [], [], []
valid_policy_files = set()
for path in sorted(glob.glob("data/policies/*.txt")):
    fname = os.path.basename(path)
    valid_policy_files.add(fname)
    text = open(path).read().strip()
    for idx, start in enumerate(range(0, len(text), 340)):
        if start == 0 or start + 60 < len(text):
            ids.append(f"{fname}_{idx}")
            docs.append(text[start:start + 400])
            metas.append({"source": fname})
policy_col.add(ids=ids, documents=docs, metadatas=metas)

parser = PydanticOutputParser(pydantic_object=RetentionBrief)

def build_brief(subscriber_id: str) -> dict:
    conn = sqlite3.connect("data/tataplay.db")
    sub_sql = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", conn, params=(subscriber_id,))
    rech_sql = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", conn, params=(subscriber_id,))
    conn.close()

    sub_sql = sub_sql.replace({None: np.nan})
    feat_row = build_subscriber_features(sub_sql, rech_sql)

    recomputed_prob = float(model.predict_proba(feat_row[ALL_FEATURES])[0, 1])
    file_prob = float(priority_df.loc[priority_df["subscriber_id"] == subscriber_id, "churn_probability"].iloc[0])
    assert abs(recomputed_prob - file_prob) < 1e-4, f"Mismatch for {subscriber_id}: {recomputed_prob} vs {file_prob}"

    risk_band = "High" if file_prob >= 0.40 else ("Medium" if file_prob >= 0.20 else "Low")
    tenure = int(feat_row["tenure_months"].iloc[0])
    n_failed = int(feat_row["n_failed_6m"].iloc[0])
    segment = str(segments_df.loc[subscriber_id, "segment_name"])

    query = f"retention offer for a {risk_band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    res = policy_col.query(query_texts=[query], n_results=3, include=["documents", "metadatas"])
    ctx_blocks = [f"[{m['source']}]\n{d}" for d, m in zip(res["documents"][0], res["metadatas"][0])]
    policy_ctx = "\n\n".join(ctx_blocks)

    sys_msg = (
        f"RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n"
        f"{parser.get_format_instructions()}"
    )
    usr_msg = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment}\n\n"
        f"POLICY CONTEXT:\n{policy_ctx}"
    )

    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}]
    for _ in range(3):
        raw = call_llm(msgs)
        try:
            brief = parser.parse(raw)
            assert brief.subscriber_id == subscriber_id
            assert brief.risk_band == risk_band
            assert brief.policy_source in valid_policy_files
            return {
                "subscriber_id": subscriber_id,
                "risk_band": risk_band,
                "tenure_months": tenure,
                "failed_recharges_6m": n_failed,
                "segment": segment,
                "brief": json.loads(brief.model_dump_json())
            }
        except (OutputParserException, AssertionError) as e:
            msgs.append({"role": "assistant", "content": raw})
            msgs.append({"role": "user", "content": f"VALIDATION ERROR: {str(e)}"})
    raise RuntimeError(f"Failed to produce valid brief for {subscriber_id}")

if __name__ == "__main__":
    mock_llm.reset()
    records = [build_brief(sid) for sid in priority_df["subscriber_id"]]
    with open("outputs/retention_briefs.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print("=== TASK 5: RETENTION BRIEFS ===")
    print("Total valid briefs:", len(records))
    bands = pd.Series([r["risk_band"] for r in records]).value_counts()
    actions = pd.Series([r["brief"]["recommended_action"] for r in records]).value_counts()
    print("By risk_band:\n", bands)
    print("By recommended_action:\n", actions)