import glob
import json
import os
import re
from typing import Literal, Optional

import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import call_llm

def langchain_llm_bridge(prompt_value):
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    msgs = [{"role": role_map.get(m.type, "user"), "content": m.content} for m in prompt_value.to_messages()]
    return call_llm(msgs)

# TASK 2: PROMPT DESIGN & FEW-SHOT
tickets_df = pd.read_csv("data/raw/tickets.csv")
readable = tickets_df[tickets_df["text"].str.strip() != "..."].copy()
fs_df = pd.read_csv("data/raw/few_shot_examples.csv")

fs_block = "\n\n".join([f"Ticket: {r['text']}\nLabel: {r['label']}" for _, r in fs_df.iterrows()])
valid_labels = {"billing", "signal", "plan_change", "cancellation"}

prompts = {
    "weak": "TICKET CLASSIFIER. Classify the ticket.",
    "zero_shot": (
        "TICKET CLASSIFIER. You are a support routing assistant. Classify the ticket into one of: "
        "billing, signal, plan_change, cancellation. Reply with only the label and do not create new labels."
    ),
    "few_shot": (
        "TICKET CLASSIFIER. You are a support routing assistant. Classify the ticket into one of: "
        "billing, signal, plan_change, cancellation. Reply with only the label and do not create new labels.\n\n"
        + fs_block
    )
}

results_cls = {"ticket_id": readable["ticket_id"].tolist(), "true_category": readable["true_category"].tolist()}
print("=== TASK 2: TICKET CLASSIFICATION ===")
for mode, sys_prompt in prompts.items():
    mock_llm.reset()
    chain = ChatPromptTemplate.from_messages([("system", sys_prompt), ("human", "{ticket}")]) | langchain_llm_bridge | StrOutputParser()
    preds = [chain.invoke({"ticket": txt}).strip() for txt in readable["text"]]
    results_cls[mode] = preds
    valid_cnt = sum(p in valid_labels for p in preds)
    acc_cnt = sum(p == t for p, t in zip(preds, readable["true_category"]))
    retries = mock_llm._state["calls"] - len(readable)
    print(f"{mode:10s} -> Valid: {valid_cnt}/{len(readable)}, Correct: {acc_cnt}/{len(readable)} ({acc_cnt/len(readable)*100:.2f}%), Retries: {retries}")

cls_df = pd.DataFrame(results_cls)
cls_df.to_csv("outputs/ticket_classification.csv", index=False)
misses = cls_df[cls_df["few_shot"] != cls_df["true_category"]]
print("Few-shot misses:\n", misses.merge(readable[["ticket_id", "text"]], on="ticket_id"))

# TASK 3: VALIDATED EXTRACTION
class TicketRecord(BaseModel):
    subscriber_id: Optional[str]
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool

print("\n=== TASK 3: PYDANTIC DEMO & EXTRACTION ===")
demo_ok = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
print("Coerced urgency:", demo_ok.urgency, type(demo_ok.urgency))
for bad_kwargs in [{"subscriber_id": None, "category": "billing", "urgency": 9, "wants_refund": False},
                   {"subscriber_id": None, "category": "refund", "urgency": 2, "wants_refund": True}]:
    try:
        TicketRecord(**bad_kwargs)
    except ValidationError as e:
        err = e.errors()[0]
        print(f"ValidationError on {err['loc']}: {err['type']}")

parser = PydanticOutputParser(pydantic_object=TicketRecord)
ext_sys = f"TICKET EXTRACTOR. Extract ticket fields.\n{parser.get_format_instructions()}"

mock_llm.reset()
ext_records = []
first_pass_valid, fixed_on_retry, manual_rev = 0, 0, 0

for _, row in tickets_df.iterrows():
    msgs = [{"role": "system", "content": ext_sys}, {"role": "user", "content": row["text"]}]
    status, attempts, rec_json = "manual_review", 0, None
    for retry_idx in range(3):
        attempts += 1
        raw_out = call_llm(msgs)
        try:
            parsed = parser.parse(raw_out)
            rec_json = json.loads(parsed.model_dump_json())
            if retry_idx == 0:
                status = "valid"
                first_pass_valid += 1
            else:
                status = "retried_valid"
                fixed_on_retry += 1
            break
        except OutputParserException as e:
            msgs.append({"role": "assistant", "content": raw_out})
            msgs.append({"role": "user", "content": f"VALIDATION ERROR: {str(e)}"})
    if status == "manual_review":
        manual_rev += 1
    ext_records.append({"ticket_id": row["ticket_id"], "status": status, "attempts": attempts, "record": rec_json})

with open("outputs/ticket_extractions.jsonl", "w") as f:
    for r in ext_records:
        f.write(json.dumps(r) + "\n")

ext_retries = mock_llm._state["calls"] - sum(r["attempts"] for r in ext_records)
print(f"Valid 1st try: {first_pass_valid}, Valid after retry: {fixed_on_retry}, Manual review: {manual_rev}, 429 Retries: {ext_retries}")

# TASK 4: RAG POLICY ASSISTANT
def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    chunks = []
    step = size - overlap
    for start in range(0, len(text), step):
        if start == 0 or start + overlap < len(text):
            chunks.append(text[start:start + size])
    return chunks

def build_collection(size: int, overlap: int, col_name: str):
    client = chromadb.Client()
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    col = client.create_collection(name=col_name, metadata={"hnsw:space": "cosine"}, embedding_function=ef)
    ids, docs, metas = [], [], []
    for path in sorted(glob.glob("data/policies/*.txt")):
        fname = os.path.basename(path)
        content = open(path).read().strip()
        for idx, ch in enumerate(chunk_text(content, size=size, overlap=overlap)):
            ids.append(f"{fname}_{idx}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": idx})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col

col_400 = build_collection(400, 60, "policies_400")
print(f"\n=== TASK 4: RAG EVALUATION (chunks={col_400.count()}) ===")

def retrieve(col, query: str, k: int = 3):
    res = col.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
    out = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        out.append({"source": meta["source"], "similarity": 1.0 - dist, "text": doc})
    return out

eval_df = pd.read_csv("data/raw/policy_eval.csv").fillna("")

policy_words = {}
for path in sorted(glob.glob("data/policies/*.txt")):
    fname = os.path.basename(path)
    words = set(re.findall(r"[a-z]+", open(path).read().lower())) - mock_llm.STOP
    policy_words[fname] = words

kw_top1, hit3, hit1 = 0, 0, 0
ans_sims, unans_sims = [], []
for _, row in eval_df.iterrows():
    q_words = set(re.findall(r"[a-z]+", row["question"].lower())) - mock_llm.STOP
    best_kw_file = min(policy_words.keys(), key=lambda fn: (-len(q_words & policy_words[fn]), fn))
    hits = retrieve(col_400, row["question"], k=3)
    if row["expected_file"]:
        if best_kw_file == row["expected_file"]:
            kw_top1 += 1
        if any(h["source"] == row["expected_file"] for h in hits):
            hit3 += 1
        if hits[0]["source"] == row["expected_file"]:
            hit1 += 1
        ans_sims.append(hits[0]["similarity"])
    else:
        unans_sims.append(hits[0]["similarity"])

print(f"Answerable (12) -> Hit@3: {hit3}/12, Hit@1: {hit1}/12 | Keyword Top-1: {kw_top1}/12")
print(f"Answerable sims: min={min(ans_sims):.3f}, max={max(ans_sims):.3f}, mean={sum(ans_sims)/len(ans_sims):.3f}")
print(f"Unanswerable sims: {[round(s, 3) for s in unans_sims]}")

THRESHOLD = 0.32
def answer_question(col, question: str, threshold: float = THRESHOLD) -> str:
    hits = retrieve(col, question, k=3)
    if hits[0]["similarity"] < threshold:
        return "I don't have enough information to answer that."
    ctx = "\n\n".join([f"[{h['source']}]\n{h['text']}" for h in hits])
    sys_msg = "POLICY ASSISTANT. Answer the question using only the context below. If the context does not contain the answer, say you do not have enough information."
    usr_msg = f"CONTEXT:\n{ctx}\n\nQUESTION:\n{question}"
    return call_llm([{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}])

mock_llm.reset()
rag_rows = []
for _, row in eval_df.iterrows():
    hits = retrieve(col_400, row["question"], k=3)
    grounded = answer_question(col_400, row["question"])
    ungrounded = call_llm([
        {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
        {"role": "user", "content": row["question"]}
    ])
    rag_rows.append({
        "question": row["question"],
        "expected_file": row["expected_file"],
        "top1_source": hits[0]["source"],
        "top1_similarity": round(hits[0]["similarity"], 4),
        "hit_at_3": int(any(h["source"] == row["expected_file"] for h in hits)) if row["expected_file"] else 0,
        "grounded_answer": grounded,
        "ungrounded_answer": ungrounded
    })

rag_out = pd.DataFrame(rag_rows)
rag_out.to_csv("outputs/rag_eval.csv", index=False)

def fact_present(text: str, fact: str) -> bool:
    norm_t = re.sub(r"\s+", " ", text).strip()
    return fact in norm_t

ans_eval = eval_df[eval_df["expected_file"] != ""]
g_ans = [answer_question(col_400, q) for q in ans_eval["question"]]
print("400-chunk grounded answers containing fact:", sum(fact_present(a, f) for a, f in zip(g_ans, ans_eval["expected_fact"])), "/ 12")

col_200 = build_collection(200, 30, "policies_200")
h3_200, g_200_ok = 0, 0
for _, row in ans_eval.iterrows():
    hits = retrieve(col_200, row["question"], k=3)
    if any(fact_present(h["text"], row["expected_fact"]) for h in hits):
        h3_200 += 1
    ans200 = answer_question(col_200, row["question"])
    if fact_present(ans200, row["expected_fact"]):
        g_200_ok += 1
print(f"200-chunk (chunks={col_200.count()}) -> Fact in top-3: {h3_200}/12, Grounded answer has fact: {g_200_ok}/12")