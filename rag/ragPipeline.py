import json
import faiss
import numpy as np
import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

# ---------------------------------------------
# Load API keys
# ---------------------------------------------
load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# ---------------------------------------------
# 1. Embedding Function
# ---------------------------------------------
def embed(text: str):
    embedding = embedding_model.encode(text, convert_to_tensor=False)
    return np.array(embedding, dtype="float32")

# ---------------------------------------------
# 2. Chunk Generation
# ---------------------------------------------
def create_chunks(data):
    chunks = []
    p = data["user_profile"]
    s = data["summaries"]

    # Profile
    chunks.append(
        f"{p['name']} earns in an {p['daily_income_pattern']} pattern using {p['currency']}."
    )

    # Summary
    chunks.append(
        f"This month, {p['name']} earned ₹{s['this_month_income_total']} and spent ₹{s['this_month_expense_total']}. Budget usage is {s['budget_used_percent']}%."
    )

    # Expenses
    for exp in data["recent_expenses"]:
        chunks.append(
            f"{p['name']} spent ₹{exp['amount']} on {exp['category']} ({exp['note']})."
        )

    # Income
    for inc in data["recent_income"]:
        chunks.append(
            f"{p['name']} earned ₹{inc['amount']} from {inc['source']}."
        )

    # Goals
    for g in data["goals"]:
        chunks.append(
            f"Goal '{g['goalName']}': target ₹{g['targetAmount']}, saved ₹{g['savedTillNow']}, deadline {g['deadline']}."
        )

    # Udhari
    for u in data["udhari"]:
        chunks.append(
            f"{p['name']} has {u['type']} ₹{u['amount']} with {u['person']} ({u['status']})."
        )

    from rag import RAGPipeline

    __all__ = ["RAGPipeline"]