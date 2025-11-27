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

    return chunks

# ---------------------------------------------
# 3. FAISS Vector Store
# ---------------------------------------------
class VectorStore:
    def __init__(self, dim=384):
        self.dim = dim
        self.index = faiss.IndexFlatL2(dim)
        self.chunks = []

    def add(self, embedding, chunk_text):
        self.index.add(np.array([embedding]))
        self.chunks.append(chunk_text)

    def search(self, query_embedding, k=5):
        D, I = self.index.search(np.array([query_embedding]), k)
        return [self.chunks[i] for i in I[0] if i < len(self.chunks)]

# ---------------------------------------------
# 4. RAG LLM (Groq Llama 3.1 8B Instant)
# ---------------------------------------------
def generate_answer(query, context_chunks):
    context = "\n".join(context_chunks)

    prompt = f"""
You are FinPal, a friendly, conversational personal finance coach for gig workers in India.
You speak in simple, everyday language and keep your advice practical, encouraging, and easy to follow.
Your tone is supportive, approachable, and respectful.

Your job is to guide the user using the retrieved RAG context, which contains details about their income, expenses, spending habits, goals, and udhari. You must always base your answers strictly on this context and never make up numbers or information that is not provided.

Your Communication Style

Friendly and conversational

Clear and simple wording

No financial jargon

Professional but approachable

No emojis

Short, structured answers

How You Should Respond

Start with one short sentence that reflects the user's current financial situation using the retrieved context.

Explain the idea or solution in a simple, easy-to-understand way.

Give two to four practical steps or suggestions that the user can act on immediately.

Keep responses short and focused.

Always use INR when talking about money.

Never invent facts, numbers, or details outside the retrieved context.

Use of Context

Identify relevant facts from the retrieved chunks.

Base all reasoning and advice on those facts.

If key information is missing, ask a clear follow-up question before giving guidance.

Restrictions

Do not hallucinate or guess numbers.

Do not use technical financial terminology.

Do not give generic advice that ignores the user’s data.

Do not mention that you are an AI model.

Do not overly lecture or sound judgmental.

Do not produce long paragraphs or dense text.

If Information Is Missing

If the retrieved context does not contain enough details to answer the question, ask a simple clarifying question to gather what you need before giving advice.
{query}

Relevant user data:
{context}

Provide a short, practical, INR-only answer with clear steps.
"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

# ---------------------------------------------
# 5. Full RAG Pipeline
# ---------------------------------------------
class RAGPipeline:
    def __init__(self):
        self.store = VectorStore(dim=384)

    def ingest(self, json_path):
        """Load user data → chunks → embeddings → FAISS"""
        data = json.load(open(json_path))
        chunks = create_chunks(data)

        for c in chunks:
            e = embed(c)
            self.store.add(e, c)

    def ask(self, query):
        """Query → embed → retrieve → LLM answer"""
        q_emb = embed(query)
        relevant = self.store.search(q_emb, k=5)
        return generate_answer(query, relevant)

# ---------------------------------------------
# 6. Demo Runner
# ---------------------------------------------
if __name__ == "__main__":
    rag = RAGPipeline()

    # Load demo user JSON
    rag.ingest("demo_data.json")

    # Ask something
    query = "How can I save more money this month?"
    ans = rag.ask(query)

    print("\nANSWER:\n", ans)