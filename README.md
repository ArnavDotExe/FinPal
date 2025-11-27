FinPal modularized

Modules:
- `embeddings.py` - Hugging Face SentenceTransformer wrapper
- `vectorstore.py` - FAISS index wrapper
- `chunks.py` - create_chunks helper
- `rag.py` - RAGPipeline and generate_answer using Groq
- `app.py` - Streamlit app (imports RAGPipeline)

Run:
1. Install deps: `pip install -r requirements.txt` (or individually `sentence-transformers faiss-cpu groq streamlit python-dotenv`)
2. Ensure `.env` contains `GROQ_API_KEY`.
3. `streamlit run app.py`
