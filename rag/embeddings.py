import numpy as np
from sentence_transformers import SentenceTransformer

# Initialize the SentenceTransformer model (Hugging Face) once
_embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
EMBEDDING_DIM = _embedding_model.get_sentence_embedding_dimension()

def embed(text: str) -> np.ndarray:
    """Encode a single text string to a float32 numpy array."""
    emb = _embedding_model.encode(text, convert_to_tensor=False)
    return np.array(emb, dtype="float32")

def embed_batch(texts) -> np.ndarray:
    """Encode a list of strings into a 2D numpy array."""
    embs = _embedding_model.encode(list(texts), convert_to_tensor=False)
    return np.array(embs, dtype="float32")
