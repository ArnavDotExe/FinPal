import faiss
import numpy as np

class VectorStore:
    def __init__(self, dim: int):
        self.dim = int(dim)
        self.index = faiss.IndexFlatL2(self.dim)
        self.chunks = []

    def add(self, embedding, chunk_text: str):
        arr = np.asarray(embedding, dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != self.dim:
            raise ValueError(f"Embedding dimensionality {arr.shape[1]} does not match index dim {self.dim}")
        self.index.add(arr)
        self.chunks.append(chunk_text)

    def search(self, query_embedding, k: int = 5):
        q = np.asarray(query_embedding, dtype="float32")
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[1] != self.dim:
            raise ValueError(f"Query embedding dimensionality {q.shape[1]} does not match index dim {self.dim}")
        D, I = self.index.search(q, k)
        return [self.chunks[i] for i in I[0] if i < len(self.chunks)]
