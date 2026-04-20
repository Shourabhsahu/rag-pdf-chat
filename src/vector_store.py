import faiss
import numpy as np


class FAISSStore:
    def __init__(self):
        self.index: faiss.IndexFlatL2 | None = None
        self.chunks: list[str] = []

    def build(self, embeddings: np.ndarray, chunks: list[str]) -> None:
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        self.chunks = chunks

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        if self.index is None:
            raise RuntimeError("Vector store not initialized. Upload a PDF first.")
        distances, indices = self.index.search(query_embedding, top_k)
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(distances[0][i])))
        return results

    @property
    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0
