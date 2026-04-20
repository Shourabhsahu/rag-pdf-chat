import numpy as np
from sentence_transformers import SentenceTransformer
from utils.config import EMBEDDING_MODEL

_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    model = get_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.astype("float32")


def embed_query(query: str) -> np.ndarray:
    model = get_model()
    embedding = model.encode([query], show_progress_bar=False, convert_to_numpy=True)
    return embedding.astype("float32")
