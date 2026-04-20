from src.embedder import embed_query
from src.vector_store import FAISSStore
from utils.config import TOP_K


def retrieve_relevant_chunks(query: str, store: FAISSStore, top_k: int = TOP_K) -> list[str]:
    query_embedding = embed_query(query)
    results = store.search(query_embedding, top_k=top_k)
    return [chunk for chunk, _ in results]
