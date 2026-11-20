"""Tool embeddings, tool-tool similarity matrices, and neighbor rankings."""

import numpy as np
from sentence_transformers import SentenceTransformer

MODELS = {
    "bge": "BAAI/bge-small-en-v1.5",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
}

# bge's instruction for retrieval queries; tool texts (the passages) get no prefix
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def tool_texts(tools):
    return [f"{name}: {desc}" for name, desc in tools.items()]


def query_texts(queries):
    return [BGE_QUERY_INSTRUCTION + q for q in queries]


def embed(texts, model_name):
    """Normalized embeddings, one row per text."""
    model = SentenceTransformer(model_name)
    return np.asarray(model.encode(texts, normalize_embeddings=True, convert_to_numpy=True))


def similarity_matrix(tools, model_name):
    """Cosine similarity between every pair of tools, indexed by tool index."""
    emb = embed(tool_texts(tools), model_name)
    return (emb @ emb.T).astype(np.float32)


def rank_neighbors(names, sim):
    """For each tool, the other tools ranked by similarity (ties broken by index)."""
    neighbors = {}
    for i, name in enumerate(names):
        order = np.argsort(-sim[i], kind="stable")
        neighbors[name] = [names[j] for j in order if j != i]
    return neighbors
