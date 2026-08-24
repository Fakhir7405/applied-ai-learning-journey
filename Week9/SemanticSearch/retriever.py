import faiss
import pickle
import streamlit as st
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"


@st.cache_resource
def load_model():
    return SentenceTransformer(
        MODEL_NAME,
        backend="torch",
        device="cpu"
    )


index = faiss.read_index(
    "indexes/index.faiss"
)

with open(
    "indexes/documents.pkl",
    "rb"
) as f:
    documents = pickle.load(f)


def retrieve(query, top_k=3):

    model = load_model()

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for distance, index_id in zip(
        distances[0],
        indices[0]
    ):

        if index_id == -1:
            continue

        results.append({
            "text": documents[index_id],
            "score": float(distance)
        })

    return results