import faiss
import pickle
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load FAISS index
index = faiss.read_index("indexes/index.faiss")

# Load original documents
with open("indexes/documents.pkl", "rb") as f:
    documents = pickle.load(f)


def semantic_search(query, top_k=3):
    query_embedding = model.encode([query])

    distances, indices = index.search(query_embedding, top_k)

    results = []

    for idx in indices[0]:
        results.append(documents[idx])

    return results


if __name__ == "__main__":
    while True:
        query = input("\nSearch: ")

        if query.lower() == "exit":
            break

        results = semantic_search(query)

        print("\nTop Results:\n")

        for i, result in enumerate(results, 1):
            print(f"{i}. {result}")