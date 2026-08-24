from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Read documents
with open("data/documents.txt", "r", encoding="utf-8") as f:
    documents = [line.strip() for line in f if line.strip()]

# Generate embeddings
embeddings = model.encode(documents)  #each sentence becomes a 384-dimensional vector

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)  #creating en empty index using the Euclidean Distance

# Add embeddings
index.add(np.array(embeddings).astype("float32"))

# Save index
faiss.write_index(index, "indexes/index.faiss")

# Save original documents
with open("indexes/documents.pkl", "wb") as f:
    pickle.dump(documents, f)

print("✅ Index built successfully!")