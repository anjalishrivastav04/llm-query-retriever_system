import faiss
import numpy as np
from openai import OpenAI

client = OpenAI()

# 🔹 Get embeddings from OpenAI
def get_embeddings(texts: list[str]) -> np.ndarray:
    response = client.embeddings.create(
        input=texts,
        model="text-embedding-3-small"
    )
    embeddings = [np.array(res.embedding, dtype=np.float32) for res in response.data]
    return np.vstack(embeddings)

# 🔹 Create a FAISS index from chunks
def create_faiss_index(chunks: list[str]):
    embeddings = get_embeddings(chunks)
    dim = embeddings.shape[1]
    
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    return index, embeddings
