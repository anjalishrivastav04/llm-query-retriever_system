import pickle
import numpy as np
from InstructorEmbedding import INSTRUCTOR
from sklearn.metrics.pairwise import cosine_similarity

try:
    print("🔄 Loading model...")
    model = INSTRUCTOR('hkunlp/instructor-large')

    instruction = "Represent the query for retrieval:"
    
    print("📂 Loading saved embeddings...")
    with open("embeddings.pkl", "rb") as f:
        data = pickle.load(f)

    if not data or not isinstance(data, list):
        print("❌ embeddings.pkl is empty or malformed.")
        exit()

    print("✅ Embeddings loaded. Total chunks:", len(data))

    chunks = [item[0] for item in data]
    embeddings = np.array([item[1] for item in data])

    print("\n🔍 Enter your query:")
    query = input("> ").strip()

    if not query:
        print("❌ No query entered.")
        exit()

    print("🧠 Encoding query...")
    query_embedding = model.encode([[instruction, query]])

    print("🔗 Computing similarities...")
    similarities = cosine_similarity(query_embedding, embeddings)[0]

    top_indices = similarities.argsort()[::-1][:3]

    print("\n📌 Top Relevant Chunks:\n")
    for idx in top_indices:
        print(f"Score: {similarities[idx]:.4f}")
        print(chunks[idx])
        print("-" * 80)

except Exception as e:
    print(f"❌ An error occurred: {e}")
