import pickle
import numpy as np
from InstructorEmbedding import INSTRUCTOR
from sklearn.metrics.pairwise import cosine_similarity
import json

# Load model
model = INSTRUCTOR("hkunlp/instructor-large")

# Clause instructions
clause_types = {
    "Confidentiality": "Represent the meaning of a confidentiality clause",
    "Governing Law": "Represent the meaning of a governing law clause",
    "Term": "Represent the meaning of a contract duration clause",
    "Termination": "Represent the meaning of a termination clause",
    "Payment Terms": "Represent the meaning of a payment terms clause",
    "Liability": "Represent the meaning of a liability clause",
    "Dispute Resolution": "Represent the meaning of a dispute resolution clause"
}

# Load saved chunk embeddings
with open("embeddings.pkl", "rb") as f:
    data = pickle.load(f)

chunks = [item[0] for item in data]
embeddings = np.array([item[1] for item in data])

# Classify each chunk
clause_embeddings = {
    label: model.encode([[instruction, ""]])
    for label, instruction in clause_types.items()
}

chunk_clause_labels = []
for i, chunk_vec in enumerate(embeddings):
    scores = {
        label: cosine_similarity([chunk_vec], clause_embeddings[label])[0][0]
        for label in clause_types
    }
    best_label = max(scores, key=scores.get)
    best_score = scores[best_label]
    chunk_clause_labels.append(best_label if best_score > 0.3 else "Unknown")

# Run query loop
while True:
    query = input("🔍 Enter your query:\n> ")
    if query.lower() in {"exit", "quit"}:
        break

    print("🧠 Encoding query...")
    query_vec = model.encode([["Represent the legal intent of this query", query]])

    print("🔗 Computing similarities...")
    scores = cosine_similarity(query_vec, embeddings)[0]
    top_k = scores.argsort()[-3:][::-1]

    results = []
    for idx in top_k:
        result = {
            "clause_type": chunk_clause_labels[idx],
            "chunk_index": int(idx),
            "similarity_score": float(scores[idx]),
            "text_snippet": chunks[idx].strip()[:400]
        }
        results.append(result)

    response = {
        "query": query,
        "top_matches": results
    }

    print("\n📦 JSON Response:\n")
    print(json.dumps(response, indent=2))
    print("-" * 80)
