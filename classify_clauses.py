# classify_clauses.py

import pickle
import numpy as np
from InstructorEmbedding import INSTRUCTOR
from sklearn.metrics.pairwise import cosine_similarity

# Clause types with short instructions
clause_types = {
    "Confidentiality": "Represent the meaning of a confidentiality clause",
    "Governing Law": "Represent the meaning of a governing law clause",
    "Term": "Represent the meaning of a contract duration clause",
    "Termination": "Represent the meaning of a termination clause",
    "Payment Terms": "Represent the meaning of a payment terms clause",
    "Liability": "Represent the meaning of a liability clause",
    "Dispute Resolution": "Represent the meaning of a dispute resolution clause"
}

# Load model
model = INSTRUCTOR("hkunlp/instructor-large")

# Load embeddings
with open("embeddings.pkl", "rb") as f:
    data = pickle.load(f)

chunks = [item[0] for item in data]
embeddings = np.array([item[1] for item in data])

# Generate clause embeddings
print("🧠 Generating clause type embeddings...")
clause_embeddings = {
    label: model.encode([[instruction, ""]])
    for label, instruction in clause_types.items()
}

# Classify each chunk
print("\n📌 Classifying chunks...\n")
for i, chunk_vec in enumerate(embeddings):
    chunk = chunks[i]
    scores = {
        label: cosine_similarity([chunk_vec], clause_embeddings[label])[0][0]
        for label in clause_types
    }
    best_label = max(scores, key=scores.get)
    best_score = scores[best_label]

    if best_score > 0.3:
        print(f"🧩 Chunk {i+1}:")
        print(f"🔖 Classified as: {best_label} (Score: {best_score:.4f})")
        print(chunks[i].strip()[:500])
        print("-" * 80)
