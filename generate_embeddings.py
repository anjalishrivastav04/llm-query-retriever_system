from InstructorEmbedding import INSTRUCTOR
from sentence_transformers.util import cos_sim
import pickle
import os
from extract_text import extract_text_from_pdf, chunk_text

# Load and chunk PDF text
pdf_path = "legal_agreement.pdf"
text = extract_text_from_pdf(pdf_path)
chunks = chunk_text(text)

# Load InstructorEmbedding model
model = INSTRUCTOR('hkunlp/instructor-xl')

# Prepare instruction-prompted inputs
instruction = "Represent the legal document chunk for semantic search"
inputs = [[instruction, chunk] for chunk in chunks]

# Generate embeddings
embeddings = model.encode(inputs)

# Save embeddings and chunks to file
with open("embeddings.pkl", "wb") as f:
    pickle.dump(list(zip(chunks, embeddings)), f)

print(f"✅ Saved {len(chunks)} embeddings to embeddings.pkl")
