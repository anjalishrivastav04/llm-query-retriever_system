import os
import pickle
from InstructorEmbedding import INSTRUCTOR
from PyPDF2 import PdfReader
import numpy as np

# Load the model
model = INSTRUCTOR("hkunlp/instructor-large")

# Load text from PDF
def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return text

# Split text into chunks
def chunk_text(text, chunk_size=500):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

# Path to your legal document (PDF)
pdf_path = "sample_bajaj.pdf"  # <-- Change this to your actual file name

# 1. Extract and chunk
print("📄 Reading and chunking document...")
full_text = extract_text_from_pdf(pdf_path)
chunks = chunk_text(full_text)

# 2. Embed
print("🧠 Generating embeddings...")
embeddings = model.encode([["Represent the legal meaning of this clause", chunk] for chunk in chunks])

# 3. Save to embeddings.pkl
with open("output/embeddings.pkl", "rb") as f:
    pickle.dump(list(zip(chunks, embeddings)), f)
with open("output/chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

print("✅ embeddings.pkl generated and saved.")
