# 🧠 Legal Clause Intelligence System

A smart legal clause query system powered by **LLM embeddings and semantic search**, built for HackRx. The system allows users to upload legal documents (PDFs), extract clauses, classify them (e.g., Termination, Confidentiality), and query them using natural language — receiving an explainable JSON response.

---

## 🔍 Features

- ✅ Extracts text from uploaded PDF legal documents
- ✂️ Chunks and embeds text using `InstructorEmbedding`
- 🧠 Classifies chunks into clause types:
  - Confidentiality
  - Governing Law
  - Term
  - Termination
  - Payment Terms
  - Liability
  - Dispute Resolution
- 🔎 Accepts user queries like _"What happens if payment is delayed?"_
- 🧾 Returns **explainable JSON** with:
  - Matched clause type
  - Relevant text snippet
  - Cosine similarity score

---

## ⚙️ Installation & Setup

### 1. Clone the repo

```bash
git clone https://github.com/yourusername/hackrx-llm-query-system.git
cd hackrx-llm-query-system
2. Create virtual environment
bash
Copy
Edit
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
3. Install dependencies
bash
Copy
Edit
pip install -r requirements.txt
📄 Usage
Step 1: Chunk and Embed the PDF
Ensure your legal document is named sample_bajaj.pdf (or update the path in chunk_embed.py).

bash
Copy
Edit
python chunk_embed.py
This will generate:

output/chunks.pkl

output/embeddings.pkl

Step 2: Run the Query System
bash
Copy
Edit
python classify_clauses.py
You’ll be prompted with:

markdown
Copy
Edit
🔍 Enter your query:
> What does accident mean here?
The system returns a JSON like:

json
Copy
Edit
{
  "query": "What does accident mean here?",
  "top_matches": [
    {
      "clause_type": "Liability",
      "chunk_index": 7,
      "similarity_score": 0.83,
      "text_snippet": "In case of an accident, the liability of each party..."
    },
    ...
  ]
}
🗂 Project Structure
bash
Copy
Edit
.
├── sample_bajaj.pdf          # Sample legal contract (PDF)
├── chunk_embed.py            # For chunking + embedding
├── classify_clauses.py       # Query + clause matching
├── utils.py                  # Text extraction, chunking, embedding helpers
├── output/
│   ├── chunks.pkl
│   └── embeddings.pkl
├── requirements.txt
└── README.md
🏁 Future Improvements
UI for uploading and querying documents

Clause boundary detection for more precise classification

Support for DOCX and email parsing

🤖 Model Used
InstructorEmbedding (hkunlp/instructor-large)

Cosine Similarity for semantic retrieval

Sklearn + SentenceTransformers

👨‍💻 Team
Anjali Shrivastav
Kanishka Saxena
Dharmpreet

Built for HackRx 2025 🏆