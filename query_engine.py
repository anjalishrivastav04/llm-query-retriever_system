from embedding_utils import get_embeddings, create_faiss_index
from openai import OpenAI
from typing import List

client = OpenAI()

def split_text(text: str, chunk_size: int = 500) -> List[str]:
    """Splits text into smaller chunks for embedding and search."""
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

def answer_questions(full_text: str, questions: List[str]) -> List[str]:
    """Answers questions by embedding the question and searching the most relevant text chunk."""
    try:
        # Step 1: Split text into chunks
        chunks = split_text(full_text)

        # Step 2: Create FAISS index from chunk embeddings
        index, _ = create_faiss_index(chunks)

        answers = []

        # Step 3: Answer each question using relevant chunk + GPT-4
        for q in questions:
            q_embed = get_embeddings([q])  # shape: (1, 1536)
            D, I = index.search(q_embed, k=1)  # Top-1 chunk
            relevant_chunk = chunks[I[0][0]]

            # Step 4: Construct prompt and call LLM
            prompt = f"""You are a helpful assistant. Based on this policy text:
---
{relevant_chunk}
---
Answer this question: "{q}"
Only answer if confident. Keep the response short and relevant."""

            completion = client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}]
            )

            answer = completion.choices[0].message.content.strip()
            answers.append(answer)

        return answers

    except Exception as e:
        print("❌ Error in answer_questions():", str(e))
        raise
