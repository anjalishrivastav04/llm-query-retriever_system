print("🚀 TinyLlama is ready to answer your questions!\n")

from llama_cpp import Llama

llm = Llama(
    model_path="models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    n_ctx=512
)

while True:
    user_question = input("You: ")
    if user_question.lower() in ['exit', 'quit']:
        break

    prompt = f"""### Instruction:
You are an intelligent assistant. Answer the question helpfully.

### Question:
{user_question}

### Answer:"""

    output = llm(prompt, max_tokens=150, temperature=0.7, top_p=0.9)
    print("\n🧠 TinyLlama:", output['choices'][0]['text'].strip(), "\n")
