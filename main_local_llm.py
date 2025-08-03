from llama_cpp import Llama

llm = Llama(model_path="models/tinyllama.gguf")

print("💬 Ask a question (or type 'exit' to quit):")
while True:
    question = input("You: ")
    if question.lower() == "exit":
        break

    output = llm(
        question,
        max_tokens=200,
        stop=["</s>"]
    )

    print("🧠 LLaMA:", output["choices"][0]["text"].strip())
