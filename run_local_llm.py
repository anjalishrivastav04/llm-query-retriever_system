from llama_cpp import Llama

print("🚀 Loading model...")
llm = Llama(
    model_path="models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    n_ctx=2048,
    n_threads=4
)
print("✅ Model loaded!")

print("💬 Sending prompt to LLM...")
output = llm("Q: What is machine learning?\nA:", max_tokens=100)

print("🧠 Model replied:")
print(output["choices"][0]["text"])
