import pickle

with open("embeddings.pkl", "rb") as f:
    data = pickle.load(f)

print(f"✅ Total chunks loaded: {len(data)}")
print(f"📄 Sample chunk: {data[0][0][:200]}...")
