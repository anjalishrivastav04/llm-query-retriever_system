import os
import requests
from tqdm import tqdm

MODEL_URL = "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-GGUF/resolve/main/tinyllama-1.1b-chat.q4_K_M.gguf"
MODEL_PATH = "models/tinyllama.gguf"

os.makedirs("models", exist_ok=True)

def download_model():
    response = requests.get(MODEL_URL, stream=True)
    total = int(response.headers.get('content-length', 0))
    with open(MODEL_PATH, 'wb') as file, tqdm(
        desc="Downloading TinyLLaMA",
        total=total,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            bar.update(size)

if not os.path.exists(MODEL_PATH):
    download_model()
else:
    print("✅ Model already downloaded.")
