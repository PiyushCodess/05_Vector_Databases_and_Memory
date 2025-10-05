from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

texts = ["AI is transforming industries.", "Cats love milk.", "AI helps automate tasks."]

embeddings = model.encode(texts)

print("Embedding shape:", embeddings.shape)
print("First embedding:", embeddings[0][:10])
