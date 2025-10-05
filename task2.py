import faiss
import numpy as np

emb_array = np.array(embeddings).astype('float32')

index = faiss.IndexFlatL2(emb_array.shape[1])
index.add(emb_array)

query = model.encode(["AI automation is powerful."]).astype('float32')
distances, indices = index.search(query, k=2)

print("Closest matches:", indices)
print("Distances:", distances)
