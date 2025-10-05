from transformers import pipeline

query_text = "How is AI used in automation?"
query_emb = model.encode([query_text]).astype('float32')
D, I = index.search(query_emb, k=1)
retrieved_context = texts[I[0][0]]

generator = pipeline("text-generation", model="gpt2")
prompt = f"Question: {query_text}\nContext: {retrieved_context}\nAnswer:"
response = generator(prompt, max_length=50, do_sample=True)

print(response[0]['generated_text'])
