from langchain.document_loaders import TextLoader
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings

loader = TextLoader("sample.txt")
docs = loader.load()

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.from_documents(docs, embeddings)

retriever = db.as_retriever()
results = retriever.get_relevant_documents("Summarize AI applications")
for r in results:
    print(r.page_content)
