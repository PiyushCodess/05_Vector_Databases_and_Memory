from langchain.document_loaders import PyPDFLoader, CSVLoader, TextLoader
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings

pdf_loader = PyPDFLoader("sample.pdf")
csv_loader = CSVLoader("data.csv")
txt_loader = TextLoader("notes.txt")

docs = pdf_loader.load() + csv_loader.load() + txt_loader.load()

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.from_documents(docs, embeddings)

query = "What does the PDF talk about?"
results = db.similarity_search(query, k=2)
for res in results:
    print(res.page_content)
