import os
from sklearn.feature_extraction.text import TfidfVectorizer

from src.document_loader import load_pdf, chunk_text
from src.vector_db import save_object
from src.config import PDF_PATH, TFIDF_PATH, CHUNKS_PATH
from src.rag_pipeline import RAGPipeline

# Build vector DB (run once)
if not os.path.exists(TFIDF_PATH):
    print("Building TF-IDF vector store...")

    text = load_pdf(PDF_PATH)
    chunks = chunk_text(text)

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(chunks)

    save_object((vectorizer, matrix), TFIDF_PATH)
    save_object(chunks, CHUNKS_PATH)

    print("Vector store created.")

# Run RAG
rag = RAGPipeline()

while True:
    q = input("\nAsk a question (or exit): ")
    if q.lower() == "exit":
        break
    print("\nAnswer:", rag.ask(q))
