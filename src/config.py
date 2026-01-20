import os

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

PDF_PATH = "data/sample.pdf"

TFIDF_PATH = "vectorstore/tfidf.pkl"
CHUNKS_PATH = "vectorstore/chunks.pkl"

GEMINI_MODEL = "models/gemini-1.0-pro"
