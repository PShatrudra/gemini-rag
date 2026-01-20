from sklearn.metrics.pairwise import cosine_similarity
from src.vector_db import load_object
from src.config import TFIDF_PATH, CHUNKS_PATH
import numpy as np

class Retriever:
    def __init__(self):
        self.vectorizer, self.matrix = load_object(TFIDF_PATH)
        self.chunks = load_object(CHUNKS_PATH)

    def retrieve(self, query, k=3):
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix)[0]
        top_indices = np.argsort(scores)[-k:][::-1]
        return [self.chunks[i] for i in top_indices]
