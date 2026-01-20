from src.retriever import Retriever
from src.gemini_llm import generate_answer

class RAGPipeline:
    def __init__(self):
        self.retriever = Retriever()

    def ask(self, question):
        docs = self.retriever.retrieve(question)
        context = "\n\n".join(docs)
        return generate_answer(context, question)
