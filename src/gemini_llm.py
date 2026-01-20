import google.generativeai as genai
import os

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def get_working_model():
    for model in genai.list_models():
        if "generateContent" in model.supported_generation_methods:
            return model.name
    raise RuntimeError("No Gemini model available for generateContent")

MODEL_NAME = get_working_model()
model = genai.GenerativeModel(MODEL_NAME)

def generate_answer(context, question):
    prompt = f"""
You are a helpful assistant.
Answer ONLY using the context below.
If the answer is not present, say "I don't know".

Context:
{context}

Question:
{question}
"""
    response = model.generate_content(prompt)
    return response.text
