from fastapi import FastAPI
from pydantic import BaseModel
from groq import Groq
import os
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

load_dotenv()

app = FastAPI()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

class PromptRequest(BaseModel):
    prompt: str


# Extract PDF text
def extract_pdf_text():
    pdf_path = "documents/resume.pdf"

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:
        text += page.extract_text()

    return text


# Split into chunks
def chunk_text(text, chunk_size=500):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks


# Create vector DB
pdf_text = extract_pdf_text()
chunks = chunk_text(pdf_text)

embeddings = embedding_model.encode(chunks)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))


@app.get("/")
def home():
    return {
        "message": "Vector RAG Running"
    }


@app.post("/ask-pdf")
def ask_pdf(data: PromptRequest):
    try:
        query_embedding = embedding_model.encode([data.prompt])

        distances, indices = index.search(
            np.array(query_embedding),
            k=2
        )

        relevant_chunks = []

        for i in indices[0]:
            relevant_chunks.append(chunks[i])

        context = "\n".join(relevant_chunks)

        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": "Answer only from provided context."
                },
                {
                    "role": "user",
                    "content": f"""
Context:
{context}

Question:
{data.prompt}
"""
                }
            ]
        )

        response = completion.choices[0].message.content

        return {
            "response": response,
            "retrieved_chunks": relevant_chunks
        }

    except Exception as e:
        return {
            "error": str(e)
        }