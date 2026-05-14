from fastapi import FastAPI
from pydantic import BaseModel
from groq import Groq
import os
from dotenv import load_dotenv
import requests
import re
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

load_dotenv()

app = FastAPI()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

weather_api_key = os.getenv("WEATHER_API_KEY")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


class PromptRequest(BaseModel):
    prompt: str


# ---------------- WEATHER TOOL ----------------
def get_weather(city):
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={weather_api_key}&units=metric"

    response = requests.get(url)
    data = response.json()

    if "main" in data:
        return {
            "city": city,
            "temperature": data["main"]["temp"],
            "weather": data["weather"][0]["description"]
        }

    return {"error": "City not found"}


# ---------------- CALCULATOR TOOL ----------------
def calculate_expression(prompt):
    expression = re.sub(r'[^0-9+\-*/(). ]', '', prompt)

    try:
        result = eval(expression)
        return {"calculation_result": result}
    except:
        return {"error": "Invalid math expression"}


# ---------------- PDF RAG TOOL ----------------
def extract_pdf_text():
    pdf_path = "documents/resume.pdf"

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:
        text += page.extract_text()

    return text


def chunk_text(text, chunk_size=500):
    chunks = []

    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])

    return chunks


pdf_text = extract_pdf_text()
chunks = chunk_text(pdf_text)

embeddings = embedding_model.encode(chunks)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))


def search_pdf(question):
    query_embedding = embedding_model.encode([question])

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
                "content": "Answer only from provided PDF context."
            },
            {
                "role": "user",
                "content": f"""
Context:
{context}

Question:
{question}
"""
            }
        ]
    )

    return completion.choices[0].message.content


# ---------------- MAIN AGENT ----------------
@app.get("/")
def home():
    return {
        "message": "Multi Tool AI Agent Running"
    }


@app.post("/agent")
def agent(data: PromptRequest):
    try:
        prompt = data.prompt.lower()

        # Weather Tool
        if "weather" in prompt:
            city = prompt.split("in")[-1].strip()
            city = re.sub(r'[^a-zA-Z\s]', '', city)

            result = get_weather(city)

            return {
                "tool_used": "weather_api",
                "result": result
            }

        # Calculator Tool
        elif any(op in prompt for op in ["+", "-", "*", "/"]):
            result = calculate_expression(prompt)

            return {
                "tool_used": "calculator",
                "result": result
            }

        # PDF Tool
        elif "resume" in prompt or "skills" in prompt:
            result = search_pdf(data.prompt)

            return {
                "tool_used": "pdf_rag",
                "result": result
            }

        # Default LLM
        else:
            completion = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {
                        "role": "user",
                        "content": data.prompt
                    }
                ]
            )

            response = completion.choices[0].message.content

            return {
                "tool_used": "llm_only",
                "response": response
            }

    except Exception as e:
        return {
            "error": str(e)
        }