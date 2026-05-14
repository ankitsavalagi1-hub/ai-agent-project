from fastapi import FastAPI
from pydantic import BaseModel
import psycopg2
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()


class PromptRequest(BaseModel):
    prompt: str


# Database connection
def get_db_connection():
    return psycopg2.connect(
        host=os.getenv("DB_HOST"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        port=os.getenv("DB_PORT")
    )


# Fetch all employees
def fetch_all_employees():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM employees")

    data = cursor.fetchall()

    cursor.close()
    conn.close()

    return data


# Fetch highest salary employee
def fetch_highest_salary():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM employees
        ORDER BY salary DESC
        LIMIT 1
    """)

    data = cursor.fetchone()

    cursor.close()
    conn.close()

    return data


@app.get("/")
def home():
    return {
        "message": "Database AI Agent Running"
    }


@app.post("/db-agent")
def db_agent(data: PromptRequest):
    try:
        prompt = data.prompt.lower()

        if "all employees" in prompt:
            result = fetch_all_employees()

            return {
                "tool_used": "database_fetch_all",
                "result": result
            }

        elif "highest salary" in prompt:
            result = fetch_highest_salary()

            return {
                "tool_used": "database_highest_salary",
                "result": result
            }

        else:
            return {
                "message": "No matching database action found"
            }

    except Exception as e:
        return {
            "error": str(e)
        }