
import os

from dotenv import load_dotenv
from google import genai


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from .env")

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-embedding-2"
OUTPUT_DIMENSIONALITY = 768


def embed_document(text, source=""):
    prepared_text = (
        f"title: {source} | "
        f"text: {text}"
    )

    response = client.models.embed_content(
        model=MODEL_NAME,
        contents=prepared_text,
        config={
            "output_dimensionality": OUTPUT_DIMENSIONALITY
        }
    )

    return response.embeddings[0].values


def embed_query(query):
    prepared_query = (
        f"task: question answering | "
        f"query: {query}"
    )

    response = client.models.embed_content(
        model=MODEL_NAME,
        contents=prepared_query,
        config={
            "output_dimensionality": OUTPUT_DIMENSIONALITY
        }
    )

    return response.embeddings[0].values


if __name__ == "__main__":
    vector = embed_document(
        "Python is a programming language.",
        "python_notes.txt"
    )

    print("Embedding dimensions:", len(vector))
    print("First 5 values:", vector[:5])
