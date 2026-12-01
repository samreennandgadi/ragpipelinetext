
import os

from dotenv import load_dotenv
from google import genai

from retrieval import retrieve


load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

LLM_MODEL = "gemini-3.8-flash"


def generate_answer(question, chunk_size=500):

    results = retrieve(
        question,
        top_k=5,
        chunk_size=chunk_size
    )

    if not results:
        return "No relevant information was retrieved."

    context = "\n\n".join(
        result["text"] for result in results
    )

    prompt = f"""
You are a document-based question answering assistant.

Answer only using the provided context.

If the context does not contain the answer,
clearly say that the information is not available
in the provided documents.

Do not invent facts.

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt
    )

    return {
        "answer": response.text,
        "sources": [
            {
                "source": result["source"],
                "chunk_id": result["chunk_id"],
                "similarity": result["similarity_score"]
            }
            for result in results
        ]
    }


if __name__ == "__main__":

    question = "What is supervised learning?"

    result = generate_answer(question)

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")
    for source in result["sources"]:
        print(source)
