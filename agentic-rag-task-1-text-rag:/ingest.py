
from pathlib import Path
import re


DATA_DIR = Path("data")


def load_documents():
    documents = []

    for file_path in DATA_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")

        documents.append({
            "text": text,
            "source": file_path.name,
            "type": "text"
        })

    if len(documents) < 3:
        raise ValueError("At least 3 text documents are required.")

    return documents


def clean_text(text):
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()


def chunk_text(text, chunk_size=500, overlap=100):
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Prefer ending at a word boundary.
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def prepare_chunks(chunk_size=500, overlap=100):
    documents = load_documents()
    all_chunks = []

    for document in documents:
        cleaned = clean_text(document["text"])

        chunks = chunk_text(
            cleaned,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "metadata": {
                    "source": document["source"],
                    "type": document["type"],
                    "chunk_id": index,
                    "chunk_size": chunk_size
                }
            })

    return all_chunks


if __name__ == "__main__":
    chunks = prepare_chunks(500)

    print("Total chunks:", len(chunks))

    for chunk in chunks[:3]:
        print("\nSOURCE:", chunk["metadata"]["source"])
        print("METADATA:", chunk["metadata"])
        print("TEXT:", chunk["text"])
