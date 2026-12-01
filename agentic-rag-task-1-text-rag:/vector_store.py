
import chromadb

from ingest import prepare_chunks
from embedding import embed_document


DB_PATH = "./chroma_db"

client = chromadb.PersistentClient(path=DB_PATH)


def build_vector_store(chunk_size):
    collection_name = f"rag_chunks_{chunk_size}"

    # Rebuild the collection for a clean experiment.
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    chunks = prepare_chunks(
        chunk_size=chunk_size,
        overlap=100
    )

    ids = []
    texts = []
    embeddings = []
    metadatas = []

    for index, item in enumerate(chunks):
        text = item["text"]
        metadata = item["metadata"]

        vector = embed_document(
            text,
            source=metadata["source"]
        )

        ids.append(f"{chunk_size}_{index}")
        texts.append(text)
        embeddings.append(vector)
        metadatas.append(metadata)

        print(
            f"Embedded {index + 1}/{len(chunks)} "
            f"for chunk size {chunk_size}"
        )

    # Insert in batches.
    batch_size = 50

    for start in range(0, len(ids), batch_size):
        end = start + batch_size

        collection.add(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end]
        )

    print("\nVector database created:", collection_name)
    print("Total records:", collection.count())


if __name__ == "__main__":
    build_vector_store(500)
    build_vector_store(1000)
