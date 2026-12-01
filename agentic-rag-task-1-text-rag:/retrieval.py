
import chromadb

from embedding import embed_query


client = chromadb.PersistentClient(
    path="./chroma_db"
)


def retrieve(query, top_k=5, chunk_size=500):

    collection_name = f"rag_chunks_{chunk_size}"

    collection = client.get_collection(
        name=collection_name
    )

    # Step 1: Convert question into embedding
    query_vector = embed_query(query)

    # Step 2: Search vector database
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    # Step 3: Prepare results
    for i in range(len(results["ids"][0])):

        distance = results["distances"][0][i]

        # Chroma cosine distance -> cosine similarity
        similarity = 1 - distance

        retrieved_chunks.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "chunk_id": results["metadatas"][0][i]["chunk_id"],
            "chunk_size": results["metadatas"][0][i]["chunk_size"],
            "similarity_score": similarity
        })

    return retrieved_chunks


if __name__ == "__main__":

    question = "What is Python??"

    results = retrieve(question, top_k=5)

    for result in results:

        print("\nSOURCE:", result["source"])
        print("CHUNK:", result["chunk_id"])
        print("SIMILARITY:", round(
            result["similarity_score"], 4
        ))
        print("TEXT:", result["text"])
