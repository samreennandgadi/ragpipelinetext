
from retrieval import retrieve


TEST_QUESTIONS = [
    {
        "question": "What is Python?",
        "category": "Direct"
    },
    {
        "question": "What are Python data types?",
        "category": "Direct"
    },
    {
        "question": "What is supervised learning?",
        "category": "Direct"
    },
    {
        "question": "What is unsupervised learning?",
        "category": "Direct"
    },
    {
        "question": "What is RAG?",
        "category": "Direct"
    },
    {
        "question": "What is an embedding?",
        "category": "Direct"
    },
    {
        "question": "Why is chunking required in RAG?",
        "category": "Conceptual"
    },
    {
        "question": "Why are embeddings useful for semantic search?",
        "category": "Conceptual"
    },
    {
        "question": "Explain the difference between a list and tuple.",
        "category": "Conceptual"
    },
    {
        "question": "What is the difference between classification and regression?",
        "category": "Conceptual"
    },
    {
        "question": "How do embeddings and vector databases work together in RAG?",
        "category": "Cross-document"
    },
    {
        "question": "How can Python functions help organize a RAG application?",
        "category": "Cross-document"
    },
    {
        "question": "How can machine learning and RAG work together in an AI application?",
        "category": "Cross-document"
    },
    {
        "question": "Who invented the Java programming language?",
        "category": "Out-of-dataset"
    },
    {
        "question": "What is the capital of Japan?",
        "category": "Out-of-dataset"
    },
    {
        "question": "What is the latest price of an iPhone?",
        "category": "Out-of-dataset"
    }
]


def run_tests(chunk_size):

    print("\n" + "=" * 70)
    print("TESTING CHUNK SIZE:", chunk_size)
    print("=" * 70)

    for index, item in enumerate(TEST_QUESTIONS, start=1):

        question = item["question"]

        print(f"\n\nTEST {index}: {question}")
        print("CATEGORY:", item["category"])

        results = retrieve(
            question,
            top_k=5,
            chunk_size=chunk_size
        )

        for rank, result in enumerate(results, start=1):

            print(f"\nRetrieved Result {rank}")
            print("Source:", result["source"])
            print("Chunk ID:", result["chunk_id"])
            print(
                "Similarity:",
                round(result["similarity_score"], 4)
            )
            print("Retrieved Text:", result["text"])


if __name__ == "__main__":

    run_tests(500)
    run_tests(1000)
