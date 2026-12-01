
# Agentic RAG Task 1 - Text RAG

## Project Overview

This project implements an end-to-end
Retrieval Augmented Generation pipeline
using text-based documents.

## Technologies

- Python
- Gemini Embedding 2
- ChromaDB
- Google Gemini LLM
- Cosine Similarity

## Dataset

1. python_notes.txt
2. machine_learning.txt
3. rag_notes.txt

## Architecture

Documents
   |
Data Cleaning
   |
Chunking
   |
Gemini Embedding 2
   |
ChromaDB
   |
Query Embedding
   |
Similarity Search
   |
Retrieved Context
   |
Gemini LLM
   |
Final Answer

## Experiments

Chunk Size 1: 500 characters
Chunk Size 2: 1000 characters

Overlap: 100 characters

Embedding Dimensions: 768

Top K: 5

## Evaluation

Tested 16 questions, including:

- Direct questions
- Conceptual questions
- Cross-document questions
- Out-of-dataset questions

## Results

Add actual experiment results here.

## How to Run

1. Install requirements.
2. Configure GEMINI_API_KEY.
3. Add documents to data/.
4. Run python ingest.py.
5. Run python embedding.py.
6. Run python vector_store.py.
7. Run python test_queries.py.

## Conclusion

Compare both chunk sizes using
retrieval relevance, context completeness
and source accuracy.
