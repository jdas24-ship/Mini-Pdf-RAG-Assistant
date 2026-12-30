# PDF RAG Application using FastAPI

## About Project
A simple Retrieval Augmented Generation (RAG)
application that answers questions from PDF documents.

## Technologies Used
- Python
- FastAPI
- LangChain
- HuggingFace Embeddings
- Google Gemini AI
- PyPDFLoader
- InMemoryVectorStore

## RAG Pipeline
1. Load PDF document.
2. Split text into chunks.
3. Generate embeddings.
4. Store embeddings in vector database.
5. Retrieve relevant chunks.
6. Generate answers using Gemini AI.

## Run Project

Install dependencies:

pip install -r requirements.txt

Run FastAPI:

uvicorn main:app --reload

Open API documentation:

http://127.0.0.1:8000/docs