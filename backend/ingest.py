import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

PDF_PATH = BASE_DIR / "data" / "spotify_web_app_architecture.pdf"
VECTOR_DB_PATH = BASE_DIR / "vector_store"


def ingest_pdf():

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OpenAI API key is missing.")

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    # Step 1: Load PDF
    print("Loading PDF...")

    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    print(f"Total pages: {len(documents)}")

    # Step 2: Split text into chunks
    print("Splitting documents...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    # Step 3: Initialize embedding model
    print("Generating embeddings...")

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    # Step 4: Create FAISS vector database
    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    # Step 5: Save vector database locally
    vector_store.save_local(str(VECTOR_DB_PATH))

    print("FAISS vector database created successfully!")
    print(f"Saved at: {VECTOR_DB_PATH}")


if __name__ == "__main__":
    ingest_pdf()
