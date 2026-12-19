import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.rag import RAGEngine

logger = logging.getLogger(__name__)


# Load RAG engine once during server startup
@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading RAG engine...")

    app.state.rag_engine = RAGEngine()

    print("RAG engine ready!")

    yield


# Initialize FastAPI
app = FastAPI(
    title="Spotify Tech Stack RAG API",
    description="PDF-based question answering using LangChain",
    version="1.0.0",
    lifespan=lifespan
)


# Request model
class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )


# Response models
class Source(BaseModel):

    page: int
    content: str


class QuestionResponse(BaseModel):

    question: str
    answer: str
    sources: list[Source]


# Root endpoint
@app.get("/")
def home():

    return {
        "message": "Spotify Tech Stack RAG API",
        "status": "running"
    }


# Health check endpoint
@app.get("/health")
def health():

    return {
        "status": "healthy",
        "vector_database": "FAISS",
        "rag_framework": "LangChain"
    }


# Question answering endpoint
@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        result = app.state.rag_engine.ask(question)

        return result

    except Exception:

        logger.exception("RAG request failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to generate an answer. Check backend logs."
        )
