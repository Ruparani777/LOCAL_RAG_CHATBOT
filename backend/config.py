from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # Ollama config
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2"
    OLLAMA_EMBED_MODEL: str = "nomic-embed-text"

    # ChromaDB config
    CHROMA_HOST: str = "chromadb"
    CHROMA_PORT: int = 8000
    CHROMA_COLLECTION: str = "db_rag_index"

    # Embedding model (local sentence-transformers fallback)
    EMBED_MODEL: str = "all-MiniLM-L6-v2"

    # Backend
    HOST: str = "0.0.0.0"
    PORT: int = 8080
    DEBUG: bool = True

    # Indexing
    MAX_ROWS_PER_TABLE: int = 500      # rows to sample per table for indexing
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 100

    class Config:
        env_file = ".env"


settings = Settings()
