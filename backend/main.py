"""
Local RAG Chatbot — FastAPI Backend
All local, no cloud dependencies.
"""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import settings
from database.connector import db_connector
from database.indexer import DatabaseIndexer
from rag.vector_store import vector_store
from rag.pipeline import RAGPipeline
from llm.ollama_client import ollama_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ── Startup / Shutdown ──────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Local RAG Chatbot backend...")
    # Initialize vector store (loads embedding model)
    try:
        vector_store.initialize()
        logger.info("Vector store initialized")
    except Exception as e:
        logger.error(f"Vector store init error: {e}")

    # Check Ollama availability
    available = await ollama_client.is_available()
    if available:
        models = await ollama_client.list_models()
        logger.info(f"Ollama available. Models: {models}")
        if not models:
            logger.info(f"Pulling default model: {settings.OLLAMA_MODEL}")
            await ollama_client.pull_model(settings.OLLAMA_MODEL)
    else:
        logger.warning("Ollama not available at startup — will retry on first request")

    yield
    # Cleanup
    db_connector.disconnect()
    logger.info("Backend shutdown complete")


# ── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Local RAG Database Chatbot",
    description="Fully local RAG + LLM system for database querying",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic Models ─────────────────────────────────────────────────────────

class ConnectRequest(BaseModel):
    connection_string: str
    auto_index: bool = True

class ChatRequest(BaseModel):
    question: str
    conversation_history: Optional[List[Dict[str, str]]] = []

class IndexRequest(BaseModel):
    max_rows_per_table: int = 500

class QueryRequest(BaseModel):
    sql: str

# ── Helper ──────────────────────────────────────────────────────────────────

def get_pipeline() -> RAGPipeline:
    return RAGPipeline(
        connector=db_connector,
        vector_store=vector_store,
        llm=ollama_client,
    )

# ── Routes ──────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """System health check."""
    ollama_ok = await ollama_client.is_available()
    models = await ollama_client.list_models() if ollama_ok else []
    return {
        "status": "ok",
        "ollama": {
            "available": ollama_ok,
            "models": models,
            "active_model": settings.OLLAMA_MODEL,
        },
        "vector_store": {
            "ready": vector_store.is_ready,
            "chunks": vector_store.count() if vector_store.is_ready else 0,
        },
        "database": {
            "connected": db_connector.is_connected(),
            "type": db_connector.db_type,
        },
    }


@app.post("/database/connect")
async def connect_database(req: ConnectRequest, background_tasks: BackgroundTasks):
    """Connect to a database and optionally auto-index it."""
    result = db_connector.connect(req.connection_string)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["error"])

    response = {
        "connected": True,
        "db_type": result["db_type"],
        "tables": result["tables"],
        "table_count": len(result["tables"]),
        "indexed": False,
    }

    if req.auto_index and vector_store.is_ready:
        # Index in the background so we don't block the response
        indexer = DatabaseIndexer(db_connector, vector_store)
        background_tasks.add_task(
            indexer.index_database, settings.MAX_ROWS_PER_TABLE
        )
        response["indexed"] = "in_progress"
        response["message"] = (
            "Database connected. Indexing started in background. "
            "You can start chatting — indexing will complete shortly."
        )

    return response


@app.post("/database/disconnect")
async def disconnect_database():
    db_connector.disconnect()
    return {"disconnected": True}


@app.get("/database/schema")
async def get_schema():
    """Get full database schema."""
    if not db_connector.is_connected():
        raise HTTPException(status_code=400, detail="Not connected to any database")
    schema = db_connector.get_schema()
    schema_text = db_connector.get_schema_as_text()
    return {
        "schema": schema,
        "schema_text": schema_text,
        "tables": list(schema.keys()),
    }


@app.get("/database/tables")
async def list_tables():
    """List all tables with row counts."""
    if not db_connector.is_connected():
        raise HTTPException(status_code=400, detail="Not connected to any database")
    tables = db_connector.get_table_names()
    counts = db_connector.get_row_counts()
    return {
        "tables": [
            {"name": t, "row_count": counts.get(t, -1)} for t in tables
        ]
    }


@app.get("/database/sample/{table_name}")
async def get_sample(table_name: str, limit: int = 20):
    """Get sample rows from a table."""
    if not db_connector.is_connected():
        raise HTTPException(status_code=400, detail="Not connected")
    columns, rows = db_connector.get_sample_data(table_name, limit=limit)
    return {"table": table_name, "columns": columns, "rows": rows}


@app.post("/database/query")
async def execute_query(req: QueryRequest):
    """Execute a raw SQL SELECT query."""
    if not db_connector.is_connected():
        raise HTTPException(status_code=400, detail="Not connected")
    result = db_connector.execute_query(req.sql)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@app.post("/index")
async def index_database(req: IndexRequest):
    """Manually trigger database re-indexing."""
    if not db_connector.is_connected():
        raise HTTPException(status_code=400, detail="Not connected to any database")
    if not vector_store.is_ready:
        raise HTTPException(status_code=500, detail="Vector store not initialized")

    indexer = DatabaseIndexer(db_connector, vector_store)
    result = indexer.index_database(max_rows_per_table=req.max_rows_per_table)
    return result


@app.get("/index/status")
async def index_status():
    """Check how many chunks are in the vector store."""
    return {
        "ready": vector_store.is_ready,
        "chunks": vector_store.count() if vector_store.is_ready else 0,
    }


@app.post("/chat")
async def chat(req: ChatRequest):
    """
    Streaming chat endpoint.
    Returns Server-Sent Events (SSE) with typed messages.
    """
    if not db_connector.is_connected():
        raise HTTPException(status_code=400, detail="Please connect a database first.")

    pipeline = get_pipeline()

    async def event_stream():
        try:
            async for event in pipeline.process(
                req.question,
                req.conversation_history or [],
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
        finally:
            yield f"data: {json.dumps({'type': 'done', 'content': ''})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/models")
async def list_models():
    """List available Ollama models."""
    available = await ollama_client.is_available()
    if not available:
        raise HTTPException(status_code=503, detail="Ollama is not available")
    models = await ollama_client.list_models()
    return {"models": models, "active": settings.OLLAMA_MODEL}


@app.post("/models/pull/{model_name}")
async def pull_model(model_name: str):
    """Pull an Ollama model."""
    success = await ollama_client.pull_model(model_name)
    return {"success": success, "model": model_name}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
