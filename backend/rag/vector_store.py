"""
Vector Store wrapper around ChromaDB (fully local).
Uses sentence-transformers for local embeddings.
"""

import logging
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from config import settings

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self):
        self.client: Optional[chromadb.HttpClient] = None
        self.collection = None
        self.embed_model: Optional[SentenceTransformer] = None
        self._initialized = False

    def initialize(self):
        """Connect to ChromaDB and load the embedding model."""
        if self._initialized:
            return

        # Load local embedding model (downloads once, then cached)
        logger.info(f"Loading embedding model: {settings.EMBED_MODEL}")
        self.embed_model = SentenceTransformer(settings.EMBED_MODEL)
        logger.info("Embedding model loaded")

        # Connect to ChromaDB
        try:
            self.client = chromadb.HttpClient(
                host=settings.CHROMA_HOST,
                port=settings.CHROMA_PORT,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self.client.heartbeat()
            logger.info(f"Connected to ChromaDB at {settings.CHROMA_HOST}:{settings.CHROMA_PORT}")
        except Exception as e:
            logger.warning(f"ChromaDB HTTP client failed ({e}), using local persistent client")
            self.client = chromadb.PersistentClient(
                path="/app/chroma_data",
                settings=ChromaSettings(anonymized_telemetry=False),
            )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._initialized = True
        logger.info(f"Vector store ready. Collection: {settings.CHROMA_COLLECTION}")

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using local sentence-transformers."""
        if not self.embed_model:
            raise RuntimeError("Embedding model not initialized")
        embeddings = self.embed_model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def add_documents(
        self,
        documents: List[str],
        metadatas: List[Dict],
        ids: List[str],
        batch_size: int = 50,
    ):
        """Add documents to the collection in batches."""
        if not self.collection:
            raise RuntimeError("Vector store not initialized")

        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i: i + batch_size]
            batch_meta = metadatas[i: i + batch_size]
            batch_ids = ids[i: i + batch_size]
            batch_embeds = self._embed(batch_docs)

            self.collection.add(
                documents=batch_docs,
                embeddings=batch_embeds,
                metadatas=batch_meta,
                ids=batch_ids,
            )
            logger.debug(f"Added batch {i // batch_size + 1} ({len(batch_docs)} docs)")

    def query(
        self,
        query_text: str,
        n_results: int = 8,
        where: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search in the vector store.
        Returns list of {document, metadata, distance} dicts.
        """
        if not self.collection:
            raise RuntimeError("Vector store not initialized")

        query_embedding = self._embed([query_text])[0]

        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, self.collection.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        output = []
        if results and results["documents"]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                output.append({
                    "document": doc,
                    "metadata": meta,
                    "score": 1 - dist,  # cosine similarity
                })
        return output

    def clear_collection(self):
        """Delete and recreate the collection (re-index)."""
        if not self.client:
            return
        try:
            self.client.delete_collection(settings.CHROMA_COLLECTION)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Collection cleared")

    def count(self) -> int:
        if not self.collection:
            return 0
        return self.collection.count()

    @property
    def is_ready(self) -> bool:
        return self._initialized and self.collection is not None


# Singleton
vector_store = VectorStore()
