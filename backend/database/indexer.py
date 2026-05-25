"""
Database Indexer
Extracts schema + sample data from connected DB,
chunks it, embeds it, and stores in ChromaDB.
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from database.connector import DatabaseConnector
from rag.vector_store import VectorStore
from config import settings

logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """Simple character-based text chunker."""
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


class DatabaseIndexer:
    def __init__(self, connector: DatabaseConnector, vector_store: VectorStore):
        self.connector = connector
        self.vs = vector_store

    def index_database(
        self,
        max_rows_per_table: int = 500,
        progress_callback=None,
    ) -> Dict[str, Any]:
        """
        Full indexing pipeline:
        1. Extract and index the schema (DDL + column descriptions)
        2. Extract and index sample data per table
        3. Index table relationship summary
        """
        if not self.connector.is_connected():
            return {"success": False, "error": "Not connected to database"}

        documents = []
        metadatas = []
        ids = []

        tables = self.connector.get_table_names()
        schema = self.connector.get_schema()
        row_counts = self.connector.get_row_counts()

        # ── 1. Schema document (full DDL) ───────────────────────────────────
        schema_text = self.connector.get_schema_as_text()
        schema_doc = (
            "DATABASE SCHEMA (DDL representation):\n\n"
            + schema_text
            + f"\n\nDatabase type: {self.connector.db_type}"
            + f"\nTotal tables: {len(tables)}"
        )
        for i, chunk in enumerate(chunk_text(schema_doc, 800, 100)):
            documents.append(chunk)
            metadatas.append({"type": "schema", "chunk_index": i})
            ids.append(f"schema_full_{i}")

        # ── 2. Per-table schema documents ───────────────────────────────────
        for table_name, info in schema.items():
            col_lines = [
                f"  - {c['name']} ({c['type']})"
                + (" [NOT NULL]" if not c["nullable"] else "")
                + (" [PK]" if c["name"] in info["primary_keys"] else "")
                for c in info["columns"]
            ]
            fk_lines = [
                f"  - {fk['column']} references {fk['references']}"
                for fk in info["foreign_keys"]
            ]

            table_doc = (
                f"TABLE: {table_name}\n"
                f"Row count: {row_counts.get(table_name, 'unknown')}\n"
                f"Columns:\n" + "\n".join(col_lines)
            )
            if fk_lines:
                table_doc += "\nForeign Keys:\n" + "\n".join(fk_lines)

            for i, chunk in enumerate(chunk_text(table_doc, 800, 100)):
                documents.append(chunk)
                metadatas.append({"type": "table_schema", "table": table_name, "chunk_index": i})
                ids.append(f"table_schema_{table_name}_{i}")

            if progress_callback:
                progress_callback(f"Indexed schema for table: {table_name}")

        # ── 3. Sample data per table ─────────────────────────────────────────
        for table_name in tables:
            columns, rows = self.connector.get_sample_data(
                table_name, limit=max_rows_per_table
            )
            if not rows:
                continue

            # Build a readable text representation of sample rows
            data_lines = []
            data_lines.append(
                f"SAMPLE DATA from table '{table_name}' "
                f"({len(rows)} rows shown, total: {row_counts.get(table_name, '?')}):"
            )
            data_lines.append("Columns: " + ", ".join(columns))
            data_lines.append("")

            for row in rows:
                row_str = " | ".join(
                    f"{col}: {val}" for col, val in zip(columns, row)
                )
                data_lines.append(row_str)

            data_text = "\n".join(data_lines)

            for i, chunk in enumerate(chunk_text(data_text, 800, 100)):
                documents.append(chunk)
                metadatas.append({
                    "type": "table_data",
                    "table": table_name,
                    "chunk_index": i,
                    "columns": ",".join(columns),
                })
                ids.append(f"data_{table_name}_{i}")

            if progress_callback:
                progress_callback(f"Indexed data for table: {table_name} ({len(rows)} rows)")

        # ── 4. Relationship summary ──────────────────────────────────────────
        rel_lines = [f"DATABASE RELATIONSHIP SUMMARY ({self.connector.db_type}):\n"]
        for table_name, info in schema.items():
            if info["foreign_keys"]:
                for fk in info["foreign_keys"]:
                    rel_lines.append(
                        f"  {table_name}.{fk['column']} → {fk['references']}"
                    )
        if len(rel_lines) > 1:
            rel_doc = "\n".join(rel_lines)
            documents.append(rel_doc)
            metadatas.append({"type": "relationships"})
            ids.append("relationships_0")

        # ── 5. Store in ChromaDB ─────────────────────────────────────────────
        try:
            self.vs.clear_collection()
            self.vs.add_documents(documents=documents, metadatas=metadatas, ids=ids)
            logger.info(f"Indexed {len(documents)} chunks into vector store")
        except Exception as e:
            logger.error(f"Vector store error: {e}")
            return {"success": False, "error": str(e)}

        return {
            "success": True,
            "tables_indexed": len(tables),
            "chunks_created": len(documents),
            "indexed_at": datetime.utcnow().isoformat(),
        }
