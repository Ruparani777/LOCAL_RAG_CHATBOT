"""
RAG Pipeline
Orchestrates: retrieval → SQL generation → execution → answer synthesis
"""

import json
import logging
import re
from typing import AsyncGenerator, Dict, Any, Optional, List

from database.connector import DatabaseConnector
from rag.vector_store import VectorStore
from llm.ollama_client import OllamaClient

logger = logging.getLogger(__name__)


def rows_to_text(columns: List[str], rows: List[Dict], max_rows: int = 50) -> str:
    """Format query results as readable text for LLM consumption."""
    if not rows:
        return "Query returned no results."

    display_rows = rows[:max_rows]
    lines = []

    # Header
    lines.append(" | ".join(columns))
    lines.append("-" * min(80, len(lines[0])))

    for row in display_rows:
        lines.append(" | ".join(str(row.get(col, "")) for col in columns))

    if len(rows) > max_rows:
        lines.append(f"... and {len(rows) - max_rows} more rows")

    lines.append(f"\nTotal rows: {len(rows)}")
    return "\n".join(lines)


class RAGPipeline:
    def __init__(
        self,
        connector: DatabaseConnector,
        vector_store: VectorStore,
        llm: OllamaClient,
    ):
        self.connector = connector
        self.vs = vector_store
        self.llm = llm

    def _classify_intent(self, question: str) -> str:
        """
        Classify whether the question is:
        - 'aggregate' → needs SQL (count, sum, avg, max, min, top N, etc.)
        - 'lookup'    → needs SQL (find, get, show, list, filter, where)
        - 'schema'    → about structure (what tables, columns, describe)
        - 'general'   → can be answered from context alone
        """
        q = question.lower()

        schema_keywords = [
            "what tables", "list tables", "describe", "schema", "columns",
            "structure", "what fields", "relationships", "foreign key",
        ]
        if any(kw in q for kw in schema_keywords):
            return "schema"

        sql_keywords = [
            "count", "how many", "total", "sum", "average", "avg",
            "maximum", "minimum", "max", "min", "top", "highest", "lowest",
            "find", "show", "list", "get", "filter", "where", "which",
            "who", "what", "when", "recent", "latest", "oldest",
            "group by", "order", "sort", "rank",
        ]
        if any(kw in q for kw in sql_keywords):
            return "lookup"

        return "general"

    def _clean_sql(self, raw: str) -> str:
        """Strip markdown, backticks, explanations from LLM SQL output."""
        # Remove ```sql ... ``` blocks
        raw = re.sub(r"```(?:sql)?", "", raw, flags=re.IGNORECASE)
        raw = raw.replace("```", "").strip()

        # Take only the first statement if there are multiple
        if ";" in raw:
            raw = raw.split(";")[0].strip() + ";"

        # Remove any leading explanation lines
        lines = raw.strip().splitlines()
        sql_lines = []
        in_sql = False
        for line in lines:
            upper = line.strip().upper()
            if upper.startswith("SELECT") or upper.startswith("WITH"):
                in_sql = True
            if in_sql:
                sql_lines.append(line)

        return "\n".join(sql_lines).strip() if sql_lines else raw.strip()

    async def process(
        self, question: str, conversation_history: List[Dict] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Main pipeline.
        Yields SSE-style dicts: {type, content}

        types:
          - 'status'   → progress update
          - 'sql'      → generated SQL query
          - 'results'  → query result summary
          - 'token'    → streamed answer token
          - 'error'    → error message
          - 'done'     → pipeline complete
        """
        if not self.connector.is_connected():
            yield {"type": "error", "content": "No database connected. Please connect a database first."}
            return

        # ── Step 1: Retrieve relevant context ──────────────────────────────
        yield {"type": "status", "content": "🔍 Searching knowledge base..."}

        try:
            context_docs = self.vs.query(question, n_results=8)
        except Exception as e:
            yield {"type": "error", "content": f"Vector search failed: {e}"}
            return

        context_text = "\n\n---\n\n".join(
            d["document"] for d in context_docs
        )

        # ── Step 2: Classify intent and maybe run SQL ───────────────────────
        intent = self._classify_intent(question)
        sql_query = None
        query_results_text = None

        if intent in ("lookup", "aggregate") and self.connector.is_connected():
            yield {"type": "status", "content": "⚙️ Generating SQL query..."}

            try:
                schema_text = self.connector.get_schema_as_text()
                raw_sql = await self.llm.generate_sql(
                    question, schema_text, self.connector.db_type
                )
                sql_query = self._clean_sql(raw_sql)

                yield {"type": "sql", "content": sql_query}

                # Execute the SQL
                yield {"type": "status", "content": "📊 Executing query..."}
                result = self.connector.execute_query(sql_query)

                if result["success"]:
                    query_results_text = rows_to_text(
                        result["columns"], result["rows"]
                    )
                    yield {
                        "type": "results",
                        "content": {
                            "columns": result["columns"],
                            "rows": result["rows"][:50],
                            "row_count": result["row_count"],
                        },
                    }
                else:
                    # SQL failed — retry once with error context
                    yield {
                        "type": "status",
                        "content": f"⚠️ SQL error: {result['error']}. Retrying...",
                    }
                    retry_sql_raw = await self.llm.generate_sql(
                        f"{question}\n\nNote: Previous attempt failed with: {result['error']}. Fix the query.",
                        schema_text,
                        self.connector.db_type,
                    )
                    sql_query = self._clean_sql(retry_sql_raw)
                    retry_result = self.connector.execute_query(sql_query)

                    if retry_result["success"]:
                        query_results_text = rows_to_text(
                            retry_result["columns"], retry_result["rows"]
                        )
                        yield {"type": "sql", "content": sql_query}
                        yield {
                            "type": "results",
                            "content": {
                                "columns": retry_result["columns"],
                                "rows": retry_result["rows"][:50],
                                "row_count": retry_result["row_count"],
                            },
                        }
                    else:
                        sql_query = None
                        yield {
                            "type": "status",
                            "content": "⚠️ SQL generation failed, answering from context only.",
                        }

            except Exception as e:
                logger.error(f"SQL pipeline error: {e}")
                sql_query = None
                yield {
                    "type": "status",
                    "content": "⚠️ Could not generate SQL, answering from context.",
                }

        # ── Step 3: Synthesize final answer ────────────────────────────────
        yield {"type": "status", "content": "💬 Generating answer..."}

        try:
            async for token in self.llm.synthesize_answer(
                question=question,
                context=context_text,
                sql_query=sql_query,
                query_results=query_results_text,
            ):
                yield {"type": "token", "content": token}
        except Exception as e:
            yield {"type": "error", "content": f"Answer generation failed: {e}"}
            return

        yield {"type": "done", "content": ""}
