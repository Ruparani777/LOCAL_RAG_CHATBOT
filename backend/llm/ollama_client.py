"""
Ollama Client — talks to the local Ollama server.
Handles chat completions and streaming.
"""

import httpx
import json
import logging
from typing import AsyncGenerator, List, Dict, Any, Optional

from config import settings

logger = logging.getLogger(__name__)


class OllamaClient:
    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL
        self.model = settings.OLLAMA_MODEL
        self.timeout = httpx.Timeout(120.0)

    async def is_available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> List[str]:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                data = resp.json()
                return [m["name"] for m in data.get("models", [])]
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []

    async def pull_model(self, model: str) -> bool:
        """Pull a model if not already downloaded."""
        try:
            async with httpx.AsyncClient(timeout=300.0) as client:
                resp = await client.post(
                    f"{self.base_url}/api/pull",
                    json={"name": model, "stream": False},
                )
                return resp.status_code == 200
        except Exception as e:
            logger.error(f"Model pull failed: {e}")
            return False

    async def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> str:
        """Synchronous chat completion."""
        model = model or self.model
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
                return data["message"]["content"]
        except Exception as e:
            logger.error(f"Chat error: {e}")
            raise RuntimeError(f"LLM inference failed: {e}")

    async def chat_stream(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> AsyncGenerator[str, None]:
        """Streaming chat completion — yields text tokens."""
        model = model or self.model
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/api/chat",
                    json=payload,
                ) as response:
                    async for line in response.aiter_lines():
                        if line.strip():
                            try:
                                data = json.loads(line)
                                token = data.get("message", {}).get("content", "")
                                if token:
                                    yield token
                                if data.get("done", False):
                                    break
                            except json.JSONDecodeError:
                                continue
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield f"\n[Error during generation: {e}]"

    async def generate_sql(
        self, natural_language: str, schema_text: str, db_type: str
    ) -> str:
        """
        Text-to-SQL: convert natural language question to SQL query.
        """
        system_prompt = f"""You are an expert SQL query generator.
You will be given a database schema and a natural language question.
Generate a valid {db_type.upper()} SQL SELECT query that answers the question.

RULES:
- Output ONLY the SQL query, no explanation, no markdown, no backticks
- Only generate SELECT or WITH queries (read-only)
- Use proper {db_type} syntax
- Use table aliases when joining multiple tables
- Handle NULL values appropriately
- Limit results to 100 rows unless asked otherwise

DATABASE SCHEMA:
{schema_text}
"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {natural_language}\n\nSQL Query:"},
        ]
        return await self.chat(messages, temperature=0.0)

    async def synthesize_answer(
        self,
        question: str,
        context: str,
        sql_query: Optional[str] = None,
        query_results: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Final answer synthesis — streams the response.
        Combines RAG context + SQL results into a coherent answer.
        """
        parts = [
            "You are a helpful data analyst assistant. Answer the user's question based on the provided context.",
            "Be concise, factual, and helpful. Format numbers nicely. Use bullet points or tables when appropriate.",
            "If the question cannot be fully answered from the context, say so clearly.",
        ]

        context_section = f"\n\nRELEVANT DATABASE CONTEXT:\n{context}"
        parts.append(context_section)

        if sql_query and query_results:
            parts.append(f"\n\nSQL QUERY EXECUTED:\n```sql\n{sql_query}\n```")
            parts.append(f"\nQUERY RESULTS:\n{query_results}")

        system_prompt = "\n".join(parts)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        async for token in self.chat_stream(messages, temperature=0.2):
            yield token


# Singleton
ollama_client = OllamaClient()
