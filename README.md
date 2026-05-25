# ⬡ LocalRAG — Fully Local Database Intelligence

A production-grade, **100% local** RAG + LLM system that connects to any database and lets you query it in natural language via a chatbot. **Zero cloud dependencies.**

```
No OpenAI. No cloud APIs. No data leaves your machine.
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         User (Browser)                          │
│                    http://localhost:3000                         │
└──────────────────────────────┬──────────────────────────────────┘
                               │ HTTP / SSE
┌──────────────────────────────▼──────────────────────────────────┐
│                      FastAPI Backend :8080                       │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────┐   │
│  │  DB Connector│  │  RAG Pipeline│  │   LLM Client        │   │
│  │  SQLAlchemy  │  │  Retrieve →  │  │   (Ollama)          │   │
│  │  Postgres    │  │  SQL Gen →   │  │   llama3.2/mistral  │   │
│  │  MySQL       │  │  Execute →   │  │   phi3 / any model  │   │
│  │  SQLite      │  │  Synthesize  │  └─────────────────────┘   │
│  │  MSSQL       │  └──────┬───────┘                            │
│  └──────────────┘         │                                     │
│                    ┌──────▼───────┐                             │
│                    │  ChromaDB    │  ← local vector store       │
│                    │  sentence-   │  ← local embeddings         │
│                    │  transformers│    (all-MiniLM-L6-v2)       │
│                    └──────────────┘                             │
└─────────────────────────────────────────────────────────────────┘
```

### How it works

1. **Connect** a database → system introspects schema + indexes sample data
2. **Ask** a question in plain English
3. **RAG retrieval** finds relevant schema/data context from ChromaDB
4. **Intent classification** decides if a SQL query is needed
5. **Text-to-SQL** generates a SQL query using the local LLM
6. **Execute** the SQL safely (SELECT only)
7. **Synthesize** a conversational answer combining context + results

---

## Quick Start

### Prerequisites

- Docker Desktop (with Docker Compose v2)
- 8GB+ RAM (16GB recommended for larger models)
- 10GB+ disk space (for model weights + data)

### One-Command Deploy

```bash
git clone <repo-url>
cd local-rag-chatbot
chmod +x scripts/setup.sh
./scripts/setup.sh
```

That's it. The script will:
- Build the backend Docker image
- Start Ollama, ChromaDB, backend, and frontend
- Pull the selected LLM model automatically

**Open: http://localhost:3000**

### Manual Deploy

```bash
# Start everything
docker compose up -d

# Check logs
docker compose logs -f backend

# Pull a model manually
docker exec localrag_ollama ollama pull llama3.2

# Stop
docker compose down
```

---

## Database Connection

Enter connection strings in the sidebar:

| Database   | Connection String                                  |
|------------|----------------------------------------------------|
| SQLite     | `sqlite:////app/data/yourdb.sqlite`                |
| PostgreSQL | `postgresql://user:password@host:5432/dbname`      |
| MySQL      | `mysql+pymysql://user:password@host:3306/dbname`   |
| MSSQL      | `mssql+pyodbc://user:pass@host/db?driver=...`      |
| SQLite (host path) | Place .sqlite files in `./data/` then use `sqlite:////app/data/yourdb.sqlite` |

### Test with Sample Database

```bash
cd scripts
python create_sample_db.py
```

Then connect with: `sqlite:////app/data/sample_ecommerce.sqlite`

---

## Example Queries

Once connected to the sample e-commerce database:

- *"How many customers do we have?"*
- *"What are the top 5 best-selling products?"*
- *"Show me all orders from Hyderabad customers"*
- *"What's the total revenue this month?"*
- *"Which orders are still pending?"*
- *"List all products with low stock (less than 100 items)"*
- *"What's the average order value?"*
- *"Show the schema of the orders table"*

---

## Configuration

Edit `docker-compose.yml` environment variables:

```yaml
environment:
  - OLLAMA_MODEL=llama3.2      # change to mistral, phi3, llama3.1:8b
  - MAX_ROWS_PER_TABLE=500     # rows to index per table
  - DEBUG=true
```

### Available Models

| Model          | Size  | Quality | Speed |
|----------------|-------|---------|-------|
| `llama3.2`     | 2.0GB | Good    | Fast  |
| `mistral`      | 4.1GB | Better  | Medium|
| `phi3`         | 2.2GB | Good    | Fast  |
| `llama3.1:8b`  | 4.9GB | Best    | Slow  |
| `codellama`    | 3.8GB | SQL++   | Medium|

Pull any model: `docker exec localrag_ollama ollama pull <model>`

### GPU Acceleration (NVIDIA)

Uncomment GPU section in `docker-compose.yml`:

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET  | `/health` | System health |
| POST | `/database/connect` | Connect to a database |
| POST | `/database/disconnect` | Disconnect |
| GET  | `/database/schema` | Full schema |
| GET  | `/database/tables` | Table list + row counts |
| GET  | `/database/sample/{table}` | Sample rows |
| POST | `/database/query` | Execute raw SQL |
| POST | `/chat` | Chat (SSE streaming) |
| POST | `/index` | Re-index database |
| GET  | `/index/status` | Index status |
| GET  | `/models` | List Ollama models |

**API Docs:** http://localhost:8080/docs

---

## Project Structure

```
local-rag-chatbot/
├── backend/
│   ├── main.py                 # FastAPI app + all routes
│   ├── config.py               # Settings
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── database/
│   │   ├── connector.py        # Universal DB connector (SQLAlchemy)
│   │   └── indexer.py          # Schema extraction + data indexing
│   ├── rag/
│   │   ├── vector_store.py     # ChromaDB + sentence-transformers
│   │   └── pipeline.py         # Full RAG pipeline
│   └── llm/
│       └── ollama_client.py    # Ollama client (chat + Text-to-SQL)
├── frontend/
│   └── index.html              # React-style chatbot (no build needed)
├── scripts/
│   ├── setup.sh               # One-command setup
│   └── create_sample_db.py    # Sample SQLite database
├── docker-compose.yml
├── nginx.conf
└── README.md
```

---

## Security Notes

- Only **SELECT** queries are executed (read-only safety)
- No data is sent to external APIs
- Credentials stay in your environment
- Suitable for sensitive/internal databases

---

## Troubleshooting

**Backend not starting?**
```bash
docker compose logs backend
```

**Ollama model slow?**
- Use a smaller model (`phi3`, `llama3.2`)
- Enable GPU support if available
- Increase Docker memory limit to 12GB+

**ChromaDB connection error?**
- Backend falls back to local persistent client automatically

**SQLite file not found?**
- Place `.sqlite` files in `./data/` directory
- Use path: `sqlite:////app/data/filename.sqlite` (4 slashes)

---

Built with: FastAPI · Ollama · ChromaDB · sentence-transformers · SQLAlchemy
