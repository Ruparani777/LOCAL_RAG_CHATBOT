#!/bin/bash
# ┌─────────────────────────────────────────────────────────┐
# │  LocalRAG Setup Script                                  │
# │  One-command local RAG + LLM deployment                 │
# └─────────────────────────────────────────────────────────┘
set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}"
cat << 'EOF'
 _                    _   ____      _    ____
| |    ___   ___ __ _| | |  _ \    / \  / ___|
| |   / _ \ / __/ _` | | | |_) |  / _ \| |  _
| |__| (_) | (_| (_| | | |  _ <  / ___ \ |_| |
|_____\___/ \___\__,_|_| |_| \_\/_/   \_\____|

  Fully Local RAG + Database Chatbot
EOF
echo -e "${NC}"

# Check Docker
if ! command -v docker &> /dev/null; then
    echo -e "${RED}✗ Docker not found. Install Docker Desktop: https://docs.docker.com/get-docker/${NC}"
    exit 1
fi

if ! docker compose version &> /dev/null 2>&1; then
    echo -e "${RED}✗ Docker Compose v2 not found. Update Docker Desktop.${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Docker found${NC}"

# Check available RAM
TOTAL_RAM=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}' || echo "unknown")
if [ "$TOTAL_RAM" != "unknown" ] && [ "$TOTAL_RAM" -lt 8 ]; then
    echo -e "${YELLOW}⚠ Warning: Less than 8GB RAM detected. LLM performance may be slow.${NC}"
fi

# Create data directory for SQLite files
mkdir -p ./data
echo -e "${GREEN}✓ Data directory ready (./data/ — place SQLite .db files here)${NC}"

echo ""
echo -e "${BLUE}Choose LLM model:${NC}"
echo "  1) llama3.2      (~2.0GB) — Recommended, fast"
echo "  2) mistral       (~4.1GB) — Better quality"
echo "  3) phi3          (~2.2GB) — Microsoft, efficient"
echo "  4) llama3.1:8b   (~4.9GB) — Best quality"
echo ""
read -p "Enter choice [1]: " model_choice
model_choice=${model_choice:-1}

case $model_choice in
    2) MODEL="mistral" ;;
    3) MODEL="phi3" ;;
    4) MODEL="llama3.1:8b" ;;
    *) MODEL="llama3.2" ;;
esac

echo -e "${GREEN}✓ Selected model: ${MODEL}${NC}"

# Update docker-compose with selected model
if [[ "$OSTYPE" == "darwin"* ]]; then
    sed -i '' "s/llama3.2/${MODEL}/g" docker-compose.yml
else
    sed -i "s/llama3.2/${MODEL}/g" docker-compose.yml
fi

echo ""
echo -e "${BLUE}Starting LocalRAG stack...${NC}"
echo "This will:"
echo "  → Build the backend container (~3-5 min first time)"
echo "  → Start Ollama, ChromaDB, backend, frontend"
echo "  → Pull the ${MODEL} model (~${model_choice == 1 && echo "2GB" || echo "4GB"})"
echo ""

docker compose build --no-cache
docker compose up -d

echo ""
echo -e "${GREEN}Waiting for services to start...${NC}"
sleep 10

# Wait for backend health
echo -n "Waiting for backend"
for i in {1..30}; do
    if curl -sf http://localhost:8080/health > /dev/null 2>&1; then
        echo -e " ${GREEN}✓${NC}"
        break
    fi
    echo -n "."
    sleep 5
done

echo ""
echo -e "${GREEN}════════════════════════════════════${NC}"
echo -e "${GREEN}  LocalRAG is running! 🚀            ${NC}"
echo -e "${GREEN}════════════════════════════════════${NC}"
echo ""
echo -e "  🌐 Chatbot UI:   ${BLUE}http://localhost:3000${NC}"
echo -e "  📡 API:          ${BLUE}http://localhost:8080${NC}"
echo -e "  📚 API Docs:     ${BLUE}http://localhost:8080/docs${NC}"
echo ""
echo -e "${YELLOW}Connection string examples:${NC}"
echo "  SQLite:     sqlite:////app/data/yourdb.sqlite"
echo "  PostgreSQL: postgresql://user:pass@host:5432/dbname"
echo "  MySQL:      mysql+pymysql://user:pass@host:3306/dbname"
echo ""
echo -e "${BLUE}To stop:${NC} docker compose down"
echo -e "${BLUE}To view logs:${NC} docker compose logs -f backend"
echo ""
