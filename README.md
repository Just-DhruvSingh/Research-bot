# Research Agent

FastAPI-based research assistant with:
- Retrieval over Qdrant
- Hugging Face LLM synthesis
- Offline document ingestion pipeline
- Config-driven provider and model settings

## Project Structure

```text
research-agent/
+-- app/
¦   +-- __init__.py
¦   +-- config.py
¦   +-- exceptions.py
¦   +-- ingestion.py
¦   +-- llm.py
¦   +-- llm_provider.py
¦   +-- main.py
¦   +-- memory.py
¦   +-- models.py
¦   +-- qdrant_store.py
¦   +-- retriever.py
¦   +-- utils.py
+-- scripts/
¦   +-- __init__.py
¦   +-- ingest.py
¦   +-- ingest_utils.py
+-- tests/
¦   +-- __init__.py
¦   +-- test_health.py
+-- data/docs/
+-- Dockerfile
+-- docker-compose.yml
+-- Makefile
+-- requirements.txt
+-- .env.example
+-- .gitignore
```

## Installation

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
# source venv/bin/activate

pip install -r requirements.txt
```

## Environment Variables

Copy and edit:

```bash
cp .env.example .env
```

Required / important vars:
- `HF_API_KEY`: Hugging Face API token
- `LLM_PROVIDER`: `huggingface`
- `HF_MODEL_ID`: default `mistralai/Mistral-7B-Instruct-v0.2`
- `QDRANT_URL`: default `http://localhost:6333`
- `COLLECTION_NAME`: vector collection name
- `EMBEDDING_MODEL`: local embedding model

## Run Locally

1. Start Qdrant (Docker):
```bash
docker run -d --name qdrant-hackathon -p 6333:6333 qdrant/qdrant:v1.15.4
```

2. Ingest documents:
```bash
python scripts/ingest.py --docs-path data/docs
```

3. Start API:
```bash
python -m uvicorn app.main:app --reload
```

## Run with Docker Compose

```bash
docker compose up --build
```

Then ingest once:

```bash
docker compose exec api python scripts/ingest.py --docs-path data/docs
```

## API Endpoints

- `GET /healthz`
- `GET /readyz`
- `POST /query`

Example request:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"user_id": "u123", "query": "What are tradeoffs of LoRA vs prompt tuning?"}'
```

## Makefile Commands

- `make install`
- `make lint`
- `make test`
- `make run`
- `make ingest`
