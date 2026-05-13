# RAG Demo — Multi-LLM Document Intelligence

A production-ready RAG system with hybrid retrieval, cross-encoder reranking, and automatic LLM routing across Claude, OpenAI, and local models.

## Architecture

### Ingestion Pipeline
- **Extraction**: PDF (PyMuPDF) and plain text support
- **Chunking**: Semantic chunking with section boundary detection — respects document structure before applying token-size splits. 512-token target, 10% overlap between chunks.
- **Embeddings**: `nomic-embed-text-v1.5` via sentence-transformers (768-dim, runs locally, no API cost)
- **Storage**: pgvector with HNSW index (`m=16, ef_construction=64`) for fast ANN search + GIN index for full-text

### Retrieval
- **Hybrid search**: Vector similarity (cosine via pgvector) + full-text keyword search (tsvector/tsquery) merged with Reciprocal Rank Fusion (RRF, k=60)
- **Re-ranking**: Cross-encoder (`bge-reranker-base`) on top-20 candidates → returns top-5. Bi-encoder retrieval is fast but approximate; the cross-encoder evaluates query+chunk together for much higher precision.

### LLM Routing
Automatic routing based on a lightweight complexity classifier:
- **Query signals**: length, multi-part structure, analytical intent keywords
- **Retrieval signal**: low confidence scores → harder question → needs better model

| Score | Provider |
|-------|----------|
| < 0.3 | Local (Ollama / llama3.1:8b) |
| 0.3–0.7 | Claude (claude-sonnet) |
| > 0.7 | Claude (claude-sonnet) |

Fallback chain: Claude → OpenAI GPT-4o → Ollama. Every routing decision is logged with complexity score, selected provider, fallback status, and latency.

### Streaming
Each provider uses a different streaming API:
- Claude: native SSE via `anthropic.AsyncAnthropic` + `messages.stream()`
- OpenAI: `stream=True` async generator
- Ollama: chunked HTTP streaming

All normalized behind a single async generator interface. Frontend receives SSE events: `meta` (routing + sources) → `token` (streamed content) → `done`.

## Stack

**Backend**: Python 3.11, FastAPI, SQLAlchemy async, pgvector, Redis  
**Frontend**: React 18, TypeScript, Vite, Tailwind CSS  
**Models**: nomic-embed-text (embeddings), bge-reranker-base (reranking), Claude/GPT-4o/Ollama (generation)  
**Infra**: Docker Compose

## Running Locally

```bash
cp .env.example .env
# Add your ANTHROPIC_API_KEY and OPENAI_API_KEY

docker compose up --build
```

Frontend: http://localhost:5173  
API docs: http://localhost:8000/docs

For local model support, install [Ollama](https://ollama.ai) and pull `llama3.1:8b`:
```bash
ollama pull llama3.1:8b
```

## API

```
POST /api/ingest          # Upload PDF or text document
GET  /api/documents       # List ingested documents
DELETE /api/documents/:id # Remove document + chunks
POST /api/chat            # Query with SSE streaming response
GET  /health
```

### Chat request
```json
{
  "query": "What does the contract say about termination?",
  "preferred_provider": null,  // null = auto-route, or "claude" | "openai" | "ollama"
  "top_k": 5
}
```

### SSE response events
```
data: {"type": "meta", "routing": {...}, "sources": [...]}
data: {"type": "token", "content": "..."}
data: {"type": "done"}
```

## Design Decisions

**Why nomic-embed-text over OpenAI embeddings?** Runs locally with no API cost per ingestion, strong on retrieval benchmarks (MTEB), and the task-prefix design (`search_document:` / `search_query:`) improves retrieval accuracy without fine-tuning.

**Why RRF over weighted sum?** RRF is rank-based so it's robust to score distribution differences between vector similarity and BM25-style scores. No tuning needed.

**Why cross-encoder reranking?** Bi-encoder retrieval is a necessary approximation for speed — you can't run a cross-encoder over your entire corpus. But the top-20 candidates are small enough to rerank precisely. The quality improvement is significant on complex queries.

**Why complexity-based routing?** Simple factual questions don't need frontier models. Routing simple queries to a local model reduces latency and cost while reserving Claude/GPT-4o for queries that benefit from stronger reasoning.
