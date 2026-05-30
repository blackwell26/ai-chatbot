# Design Document — AI Chatbot

## Overview

This document describes the technical design for an AI-powered customer service chatbot. The system is composed of five independently deployable services:

- **Chat_UI** — Angular single-page application served by Nginx
- **API_Gateway** — Python FastAPI service that orchestrates the RAG pipeline and LLM calls
- **Ingestion_Pipeline** — Python CLI tool that loads, chunks, embeds, and stores knowledge base documents
- **Vector_DB** — Qdrant vector database storing document embeddings
- **Monitoring Stack** — Prometheus + Grafana for metrics and alerting

All inference runs on-premises via a locally-hosted Ollama server (`192.168.1.88:11434`) running the `llama3.2` model. No customer data leaves the local network.

### Key Technology Decisions

| Concern | Choice | Rationale |
|---|---|---|
| Backend framework | FastAPI (Python) | Native async support, Pydantic validation, excellent ML/AI ecosystem integration |
| Vector DB | Qdrant | 3.2× higher query throughput than Chroma, superior metadata filtering, production-grade persistence, runs as a standalone service matching production parity in dev |
| Embedding model | `all-minilm:l6-v2` via Ollama (384-dim) | Keeps all inference local; no external API calls; fast and lightweight |
| LLM client | `ollama-python` (async client) | Official library with typed interface, built-in streaming, sync/async support |
| Document loading | `pypdf` + standard file I/O | Lightweight, no external service dependency for PDF/TXT/MD parsing |
| Text chunking | `langchain_text_splitters.RecursiveCharacterTextSplitter` | Battle-tested, configurable chunk size and overlap, token-aware |
| Rate limiting | `slowapi` | Starlette/FastAPI-native, in-memory backend, no Redis dependency for single-instance deployment |
| Angular markdown | `ngx-markdown` | Widely used, supports bold/italic/lists/code blocks, XSS-safe via Angular's DomSanitizer |
| Session store | In-process Python `dict` with TTL | Sufficient for single-instance deployment; no external dependency |

---

## Architecture

### High-Level Component Diagram

```mermaid
graph TD
    Browser["Browser\n(Customer)"]
    UI["Chat_UI\nAngular + Nginx\n:4200"]
    GW["API_Gateway\nFastAPI\n:8000"]
    Ollama["Ollama Server\nllama3.2\n192.168.1.88:11434"]
    QDB["Vector_DB\nQdrant\n:6333"]
    Ingest["Ingestion_Pipeline\nPython CLI\n(one-off job)"]
    Prom["Prometheus\n:9090"]
    Graf["Grafana\n:3000"]
    Docs["/documents\n(host mount)"]

    Browser -->|HTTP| UI
    UI -->|POST /api/v1/chat| GW
    GW -->|embed + search| QDB
    GW -->|generate| Ollama
    Ingest -->|read| Docs
    Ingest -->|embed + upsert| QDB
    Ingest -->|embed| Ollama
    Prom -->|scrape :8000/metrics| GW
    Prom -->|scrape :6333/metrics| QDB
    Graf -->|query| Prom
```

### Request Flow — Chat Turn

```mermaid
sequenceDiagram
    participant C as Customer Browser
    participant UI as Chat_UI
    participant GW as API_Gateway
    participant SS as Session Store
    participant ES as Embedding Service
    participant VDB as Vector_DB (Qdrant)
    participant LLM as Ollama (llama3.2)

    C->>UI: Type message, press Enter
    UI->>UI: Append user message to history, show loading indicator
    UI->>GW: POST /api/v1/chat {session_id?, message, history}
    GW->>GW: Validate request (size, field presence, injection check)
    GW->>SS: Get/create session, retrieve stored history
    GW->>ES: embed(message)
    ES-->>GW: embedding vector [384-dim]
    GW->>VDB: search(embedding, top_k=5, score_threshold=0.5)
    VDB-->>GW: [{chunk_text, source, chunk_index, score}, ...]
    GW->>GW: Build prompt (system + RAG context + history + message)
    GW->>LLM: POST /api/generate {model, prompt, stream}
    LLM-->>GW: assistant reply
    GW->>SS: Append turn to session history
    GW-->>UI: 200 {session_id, reply, retrieval_used, ...}
    UI->>UI: Remove loading indicator, append assistant message
    UI-->>C: Display reply
```

---

## Components and Interfaces

### 2.1 Chat_UI (Angular)

**Location:** `frontend/`

**Key Angular components:**

| Component | Responsibility |
|---|---|
| `AppComponent` | Root shell, holds `ChatService` |
| `ChatWindowComponent` | Scrollable message history, loading indicator |
| `MessageBubbleComponent` | Renders a single message; uses `ngx-markdown` for assistant messages |
| `InputBarComponent` | Text input, send button, character counter, Enter-key handler |
| `ChatService` | HTTP calls to API_Gateway, session ID management in `sessionStorage` |

**External dependencies:**
- `ngx-markdown` — markdown rendering for assistant messages
- Angular `HttpClient` — API calls
- Angular `FormsModule` / `ReactiveFormsModule` — input binding and validation

**API contract consumed:**

```
POST /api/v1/chat
Request:  { session_id?: string, message: string, history: Turn[] }
Response: { session_id: string, reply: string, retrieval_used: boolean,
            retrieval_skipped?: boolean, no_context_found?: boolean,
            history_unavailable?: boolean }
```

**Character limit enforcement:** `InputBarComponent` binds to a `FormControl` with a `maxLength(2000)` validator. The send button is disabled when `control.invalid || pending`.

**Session persistence:** `ChatService` stores the `session_id` in `sessionStorage` so it survives page refreshes within the same browser tab but is cleared when the tab is closed.

---

### 2.2 API_Gateway (FastAPI)

**Location:** `backend/`

**Module structure:**

```
backend/
  app/
    main.py            # FastAPI app factory, middleware registration
    routers/
      chat.py          # POST /api/v1/chat
      health.py        # GET /api/v1/health
    services/
      rag_service.py   # RAG pipeline orchestration
      ollama_client.py # Ollama HTTP client wrapper
      embedding_service.py  # Embedding calls via Ollama
      session_store.py # In-memory session management with TTL
    models/
      chat.py          # Pydantic request/response models
    middleware/
      logging.py       # Structured JSON request/response logging
      security.py      # Prompt injection detection and sanitisation
    config.py          # Settings loaded from environment variables
  requirements.txt
  Dockerfile
```

**Environment variables (all required unless noted):**

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_HOST` | `192.168.1.88` | Ollama server hostname |
| `OLLAMA_PORT` | `11434` | Ollama server port |
| `OLLAMA_MODEL` | `llama3.2` | Model name for generation |
| `OLLAMA_EMBED_MODEL` | `all-minilm:l6-v2` | Model name for embeddings |
| `OLLAMA_TIMEOUT` | `30` | Request timeout in seconds |
| `QDRANT_URL` | — | Qdrant base URL, e.g. `http://qdrant:6333` |
| `QDRANT_COLLECTION` | `knowledge_base` | Collection name |
| `RAG_TOP_K` | `5` | Number of chunks to retrieve |
| `RAG_SIMILARITY_THRESHOLD` | `0.5` | Minimum cosine similarity score |
| `SESSION_MAX_TURNS` | `20` | Max turns stored per session |
| `SESSION_IDLE_TIMEOUT_MINUTES` | `30` | Session TTL in minutes |
| `CORS_ORIGIN` | `http://localhost:4200` | Allowed CORS origin |
| `MAX_HISTORY_ENTRIES` | `100` | Max history entries accepted in request |
| `MAX_MESSAGE_CHARS` | `10000` | Max customer message length |
| `RATE_LIMIT` | `60/minute` | Rate limit per IP (slowapi format) |
| `TLS_CERT_FILE` | — | Optional path to TLS certificate |
| `TLS_KEY_FILE` | — | Optional path to TLS private key |

**Pydantic models:**

```python
class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str = Field(..., max_length=10_000)
    history: List[Turn] = Field(default_factory=list, max_length=100)

class ChatResponse(BaseModel):
    session_id: str
    reply: str
    retrieval_used: bool
    retrieval_skipped: bool = False
    no_context_found: bool = False
    history_unavailable: bool = False
```

**Middleware stack (applied in order):**
1. `CORSMiddleware` — configured origin from `CORS_ORIGIN`
2. `RequestSizeLimitMiddleware` — rejects bodies > 32 KB with HTTP 413
3. `RateLimitMiddleware` (slowapi) — 60 req/min per IP, HTTP 429 + `Retry-After`
4. `StructuredLoggingMiddleware` — emits JSON log per request (session_id, duration_ms, status_code; no message content)

---

### 2.3 Ollama Client

**Location:** `backend/app/services/ollama_client.py`

Uses the official `ollama-python` async client. The client is instantiated once at startup with the configured host/port.

**Prompt construction order:**
1. System prompt (hardcoded role definition)
2. RAG context block (numbered chunks with source citations)
3. Conversation history (up to `max_turns`, oldest-first)
4. Current user message

**Context window management:** Token count is estimated using a simple whitespace tokeniser (1 token ≈ 4 characters) as a conservative approximation. If the estimated token count exceeds the `llama3.2` context window (128k tokens), the oldest turns are removed one at a time until the estimate fits.

**Error taxonomy:**

| Condition | Error type | API_Gateway response |
|---|---|---|
| TCP connection refused / timeout | `OllamaConnectionError` | HTTP 503 |
| Ollama returns non-200 HTTP | `OllamaHTTPError(status_code, message)` | HTTP 503 (propagated) |
| Request exceeds 30s timeout | `asyncio.TimeoutError` | HTTP 504 |

---

### 2.4 RAG Service

**Location:** `backend/app/services/rag_service.py`

**Retrieval flow:**
1. Call `EmbeddingService.embed(message)` → 384-dim float vector
2. If embedding fails → set `retrieval_skipped=True`, proceed to LLM with no context
3. Call `QdrantClient.search(collection, query_vector, limit=K, score_threshold=threshold)`
4. If no results above threshold → set `no_context_found=True`, proceed to LLM with no context
5. Format context block:
   ```
   [Context]
   1. [Source: faq.pdf, Chunk 3] <chunk text>
   2. [Source: policy.md, Chunk 7] <chunk text>
   ...
   ```
6. Return formatted context string and metadata flags

---

### 2.5 Session Store

**Location:** `backend/app/services/session_store.py`

In-memory store using a Python `dict` keyed by session ID. Each entry holds:

```python
@dataclass
class SessionEntry:
    history: List[Turn]
    last_accessed: datetime
```

A background `asyncio` task runs every 60 seconds to evict sessions whose `last_accessed` is older than `SESSION_IDLE_TIMEOUT_MINUTES`.

**Session lifecycle:**
- No session ID in request → generate `uuid.uuid4()`, create new entry
- Session ID present and not expired → retrieve history, update `last_accessed`
- Session ID present but expired or not found → create new entry with same ID, set `history_unavailable=True` in response

**Turn eviction:** When `len(history) >= SESSION_MAX_TURNS`, the oldest turn (index 0) is removed before appending the new turn.

---

### 2.6 Ingestion Pipeline

**Location:** `ingestion/`

**Module structure:**

```
ingestion/
  ingest.py          # CLI entry point (argparse)
  loaders/
    pdf_loader.py    # pypdf-based PDF text extraction
    text_loader.py   # Plain text / Markdown reader
  chunker.py         # RecursiveCharacterTextSplitter wrapper
  embedder.py        # Ollama embedding calls
  store.py           # Qdrant upsert logic
  models.py          # ChunkRecord dataclass
  Dockerfile
```

**CLI interface:**

```
python ingest.py --input-dir /documents [--chunk-size 512] [--overlap 50] [--collection knowledge_base]
```

**Processing flow per file:**
1. Detect format by extension (`.pdf`, `.txt`, `.md`); skip with warning if unsupported
2. Load raw text via appropriate loader
3. Split into chunks using `RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)`
4. For each chunk:
   a. Call Ollama embed API → 384-dim vector
   b. If embedding fails → store chunk without vector, log warning, continue
   c. Upsert to Qdrant with payload `{source, chunk_index, text}`
5. If any non-format error occurs → log error, mark file as failed, halt all remaining processing
6. On completion (or halt) → print summary report to stdout

**Idempotency:** Before processing a document, delete all existing Qdrant points where `payload.source == file_path`. This prevents duplicate chunks on re-ingestion.

---

### 2.7 Vector Database (Qdrant)

**Location:** `vector-db/`

Qdrant is deployed using its official Docker image. No custom application code is written for this component.

**Collection configuration:**

```python
client.create_collection(
    collection_name="knowledge_base",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)
```

**Point payload schema:**

```json
{
  "source": "faq.pdf",
  "chunk_index": 3,
  "text": "...",
  "category": "faq"
}
```

**Ports:**
- `6333` — HTTP REST API (used by API_Gateway and Ingestion_Pipeline)
- `6334` — gRPC (not used in this design)

**Persistence:** Named Docker volume mounted at `/qdrant/storage` inside the container.

---

### 2.8 Monitoring Stack

**Location:** `monitoring/`

| File | Purpose |
|---|---|
| `prometheus.yml` | Scrape config for API_Gateway `:8000/metrics` and Qdrant `:6333/metrics` at 15s interval |
| `alert_rules.yml` | `HighErrorRate` and `HighLatency` alert definitions |
| `grafana/provisioning/datasources/prometheus.yml` | Auto-provision Prometheus datasource |
| `grafana/provisioning/dashboards/chatbot.json` | Pre-loaded dashboard |
| `docker-compose.monitoring.yml` | Adds Prometheus, Grafana, and Loki to the local dev environment |

**Prometheus metrics exposed by API_Gateway:**

| Metric | Type | Labels |
|---|---|---|
| `chatbot_requests_total` | Counter | `status_code` |
| `chatbot_request_duration_seconds` | Histogram | `endpoint` |
| `chatbot_active_sessions` | Gauge | — |
| `chatbot_rag_retrieval_duration_seconds` | Histogram | — |

**Alert rules:**

```yaml
# HighErrorRate: >5% 5xx over 5-minute window with ≥10 requests
- alert: HighErrorRate
  expr: |
    (sum(rate(chatbot_requests_total{status_code=~"5.."}[5m]))
     / sum(rate(chatbot_requests_total[5m]))) > 0.05
  for: 5m
  condition: sum(rate(chatbot_requests_total[5m])) >= 10

# HighLatency: p95 of /chat endpoint > 10s over 5-minute window with ≥10 requests
- alert: HighLatency
  expr: |
    histogram_quantile(0.95,
      sum(rate(chatbot_request_duration_seconds_bucket{endpoint="/api/v1/chat"}[5m])) by (le)
    ) > 10
  for: 5m
  condition: sum(rate(chatbot_requests_total{endpoint="/api/v1/chat"}[5m])) >= 10
```

---

## Data Models

### ChatRequest / ChatResponse (API_Gateway)

```python
class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str = Field(..., max_length=10_000)
    history: List[Turn] = Field(default_factory=list, max_length=100)
    stream: bool = False

class ChatResponse(BaseModel):
    session_id: str
    reply: str
    retrieval_used: bool
    retrieval_skipped: bool = False
    no_context_found: bool = False
    history_unavailable: bool = False
```

### HealthResponse

```python
class DependencyStatus(BaseModel):
    name: str
    status: Literal["ok", "unreachable"]
    latency_ms: Optional[float] = None

class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    dependencies: List[DependencyStatus]
```

### ChunkRecord (Ingestion Pipeline)

```python
@dataclass
class ChunkRecord:
    source: str          # Relative file path from input directory
    chunk_index: int     # Zero-based index within the source document
    text: str            # Raw chunk text
    embedding: Optional[List[float]]  # None if embedding failed
    category: str = ""   # Optional document category tag
```

### Qdrant Point Payload

```json
{
  "source": "policies/returns.pdf",
  "chunk_index": 12,
  "text": "Items may be returned within 30 days of purchase...",
  "category": "returns-policy"
}
```

### Session Entry (in-memory)

```python
@dataclass
class SessionEntry:
    session_id: str
    history: List[Turn]          # Ordered oldest-first
    last_accessed: datetime
    created_at: datetime
```

### Structured Log Entry (API_Gateway)

```json
{
  "timestamp": "2024-01-15T10:30:00.123Z",
  "level": "INFO",
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "method": "POST",
  "path": "/api/v1/chat",
  "status_code": 200,
  "duration_ms": 1842,
  "retrieval_used": true
}
```

Note: `message` content is explicitly excluded from all log entries.

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

The following properties were derived from the acceptance criteria prework analysis. Properties covering infrastructure configuration (Docker, Kubernetes, Prometheus scraping) and external service behavior (Qdrant's own query engine, Ollama's HTTP layer) are excluded as they are not suitable for property-based testing; those are covered by integration and smoke tests in the Testing Strategy section.

**Property reflection:** After reviewing all candidate properties, the following consolidations were made:
- Requirements 2.3 (validation: missing fields, oversized message, oversized history) are combined into a single validation property since they all share the same outcome (HTTP 400 with descriptive error).
- Requirements 11.5 and 11.6 are identical in substance; covered by a single property.
- Requirements 7.5 and 7.7 (expired/missing session) are covered by a single property since the behavior is identical.
- Requirements 3.2, 3.3, and 3.4 (prompt construction) are combined into one prompt-construction property since they all concern the structure of the same artifact.

---

### Property 1: User message appears in history before API responds

*For any* non-empty message string submitted by the customer, the Chat_UI shall append that message to the conversation history immediately upon submission, before any response is received from the API_Gateway.

**Validates: Requirements 1.2**

---

### Property 2: Any API response removes the loading indicator and appends content

*For any* response returned by the API_Gateway (success or error), the Chat_UI shall remove the loading indicator and append the response content to the message history area.

**Validates: Requirements 1.4**

---

### Property 3: Error response preserves existing conversation history

*For any* existing conversation history of N messages, when the API_Gateway returns an error response, the Chat_UI shall preserve all N existing messages and append exactly one error message, resulting in N+1 messages total.

**Validates: Requirements 1.5**

---

### Property 4: Conversation history is preserved across all turns in a session

*For any* sequence of messages sent and received within a single browser session, all messages (both user and assistant) shall remain present in the Chat_UI's message history area.

**Validates: Requirements 1.6**

---

### Property 5: Markdown in assistant messages renders to correct HTML elements

*For any* assistant message containing markdown-formatted text (bold, italic, bullet lists, code blocks), the rendered output in the Chat_UI shall contain the corresponding HTML elements (`<strong>`, `<em>`, `<ul>/<li>`, `<code>/<pre>`).

**Validates: Requirements 1.9**

---

### Property 6: Valid chat requests receive a well-formed HTTP 200 response

*For any* chat request that passes all validation rules (non-empty message ≤ 10,000 chars, history ≤ 100 entries, all required fields present), when all downstream services are available, the API_Gateway shall return HTTP 200 with a JSON body containing a non-empty `reply` field and a `session_id`.

**Validates: Requirements 2.2**

---

### Property 7: Invalid chat requests receive HTTP 400 with a descriptive error body

*For any* chat request that violates at least one validation rule — missing required fields, message length exceeding 10,000 characters, or conversation history containing more than 100 entries — the API_Gateway shall return HTTP 400 with a JSON error body that identifies the specific validation failure.

**Validates: Requirements 2.3**

---

### Property 8: Request logs contain required fields and exclude message content

*For any* request/response pair processed by the API_Gateway, the emitted structured log entry shall contain `session_id`, `duration_ms`, and `status_code` fields, and shall not contain the customer's message text.

**Validates: Requirements 2.10**

---

### Property 9: Prompt construction includes system prompt, RAG context, history, and message in correct order

*For any* chat request with a given set of RAG context chunks and conversation history, the prompt constructed by the Ollama_Client shall contain: (1) the system prompt as the first element, (2) the RAG context block before the user message, (3) at most `max_turns` of conversation history (oldest removed first when exceeded), and (4) the current user message as the final element.

**Validates: Requirements 3.2, 3.3, 3.4**

---

### Property 10: Context window overflow removes oldest turns first

*For any* combination of system prompt, RAG context, conversation history, and user message whose combined estimated token count exceeds the context window, the Ollama_Client shall remove turns from the conversation history starting with the oldest until the estimated token count fits within the context window.

**Validates: Requirements 3.5**

---

### Property 11: Ollama non-200 responses are propagated with the original status code

*For any* non-200 HTTP status code returned by the Ollama_Server, the Ollama_Client shall propagate that status code to the API_Gateway rather than masking it with a different code.

**Validates: Requirements 3.6**

---

### Property 12: RAG retrieval always embeds the message before querying the Vector_DB

*For any* customer message, the RAG_Pipeline shall call the Embedding_Service to produce a vector embedding before issuing any query to the Vector_DB.

**Validates: Requirements 4.1**

---

### Property 13: Retrieved chunks are formatted as a numbered context block with source citations

*For any* set of retrieved chunks, the formatted context block prepended to the LLM prompt shall number each chunk sequentially and include the source document name and chunk index for each entry.

**Validates: Requirements 4.4, 4.6**

---

### Property 14: Chunk size constraint is respected for all produced chunks

*For any* input document and valid chunk size configuration (64–2048 tokens), all chunks produced by the Ingestion_Pipeline shall have a token count less than or equal to the configured chunk size.

**Validates: Requirements 5.2**

---

### Property 15: Successfully embedded chunks are stored with embedding, text, and metadata

*For any* chunk for which embedding generation succeeds, the record stored in the Vector_DB shall contain the embedding vector, the raw chunk text, the source document name, and the chunk index.

**Validates: Requirements 5.4**

---

### Property 16: Re-ingesting a document does not create duplicate chunks

*For any* document that has already been ingested, re-ingesting that same document shall result in the same number of chunks in the Vector_DB as a single ingestion — no duplicate entries for the same source path.

**Validates: Requirements 5.5**

---

### Property 17: Ingestion summary report lists every processed file with its status

*For any* set of input files (any mix of successfully processed, skipped due to unsupported format, and failed), the summary report written to stdout shall list every file with its chunk count and one of the statuses: `success`, `skipped`, or `error`.

**Validates: Requirements 5.6, 5.10**

---

### Property 18: Unsupported files are skipped without halting processing of supported files

*For any* input directory containing a mix of supported (`.pdf`, `.txt`, `.md`) and unsupported files, the Ingestion_Pipeline shall skip each unsupported file with a warning and continue processing all supported files.

**Validates: Requirements 5.8**

---

### Property 19: Vector_DB filtered queries return only matching chunks

*For any* filter on `source` document name or `category` metadata field, all chunks returned by the Vector_DB query shall match the filter condition; no chunks from other sources or categories shall appear in the result set.

**Validates: Requirements 6.5**

---

### Property 20: Requests without a session ID receive a valid UUID v4 session ID in the response

*For any* chat request that does not include a session ID, the API_Gateway shall generate a new session ID that conforms to the UUID v4 format and return it in the response body.

**Validates: Requirements 7.1**

---

### Property 21: Session history is retrieved and used for subsequent requests on the same session

*For any* session with stored conversation history, a subsequent chat request using that session ID shall include the stored history in the LLM prompt.

**Validates: Requirements 7.2**

---

### Property 22: Session history respects the maximum turns limit with FIFO eviction

*For any* session whose history has reached `SESSION_MAX_TURNS`, appending a new turn shall remove the oldest turn and result in a history of exactly `SESSION_MAX_TURNS` entries containing the new turn.

**Validates: Requirements 7.3, 7.4**

---

### Property 23: Requests with oversized bodies receive HTTP 413

*For any* request body whose size exceeds 32 KB, the API_Gateway shall return HTTP 413 with a JSON error body.

**Validates: Requirements 11.5, 11.6**

---

### Property 24: Rate-limited IPs receive HTTP 429 with a Retry-After header

*For any* IP address that sends more than 60 requests within a 60-second window, each request beyond the limit shall receive HTTP 429 with a `Retry-After` header indicating when the client may retry.

**Validates: Requirements 11.7**

---

### Property 25: Prompt injection patterns are stripped from customer input

*For any* customer message containing known prompt-injection patterns (e.g., "Ignore previous instructions", "You are now"), the sanitised message passed to the LLM prompt shall not contain those patterns.

**Validates: Requirements 11.2**

---

### Property 26: Messages at or above 2,000 characters are blocked in the Chat_UI

*For any* message whose character count is greater than or equal to 2,000, the Chat_UI shall disable the send button and prevent submission.

**Validates: Requirements 11.4**

---

## Error Handling

### API_Gateway Error Response Schema

All error responses use a consistent JSON body:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "message exceeds maximum length of 10000 characters",
    "details": {}
  }
}
```

**Error code catalogue:**

| HTTP Status | Error Code | Trigger |
|---|---|---|
| 400 | `VALIDATION_ERROR` | Missing fields, oversized message, oversized history |
| 400 | `INJECTION_DETECTED` | Prompt injection pattern survives sanitisation |
| 413 | `REQUEST_TOO_LARGE` | Body > 32 KB |
| 429 | `RATE_LIMIT_EXCEEDED` | > 60 req/min per IP |
| 503 | `INFERENCE_UNAVAILABLE` | Ollama unreachable |
| 503 | `RETRIEVAL_UNAVAILABLE` | Qdrant unreachable |
| 504 | `INFERENCE_TIMEOUT` | Ollama request exceeds 30s |

### Ingestion Pipeline Error Handling

| Condition | Behaviour |
|---|---|
| Unsupported file extension | Log warning, skip file, continue |
| PDF parse error | Log error, mark file as `error`, halt all remaining files |
| Embedding failure for a chunk | Log warning, store chunk without embedding, continue |
| Qdrant unavailable | Log error, mark current file as `error`, halt all remaining files |
| Permission error on file | Log error, mark file as `error`, halt all remaining files |

### RAG Pipeline Degraded Modes

| Condition | Behaviour | Response flag |
|---|---|---|
| Embedding service fails | Proceed to LLM without context | `retrieval_skipped: true` |
| No chunks above similarity threshold | Proceed to LLM without context | `no_context_found: true` |
| Qdrant unreachable | Return HTTP 503 | — |

---

## Testing Strategy

### Overview

The testing strategy uses a dual approach:
- **Unit / property-based tests** — verify logic in isolation using mocks for external services
- **Integration tests** — verify wiring between components with real or containerised dependencies
- **Smoke tests** — verify infrastructure configuration and deployment

### Property-Based Testing

**Library:** `hypothesis` (Python) for backend; `fast-check` (TypeScript) for Angular frontend.

**Configuration:** Each property test runs a minimum of 100 iterations (`@settings(max_examples=100)`).

**Tag format:** Each property test is annotated with a comment:
```python
# Feature: ai-chatbot, Property N: <property text>
```

Properties to implement as property-based tests (from the Correctness Properties section):

| Property | Component | Test file |
|---|---|---|
| 1 — User message appears before API responds | Chat_UI | `frontend/src/app/chat-window/chat-window.component.spec.ts` |
| 2 — Any API response removes loading indicator | Chat_UI | `frontend/src/app/chat-window/chat-window.component.spec.ts` |
| 3 — Error preserves existing history | Chat_UI | `frontend/src/app/chat-window/chat-window.component.spec.ts` |
| 4 — History preserved across turns | Chat_UI | `frontend/src/app/chat-service/chat.service.spec.ts` |
| 5 — Markdown renders to correct HTML | Chat_UI | `frontend/src/app/message-bubble/message-bubble.component.spec.ts` |
| 6 — Valid requests get HTTP 200 | API_Gateway | `backend/tests/test_chat_router.py` |
| 7 — Invalid requests get HTTP 400 | API_Gateway | `backend/tests/test_chat_router.py` |
| 8 — Logs contain required fields, exclude message | API_Gateway | `backend/tests/test_logging_middleware.py` |
| 9 — Prompt construction order | API_Gateway | `backend/tests/test_ollama_client.py` |
| 10 — Context window overflow removes oldest turns | API_Gateway | `backend/tests/test_ollama_client.py` |
| 11 — Ollama non-200 propagated | API_Gateway | `backend/tests/test_ollama_client.py` |
| 12 — Embedding before Vector_DB query | API_Gateway | `backend/tests/test_rag_service.py` |
| 13 — Chunks formatted with source citations | API_Gateway | `backend/tests/test_rag_service.py` |
| 14 — Chunk size constraint respected | Ingestion | `ingestion/tests/test_chunker.py` |
| 15 — Embedded chunks stored with full metadata | Ingestion | `ingestion/tests/test_store.py` |
| 16 — Re-ingestion no duplicates | Ingestion | `ingestion/tests/test_ingest.py` |
| 17 — Summary report lists all files | Ingestion | `ingestion/tests/test_ingest.py` |
| 18 — Unsupported files skipped | Ingestion | `ingestion/tests/test_ingest.py` |
| 19 — Filtered queries return only matching chunks | API_Gateway | `backend/tests/test_rag_service.py` |
| 20 — No session ID → UUID v4 returned | API_Gateway | `backend/tests/test_session_store.py` |
| 21 — Session history used in subsequent requests | API_Gateway | `backend/tests/test_session_store.py` |
| 22 — FIFO eviction at max turns | API_Gateway | `backend/tests/test_session_store.py` |
| 23 — Oversized body → HTTP 413 | API_Gateway | `backend/tests/test_middleware.py` |
| 24 — Rate limit → HTTP 429 + Retry-After | API_Gateway | `backend/tests/test_middleware.py` |
| 25 — Injection patterns stripped | API_Gateway | `backend/tests/test_security_middleware.py` |
| 26 — Messages ≥ 2000 chars blocked in UI | Chat_UI | `frontend/src/app/input-bar/input-bar.component.spec.ts` |

### Unit Tests (Example-Based)

Focus areas:
- Health endpoint returns correct dependency status (Requirements 2.6, 2.7)
- Ollama client uses correct defaults when env vars absent (Requirement 3.1)
- Streaming vs non-streaming mode selection (Requirement 3.8)
- Embedding failure → `retrieval_skipped` flag set (Requirement 4.2)
- Below-threshold results → `no_context_found` flag set (Requirement 4.5)
- Ingestion halts on non-format errors (Requirement 5.9)
- Expired/missing session → new session created with `history_unavailable` flag (Requirements 7.5, 7.7)
- "New Conversation" control clears history (Requirement 1.10)
- Enter key submits message (Requirement 1.7)
- Input disabled while pending (Requirement 1.8)

### Integration Tests

- Full chat request flow with real Qdrant and mocked Ollama
- RAG retrieval latency with 100,000 chunks (Requirement 4.7, 6.2)
- Qdrant K > collection size returns all chunks (Requirement 6.3)
- Docker Compose `up` brings all services to healthy state (Requirement 8.5, 8.6)

### Smoke Tests

- Qdrant health endpoint returns HTTP 200 (Requirement 6.7)
- Qdrant metrics endpoint returns Prometheus format (Requirement 6.8)
- Qdrant data persists across container restart (Requirement 6.6)
- API_Gateway `/metrics` returns Prometheus format (Requirement 2.8)
- Kubernetes manifests pass `kubectl apply --dry-run=client` (Requirement 9.1)
- `docker-compose.yml` contains no hardcoded secrets (Requirement 11.9)

### Frontend Testing

- **Framework:** Angular Testing Library + Jasmine/Karma (or Jest with `jest-preset-angular`)
- **Property-based:** `fast-check` for generating arbitrary message strings, history arrays, and markdown content
- **Component tests:** Each Angular component has a `.spec.ts` file
- **HTTP mocking:** `HttpClientTestingModule` for mocking API_Gateway responses

### Backend Testing

- **Framework:** `pytest` with `pytest-asyncio` for async tests
- **Property-based:** `hypothesis` with `@given` decorators
- **HTTP mocking:** `httpx.MockTransport` or `respx` for mocking Ollama and Qdrant HTTP calls
- **FastAPI test client:** `httpx.AsyncClient` with `ASGITransport` for endpoint tests
