# Implementation Plan: AI Chatbot

## Overview

This plan breaks the AI chatbot system into incremental coding tasks across five independently deployable components: the Angular Chat_UI, the FastAPI API_Gateway (including RAG pipeline, Ollama client, and session store), the Python Ingestion_Pipeline, the Qdrant Vector_DB configuration, and the monitoring/infrastructure layer. Tasks are ordered so each step builds on the previous, with property-based tests placed close to the code they validate.

---

## Tasks

- [~] 1. Set up project structure and shared configuration
  - Create `backend/`, `frontend/`, `ingestion/`, `vector-db/`, `monitoring/`, `docker/`, `k8s/` directory scaffolding with placeholder `README.md` files
  - Create `backend/requirements.txt` with pinned versions: `fastapi==0.115.0`, `uvicorn[standard]==0.30.6`, `pydantic==2.7.4`, `ollama==0.3.3`, `qdrant-client==1.10.1`, `hypothesis==6.112.0`, `pytest==8.3.3`, `pytest-asyncio==0.23.8`, `httpx==0.27.2`, `slowapi==0.1.9`, `prometheus-client==0.21.0`, `python-multipart==0.0.9`
  - Create `ingestion/requirements.txt` with pinned versions: `pypdf==4.3.1`, `langchain-text-splitters==0.3.0`, `qdrant-client==1.10.1`, `ollama==0.3.3`, `hypothesis==6.112.0`, `pytest==8.3.3`
  - Create `frontend/package.json` bootstrapped with Angular 17, `ngx-markdown@17`, and `fast-check@3.21.0`
  - _Requirements: 8.1, 8.2, 8.3_

- [x] 2. Implement API_Gateway configuration and data models
  - [x] 2.1 Create `backend/app/config.py` — `Settings` class using `pydantic-settings` reading all environment variables listed in the design (OLLAMA_HOST, OLLAMA_PORT, OLLAMA_MODEL, OLLAMA_EMBED_MODEL, OLLAMA_TIMEOUT, QDRANT_URL, QDRANT_COLLECTION, RAG_TOP_K, RAG_SIMILARITY_THRESHOLD, SESSION_MAX_TURNS, SESSION_IDLE_TIMEOUT_MINUTES, CORS_ORIGIN, MAX_HISTORY_ENTRIES, MAX_MESSAGE_CHARS, RATE_LIMIT, TLS_CERT_FILE, TLS_KEY_FILE) with the defaults specified in the design
    - _Requirements: 11.1_

  - [x] 2.2 Create `backend/app/models/chat.py` — Pydantic models: `Turn`, `ChatRequest`, `ChatResponse`, `DependencyStatus`, `HealthResponse`, and the error envelope `ErrorBody`/`ErrorResponse`
    - Include `stream: bool = False` on `ChatRequest`
    - _Requirements: 2.1, 2.2, 2.3, 7.1_

  - [x] 2.3 Write property test for ChatRequest validation
    - **Property 7: Invalid chat requests receive HTTP 400 with a descriptive error body**
    - **Validates: Requirements 2.3**
    - File: `backend/tests/test_chat_router.py`

- [ ] 3. Implement API_Gateway middleware stack
  - [x] 3.1 Create `backend/app/middleware/logging.py` — `StructuredLoggingMiddleware` that emits a JSON log entry per request containing `timestamp`, `level`, `session_id`, `method`, `path`, `status_code`, `duration_ms`, `retrieval_used`; explicitly excludes message content
    - _Requirements: 2.10, 10.7_

  - [ ]* 3.2 Write property test for structured logging middleware
    - **Property 8: Request logs contain required fields and exclude message content**
    - **Validates: Requirements 2.10**
    - File: `backend/tests/test_logging_middleware.py`

  - [x] 3.3 Create `backend/app/middleware/security.py` — `PromptInjectionMiddleware` that strips known injection patterns (e.g., "Ignore previous instructions", "You are now") from the customer message field; if a pattern survives stripping, returns HTTP 400 with `INJECTION_DETECTED` error code
    - _Requirements: 11.2, 11.3_

  - [ ]* 3.4 Write property test for prompt injection sanitisation
    - **Property 25: Prompt injection patterns are stripped from customer input**
    - **Validates: Requirements 11.2**
    - File: `backend/tests/test_security_middleware.py`

  - [~] 3.5 Register `CORSMiddleware`, `RequestSizeLimitMiddleware` (32 KB limit → HTTP 413), and `slowapi` rate limiter (60 req/min per IP → HTTP 429 + `Retry-After`) in `backend/app/main.py`
    - _Requirements: 2.9, 11.5, 11.6, 11.7_

  - [ ]* 3.6 Write property test for oversized body rejection
    - **Property 23: Requests with oversized bodies receive HTTP 413**
    - **Validates: Requirements 11.5, 11.6**
    - File: `backend/tests/test_middleware.py`

  - [ ]* 3.7 Write property test for rate limiting
    - **Property 24: Rate-limited IPs receive HTTP 429 with a Retry-After header**
    - **Validates: Requirements 11.7**
    - File: `backend/tests/test_middleware.py`

- [~] 4. Checkpoint — Ensure all backend middleware tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Implement session store
  - [x] 5.1 Create `backend/app/services/session_store.py` — `SessionStore` class with in-memory `dict` keyed by session ID; `SessionEntry` dataclass holding `session_id`, `history: List[Turn]`, `last_accessed`, `created_at`; methods: `get_or_create(session_id)`, `append_turn(session_id, turn)`, `expire_sessions()`; background `asyncio` task evicting sessions idle longer than `SESSION_IDLE_TIMEOUT_MINUTES`; FIFO eviction when `len(history) >= SESSION_MAX_TURNS`
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7_

  - [ ]* 5.2 Write property test for session ID generation
    - **Property 20: Requests without a session ID receive a valid UUID v4 session ID in the response**
    - **Validates: Requirements 7.1**
    - File: `backend/tests/test_session_store.py`

  - [ ]* 5.3 Write property test for session history retrieval
    - **Property 21: Session history is retrieved and used for subsequent requests on the same session**
    - **Validates: Requirements 7.2**
    - File: `backend/tests/test_session_store.py`

  - [ ]* 5.4 Write property test for FIFO turn eviction
    - **Property 22: Session history respects the maximum turns limit with FIFO eviction**
    - **Validates: Requirements 7.3, 7.4**
    - File: `backend/tests/test_session_store.py`

- [ ] 6. Implement Ollama client
  - [x] 6.1 Create `backend/app/services/ollama_client.py` — async `OllamaClient` wrapping `ollama.AsyncClient`; instantiated at startup with host/port from `Settings`; `generate(prompt_parts, stream)` method; prompt construction order: (1) system prompt, (2) RAG context block, (3) conversation history up to `max_turns` oldest-first, (4) current user message; token estimation via `len(text) // 4`; context window overflow removes oldest turns one at a time; error taxonomy: `OllamaConnectionError` for TCP failures, `OllamaHTTPError(status_code, message)` for non-200 responses, `asyncio.TimeoutError` for timeout
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9_

  - [~] 6.2 Write property test for prompt construction order
    - **Property 9: Prompt construction includes system prompt, RAG context, history, and message in correct order**
    - **Validates: Requirements 3.2, 3.3, 3.4**
    - File: `backend/tests/test_ollama_client.py`

  - [ ]* 6.3 Write property test for context window overflow
    - **Property 10: Context window overflow removes oldest turns first**
    - **Validates: Requirements 3.5**
    - File: `backend/tests/test_ollama_client.py`

  - [ ]* 6.4 Write property test for Ollama non-200 propagation
    - **Property 11: Ollama non-200 responses are propagated with the original status code**
    - **Validates: Requirements 3.6**
    - File: `backend/tests/test_ollama_client.py`

- [ ] 7. Implement embedding service and RAG pipeline
  - [~] 7.1 Create `backend/app/services/embedding_service.py` — `EmbeddingService` class with async `embed(text: str) -> List[float]` method calling Ollama's embed API with `OLLAMA_EMBED_MODEL`; raises `EmbeddingError` on failure
    - _Requirements: 4.1, 4.2_

  - [~] 7.2 Create `backend/app/services/rag_service.py` — `RAGService` class; `retrieve(message)` method: (1) calls `EmbeddingService.embed(message)`, on failure sets `retrieval_skipped=True` and returns empty context; (2) queries Qdrant with `top_k=RAG_TOP_K`, `score_threshold=RAG_SIMILARITY_THRESHOLD`; (3) if no results above threshold sets `no_context_found=True`; (4) formats context block as numbered list with `[Source: <name>, Chunk <index>]` citations; returns `(context_str, retrieval_used, retrieval_skipped, no_context_found)`
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7_

  - [ ]* 7.3 Write property test for embedding-before-query ordering
    - **Property 12: RAG retrieval always embeds the message before querying the Vector_DB**
    - **Validates: Requirements 4.1**
    - File: `backend/tests/test_rag_service.py`

  - [ ]* 7.4 Write property test for context block formatting
    - **Property 13: Retrieved chunks are formatted as a numbered context block with source citations**
    - **Validates: Requirements 4.4, 4.6**
    - File: `backend/tests/test_rag_service.py`

  - [ ]* 7.5 Write property test for filtered Vector_DB queries
    - **Property 19: Vector_DB filtered queries return only matching chunks**
    - **Validates: Requirements 6.5**
    - File: `backend/tests/test_rag_service.py`

- [ ] 8. Implement chat router and health endpoint
  - [~] 8.1 Create `backend/app/routers/chat.py` — `POST /api/v1/chat` handler: validate `ChatRequest` (Pydantic handles field/length validation → HTTP 400); call `SessionStore.get_or_create`; call `RAGService.retrieve`; call `OllamaClient.generate`; append turn to session; return `ChatResponse`; enforce 30-second overall timeout → HTTP 504; expose `session_id` in response
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.11, 7.1, 7.2_

  - [~] 8.2 Create `backend/app/routers/health.py` — `GET /api/v1/health` handler: probe Ollama and Qdrant with 5-second timeout each; return `HealthResponse` with HTTP 200 if all healthy, HTTP 503 if any dependency unresponsive; list each dependency name and status
    - _Requirements: 2.6, 2.7_

  - [~] 8.3 Add Prometheus metrics instrumentation to `backend/app/main.py`: register `chatbot_requests_total` (Counter, label `status_code`), `chatbot_request_duration_seconds` (Histogram, label `endpoint`), `chatbot_active_sessions` (Gauge), `chatbot_rag_retrieval_duration_seconds` (Histogram); expose `GET /metrics` endpoint via `prometheus-client`
    - _Requirements: 2.8, 10.1_

  - [ ]* 8.4 Write property test for valid chat request → HTTP 200
    - **Property 6: Valid chat requests receive a well-formed HTTP 200 response**
    - **Validates: Requirements 2.2**
    - File: `backend/tests/test_chat_router.py`

  - [ ]* 8.5 Write property test for invalid chat request → HTTP 400
    - **Property 7: Invalid chat requests receive HTTP 400 with a descriptive error body**
    - **Validates: Requirements 2.3**
    - File: `backend/tests/test_chat_router.py`

- [~] 9. Checkpoint — Ensure all backend service and router tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 10. Implement Ingestion Pipeline
  - [x] 10.1 Create `ingestion/models.py` — `ChunkRecord` dataclass with fields `source`, `chunk_index`, `text`, `embedding`, `category`
    - _Requirements: 5.4_

  - [-] 10.2 Create `ingestion/loaders/pdf_loader.py` using `pypdf` and `ingestion/loaders/text_loader.py` for `.txt`/`.md` files; both return raw text strings
    - _Requirements: 5.1_

  - [-] 10.3 Create `ingestion/chunker.py` — `Chunker` class wrapping `RecursiveCharacterTextSplitter`; accepts `chunk_size` (64–2048, default 512) and `overlap` (0–50% of chunk size, default 50); returns `List[str]`
    - _Requirements: 5.2_

  - [ ]* 10.4 Write property test for chunk size constraint
    - **Property 14: Chunk size constraint is respected for all produced chunks**
    - **Validates: Requirements 5.2**
    - File: `ingestion/tests/test_chunker.py`

  - [~] 10.5 Create `ingestion/embedder.py` — `Embedder` class with `embed(text: str) -> Optional[List[float]]`; returns `None` and logs a warning on failure
    - _Requirements: 5.3_

  - [~] 10.6 Create `ingestion/store.py` — `VectorStore` class with `delete_by_source(source)` and `upsert(chunk_record: ChunkRecord)` methods using `qdrant-client`; `upsert` stores embedding (if present), text, source, chunk_index, category in the Qdrant collection
    - _Requirements: 5.3, 5.4, 5.5_

  - [ ]* 10.7 Write property test for embedded chunk storage
    - **Property 15: Successfully embedded chunks are stored with embedding, text, and metadata**
    - **Validates: Requirements 5.4**
    - File: `ingestion/tests/test_store.py`

  - [~] 10.8 Create `ingestion/ingest.py` — CLI entry point using `argparse`; accepts `--input-dir`, `--chunk-size`, `--overlap`, `--collection`; recursively walks input directory; dispatches to correct loader by extension; skips unsupported formats with warning; calls `VectorStore.delete_by_source` before processing each file (idempotency); on non-format error logs error, marks file as `error`, halts remaining files; prints summary report to stdout listing each file with chunk count and status (`success`, `skipped`, `error`)
    - _Requirements: 5.5, 5.6, 5.7, 5.8, 5.9, 5.10, 5.11_

  - [ ]* 10.9 Write property test for re-ingestion deduplication
    - **Property 16: Re-ingesting a document does not create duplicate chunks**
    - **Validates: Requirements 5.5**
    - File: `ingestion/tests/test_ingest.py`

  - [ ]* 10.10 Write property test for summary report completeness
    - **Property 17: Ingestion summary report lists every processed file with its status**
    - **Validates: Requirements 5.6, 5.10**
    - File: `ingestion/tests/test_ingest.py`

  - [ ]* 10.11 Write property test for unsupported file skipping
    - **Property 18: Unsupported files are skipped without halting processing of supported files**
    - **Validates: Requirements 5.8**
    - File: `ingestion/tests/test_ingest.py`

- [~] 11. Checkpoint — Ensure all ingestion pipeline tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 12. Implement Angular Chat_UI
  - [-] 12.1 Generate Angular project in `frontend/` with routing disabled; install `ngx-markdown@17` and `fast-check@3.21.0`; configure `AppModule` to import `MarkdownModule.forRoot()`, `HttpClientModule`, `ReactiveFormsModule`
    - _Requirements: 1.1, 1.9_

  - [~] 12.2 Create `ChatService` (`frontend/src/app/chat-service/chat.service.ts`) — manages `sessionStorage`-backed `session_id`; `sendMessage(message, history)` method posting to `POST /api/v1/chat`; exposes `pending$: BehaviorSubject<boolean>`; exposes `newConversation()` method that clears history and removes `session_id` from `sessionStorage`
    - _Requirements: 1.2, 1.3, 1.6, 1.10, 7.1_

  - [ ]* 12.3 Write property test for conversation history preservation
    - **Property 4: Conversation history is preserved across all turns in a session**
    - **Validates: Requirements 1.6**
    - File: `frontend/src/app/chat-service/chat.service.spec.ts`

  - [~] 12.4 Create `MessageBubbleComponent` (`frontend/src/app/message-bubble/`) — renders a single `Turn`; uses `ngx-markdown` for assistant messages; plain text for user messages
    - _Requirements: 1.9_

  - [ ]* 12.5 Write property test for markdown rendering
    - **Property 5: Markdown in assistant messages renders to correct HTML elements**
    - **Validates: Requirements 1.9**
    - File: `frontend/src/app/message-bubble/message-bubble.component.spec.ts`

  - [~] 12.6 Create `InputBarComponent` (`frontend/src/app/input-bar/`) — `FormControl` with `Validators.maxLength(2000)`; character count indicator; send button disabled when `control.invalid || pending`; Enter key triggers submit; emits `messageSent` event
    - _Requirements: 1.7, 1.8, 11.4_

  - [ ]* 12.7 Write property test for message length blocking
    - **Property 26: Messages at or above 2,000 characters are blocked in the Chat_UI**
    - **Validates: Requirements 11.4**
    - File: `frontend/src/app/input-bar/input-bar.component.spec.ts`

  - [~] 12.8 Create `ChatWindowComponent` (`frontend/src/app/chat-window/`) — scrollable message history area; renders `MessageBubbleComponent` for each turn; shows loading indicator while `pending$` is true; appends assistant reply or user-readable error message on response; "New Conversation" button calls `ChatService.newConversation()`
    - _Requirements: 1.1, 1.3, 1.4, 1.5, 1.10_

  - [ ]* 12.9 Write property test for user message appearing before API responds
    - **Property 1: User message appears in history before API responds**
    - **Validates: Requirements 1.2**
    - File: `frontend/src/app/chat-window/chat-window.component.spec.ts`

  - [ ]* 12.10 Write property test for loading indicator removal on any response
    - **Property 2: Any API response removes the loading indicator and appends content**
    - **Validates: Requirements 1.4**
    - File: `frontend/src/app/chat-window/chat-window.component.spec.ts`

  - [ ]* 12.11 Write property test for error response preserving history
    - **Property 3: Error response preserves existing conversation history**
    - **Validates: Requirements 1.5**
    - File: `frontend/src/app/chat-window/chat-window.component.spec.ts`

  - [~] 12.12 Wire `AppComponent` (`frontend/src/app/app.component.ts`) to host `ChatWindowComponent` and `InputBarComponent`; connect `messageSent` event to `ChatService.sendMessage`
    - _Requirements: 1.1_

- [~] 13. Checkpoint — Ensure all frontend tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 14. Configure Vector_DB (Qdrant)
  - [ ] 14.1 Create `vector-db/init_collection.py` — script that connects to Qdrant and creates the `knowledge_base` collection with `VectorParams(size=384, distance=Distance.COSINE)` if it does not already exist; idempotent (no error if collection exists)
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5_

- [ ] 15. Write Docker configuration
  - [~] 15.1 Create `backend/Dockerfile` — multi-stage build; final stage runs `uvicorn app.main:app --host 0.0.0.0 --port 8000`; exposes port 8000
    - _Requirements: 8.2_

  - [~] 15.2 Create `frontend/Dockerfile` — multi-stage build: stage 1 builds Angular app with `ng build --configuration production`; stage 2 serves compiled output via Nginx on port 80; include `frontend/nginx.conf` with proxy pass for `/api/` to `api_gateway:8000`
    - _Requirements: 8.1_

  - [~] 15.3 Create `ingestion/Dockerfile` — single-stage Python image; sets `WORKDIR /app`; `ENTRYPOINT ["python", "ingest.py"]`; documents that `/documents` should be mounted at runtime
    - _Requirements: 8.3_

  - [~] 15.4 Create `docker/docker-compose.yml` — defines services: `chat_ui` (port 4200→80), `api_gateway` (port 8000→8000), `qdrant` (official image, named volume at `/qdrant/storage`, port 6333), `ingestion` (profile: `ingestion`, mounts host dir to `/documents`); dedicated bridge network; all secrets via `.env` file; no hardcoded credentials
    - _Requirements: 8.4, 8.5, 8.6, 8.7, 8.8, 11.9_

- [ ] 16. Write monitoring configuration
  - [~] 16.1 Create `monitoring/prometheus.yml` — scrape configs for `api_gateway:8000/metrics` and `qdrant:6333/metrics` at 15-second interval; reference `alert_rules.yml`
    - _Requirements: 10.2_

  - [~] 16.2 Create `monitoring/alert_rules.yml` — `HighErrorRate` alert (>5% 5xx over 5-minute window, ≥10 requests) and `HighLatency` alert (p95 of `/api/v1/chat` > 10s over 5-minute window, ≥10 requests)
    - _Requirements: 10.3, 10.5, 10.6_

  - [~] 16.3 Create `monitoring/grafana/provisioning/datasources/prometheus.yml` and `monitoring/grafana/provisioning/dashboards/chatbot.json` — pre-loaded dashboard panels: request rate, error rate, p50/p95/p99 latency, active sessions, RAG retrieval latency
    - _Requirements: 10.4_

  - [~] 16.4 Create `monitoring/docker-compose.monitoring.yml` — adds Prometheus (port 9090), Grafana (port 3000), and Loki services to the local dev environment; references `monitoring/prometheus.yml` and `monitoring/alert_rules.yml`
    - _Requirements: 10.8_

- [ ] 17. Write Kubernetes manifests
  - [~] 17.1 Create `k8s/api-gateway/` — `Deployment` (liveness + readiness probes on `GET /api/v1/health`, `initialDelaySeconds: 10`, `periodSeconds: 15`, `failureThreshold: 3`; CPU resource requests defined), `Service`, `ConfigMap`; create `k8s/api-gateway/hpa.yaml` — `HorizontalPodAutoscaler` scaling 1–5 replicas at 70% CPU
    - _Requirements: 9.1, 9.2, 9.6, 9.7_

  - [~] 17.2 Create `k8s/chat-ui/` — `Deployment` (liveness + readiness probes on HTTP GET `/`, `initialDelaySeconds: 5`, `periodSeconds: 10`, `failureThreshold: 3`), `Service`, `ConfigMap`
    - _Requirements: 9.1, 9.3_

  - [~] 17.3 Create `k8s/vector-db/` — `StatefulSet` with `PersistentVolumeClaim` of 10Gi, `Service`, `ConfigMap`
    - _Requirements: 9.1, 9.4_

  - [~] 17.4 Create `k8s/ingestion/` — Kubernetes `Job` manifest, `ConfigMap`
    - _Requirements: 9.1_

  - [~] 17.5 Create `k8s/secrets.yaml` — `Secret` manifest template with placeholder values for all sensitive configuration (Ollama credentials, Qdrant credentials, TLS cert paths)
    - _Requirements: 9.5_

- [~] 18. Final checkpoint — Ensure all tests pass and manifests validate
  - Ensure all tests pass, ask the user if questions arise.

---

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Property tests use `hypothesis` (Python backend) and `fast-check` (Angular frontend)
- All property tests are annotated with `# Feature: ai-chatbot, Property N: <text>` per the design's tag format
- Checkpoints ensure incremental validation at logical boundaries
- The Qdrant Vector_DB uses its official Docker image — no custom application code is written for it beyond the collection initialisation script and Docker/K8s configuration

---

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["2.1", "2.2", "10.1"] },
    { "id": 1, "tasks": ["2.3", "3.1", "3.3", "5.1", "6.1", "10.2", "10.3", "12.1", "14.1"] },
    { "id": 2, "tasks": ["3.2", "3.4", "3.5", "5.2", "5.3", "5.4", "6.2", "6.3", "6.4", "10.4", "10.5", "12.2"] },
    { "id": 3, "tasks": ["3.6", "3.7", "6.5", "7.1", "10.6", "12.3", "12.4"] },
    { "id": 4, "tasks": ["7.2", "7.3", "7.4", "7.5", "10.7", "10.8", "12.5", "12.6"] },
    { "id": 5, "tasks": ["8.1", "8.2", "8.3", "10.9", "10.10", "10.11", "12.7", "12.8"] },
    { "id": 6, "tasks": ["8.4", "8.5", "12.9", "12.10", "12.11"] },
    { "id": 7, "tasks": ["12.12", "15.1", "15.2", "15.3"] },
    { "id": 8, "tasks": ["15.4", "16.1", "16.2", "16.3", "16.4", "17.1", "17.2", "17.3", "17.4", "17.5"] }
  ]
}
```
