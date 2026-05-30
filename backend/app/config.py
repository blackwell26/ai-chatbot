"""
Application configuration loaded from environment variables.

All settings are read from the environment (or a .env file) using
pydantic-settings.  A module-level singleton ``settings`` is exported
so that the rest of the application can import it directly:

    from app.config import settings
"""

from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------ #
    # Ollama                                                               #
    # ------------------------------------------------------------------ #
    ollama_host: str = "192.168.1.88"
    ollama_port: int = 11434
    ollama_model: str = "llama3.2"
    ollama_embed_model: str = "all-minilm:l6-v2"
    ollama_timeout: int = 30  # seconds

    # ------------------------------------------------------------------ #
    # Qdrant / Vector DB                                                   #
    # ------------------------------------------------------------------ #
    qdrant_url: Optional[str] = None  # e.g. "http://qdrant:6333"
    qdrant_collection: str = "knowledge_base"

    # ------------------------------------------------------------------ #
    # RAG pipeline                                                         #
    # ------------------------------------------------------------------ #
    rag_top_k: int = 5
    rag_similarity_threshold: float = 0.5

    # ------------------------------------------------------------------ #
    # Session management                                                   #
    # ------------------------------------------------------------------ #
    session_max_turns: int = 20
    session_idle_timeout_minutes: int = 30

    # ------------------------------------------------------------------ #
    # CORS                                                                 #
    # ------------------------------------------------------------------ #
    cors_origin: str = "http://localhost:4200"

    # ------------------------------------------------------------------ #
    # Request validation                                                   #
    # ------------------------------------------------------------------ #
    max_history_entries: int = 100
    max_message_chars: int = 10_000

    # ------------------------------------------------------------------ #
    # Rate limiting (slowapi format)                                       #
    # ------------------------------------------------------------------ #
    rate_limit: str = "60/minute"

    # ------------------------------------------------------------------ #
    # TLS (optional)                                                       #
    # ------------------------------------------------------------------ #
    tls_cert_file: Optional[str] = None
    tls_key_file: Optional[str] = None


# Module-level singleton — import this throughout the application.
settings = Settings()
