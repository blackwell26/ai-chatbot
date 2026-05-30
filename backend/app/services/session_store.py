"""
In-memory session store for the AI Chatbot API Gateway.

Manages conversation history per session with:
- FIFO turn eviction when the history reaches SESSION_MAX_TURNS (Requirement 7.3, 7.4)
- Idle-timeout expiry via a background asyncio task (Requirement 7.6)
- UUID v4 session ID generation for new sessions (Requirement 7.1)
- history_unavailable flag for expired/missing sessions (Requirement 7.5, 7.7)
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from app.models.chat import Turn

logger = logging.getLogger(__name__)

# Interval at which the background eviction task runs (seconds).
_EVICTION_INTERVAL_SECONDS = 60


@dataclass
class SessionEntry:
    """
    Holds the state for a single chat session.

    ``history`` is ordered oldest-first; the most recent turn is at the end.
    ``last_accessed`` is updated on every ``get_or_create`` call so that the
    idle-timeout eviction task can determine staleness.
    """

    session_id: str
    history: List[Turn] = field(default_factory=list)
    last_accessed: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class SessionStore:
    """
    Thread-safe (asyncio-safe) in-memory session store.

    Parameters
    ----------
    max_turns:
        Maximum number of turns to retain per session.  When the limit is
        reached the oldest turn is evicted before the new one is appended
        (FIFO eviction, Requirements 7.3 and 7.4).
    idle_timeout_minutes:
        Sessions that have not been accessed for this many minutes are
        evicted by the background task (Requirements 7.6 and 7.7).
    """

    def __init__(self, max_turns: int, idle_timeout_minutes: int) -> None:
        if max_turns < 1 or max_turns > 100:
            raise ValueError("max_turns must be between 1 and 100")
        if idle_timeout_minutes < 1 or idle_timeout_minutes > 1440:
            raise ValueError("idle_timeout_minutes must be between 1 and 1440")

        self._max_turns = max_turns
        self._idle_timeout = timedelta(minutes=idle_timeout_minutes)
        self._store: Dict[str, SessionEntry] = {}
        self._background_task: Optional[asyncio.Task] = None  # type: ignore[type-arg]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_or_create(self, session_id: Optional[str]) -> Tuple[SessionEntry, bool]:
        """
        Retrieve an existing, non-expired session or create a new one.

        Parameters
        ----------
        session_id:
            The session ID supplied by the client, or ``None`` when no
            session ID was provided.

        Returns
        -------
        entry:
            The ``SessionEntry`` for this session.
        history_unavailable:
            ``True`` when a new session was created because the supplied
            session ID was absent, expired, or not found (Requirements 7.1,
            7.5, 7.7).  ``False`` when an existing, valid session was
            retrieved (Requirement 7.2).
        """
        now = datetime.now(timezone.utc)

        # --- No session ID supplied: generate a new UUID v4 (Requirement 7.1) ---
        if session_id is None:
            new_id = str(uuid.uuid4())
            entry = SessionEntry(session_id=new_id)
            self._store[new_id] = entry
            logger.debug("Created new session %s (no session_id in request)", new_id)
            return entry, False

        # --- Session ID supplied: look it up ---
        existing = self._store.get(session_id)

        if existing is not None and not self._is_expired(existing, now):
            # Valid, non-expired session — update last_accessed (Requirement 7.2)
            existing.last_accessed = now
            logger.debug("Resumed session %s", session_id)
            return existing, False

        # --- Expired or not found: create a new entry with the same ID ---
        # (Requirements 7.5 and 7.7)
        if existing is not None:
            logger.debug(
                "Session %s has expired (last_accessed=%s); creating fresh entry",
                session_id,
                existing.last_accessed.isoformat(),
            )
        else:
            logger.debug("Session %s not found; creating fresh entry", session_id)

        entry = SessionEntry(session_id=session_id)
        self._store[session_id] = entry
        return entry, True

    def append_turn(self, session_id: str, turn: Turn) -> None:
        """
        Append a turn to the session history, evicting the oldest turn first
        when the history is at capacity (Requirements 7.3 and 7.4).

        Parameters
        ----------
        session_id:
            The session to update.  Must already exist in the store (call
            ``get_or_create`` first).
        turn:
            The ``Turn`` to append.

        Raises
        ------
        KeyError
            If ``session_id`` is not present in the store.
        """
        entry = self._store[session_id]

        # FIFO eviction: remove oldest turn when at capacity
        if len(entry.history) >= self._max_turns:
            evicted = entry.history.pop(0)
            logger.debug(
                "Session %s: evicted oldest turn (role=%s) to stay within max_turns=%d",
                session_id,
                evicted.role,
                self._max_turns,
            )

        entry.history.append(turn)
        entry.last_accessed = datetime.now(timezone.utc)

    def expire_sessions(self) -> None:
        """
        Evict all sessions whose ``last_accessed`` timestamp is older than
        the configured idle timeout (Requirements 7.6 and 7.7).

        This method is called periodically by the background task and may
        also be called directly in tests.
        """
        now = datetime.now(timezone.utc)
        expired_ids = [
            sid
            for sid, entry in self._store.items()
            if self._is_expired(entry, now)
        ]
        for sid in expired_ids:
            del self._store[sid]
            logger.info("Expired session %s due to idle timeout", sid)

        if expired_ids:
            logger.debug("Evicted %d expired session(s)", len(expired_ids))

    def start_background_task(self) -> None:
        """
        Start the asyncio background task that periodically calls
        ``expire_sessions()``.

        Must be called from within a running event loop (e.g. from a
        FastAPI ``lifespan`` handler or ``startup`` event).
        """
        if self._background_task is not None and not self._background_task.done():
            logger.warning("Background eviction task is already running; ignoring start request")
            return

        self._background_task = asyncio.create_task(
            self._eviction_loop(), name="session-store-eviction"
        )
        logger.info(
            "Session eviction background task started (interval=%ds, idle_timeout=%s)",
            _EVICTION_INTERVAL_SECONDS,
            self._idle_timeout,
        )

    def stop_background_task(self) -> None:
        """
        Cancel the background eviction task.

        Safe to call even if the task was never started or has already
        finished.
        """
        if self._background_task is not None and not self._background_task.done():
            self._background_task.cancel()
            logger.info("Session eviction background task stopped")
        self._background_task = None

    # ------------------------------------------------------------------
    # Properties (read-only introspection helpers)
    # ------------------------------------------------------------------

    @property
    def session_count(self) -> int:
        """Return the number of active sessions currently in the store."""
        return len(self._store)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _is_expired(self, entry: SessionEntry, now: datetime) -> bool:
        """Return ``True`` if the entry's idle time exceeds the configured timeout."""
        return (now - entry.last_accessed) > self._idle_timeout

    async def _eviction_loop(self) -> None:
        """
        Coroutine that runs indefinitely, calling ``expire_sessions()`` every
        ``_EVICTION_INTERVAL_SECONDS`` seconds.
        """
        try:
            while True:
                await asyncio.sleep(_EVICTION_INTERVAL_SECONDS)
                try:
                    self.expire_sessions()
                except Exception:
                    logger.exception("Unexpected error during session eviction")
        except asyncio.CancelledError:
            logger.debug("Session eviction loop received cancellation")
            raise
