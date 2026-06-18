"""
Property-based tests for SessionStore.

# Feature: ai-chatbot, Property 20: Requests without a session ID receive a valid UUID v4 session ID
# Feature: ai-chatbot, Property 21: Session history is retrieved and used for subsequent requests
# Feature: ai-chatbot, Property 22: Session history respects the maximum turns limit with FIFO eviction

Validates: Requirements 7.1, 7.2, 7.3, 7.4
"""

from __future__ import annotations

import re
import uuid

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.models.chat import Turn
from app.services.session_store import SessionStore, SessionEntry

# UUID v4 regex
_UUID4_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

valid_role_st = st.sampled_from(["user", "assistant"])
valid_turn_st = st.builds(Turn, role=valid_role_st, content=st.text(min_size=1, max_size=100))
valid_max_turns_st = st.integers(min_value=1, max_value=20)
valid_content_st = st.text(min_size=1, max_size=200)


def make_store(max_turns: int = 10) -> SessionStore:
    return SessionStore(max_turns=max_turns, idle_timeout_minutes=30)


# ---------------------------------------------------------------------------
# Property 20: No session ID → valid UUID v4 session ID generated
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(n=st.integers(min_value=1, max_value=20))
def test_property_new_session_generates_uuid4(n: int) -> None:
    """
    # Feature: ai-chatbot, Property 20: Requests without a session ID receive a valid UUID v4 session ID
    Validates: Requirements 7.1

    Each call to get_or_create(None) must produce a unique UUID v4 session ID.
    """
    store = make_store()
    session_ids = set()
    for _ in range(n):
        entry, _ = store.get_or_create(None)
        sid = entry.session_id
        assert _UUID4_RE.match(sid), f"Session ID {sid!r} is not a valid UUID v4"
        session_ids.add(sid)

    # All generated IDs must be unique
    assert len(session_ids) == n


# ---------------------------------------------------------------------------
# Property 21: Session history retrieved and used for subsequent requests
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(turns=st.lists(valid_turn_st, min_size=1, max_size=10))
def test_property_session_history_persists(turns: list) -> None:
    """
    # Feature: ai-chatbot, Property 21: Session history is retrieved and used for subsequent requests
    Validates: Requirements 7.2
    """
    store = make_store(max_turns=100)
    entry, _ = store.get_or_create(None)
    sid = entry.session_id

    # Append turns
    for turn in turns:
        store.append_turn(sid, turn)

    # Retrieve the same session and verify history is intact
    retrieved, history_unavailable = store.get_or_create(sid)
    assert not history_unavailable, "Existing session should not set history_unavailable"
    assert retrieved.session_id == sid
    assert len(retrieved.history) == len(turns)
    for original, stored in zip(turns, retrieved.history):
        assert stored.role == original.role
        assert stored.content == original.content


@settings(max_examples=50)
@given(
    n_initial=st.integers(min_value=1, max_value=10),
    new_turn=valid_turn_st,
)
def test_property_subsequent_request_includes_previous_history(n_initial: int, new_turn: Turn) -> None:
    """After appending N turns, the session history contains exactly those N turns."""
    store = make_store(max_turns=100)
    entry, _ = store.get_or_create(None)
    sid = entry.session_id

    for i in range(n_initial):
        store.append_turn(sid, Turn(role="user", content=f"msg {i}"))

    # Retrieve and check
    retrieved, _ = store.get_or_create(sid)
    assert len(retrieved.history) == n_initial


# ---------------------------------------------------------------------------
# Property 22: FIFO eviction at max turns
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(
    max_turns=st.integers(min_value=1, max_value=10),
    extra=st.integers(min_value=1, max_value=5),
)
def test_property_fifo_eviction_at_max_turns(max_turns: int, extra: int) -> None:
    """
    # Feature: ai-chatbot, Property 22: Session history respects the maximum turns limit with FIFO eviction
    Validates: Requirements 7.3, 7.4

    When history reaches max_turns, the oldest turn is evicted before the new
    one is appended. After appending max_turns + extra turns, history length
    must equal max_turns and contain the latest max_turns turns.
    """
    store = make_store(max_turns=max_turns)
    entry, _ = store.get_or_create(None)
    sid = entry.session_id

    all_turns = []
    for i in range(max_turns + extra):
        t = Turn(role="user", content=f"turn-{i}")
        store.append_turn(sid, t)
        all_turns.append(t)

    retrieved, _ = store.get_or_create(sid)
    history = retrieved.history

    # Length must be exactly max_turns
    assert len(history) == max_turns

    # History must contain the last max_turns turns (newest ones)
    expected = all_turns[-max_turns:]
    for expected_turn, actual_turn in zip(expected, history):
        assert actual_turn.content == expected_turn.content
        assert actual_turn.role == expected_turn.role


@settings(max_examples=50)
@given(max_turns=st.integers(min_value=2, max_value=10))
def test_property_oldest_turn_evicted_first(max_turns: int) -> None:
    """The oldest (first) turn is evicted when capacity is reached."""
    store = make_store(max_turns=max_turns)
    entry, _ = store.get_or_create(None)
    sid = entry.session_id

    # Fill to capacity
    for i in range(max_turns):
        store.append_turn(sid, Turn(role="user", content=f"msg-{i}"))

    # Add one more — should evict msg-0
    store.append_turn(sid, Turn(role="user", content="newest"))

    retrieved, _ = store.get_or_create(sid)
    contents = [t.content for t in retrieved.history]
    assert "msg-0" not in contents, "Oldest turn was not evicted"
    assert "newest" in contents, "Newest turn is missing"
