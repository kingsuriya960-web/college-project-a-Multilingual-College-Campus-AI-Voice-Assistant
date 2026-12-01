"""Tests for the campus voice assistant engine.

Every test runs against a temporary vault, so the real Obsidian notes are never
touched. Network calls are exercised only by the opt-in TTS test.
"""

from __future__ import annotations

import pytest

import voice_engine as engine


@pytest.fixture()
def vault(tmp_path, monkeypatch):
    """An isolated vault with two notes and offline mode forced on."""
    (tmp_path / "library.md").write_text(
        "# Library\n"
        "- The library opens at 8:00 AM and closes at 8:00 PM on weekdays.\n"
        "- Students can borrow four books for fourteen days.\n",
        encoding="utf-8",
    )
    (tmp_path / "hostel.md").write_text(
        "# Hostel\n"
        "- Hostel fee is 48,000 rupees per year including mess.\n"
        "- Check-in time is 9:00 PM.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OFFLINE_MODE", "on")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return tmp_path


# ---------------------------------------------------------------------------
# Language handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("When is the library open?", "english"),
        ("লাইব্রেরি কখন খোলা থাকে?", "bengali"),
        ("पुस्तकालय कब खुला रहता है?", "hindi"),
        ("", "english"),
        ("The hostel ফি is 48000", "english"),
        ("হোস্টেল ফি কত এবং library timing কী", "bengali"),
    ],
)
def test_detect_language(text, expected):
    assert engine.detect_language(text) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [("Bengali", "bengali"), ("bn", "bengali"), ("Bangla", "bengali"),
     ("HI", "hindi"), ("english", "english"), ("en-IN", "english"),
     ("klingon", "english"), (None, "english")],
)
def test_normalize_language(value, expected):
    assert engine.normalize_language(value) == expected


def test_normalize_language_uses_text_when_unknown():
    assert engine.normalize_language("unknown", "হোস্টেল কত") == "bengali"


# ---------------------------------------------------------------------------
# Teaching detection and extraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Remember that the coding club meets on Friday.",
        "Please note that the exam starts at 10 AM.",
        "Learn this: the library closes at 8 PM.",
        "মনে রাখবে যে পরীক্ষা ৮ ডিসেম্বর শুরু।",
        "याद रखना कि छात्रावास का शुल्क 48000 रुपये है।",
    ],
)
def test_looks_like_teaching_positive(text):
    assert engine.looks_like_teaching(text) is True


@pytest.mark.parametrize(
    "text",
    ["When is the library open?", "লাইব্রেরি কখন খোলা থাকে?", "पुस्तकालय कब खुला है?"],
)
def test_looks_like_teaching_negative(text):
    assert engine.looks_like_teaching(text) is False


def test_split_teaching_english():
    topic, fact = engine.split_teaching("Remember that Rahul Das is the coding club lead.")
    assert topic == "Rahul Das"
    assert fact == "the coding club lead."


def test_split_teaching_question_answer_form():
    topic, fact = engine.split_teaching("Q: Who is the principal? A: Dr. Ananya Sengupta.")
    assert topic == "Who is the principal?"
    assert fact == "Dr. Ananya Sengupta."


def test_split_teaching_bengali():
    topic, fact = engine.split_teaching("মনে রাখবে যে পরীক্ষা ৮ ডিসেম্বর শুরু হয়।")
    assert "পরীক্ষা" in topic
    assert "ডিসেম্বর" in fact


def test_split_teaching_falls_back_to_single_fact():
    topic, fact = engine.split_teaching("Remember that the campus has two hostels")
    assert topic and fact
    assert "two hostels" in fact


# ---------------------------------------------------------------------------
# Vault loading and memory persistence
# ---------------------------------------------------------------------------


def test_load_vault_creates_memory_note_first(vault):
    snapshot = engine.load_vault(vault)
    files = [note.file for note in snapshot.notes]
    assert files[0] == engine.MEMORY_FILE
    assert files == sorted(files, key=lambda name: (name != engine.MEMORY_FILE, name))
    assert (vault / engine.MEMORY_FILE).exists()
    assert (vault / engine.AUTO_MEMORY_FILE).exists()
    assert snapshot.note_count == 4


def test_load_vault_ignores_hidden_directories(vault):
    hidden = vault / ".obsidian"
    hidden.mkdir()
    (hidden / "workspace.md").write_text("internal", encoding="utf-8")
    snapshot = engine.load_vault(vault)
    assert ".obsidian/workspace.md" not in [note.file for note in snapshot.notes]


def test_append_memory_persists_and_parses(vault):
    entry = engine.append_memory("Who is the coding club lead?", "Rahul Das leads it.", vault)
    assert "Rahul Das leads it." in entry

    entries = engine.learned_entries(vault)
    assert len(entries) == 1
    assert entries[0]["topic"] == "Who is the coding club lead?"
    assert entries[0]["fact"] == "Rahul Das leads it."
    assert entries[0]["timestamp"]

    raw = (vault / engine.MEMORY_FILE).read_text(encoding="utf-8")
    assert "Learned" in raw and "Rahul Das leads it." in raw


def test_append_memory_replaces_same_topic(vault):
    engine.append_memory("Hostel fee?", "48,000 rupees.", vault)
    engine.append_memory("hostel fee", "52,000 rupees from next year.", vault)

    entries = engine.learned_entries(vault)
    assert len(entries) == 1
    assert entries[0]["fact"] == "52,000 rupees from next year."


def test_append_memory_keeps_distinct_topics(vault):
    engine.append_memory("Hostel fee?", "48,000 rupees.", vault)
    engine.append_memory("Library hours?", "8 AM to 8 PM.", vault)
    assert len(engine.learned_entries(vault)) == 2


def test_append_memory_rejects_empty(vault):
    with pytest.raises(ValueError):
        engine.append_memory("", "fact", vault)
    with pytest.raises(ValueError):
        engine.append_memory("topic", "  ", vault)


def test_forget_memory(vault):
    engine.append_memory("Hostel fee?", "48,000 rupees.", vault)
    assert engine.forget_memory("Hostel Fee", vault) is True
    assert engine.learned_entries(vault) == []
    assert engine.forget_memory("Hostel fee?", vault) is False


def test_ensure_memory_file_is_idempotent(vault):
    first = engine.ensure_memory_file(vault)
    content = first.read_text(encoding="utf-8")
    second = engine.ensure_memory_file(vault)
    assert second.read_text(encoding="utf-8") == content


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def test_vault_context_puts_memory_first_and_respects_budget(vault):
    engine.append_memory("Sports day", "Sports day is on 3 February.", vault)
    snapshot = engine.load_vault(vault)
    context = engine.vault_context(snapshot, "when is sports day", budget=400)
    assert context.startswith("### LEARNED FACTS")
    assert "Sports day is on 3 February." in context
    assert len(context) <= 400 + 200


def test_find_best_line_matches_correct_note(vault):
    snapshot = engine.load_vault(vault)
    match = engine.find_best_line("When does the library close?", snapshot.notes)
    assert match is not None
    assert match.note.file == "library.md"
    assert "8:00 PM" in match.line


def test_find_best_line_hostel_fee(vault):
    snapshot = engine.load_vault(vault)
    match = engine.find_best_line("how much is the hostel fee", snapshot.notes)
    assert match is not None
    assert match.note.file == "hostel.md"
    assert "48,000" in match.line


def test_find_best_line_returns_none_without_overlap(vault):
    snapshot = engine.load_vault(vault)
    assert engine.find_best_line("what is the capital of France", snapshot.notes) is None


def test_find_best_line_prefers_rare_tokens(vault):
    (vault / "clubs.md").write_text(
        "# Clubs\n"
        "- Coding Club meets every Friday at 4 PM in Lab 204.\n"
        "- Robotics Society builds autonomous robots every Saturday.\n",
        encoding="utf-8",
    )
    snapshot = engine.load_vault(vault)
    match = engine.find_best_line("tell me about the robotics society", snapshot.notes)
    assert match is not None
    assert "Robotics" in match.line


# ---------------------------------------------------------------------------
# Offline answers
# ---------------------------------------------------------------------------


def test_offline_answer_teaching_creates_memory(vault):
    snapshot = engine.load_vault(vault)
    reply = engine.offline_answer(
        "Remember that the coding club meets on Friday at 4 PM", snapshot, vault
    )
    assert reply["is_teaching"] is True
    assert reply["learned_fact"]
    assert reply["mode"] == "offline"


def test_offline_answer_unknown_question(vault):
    snapshot = engine.load_vault(vault)
    reply = engine.offline_answer("Who won the 1998 world cup?", snapshot, vault)
    assert reply["is_teaching"] is False
    assert "do not have that" in reply["reply_text"]


def test_offline_answer_uses_language_of_question(vault):
    snapshot = engine.load_vault(vault)
    reply = engine.offline_answer("পাঠাগার কখন খোলে?", snapshot, vault)
    assert reply["language"] == "bengali"


def test_offline_answer_empty_vault(tmp_path):
    reply = engine.offline_answer("anything", engine.load_vault(tmp_path), tmp_path)
    assert reply["reply_text"] == engine._OFFLINE_PHRASES["english"]["empty"]


# ---------------------------------------------------------------------------
# End-to-end turn (offline)
# ---------------------------------------------------------------------------


def test_answer_text_teaches_then_recalls(vault):
    reply = engine.answer_text(
        "Remember that the coding club organizer is Rahul Das", directory=vault
    )
    assert reply["is_teaching"] is True
    assert reply["source_note"].startswith(engine.MEMORY_FILE)

    stored = engine.learned_entries(vault)
    assert len(stored) == 1
    assert "Rahul Das" in stored[0]["fact"]

    recalled = engine.answer_text("Who is the coding club organizer?", directory=vault)
    assert recalled["is_teaching"] is False
    assert recalled["source_note"] == engine.MEMORY_FILE
    assert "Rahul Das" in recalled["reply_text"]


def test_answer_text_answers_from_notes(vault):
    reply = engine.answer_text("What time does the library open?", directory=vault)
    assert reply["source_note"] == "library.md"
    assert "8:00 AM" in reply["reply_text"]


def test_answer_text_rejects_empty(vault):
    with pytest.raises(ValueError):
        engine.answer_text("   ", directory=vault)


# ---------------------------------------------------------------------------
# Model output normalisation
# ---------------------------------------------------------------------------


def test_normalize_reply_defaults():
    reply = engine.normalize_reply({"reply_text": "Hello there."}, "hi")
    assert reply["language"] == "english"
    assert reply["is_teaching"] is False
    assert reply["learned_fact"] == ""
    assert reply["reply_text"] == "Hello there."


def test_normalize_reply_teaching_requires_fact():
    reply = engine.normalize_reply(
        {"is_teaching": True, "learned_topic": "Club lead", "reply_text": "Saved."}
    )
    assert reply["is_teaching"] is False

    reply = engine.normalize_reply(
        {
            "is_teaching": True,
            "learned_topic": "Club lead",
            "learned_fact": "Rahul Das leads the club.",
            "language": "bengali",
            "reply_text": "মনে রেখেছি।",
        }
    )
    assert reply["is_teaching"] is True
    assert reply["language"] == "bengali"


def test_normalize_reply_handles_non_dict():
    reply = engine.normalize_reply("not a dict")  # type: ignore[arg-type]
    assert reply["reply_text"] == ""
    assert reply["is_teaching"] is False


# ---------------------------------------------------------------------------
# Status and configuration
# ---------------------------------------------------------------------------


def test_status_shape(vault, monkeypatch):
    monkeypatch.setenv("VAULT_DIR", str(vault))
    info = engine.status()
    assert info["mode"] == "offline"
    assert info["note_count"] >= 3
    assert set(info["voices"]) == {"bengali", "hindi", "english"}


def test_offline_mode_auto_without_key(monkeypatch):
    monkeypatch.setenv("OFFLINE_MODE", "auto")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert engine.offline_mode() is True


def test_offline_mode_auto_with_key(monkeypatch):
    monkeypatch.setenv("OFFLINE_MODE", "auto")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(engine, "probe_api_key", lambda force=False: True)
    assert engine.offline_mode() is False


def test_offline_mode_auto_with_rejected_key(monkeypatch):
    monkeypatch.setenv("OFFLINE_MODE", "auto")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(engine, "probe_api_key", lambda force=False: False)
    assert engine.offline_mode() is True


def test_missing_api_key_raises_helpful_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(engine.MissingApiKeyError) as excinfo:
        engine.get_client()
    assert "GROQ_API_KEY" in str(excinfo.value)


def test_load_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("CAMPUS_TEST_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nCAMPUS_TEST_KEY="hello world"\nexport CAMPUS_OTHER=1\n', encoding="utf-8")
    assert engine.load_env_file(env_file) is True
    import os

    assert os.environ["CAMPUS_TEST_KEY"] == "hello world"
    assert os.environ["CAMPUS_OTHER"] == "1"


# ---------------------------------------------------------------------------
# Text to speech (network; skipped when edge-tts cannot reach Microsoft)
# ---------------------------------------------------------------------------


def test_synthesize_speech_produces_mp3(tmp_path):
    output = tmp_path / "reply.mp3"
    try:
        path = engine.synthesize_speech("The library is open.", "english", output)
    except engine.EngineError as exc:
        pytest.skip(f"edge-tts unavailable: {exc}")
    data = path.read_bytes()
    assert data[:2] in (b"\xff\xfb", b"\xff\xf3", b"ID") or data[:3] == b"ID3"
    assert len(data) > 2000


def test_synthesize_speech_rejects_empty():
    with pytest.raises(ValueError):
        engine.synthesize_speech("   ", "english")
