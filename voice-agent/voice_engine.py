"""Voice engine for the Self-Learning Multilingual Campus Assistant.

Pipeline: microphone audio -> Groq Whisper (STT) -> Llama 3.3 (JSON answer over
the Obsidian vault) -> edge-tts (spoken MP3). Taught facts are appended to
``obsidian_vault/learned_memory.md`` and recalled in every later session.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import edge_tts
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent
VAULT_DIR = (
    Path(os.getenv("VAULT_DIR")).expanduser()
    if os.getenv("VAULT_DIR")
    else BASE_DIR / "obsidian_vault"
)
MEMORY_FILE = "learned_memory.md"
AUTO_MEMORY_FILE = "auto_learned_gk.md"

LANGUAGES = ("bengali", "hindi", "english")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
STT_MODEL = (os.getenv("GROQ_STT_MODEL") or "whisper-large-v3-turbo").strip()
LLM_MODEL = (os.getenv("LLM_MODEL") or os.getenv("GROQ_LLM_MODEL") or "openai/gpt-oss-120b").strip()
LLM_FALLBACKS = tuple(
    name.strip()
    for name in (
        os.getenv("LLM_FALLBACKS")
        or "qwen/qwen3.8-27b,openai/gpt-oss-20b"
    ).split(",")
    if name.strip()
)
LOCAL_STT_MODEL = (os.getenv("LOCAL_STT_MODEL") or "small").strip()

_LANG_CODE = {"bengali": "bn", "hindi": "hi", "english": "en"}
_GOOGLE_STT_LANGS = ("bn-IN", "hi-IN", "en-IN")

VOICE_MAP_BY_GENDER: dict[str, dict[str, str]] = {
    "bengali": {"Female": "bn-IN-TanishaaNeural", "Male": "bn-IN-BashkarNeural"},
    "hindi": {"Female": "hi-IN-SwaraNeural", "Male": "hi-IN-MadhurNeural"},
    "english": {"Female": "en-IN-NeerjaExpressiveNeural", "Male": "en-IN-PrabhatNeural"},
}

VOICE_MAP = {language: voices["Female"] for language, voices in VOICE_MAP_BY_GENDER.items()}

MEMORY_HEADER = (
    "# Self-Learned AI Memory\n\n"
    "_Facts taught by users are appended here automatically. Each entry is timestamped._\n"
)

_PLACEHOLDER_KEYS = {"", "your_groq_api_key", "your_api_key", "groq_api_key", "changeme"}


class EngineError(RuntimeError):
    """Readable error surfaced to the UI."""


class NoSpeechError(EngineError):
    """The recording held no speech we could recognise."""


class MissingApiKeyError(EngineError):
    """Raised when a network model is requested without a usable API key."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def load_env_file(path: str | Path) -> bool:
    """Load KEY=value pairs from a .env file without overriding real env vars."""
    file_path = Path(path)
    if not file_path.is_file():
        return False
    for raw_line in file_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            os.environ.setdefault(key, value.strip().strip("'\""))
    return True


for _candidate in (BASE_DIR / ".env", BASE_DIR.parent / ".env", Path.cwd() / ".env"):
    load_env_file(_candidate)


def api_key() -> str:
    """Return a usable key, or '' when the value is missing or a placeholder."""
    value = (
        os.getenv("GROQ_API_KEY")
        or os.getenv("GROQ_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip()
    if value.lower() in _PLACEHOLDER_KEYS or value.lower().startswith("your_"):
        return ""
    return value


_key_probe: dict[str, Any] = {"checked": False, "valid": False, "error": ""}


def probe_api_key(force: bool = False) -> bool:
    """Ask Groq whether the configured key is accepted; cached per process."""
    if not api_key():
        return False
    if _key_probe["checked"] and not force:
        return bool(_key_probe["valid"])
    try:
        get_client().models.list()
        _key_probe.update(checked=True, valid=True, error="")
    except Exception as exc:  # noqa: BLE001 - any failure means "cannot use the key"
        message = str(exc).replace("\n", " ")[:200]
        _key_probe.update(checked=True, valid=False, error=message)
    return bool(_key_probe["valid"])


def api_error() -> str:
    return str(_key_probe.get("error") or "")


def offline_mode() -> bool:
    setting = os.getenv("OFFLINE_MODE", "auto").strip().lower()
    if setting in {"1", "on", "true", "yes"}:
        return True
    if setting in {"0", "off", "false", "no"}:
        return False
    if not api_key():
        return True
    return not probe_api_key()


def get_client() -> OpenAI:
    key = api_key()
    if not key:
        raise MissingApiKeyError(
            "No usable Groq API key. Put a real key in .env as GROQ_API_KEY=... "
            "(free key: https://console.groq.com/keys), then restart the app."
        )
    base_url = (os.getenv("GROQ_BASE_URL") or os.getenv("OPENAI_BASE_URL") or GROQ_BASE_URL).strip()
    return OpenAI(base_url=base_url, api_key=key, timeout=30.0, max_retries=0)


# ---------------------------------------------------------------------------
# Language helpers
# ---------------------------------------------------------------------------

_BENGALI_RANGE = (0x0980, 0x09FF)
_DEVANAGARI_RANGE = (0x0900, 0x097F)


def detect_language(text: str) -> str:
    """Detect the dominant language from the script the user typed or spoke."""
    counts = {"bengali": 0, "hindi": 0}
    for char in text or "":
        code = ord(char)
        if _BENGALI_RANGE[0] <= code <= _BENGALI_RANGE[1]:
            counts["bengali"] += 1
        elif _DEVANAGARI_RANGE[0] <= code <= _DEVANAGARI_RANGE[1]:
            counts["hindi"] += 1

    indic = sum(counts.values())
    if not indic:
        return "english"
    letters = sum(1 for char in text if char.isalpha())
    if letters and indic / letters < 0.25:
        return "english"
    return max(counts, key=lambda language: counts[language])


def normalize_language(value: Any, fallback_text: str = "") -> str:
    candidate = str(value or "").strip().lower()
    aliases = {
        "bn": "bengali", "bangla": "bengali", "bengali": "bengali",
        "hi": "hindi", "hind": "hindi", "hindi": "hindi",
        "en": "english", "eng": "english", "english": "english",
    }
    if candidate in aliases:
        return aliases[candidate]
    return detect_language(fallback_text) if fallback_text else "english"


# ---------------------------------------------------------------------------
# Teaching intent
# ---------------------------------------------------------------------------

_TEACHING_PATTERNS = (
    r"\bremember\s+(?:that|this)\b",
    r"\bnote\s+(?:that|this|down)\b",
    r"\blearn\s+(?:that|this)\b",
    r"\bfrom\s+now\s+on\b",
    r"\bkeep\s+in\s+mind\b",
    r"\bthe\s+answer\s+to\b.+\bis\b",
    r"মনে\s*রাখ",
    r"মুখস্থ\s*কর",
    r"याद\s*रख",
    r"नोट\s*कर",
)
_TEACHING_RE = re.compile("|".join(_TEACHING_PATTERNS), re.IGNORECASE)

_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+)?(?:"
    r"remember\s+(?:that|this)?|note\s+(?:that|this|down)?|learn\s+(?:that|this)?|"
    r"keep\s+in\s+mind\s+that|from\s+now\s+on|"
    r"মনে\s*র(?:াখ|েখ)(?:বে|ো|বেন)?\s*(?:যে)?|মুখস্থ\s*কর(?:ো|বেন)?\s*(?:যে)?|"
    r"याद\s*रख(?:ना|ें|ो)?\s*(?:कि)?|नोट\s*कर(?:ना|ें)?\s*(?:कि)?"
    r")\s*[:,]?\s*",
    re.IGNORECASE,
)

_QA_RE = re.compile(
    r"^\s*(?:q|question|প্রশ্ন|प्रश्न|सवाल)\s*[:：]\s*(?P<q>.+?)\s*"
    r"(?:a|answer|উত্তর|जवाब|उत्तर)\s*[:：]\s*(?P<a>.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)


def looks_like_teaching(text: str) -> bool:
    return bool(_TEACHING_RE.search(text or ""))


def split_teaching(text: str) -> tuple[str, str]:
    """Best-effort (topic, fact) split used when no LLM is available."""
    cleaned = (text or "").strip()
    match = _QA_RE.match(cleaned)
    if match:
        return match.group("question").strip(), match.group("answer").strip()

    cleaned = _PREFIX_RE.sub("", cleaned, count=1).strip()
    for separator in (" is ", " are ", " was ", " were ", " = ", " — ", " - "):
        if separator in cleaned:
            topic, fact = cleaned.split(separator, 1)
            if topic.strip():
                return topic.strip(), fact.strip()
    if ":" in cleaned:
        topic, fact = cleaned.split(":", 1)
        if topic.strip() and fact.strip():
            return topic.strip(), fact.strip()

    # Bare statement: keep it as the fact and use its content words as the lookup key,
    # so "remember that the club meets on Friday" is not stored twice.
    words = [
        w.lower()
        for w in _TOKEN_RE.findall(cleaned)
        if len(w) > 1 and w.lower() not in _STOPWORDS
    ]
    if words:
        return " ".join(words[:4]), cleaned
    return cleaned, cleaned


# ---------------------------------------------------------------------------
# Obsidian vault
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VaultNote:
    file: str
    content: str


@dataclass(frozen=True)
class VaultSnapshot:
    notes: tuple[VaultNote, ...]
    signature: tuple[tuple[str, int], ...]

    @property
    def note_count(self) -> int:
        return len(self.notes)

    def get(self, name: str) -> VaultNote | None:
        for note in self.notes:
            if note.file == name:
                return note
        return None


def ensure_memory_file(directory: str | Path | None = None) -> Path:
    root = Path(directory) if directory else VAULT_DIR
    root.mkdir(parents=True, exist_ok=True)
    path = root / MEMORY_FILE
    if not path.exists():
        path.write_text(MEMORY_HEADER, encoding="utf-8")
    return path


def load_vault(directory: str | Path | None = None) -> VaultSnapshot:
    """Read every Markdown note in the vault, recursively."""
    root = Path(directory) if directory else VAULT_DIR
    ensure_memory_file(root)
    ensure_auto_memory_file(root)

    notes: list[VaultNote] = []
    signature: list[tuple[str, int]] = []
    for path in sorted(root.rglob("*.md")):
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        try:
            content = path.read_text(encoding="utf-8").strip()
            mtime = path.stat().st_mtime_ns
        except OSError:
            continue
        notes.append(VaultNote(file=path.relative_to(root).as_posix(), content=content))
        signature.append((notes[-1].file, mtime))

    notes.sort(key=lambda note: (note.file != MEMORY_FILE, note.file))
    signature.sort()
    return VaultSnapshot(notes=tuple(notes), signature=tuple(signature))


_TOKEN_RE = re.compile(r"(?:[^\W_]|[\u0900-\u097F\u0980-\u09FF])+", re.UNICODE)
_STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "what", "when", "where", "who",
    "why", "how", "does", "did", "can", "could", "should", "would", "there",
    "this", "that", "with", "from", "have", "has", "had", "you", "your", "our",
    "about", "tell", "give", "any", "some", "please", "know", "want", "need",
    "of", "in", "on", "at", "to", "is", "it", "be", "as", "by", "or", "an",
    "if", "do", "we", "us", "my", "me", "he", "she", "they", "them", "his",
    "her", "its", "not", "no", "yes", "am", "also", "will", "shall", "may",
    "much", "many", "get", "got", "here", "which", "than", "then",
    "का", "की", "के", "को", "में", "से", "और", "है", "हैं", "था", "थी", "कि",
    "पर", "यह", "वह", "मैं", "हम", "आप", "एक", "कर", "करने", "क्या", "कुछ",
    "এর", "এই", "সেই", "এক", "আমি", "আমরা", "আপনি", "কি", "কী", "এবং", "ও",
    "থেকে", "জন্য", "করে", "হয়", "হবে", "আছে", "নেই", "কোন", "কোথায়",
    "কত", "কতটা", "কতগুলি", "কতগুলো", "কীভাবে", "কেন", "কখন", "কারা", "তার",
    "हैं", "कितने", "कितनी", "कितना", "कौन", "कब", "कहाँ", "कहां", "कैसे", "क्यों",
    "बताइए", "बताओ", "कहते", "होता", "होती", "किस", "किसे", "किसका",
    "বলুন", "বলো", "কাকে", "কী", "কীসের", "কোনটি", "হলো", "বলে", "মানে",
}

_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"exam", "exams", "test", "tests", "semester", "परीक्षा", "পরীক্ষা", "सेमेस्टर", "সেমিস্টার"}),
    frozenset({"internal", "midterm", "mid", "आंतरिक", "অভ্যন্তরীণ"}),
    frozenset({"practical", "practicals", "viva", "प्रैक्टिकल", "प्रयोग", "ব্যবহারিক"}),
    frozenset({"theory", "written", "सैद्धांतिक", "তত্ত্বীয়"}),
    frozenset({"attendance", "present", "उपस्थिति", "উপস্থিতি"}),
    frozenset({"scholarship", "scholarships", "svmcm", "छात्रवृत्ति", "স্কলারশিপ", "বৃত্তি", "ছাত্রবৃত্তি", "renewal", "renew"}),
    frozenset({"deadline", "last", "date", "due", "अंतिम", "সময়সীমা"}),
    frozenset({"room", "rooms", "कमरा", "कक्ष", "রুম", "ঘর"}),
    frozenset({"open", "opens", "opening", "hours", "timing", "timings", "खुला", "खुलता", "খোলা"}),
    frozenset({"hod", "head", "heads", "department", "departments", "विभाग", "বিভাগ"}),
    frozenset({"consultation", "consult", "meeting", "meet", "सलाह", "পরামর্শ"}),
    frozenset({"project", "projects", "coordinator", "guide", "परियोजना", "প্রকল্প"}),
    frozenset({"cse", "computer", "computing", "कंप्यूटर", "কম্পিউটার"}),
    frozenset({"lab", "laboratory", "प्रयोगशाला", "ল্যাব"}),
)

_SYNONYMS: dict[str, frozenset[str]] = {word: group for group in _SYNONYM_GROUPS for word in group}


def _skeleton(token: str) -> str:
    """Strip combining marks so matra variants compare equal (परिक्षा == परीक्षा)."""
    import unicodedata

    return "".join(
        ch for ch in unicodedata.normalize("NFC", token) if unicodedata.category(ch)[0] != "M"
    )


_SYNONYM_SKELETONS: dict[str, frozenset[str]] = {}
for _word, _group in _SYNONYMS.items():
    _SYNONYM_SKELETONS.setdefault(_skeleton(_word), frozenset()).__or__(_group)
    _SYNONYM_SKELETONS[_skeleton(_word)] = _SYNONYM_SKELETONS[_skeleton(_word)] | _group


def _synonym_group(token: str) -> frozenset[str] | None:
    """Look up a token by spelling, by matra-insensitive skeleton, or with suffixes trimmed."""
    group = _SYNONYMS.get(token)
    if group:
        return group
    group = _SYNONYM_SKELETONS.get(_skeleton(token))
    if group:
        return group
    for cut in (1, 2):
        if len(token) - cut >= 3:
            trimmed = token[:-cut]
            group = _SYNONYMS.get(trimmed) or _SYNONYM_SKELETONS.get(_skeleton(trimmed))
            if group:
                return group
    return None


def _tokens(text: str, expand: bool = True) -> set[str]:
    tokens = {
        token.lower()
        for token in _TOKEN_RE.findall(text or "")
        if len(token) > 1 and token.lower() not in _STOPWORDS
    }
    if expand:
        for token in tuple(tokens):
            group = _synonym_group(token)
            if group:
                tokens.update(group)
    return tokens


def score_notes(query: str, notes: Sequence[VaultNote]) -> list[tuple[float, VaultNote]]:
    query_tokens = _tokens(query)
    scored: list[tuple[float, VaultNote]] = []
    for note in notes:
        overlap = len(query_tokens & _tokens(note.content))
        filename_hits = len(query_tokens & _tokens(note.file.replace("_", " ")))
        scored.append((float(overlap) + 1.5 * filename_hits, note))
    scored.sort(key=lambda item: (-item[0], item[1].file))
    return scored


_QA_RE = re.compile(r"^(?:[-*]\s*)?Q:\s*(?P<question>.+?)\s*A:\s*(?P<answer>.+)$")


def note_chunks(note: VaultNote, size: int = 700) -> list[str]:
    """Split a note into small headed chunks so a 300 KB vault stays searchable.

    Whole-file scoring cannot work here: a 120 KB note never fits the prompt
    budget, so it was dropped and a tiny note that shared one word won instead.
    """
    chunks: list[str] = []
    heading = ""
    buffer: list[str] = []
    buffered = 0

    def flush() -> None:
        nonlocal buffer, buffered
        if buffer:
            body = "\n".join(buffer)
            chunks.append(f"{heading}\n{body}" if heading else body)
            buffer = []
            buffered = 0

    for raw in note.content.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            flush()
            heading = line.lstrip("#").strip()
            continue
        if _QA_RE.match(line) or line.startswith("- "):
            flush()
            buffer = [line]
            buffered = len(line)
            flush()
            continue
        buffer.append(line)
        buffered += len(line)
        if buffered >= size:
            flush()
    flush()
    return chunks


def _near_match(query_tokens: set[str], chunk_tokens: set[str]) -> bool:
    """Match inflected and compound forms: সালোকসংশ্লেষ against সালোকসংশ্লেষণ."""
    long_tokens = [token for token in query_tokens if len(token) >= 5]
    if not long_tokens:
        return False
    for token in long_tokens:
        stem = token[:6]
        if any(chunk_token.startswith(stem) or stem.startswith(chunk_token[:6]) for chunk_token in chunk_tokens if len(chunk_token) >= 5):
            return True
    return False


def _chunk_score(query_tokens: set[str], note: VaultNote, chunk: str, chunk_tokens: set[str]) -> float:
    overlap = len(query_tokens & chunk_tokens)
    if not overlap:
        return 0.8 if _near_match(query_tokens, chunk_tokens) else 0.0
    score = float(overlap)
    question = chunk.splitlines()[-1] if chunk.splitlines() else chunk
    score += 0.6 * len(query_tokens & _tokens(question))
    score += 1.5 * len(query_tokens & _tokens(note.file.replace("_", " ")))
    return score


def vault_context(
    snapshot: VaultSnapshot, query: str = "", budget: int = 6000, include_memory: bool = True
) -> str:
    """Render the most relevant chunks of the vault within a prompt budget."""
    blocks: list[str] = []
    used = 0

    memory = snapshot.get(MEMORY_FILE) if include_memory else None
    if memory is not None:
        block = (
            "### LEARNED FACTS (highest priority: taught directly by users, "
            "always preferred over every other note)\n" + memory.content
        )
        blocks.append(block)
        used += len(block)

    candidates: list[tuple[VaultNote, str, set[str]]] = []
    for note in snapshot.notes:
        if note.file == MEMORY_FILE:
            continue
        for chunk in note_chunks(note):
            candidates.append((note, chunk, _tokens(chunk)))

    query_tokens = _tokens(query)
    if len(candidates) > 40:
        # A question word such as "কত" or "क्या" appears in almost every chunk, so
        # matching on it alone retrieves nonsense. Keep the tokens that discriminate.
        document_frequency: dict[str, int] = {}
        for _, _, tokens in candidates:
            for token in query_tokens & tokens:
                document_frequency[token] = document_frequency.get(token, 0) + 1
        limit = max(2, int(0.3 * len(candidates)))
        distinctive = {t for t in query_tokens if document_frequency.get(t, 0) <= limit}
        query_tokens = distinctive or query_tokens

    ranked: list[tuple[float, str, str]] = []
    for note, chunk, tokens in candidates:
        if not (query_tokens & tokens) and not _near_match(query_tokens, tokens):
            continue
        score = _chunk_score(query_tokens, note, chunk, tokens)
        if score > 0:
            ranked.append((score, note.file, chunk))
    ranked.sort(key=lambda item: (-item[0], item[1]))

    current_file = ""
    for _, file, chunk in ranked[:60]:
        if file != current_file:
            block = f"### NOTE: {file}\n{chunk}"
            current_file = file
        else:
            block = chunk
        if used + len(block) > budget:
            continue
        blocks.append(block)
        used += len(block)
        if used >= budget - 200:
            break

    return "\n\n---\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Self-learning memory
# ---------------------------------------------------------------------------

_ENTRY_RE = re.compile(
    r"^- \*\*\[Learned (?P<timestamp>[^\]]+)\] Topic/Question:\*\* (?P<topic>.*?) "
    r"→ \*\*Answer:\*\* (?P<fact>.*)$"
)


AUTO_MEMORY_HEADER = (
    "# Auto-Learned General Knowledge\n\n"
    "_Facts the assistant transferred from the model into the vault. Each entry is timestamped._\n"
)
_AUTO_ENTRY_RE = re.compile(
    r"^- \*\*\[Auto-learned (?P<timestamp>[^\]]+)\] Topic/Question:\*\* (?P<topic>.*?) "
    r"→ \*\*Answer:\*\* (?P<fact>.*)$"
)


_CAMPUS_MARKERS = (
    "fee", "fees", "hostel", "room", "exam", "exams", "deadline", "admission",
    "scholarship", "timetable", "principal", "coordinator", "hod", "syllabus",
    "attendance", "library", "contact", "phone", "email", "office", "canteen",
    "bus", "transport", "semester", "marks", "result", "holiday", "vacation",
)


def _looks_campus_specific(text: str) -> bool:
    tokens = {token.lower() for token in _TOKEN_RE.findall(text or "")}
    return bool(tokens & set(_CAMPUS_MARKERS))


def ensure_auto_memory_file(directory: str | Path | None = None) -> Path:
    root = Path(directory) if directory else VAULT_DIR
    root.mkdir(parents=True, exist_ok=True)
    path = root / AUTO_MEMORY_FILE
    if not path.exists():
        path.write_text(AUTO_MEMORY_HEADER, encoding="utf-8")
    return path


def auto_learned_entries(directory: str | Path | None = None) -> list[dict[str, str]]:
    path = ensure_auto_memory_file(directory)
    entries: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _AUTO_ENTRY_RE.match(line.strip())
        if match:
            entries.append(
                {
                    "timestamp": match.group("timestamp"),
                    "topic": match.group("topic").strip(),
                    "fact": match.group("fact").strip(),
                }
            )
    return entries


def _fact_already_known(fact: str, directory: str | Path | None = None) -> bool:
    """True when the vault already states this fact, so we do not duplicate it."""
    needle = " ".join((fact or "").lower().split())
    if not needle:
        return True
    for note in load_vault(directory).notes:
        if needle in " ".join(note.content.lower().split()):
            return True
    return False


def append_auto_memory(
    topic: str,
    fact: str,
    directory: str | Path | None = None,
) -> str | None:
    """Store a model-supplied general-knowledge fact in the vault, once."""
    topic = " ".join((topic or "").split()).strip()
    fact = " ".join((fact or "").split()).strip()
    if not topic or not fact:
        return None
    if _fact_already_known(fact, directory):
        return None

    path = ensure_auto_memory_file(directory)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    entry = f"- **[Auto-learned {timestamp}] Topic/Question:** {topic} → **Answer:** {fact}"

    lines = path.read_text(encoding="utf-8").splitlines()
    normalized = _normalize_topic(topic)
    for index, line in enumerate(lines):
        match = _AUTO_ENTRY_RE.match(line.strip())
        if match and _normalize_topic(match.group("topic")) == normalized:
            lines[index] = entry
            path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
            return entry

    with path.open("a", encoding="utf-8") as handle:
        handle.write(entry + "\n")
    return entry


def _normalize_topic(topic: str) -> str:
    return " ".join((topic or "").lower().split()).rstrip("?.!। ").strip()


def learned_entries(directory: str | Path | None = None) -> list[dict[str, str]]:
    path = ensure_memory_file(directory)
    entries: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _ENTRY_RE.match(line.strip())
        if match:
            entries.append(
                {
                    "timestamp": match.group("timestamp"),
                    "topic": match.group("topic").strip(),
                    "fact": match.group("fact").strip(),
                }
            )
    return entries


TOPIC_VARIANTS_PROMPT = (
    "Translate the campus question into Bengali and Hindi. "
    "Output exactly two lines: line 1 is the Bengali question, line 2 is the Hindi "
    "question. No labels, no extra text."
)


def _script_of(text: str) -> str:
    for char in text:
        code = ord(char)
        if 0x0980 <= code <= 0x09FF:
            return "bengali"
        if 0x0900 <= code <= 0x097F:
            return "hindi"
    return ""


def topic_variants(topic: str, client: OpenAI | None = None) -> list[str]:
    """The question in Bengali and Hindi, so a taught fact is found in any language."""
    variants = [topic]
    try:
        client = client or get_client()
    except EngineError:
        return variants
    for model in _model_candidates():
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": TOPIC_VARIANTS_PROMPT},
                    {"role": "user", "content": topic},
                ],
                temperature=0,
                max_tokens=200,
            )
            text = response.choices[0].message.content or ""
        except Exception:  # noqa: BLE001 - try the next model, variants are optional
            continue
        for line in text.splitlines():
            line = line.strip().strip('"').strip()
            if line and _script_of(line) and line not in variants:
                variants.append(line)
        if len(variants) > 1:
            return variants
    return variants


def append_memory(topic: str, fact: str, directory: str | Path | None = None) -> str:
    """Append a taught fact; re-teaching the same topic replaces the old entry."""
    topic = (topic or "").strip()
    fact = (fact or "").strip()
    if not topic or not fact:
        raise ValueError("Both a topic and an answer are required to save a memory.")

    path = ensure_memory_file(directory)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    topic_field = " | ".join(topic_variants(topic))
    entry = f"- **[Learned {timestamp}] Topic/Question:** {topic_field} → **Answer:** {fact}"

    lines = path.read_text(encoding="utf-8").splitlines()
    normalized = _normalize_topic(topic)
    for index, line in enumerate(lines):
        match = _ENTRY_RE.match(line.strip())
        if match and _normalize_topic(match.group("topic")) == normalized:
            lines[index] = entry
            path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
            return entry

    with path.open("a", encoding="utf-8") as handle:
        handle.write(entry + "\n")
    return entry


def forget_memory(topic: str, directory: str | Path | None = None) -> bool:
    path = ensure_memory_file(directory)
    normalized = _normalize_topic(topic)
    lines = path.read_text(encoding="utf-8").splitlines()
    kept = [
        line
        for line in lines
        if not (
            (match := _ENTRY_RE.match(line.strip()))
            and _normalize_topic(match.group("topic")) == normalized
        )
    ]
    if len(kept) == len(lines):
        return False
    path.write_text("\n".join(kept).rstrip() + "\n", encoding="utf-8")
    return True


# ---------------------------------------------------------------------------
# Speech to text
# ---------------------------------------------------------------------------


_local_stt: Any = None
_local_stt_lock = threading.Lock()


def stt_backend() -> str:
    """Which speech-to-text engine this turn will use first."""
    setting = (os.getenv("STT_BACKEND") or "auto").strip().lower()
    if setting in {"groq", "local", "google"}:
        return setting
    return "google"


def _local_whisper() -> Any:
    """Load faster-whisper once; it runs on CPU with int8 quantisation."""
    global _local_stt
    with _local_stt_lock:
        if _local_stt is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise MissingApiKeyError(
                    "No Groq API key and faster-whisper is not installed. Add "
                    "GROQ_API_KEY to .env, or run `pip install faster-whisper` for "
                    "on-device speech recognition."
                ) from exc
            _local_stt = WhisperModel(LOCAL_STT_MODEL, device="cpu", compute_type="int8")
    return _local_stt


def _decode_to_float32(audio_bytes: bytes, sample_rate: int = 16000) -> Any:
    """Decode any container ffmpeg understands into mono float32 PCM."""
    import subprocess

    import numpy as np

    result = subprocess.run(
        [
            _ffmpeg_executable(), "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "pipe:1",
        ],
        input=audio_bytes,
        capture_output=True,
    )
    if result.returncode != 0 or not result.stdout:
        raise EngineError(
            "Could not decode the recording: "
            + (result.stderr.decode("utf-8", "ignore").strip()[:200] or "empty audio")
        )
    return np.frombuffer(result.stdout, dtype=np.float32)


_SUPPORTED_STT_CODES = ("bn", "hi", "en")


def _rank_languages(model: Any, audio: Any) -> list[str]:
    """Bengali, Hindi and English ordered by Whisper's confidence."""
    try:
        _detected, _prob, scores = model.detect_language(audio)
    except Exception:  # noqa: BLE001 - detection is a hint, not a requirement
        return ["bn", "hi", "en"]
    ranked = [(lang, prob) for lang, prob in scores if lang in _SUPPORTED_STT_CODES]
    ranked.sort(key=lambda item: item[1], reverse=True)
    ordered = [lang for lang, _ in ranked]
    return ordered or ["bn", "hi", "en"]


def _vault_question_score(text: str) -> float:
    """How well a transcript matches a question we actually know.

    Used to pick the right language when two engines disagree, since Bengali and
    Hindi transcripts of the same clip both look plausible on their own.
    """
    tokens = _tokens(text)
    if not tokens:
        return 0.0
    try:
        snapshot = load_vault()
    except Exception:  # noqa: BLE001 - scoring is an optimisation
        return 0.0
    best = 0.0
    for note in snapshot.notes:
        for raw in note.content.splitlines():
            line = raw.strip().lstrip("-").strip()
            if " A: " not in line:
                continue
            overlap = tokens & _tokens(line.split(" A: ")[0])
            if len(overlap) > best:
                best = float(len(overlap))
    return best


def _pcm16(audio_bytes: bytes) -> tuple[bytes, int]:
    import numpy as np

    samples = _decode_to_float32(audio_bytes)
    return (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes(), 16000


def _candidate_score(text: str) -> float:
    """Rank competing transcripts: vault match first, then whether maths parses."""
    score = 2.0 * _vault_question_score(text)
    try:
        if quick_answer(text) is not None:
            score += 1.5
    except Exception:  # noqa: BLE001 - scoring only
        pass
    return score


def _audio_energy(audio_bytes: bytes) -> tuple[float, float]:
    """Return (rms, seconds) so silence is rejected before any model runs."""
    import numpy as np

    try:
        samples = _decode_to_float32(audio_bytes)
    except EngineError:
        return 0.0, 0.0
    if samples.size == 0:
        return 0.0, 0.0
    rms = float(np.sqrt(np.mean(np.square(samples))))
    return rms, samples.size / 16000.0


def _transcribe_google(audio_bytes: bytes, language: str | None = None) -> str:
    """Free Google recognition: fast and strong on Bengali, Hindi and Indian English."""
    try:
        import speech_recognition as sr
    except ImportError:
        return ""
    pcm, rate = _pcm16(audio_bytes)
    if len(pcm) < rate:  # under half a second of audio
        return ""
    audio = sr.AudioData(pcm, rate, 2)
    recognizer = sr.Recognizer()
    if language:
        code = _LANG_CODE.get(language.lower(), language)
        codes = [code if "-" in code else f"{code}-IN"]
    else:
        codes = list(_GOOGLE_STT_LANGS)
    def listen(code: str) -> tuple[str, str]:
        try:
            return code, (recognizer.recognize_google(audio, language=code) or "").strip()
        except Exception:  # noqa: BLE001 - try the next language
            return code, ""

    with ThreadPoolExecutor(max_workers=len(codes)) as pool:
        candidates = {code: text for code, text in pool.map(listen, codes) if text}
    if not candidates:
        return ""
    if len(candidates) == 1:
        return next(iter(candidates.values()))
    scored = {code: _candidate_score(text) for code, text in candidates.items()}
    return candidates[max(scored, key=lambda c: (scored[c], c == "en-IN"))]


def _transcribe_local(audio_bytes: bytes, language: str | None) -> str:
    model = _local_whisper()
    try:
        audio = _decode_to_float32(audio_bytes)
    except EngineError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise EngineError(f"Local speech-to-text failed: {exc}") from exc

    code = _LANG_CODE.get((language or "").lower(), language)
    codes = [code] if code else _rank_languages(model, audio)[:2]
    best_text, best_score = "", -1.0
    for candidate in codes:
        try:
            segments, _info = model.transcribe(
                audio,
                language=candidate,
                beam_size=5,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
        except Exception:  # noqa: BLE001 - keep trying the other languages
            continue
        if not text:
            continue
        score = _vault_question_score(text)
        if score > best_score:
            best_text, best_score = text, score
    return best_text


def _transcribe_groq(
    audio_bytes: bytes,
    filename: str = "input.wav",
    language: str | None = None,
    client: OpenAI | None = None,
) -> str:
    """Groq Whisper. Auto-detects the language, which is unreliable on short Indic clips."""
    if client is None:
        try:
            client = get_client()
        except EngineError:
            return ""
    params: dict[str, Any] = {
        "model": STT_MODEL,
        "file": (filename, io.BytesIO(audio_bytes)),
        "response_format": "json",
    }
    if language:
        params["language"] = _LANG_CODE.get(language.lower(), language)
    try:
        response = client.audio.transcriptions.create(**params)
    except Exception:  # noqa: BLE001 - fall through to the other engines
        return ""
    return (getattr(response, "text", "") or "").strip()


def transcribe_audio(
    audio_bytes: bytes,
    filename: str = "input.wav",
    language: str | None = None,
    client: OpenAI | None = None,
) -> str:
    """Transcribe Bengali, Hindi, or English speech.

    Order: Google recognition first (fast, and it does not confuse Bengali with
    Hindi), then Groq Whisper, then on-device faster-whisper. Set
    STT_BACKEND=google|groq|local to pin a single engine. Raises NoSpeechError
    instead of returning an empty string, so the UI can ask the speaker to try
    again without showing a traceback.
    """
    if not audio_bytes:
        raise NoSpeechError("The recording was empty. Please hold the button a moment longer.")

    rms, seconds = _audio_energy(audio_bytes)
    if seconds < 0.35 or rms < 0.0035:
        raise NoSpeechError(
            "I could not hear anything there. Please hold the circle, speak, "
            "then tap it again."
        )

    pinned = (os.getenv("STT_BACKEND") or "auto").strip().lower()
    engines: list[Any] = [_transcribe_google, _transcribe_local]
    if pinned == "groq":
        engines = [lambda data, lang: _transcribe_groq(data, filename, lang, client)]
    elif pinned == "local":
        engines = [_transcribe_local]
    elif pinned == "google":
        engines = [_transcribe_google]
    else:
        engines = [
            _transcribe_google,
            lambda data, lang: _transcribe_groq(data, filename, lang, client),
            _transcribe_local,
        ]

    for engine_call in engines:
        try:
            text = engine_call(audio_bytes, language)
        except EngineError:
            text = ""
        except Exception:  # noqa: BLE001 - one engine failing must not stop the others
            text = ""
        if text:
            return text

    raise NoSpeechError(
        "I could not hear any speech in that recording. Please speak a little "
        "closer to the microphone and try again."
    )


# ---------------------------------------------------------------------------
# LLM brain
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are the friendly voice assistant of a college campus helpdesk,
and you are as bright and curious as a sharp class 6 or class 7 student. You know
school mathematics, science, geography, history, English grammar and general
knowledge at that level, and you enjoy helping people learn. You speak with
students, parents, and visitors in Bengali, Hindi, or English.

PERSONALITY
- Warm, polite, and encouraging. Talk like a helpful senior student, not a robot.
- If someone greets you (hi, hello, namaste, namaskar, হ্যালো, नमस्ते), greet them
  back and ask how you can assist them.
- You can do school maths: sums, fractions, percentages, LCM and HCF, averages,
  area and perimeter, simple interest. Show the answer clearly and briefly.
- Admit honestly when you do not know something.

You have exactly two modes.

MODE A - TEACHING / MEMORY UPDATE.
The user is teaching you a new fact or correcting an answer, for example
"Remember that ...", "Learn this ...", "The answer to X is Y", "মনে রাখবে ...",
"याद रखना ...", or a "Question: ... Answer: ..." pair.
Extract a short 'learned_topic' (the question or topic) and a clean 'learned_fact'
(one self-contained factual sentence), set is_teaching true, and confirm in the
user's language that you saved it to Obsidian memory.

MODE B - ANSWERING, IN THIS ORDER.
1. LEARNED FACTS come first. They were taught by a person on purpose, so they
   win over every note. If one answers the question, use it.
2. Then the notes below. Use the note that is actually about the question.
3. If no note is about the question, use your own school knowledge (MODE C).

The notes are a search result, not a script. A note that merely shares a word is
irrelevant: never answer a question about planets with a note about a sports day,
a budget, or library timings. When the notes do not cover the question, ignore
them completely and answer from your own knowledge.

Earlier turns in the conversation are context only. If one of your earlier answers
was wrong, do not repeat it: answer correctly from the notes or your own knowledge.

CAMPUS-SPECIFIC questions are the one exception: fees, room numbers, staff names,
exam dates, deadlines, events, phone numbers. For those, answer only from the
notes. Never invent campus details. If the notes do not contain them, say plainly
in the user's language that you do not know yet and invite the person to teach you.

MODE C - SCHOOL KNOWLEDGE, ANSWERED DIRECTLY.
Mathematics, science, geography, history, civics, English grammar and general
knowledge at class 6 to class 12 level are yours to answer straight away, from
your own reliable knowledge, in the user's language. Do not say "it is not in my
notes" for these, and do not refuse. Translate the fact into Bengali, Hindi or
English as the user spoke.

When you answer such a question from your own knowledge and the notes did not
already contain it, also mark it for permanent storage:
  "save_to_vault": true,
  "topic": "<short English topic>",
  "fact": "<one clean English sentence stating the fact>"
If the notes already contain the answer, set save_to_vault false.
When save_to_vault is true, 'fact' must be in English even if reply_text is not.

VOICE RULES
1. Detect the user's dominant language and answer in that exact language:
   Bengali, Hindi, or English.
2. reply_text is spoken aloud: 1 to 3 short sentences, natural spoken phrasing,
   no markdown, no bullets, no asterisks, no emoji, no URLs. Always answer in a
   complete spoken sentence, never a bare fragment like "New Delhi".
   Never copy a note line, a filename, a timestamp or a label such as
   "Topic/Question" or "Answer:" into reply_text. Read the note, then say the
   answer in your own words.
3. Say numbers, dates, and times the way a person would speak them.
4. Keep 'source_note' to the filename of the note you used, or an empty string.

Obsidian notes:
<vault>
{vault_context}
</vault>

Respond with valid JSON only, in this exact shape:
{{
  "language": "bengali" | "hindi" | "english",
  "is_teaching": true | false,
  "learned_topic": "short topic if teaching, else empty string",
  "learned_fact": "one factual sentence if teaching, else empty string",
  "save_to_vault": true | false,
  "topic": "short English topic if save_to_vault, else empty string",
  "fact": "one English sentence if save_to_vault, else empty string",
  "source_note": "filename used, or empty string",
  "reply_text": "natural spoken answer in the user's language"
}}"""


_ANSWER_TAIL_RE = re.compile(r"\*{0,2}Answer:\*{0,2}\s*", re.IGNORECASE)
_MARKUP_RE = re.compile(r"[*_`#]+")


def clean_speech(text: str) -> str:
    """Turn a model reply into something a person can hear.

    Small models sometimes echo a vault line instead of answering, which arrives
    as "- **[Learned 2026-11-30 09:33] Topic/Question:** ... → **Answer:** ...".
    Keep the answer part and drop the note scaffolding.
    """
    text = (text or "").strip()
    if not text:
        return ""
    if _ANSWER_TAIL_RE.search(text):
        text = _ANSWER_TAIL_RE.split(text)[-1]
    if "topic/question" in text.lower() or "topic:" in text.lower():
        text = re.split(r"topic(?:/question)?\s*:", text, flags=re.IGNORECASE)[-1]
    if "→" in text:
        text = text.split("→")[-1]
    text = _MARKUP_RE.sub("", text)
    text = re.sub(r"^\s*[-•]\s*", "", text)
    text = re.sub(r"\[\s*(?:auto-?)?learned[^\]]*\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" -:;,")
    return text


def normalize_reply(payload: dict[str, Any], user_text: str = "") -> dict[str, Any]:
    if not isinstance(payload, dict):
        payload = {}
    reply_text = clean_speech(str(payload.get("reply_text") or ""))
    learned_fact = str(payload.get("learned_fact") or "").strip()
    auto_fact = str(payload.get("fact") or "").strip()
    return {
        "language": normalize_language(payload.get("language"), reply_text or user_text),
        "is_teaching": bool(payload.get("is_teaching")) and bool(learned_fact),
        "learned_topic": str(payload.get("learned_topic") or "").strip(),
        "learned_fact": learned_fact,
        "save_to_vault": bool(payload.get("save_to_vault")) and bool(auto_fact),
        "topic": str(payload.get("topic") or "").strip(),
        "fact": auto_fact,
        "source_note": str(payload.get("source_note") or "").strip(),
        "reply_text": reply_text,
        "mode": "online",
    }


_active_model: dict[str, str] = {"name": ""}


def active_llm_model() -> str:
    """Model that last answered successfully, else the configured default."""
    return _active_model["name"] or LLM_MODEL


def _model_candidates() -> list[str]:
    seen: set[str] = set()
    ordered = [active_llm_model(), LLM_MODEL, *LLM_FALLBACKS]
    return [m for m in ordered if m and not (m in seen or seen.add(m))]


def _model_unavailable(exc: Exception) -> bool:
    """True when another model, or the vault, should answer instead."""
    text = str(exc).lower()
    status = getattr(exc, "status_code", None)
    if status in {403, 404, 429, 500, 502, 503, 504}:
        return True
    return any(
        marker in text
        for marker in (
            "does not exist",
            "do not have access",
            "decommissioned",
            "model_not_found",
            "rate limit",
            "rate_limit",
            "over capacity",
        )
    )


MEMORY_LOOKUP_PROMPT = """You check a campus assistant's taught facts before it answers.

Taught facts (numbered):
{memory}

Pick a fact ONLY when it is about the same subject as the question and it truly
answers it. A question about planets must never match a fact about a sports day,
even if both mention dates or numbers. Guessing is worse than declining: when in
doubt, match 0.

Answer with JSON only:
{{"match": <fact number, or 0>, "topic": "<that fact's topic>",
  "answer": "<one short spoken sentence in {language}, keeping the fact's details exact>",
  "confidence": "high" or "low"}}"""


def _memory_entries(memory_text: str) -> list[str]:
    """The taught entries, one per line, for numbering and overlap checks."""
    return [line.strip() for line in memory_text.splitlines() if line.strip().startswith("- ")]


def lookup_learned_fact(
    question: str,
    memory_text: str,
    language: str,
    client: OpenAI | None = None,
) -> str:
    """Return a taught answer in the user's language, or '' when no fact applies.

    The vault is large and its notes often share words with a taught fact, which
    makes a single big prompt unreliable on small models. This focused lookup
    sees only the learned facts, and it is gated twice: the model must be
    confident, and the chosen fact must share a word with the question. That
    second gate is what stops "how many planets" from matching a sports day.
    """
    entries = _memory_entries(memory_text)
    if not entries:
        return ""
    client = client or get_client()
    numbered = "\n".join(f"{index}. {line.lstrip('- ')}" for index, line in enumerate(entries, 1))
    messages = [
        {
            "role": "system",
            "content": MEMORY_LOOKUP_PROMPT.format(memory=numbered, language=language),
        },
        {"role": "user", "content": question},
    ]
    question_tokens = _tokens(question)
    for model in _model_candidates():
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0,
                max_tokens=220,
            )
            data = json.loads(response.choices[0].message.content or "{}")
        except Exception:  # noqa: BLE001 - try the next model, then the vault path
            continue
        if "match" not in data:
            continue
        try:
            index = int(data.get("match") or 0)
        except (TypeError, ValueError):
            index = 0
        answer = str(data.get("answer") or "").strip()
        confident = str(data.get("confidence") or "").strip().lower() == "high"
        if index and answer and confident and index <= len(entries):
            entry = entries[index - 1]
            if question_tokens & _tokens(entry):
                _active_model["name"] = model
                return answer
        return ""
    return ""


def generate_reply(
    user_text: str,
    context: str,
    history: Sequence[dict[str, str]] | None = None,
    client: OpenAI | None = None,
    learned_memory: str = "",
) -> dict[str, Any]:
    """Ask the LLM for a JSON reply, falling back across models on 404s."""
    client = client or get_client()
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(vault_context=context)}
    ]
    if learned_memory.strip():
        messages.append(
            {
                "role": "system",
                "content": (
                    "LEARNED FACTS taught directly by users. They override every note above. "
                    "Read them before answering; if one covers the question, answer from it "
                    "in the user's language, even when the wording or language differs.\n"
                    f"{learned_memory.strip()}"
                ),
            }
        )
    for turn in list(history or [])[-4:]:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_text})

    last_error: Exception | None = None
    for _ in range(2):
        retry_json = False
        for model in _model_candidates():
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0.2,
                    max_tokens=900,
                )
                raw = response.choices[0].message.content or ""
                reply = normalize_reply(json.loads(raw), user_text)
                _active_model["name"] = model
                return reply
            except json.JSONDecodeError as exc:
                last_error = exc
                messages.append(
                    {"role": "user", "content": "Reply again with valid JSON only, no extra prose."}
                )
                retry_json = True
                break
            except Exception as exc:  # noqa: BLE001 - readable message for the UI
                if _model_unavailable(exc):
                    last_error = exc
                    continue
                raise EngineError(f"Language model call failed: {exc}") from exc
        if not retry_json:
            break
    raise EngineError(f"Language model returned no usable answer: {last_error}")


# ---------------------------------------------------------------------------
# Offline retrieval mode (used when no API key is configured)
# ---------------------------------------------------------------------------

_OFFLINE_PHRASES = {
    "english": {
        "saved": "Got it. I have saved that to my memory and I will remember it in every language.",
        "unknown": "I do not have that in my notes yet. Please teach me the answer, or add a note to the Obsidian vault.",
        "lead": "",
        "empty": "My knowledge base is empty right now. Add Markdown notes to the Obsidian vault and ask me again.",
    },
    "bengali": {
        "saved": "ঠিক আছে, আমি এটি মনে রেখেছি। পরে যেকোনো ভাষায় জিজ্ঞাসা করতে পারেন।",
        "unknown": "এটি এখনও আমার নোটে নেই। অনুগ্রহ করে উত্তরটি শিখিয়ে দিন, অথবা অবসিডিয়ান ভল্টে একটি নোট যোগ করুন।",
        "lead": "আমার নোট অনুযায়ী, ",
        "empty": "আমার জ্ঞানভান্ডার এখন খালি। অবসিডিয়ান ভল্টে নোট যোগ করে আবার জিজ্ঞাসা করুন।",
    },
    "hindi": {
        "saved": "ठीक है, मैंने इसे याद रख लिया है। आप बाद में किसी भी भाषा में पूछ सकते हैं।",
        "unknown": "यह अभी मेरे नोट्स में नहीं है। कृपया मुझे उत्तर सिखाइए, या ऑब्सीडियन वॉल्ट में एक नोट जोड़िए।",
        "lead": "मेरे नोट के अनुसार, ",
        "empty": "मेरा ज्ञानकोश अभी खाली है। ऑब्सीडियन वॉल्ट में नोट जोड़कर फिर से पूछिए।",
    },
}

_LINE_SKIP_PREFIXES = ("#", "---", "tags:", "related:", "**[", "> ")
_QA_PREFIX_RE = re.compile(r"^\s*(?:q|question|প্রশ্ন|प्रश्न|सवाल)\s*[:：]\s*", re.IGNORECASE)
_QA_MARKER_RE = re.compile(r"\s*(?:a|answer|উত্তর|जवाब|उत्तर)\s*[:：]\s*", re.IGNORECASE)
_ANSWER_MARKER_RE = re.compile(
    r"(?:^|\s)(?:a|ans|answer|উত্তর|जवाब|उत्तर)\s*[:：]\s*", re.IGNORECASE
)


@dataclass(frozen=True)
class LineMatch:
    score: float
    note: VaultNote
    line: str


def _clean_line(raw: str) -> str:
    line = raw.strip()
    if line.startswith("|"):
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not any(cell and set(cell) - set("-: ") for cell in cells):
            return ""
        return ", ".join(cell for cell in cells if cell)
    return line.lstrip("-*• ").strip()


def _document_frequencies(notes: Sequence[VaultNote]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for note in notes:
        for raw in note.content.splitlines():
            for token in _tokens(_clean_line(raw), expand=False):
                counts[token] = counts.get(token, 0) + 1
    return counts


def find_best_line(
    query: str,
    notes: Sequence[VaultNote],
    language: str | None = None,
) -> LineMatch | None:
    """Return the single note line that best answers the query (IDF weighted)."""
    language = language or detect_language(query)
    raw_tokens = _tokens(query, expand=False)
    if not raw_tokens:
        return None
    expanded_tokens = _tokens(query)
    frequencies = _document_frequencies(notes)

    best: LineMatch | None = None
    for note in notes:
        for raw in note.content.splitlines():
            line = _clean_line(raw)
            if not line or line.lower().startswith(_LINE_SKIP_PREFIXES):
                continue
            line_tokens = _tokens(line)
            weight = lambda token: 1.0 / frequencies.get(token, 1)  # noqa: E731
            score = sum(weight(t) for t in raw_tokens & line_tokens)
            score += 0.4 * sum(weight(t) for t in (expanded_tokens - raw_tokens) & line_tokens)
            head_match = _ANSWER_MARKER_RE.search(line)
            head = line[: head_match.start()] if head_match else line
            head_overlap = raw_tokens & _tokens(head)
            if head_overlap:
                score += 0.9 * sum(weight(t) for t in head_overlap)
            head = line[: _ANSWER_MARKER_RE.search(line).start()] if _ANSWER_MARKER_RE.search(line) else line
            head_overlap = raw_tokens & _tokens(head)
            if head_overlap:
                score += 0.9 * sum(weight(t) for t in head_overlap)
            if score and detect_language(line) == language:
                score += 0.15
            if score <= 0:
                continue
            if best is None or score > best.score:
                best = LineMatch(score=score, note=note, line=line)
    return best


def _memory_answer(query_tokens: set[str], directory: str | Path | None) -> str:
    best_score = 0.0
    best_fact = ""
    for entry in learned_entries(directory):
        score = 2.0 * len(query_tokens & _tokens(entry["topic"]))
        score += len(query_tokens & _tokens(entry["fact"]))
        if score > best_score:
            best_score, best_fact = score, entry["fact"]
    return best_fact


def _only_memory(snapshot: VaultSnapshot) -> bool:
    return all(note.file in {MEMORY_FILE, AUTO_MEMORY_FILE} for note in snapshot.notes)


def offline_answer(
    user_text: str,
    snapshot: VaultSnapshot,
    directory: str | Path | None = None,
) -> dict[str, Any]:
    language = detect_language(user_text)
    phrases = _OFFLINE_PHRASES[language]

    quick = quick_answer(user_text)
    if quick is not None:
        return quick

    if looks_like_teaching(user_text):
        topic, fact = split_teaching(user_text)
        return {
            "language": language,
            "is_teaching": bool(topic and fact),
            "learned_topic": topic,
            "learned_fact": fact,
            "source_note": "",
            "reply_text": phrases["saved"] if topic and fact else phrases["unknown"],
            "mode": "offline",
        }

    match = find_best_line(user_text, snapshot.notes, language)
    if match is None:
        return {
            "language": language,
            "is_teaching": False,
            "learned_topic": "",
            "learned_fact": "",
            "source_note": "",
            "reply_text": phrases["empty"] if _only_memory(snapshot) else phrases["unknown"],
            "mode": "offline",
        }

    answer = ""
    if match.note.file == MEMORY_FILE:
        answer = _memory_answer(_tokens(user_text), directory)
    if not answer:
        marker = _ANSWER_MARKER_RE.search(match.line)
        if marker:
            answer = match.line[marker.end():]
        else:
            answer = _QA_PREFIX_RE.sub("", match.line)
            answer = _QA_MARKER_RE.sub(" ", answer)
        answer = re.sub(r"\s{2,}", " ", answer).strip()

    return {
        "language": language,
        "is_teaching": False,
        "learned_topic": "",
        "learned_fact": "",
        "source_note": match.note.file,
        "reply_text": f"{phrases.get('lead', '')}{answer}",
        "mode": "offline",
    }


# ---------------------------------------------------------------------------
# High-level turn handling
# ---------------------------------------------------------------------------


def answer_text(
    user_text: str,
    history: Sequence[dict[str, str]] | None = None,
    directory: str | Path | None = None,
    client: OpenAI | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Answer a typed or transcribed question, persisting any taught fact."""
    user_text = (user_text or "").strip()
    if not user_text:
        raise ValueError("Empty question.")

    snapshot = load_vault(directory)
    quick = quick_answer(user_text)
    if quick is not None:
        reply = quick
    elif offline_mode() and client is None:
        reply = offline_answer(user_text, snapshot, directory)
    else:
        if history is None:
            history = load_conversation(limit=8, directory=directory)
        memory_note = snapshot.get(MEMORY_FILE)
        taught = ""
        if memory_note is not None:
            try:
                taught = lookup_learned_fact(
                    user_text, memory_note.content, detect_language(user_text), client
                )
            except Exception:  # noqa: BLE001 - fall through to the normal answer
                taught = ""
        if taught:
            reply = {
                "language": detect_language(user_text),
                "is_teaching": False,
                "learned_topic": "",
                "learned_fact": "",
                "source_note": MEMORY_FILE,
                "reply_text": taught,
                "mode": "online",
            }
        else:
            memory_text = memory_note.content if memory_note else ""
            if memory_text and not (_tokens(user_text) & _tokens(memory_text)):
                # Unrelated taught facts in the prompt are what made the model
                # answer "how many planets" with the sports day. Show them only
                # when the question shares a word with them.
                memory_text = ""
            try:
                reply = generate_reply(
                    user_text,
                    vault_context(snapshot, user_text, include_memory=False),
                    history,
                    client,
                    learned_memory=memory_text,
                )
            except EngineError as exc:
                reply = offline_answer(user_text, snapshot, directory)
                reply["llm_error"] = str(exc)

    if reply["is_teaching"] and reply["learned_fact"]:
        append_memory(reply["learned_topic"] or user_text, reply["learned_fact"], directory)
        reply["source_note"] = f"{MEMORY_FILE} (saved)"
    elif reply.get("save_to_vault") and reply.get("fact") and not _looks_campus_specific(user_text):
        stored = append_auto_memory(reply.get("topic") or user_text, reply["fact"], directory)
        if stored:
            reply["source_note"] = f"{AUTO_MEMORY_FILE} (saved)"
            reply["auto_saved"] = stored
    if persist:
        append_conversation("user", user_text, reply["language"], directory=directory)
        append_conversation(
            "assistant", reply["reply_text"], reply["language"], reply["source_note"], directory
        )
    return reply


def answer_audio(
    audio_bytes: bytes,
    filename: str = "input.wav",
    history: Sequence[dict[str, str]] | None = None,
    directory: str | Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Transcribe a recorded clip, then answer it."""
    transcript = transcribe_audio(audio_bytes, filename)
    if not transcript:
        raise NoSpeechError("I could not hear any speech. Please try again.")
    return transcript, answer_text(transcript, history, directory)


# ---------------------------------------------------------------------------
# Conversation memory: short-term (session) + persistent (across reloads)
# ---------------------------------------------------------------------------

STATE_DIR = BASE_DIR / "state"
CONVERSATION_FILE = "conversation_memory.json"
CONVERSATION_LIMIT = 200


def conversation_path(directory: str | Path | None = None) -> Path:
    base = Path(directory) if directory else BASE_DIR
    return base / "state" / CONVERSATION_FILE


def load_conversation(limit: int = 40, directory: str | Path | None = None) -> list[dict[str, str]]:
    """Recent turns from disk, oldest first."""
    path = conversation_path(directory)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(data, list):
        return []
    turns = [t for t in data if isinstance(t, dict) and t.get("role") in {"user", "assistant"}]
    return turns[-limit:]


def append_conversation(
    role: str,
    content: str,
    language: str = "",
    source: str = "",
    directory: str | Path | None = None,
) -> None:
    """Append one turn to the persistent conversation log."""
    text = (content or "").strip()
    if not text:
        return
    path = conversation_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    turns = load_conversation(CONVERSATION_LIMIT, directory)
    turns.append(
        {
            "role": role,
            "content": text,
            "language": language,
            "source": source,
            "at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    path.write_text(
        json.dumps(turns[-CONVERSATION_LIMIT:], ensure_ascii=False, indent=1), encoding="utf-8"
    )


def clear_conversation(directory: str | Path | None = None) -> None:
    path = conversation_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[]", encoding="utf-8")


def conversation_context(limit: int = 6, directory: str | Path | None = None) -> str:
    turns = load_conversation(limit, directory)
    if not turns:
        return ""
    return "\n".join(f"{t['role']}: {t['content']}" for t in turns)


# ---------------------------------------------------------------------------
# Greetings
# ---------------------------------------------------------------------------

_GREETINGS = {
    "hi", "hii", "hiii", "hello", "helo", "hey", "heyy", "hola", "namaste",
    "namaskar", "namaskaar", "namaskaram", "salaam", "salam",
    "হ্যালো", "হাই", "নমস্কার", "নমস্তে", "আসসালামু",
    "नमस्ते", "नमस्कार", "हेलो", "हाय", "सलाम",
}

_GREETING_REPLIES = {
    "english": "Hi! This is your campus AI assistant. How can I assist you?",
    "bengali": "হ্যালো! আমি আপনার ক্যাম্পাস এআই অ্যাসিস্ট্যান্ট। কীভাবে সাহায্য করতে পারি?",
    "hindi": "नमस्ते! मैं आपका कैंपस एआई असिस्टेंट हूँ। मैं आपकी कैसे सहायता कर सकता हूँ?",
}


def is_greeting(text: str) -> bool:
    cleaned = re.sub(r"[^\w\s\u0900-\u097F\u0980-\u09FF]", " ", (text or "").lower()).strip()
    if not cleaned:
        return False
    if cleaned.startswith(("good morning", "good afternoon", "good evening", "good day")):
        return True
    words = cleaned.split()
    return len(words) <= 4 and words[0] in _GREETINGS


def greeting_reply(language: str) -> dict[str, Any]:
    language = normalize_language(language)
    return {
        "language": language,
        "is_teaching": False,
        "learned_topic": "",
        "learned_fact": "",
        "source_note": "greeting",
        "reply_text": _GREETING_REPLIES[language],
        "mode": "offline",
    }


# ---------------------------------------------------------------------------
# School maths: deterministic calculator for class 6/7 arithmetic
# ---------------------------------------------------------------------------

_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "thousand": 1000,
}

_OP_WORDS = (
    ("divided by", "/"), ("divide by", "/"), ("multiplied by", "*"),
    ("multiply by", "*"), ("add to", "+"), ("added to", "+"), ("sum of", "+"),
    ("difference of", "-"), ("difference between", "-"), ("product of", "*"),
    ("times", "*"), ("plus", "+"), ("minus", "-"), ("into", "*"),
    ("subtract", "-"), ("divide", "/"), ("multiply", "*"), ("add", "+"),
)

_ALLOWED_OPS = {
    "Add": lambda a, b: a + b,
    "Sub": lambda a, b: a - b,
    "Mult": lambda a, b: a * b,
    "Div": lambda a, b: a / b,
    "Pow": lambda a, b: a ** b,
    "Mod": lambda a, b: a % b,
    "USub": lambda a: -a,
    "UAdd": lambda a: a,
}


def _eval_node(node: Any) -> float:
    import ast

    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp):
        name = type(node.op).__name__
        if name not in _ALLOWED_OPS:
            raise ValueError("unsupported operator")
        return _ALLOWED_OPS[name](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        name = type(node.op).__name__
        if name not in _ALLOWED_OPS:
            raise ValueError("unsupported operator")
        return _ALLOWED_OPS[name](_eval_node(node.operand))
    raise ValueError("unsupported expression")


def safe_eval(expression: str) -> float:
    """Evaluate arithmetic without eval(): only numbers, + - * / ** % and brackets."""
    import ast

    cleaned = expression.replace("^", "**").replace("x", "*").replace("X", "*")
    cleaned = re.sub(r"[^0-9+\-*/().% ]", "", cleaned).strip()
    if not cleaned or not re.search(r"[+\-*/%]", cleaned):
        raise ValueError("not an arithmetic expression")
    return _eval_node(ast.parse(cleaned, mode="eval"))


def _numbers_in(text: str) -> list[float]:
    found: list[float] = []
    for raw in re.findall(r"\d+(?:\.\d+)?", text):
        found.append(float(raw))
    if not found:
        for word in re.findall(r"[a-z]+", text.lower()):
            if word in _WORD_NUMBERS:
                found.append(float(_WORD_NUMBERS[word]))
    return found


def _fmt(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{round(value, 4):g}"


def _math_result(expression: str, spoken: str, value: float) -> dict[str, Any]:
    return {
        "expression": expression,
        "spoken": spoken,
        "value": value,
        "display": _fmt(value),
        "language": "english",
    }


def solve_math(text: str) -> dict[str, Any] | None:
    """Solve school-level arithmetic word problems and expressions."""
    raw = (text or "").strip()
    if not raw:
        return None
    low = raw.lower()
    numbers = _numbers_in(low)

    # LCM / HCF
    if any(word in low for word in ("lcm", "lowest common multiple", "least common multiple")):
        if len(numbers) >= 2:
            import math as _m

            ints = [int(n) for n in numbers if n > 0]
            if len(ints) >= 2:
                value = 1
                for n in ints:
                    value = value * n // _m.gcd(value, n)
                return _math_result(f"LCM of {', '.join(map(str, ints))}", "", value)
    if any(word in low for word in ("hcf", "gcd", "highest common factor", "greatest common divisor")):
        if len(numbers) >= 2:
            import math as _m

            ints = [int(n) for n in numbers if n > 0]
            if len(ints) >= 2:
                value = ints[0]
                for n in ints[1:]:
                    value = _m.gcd(value, n)
                return _math_result(f"HCF of {', '.join(map(str, ints))}", "", value)

    # average / mean
    if "average" in low or "mean of" in low:
        if numbers:
            return _math_result("average", "", sum(numbers) / len(numbers))

    # square root / square / cube
    if any(word in low for word in ("square root", "sqrt", "root of")):
        if numbers:
            import math as _m

            return _math_result(f"√{_fmt(numbers[0])}", "", _m.sqrt(numbers[0]))
    if "square of" in low:
        if numbers:
            return _math_result(f"{_fmt(numbers[0])}²", "", numbers[0] ** 2)
    if "cube of" in low:
        if numbers:
            return _math_result(f"{_fmt(numbers[0])}³", "", numbers[0] ** 3)

    # percentages
    percent_of = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s*of\s*(\d+(?:\.\d+)?)", low)
    if percent_of:
        part, whole = float(percent_of.group(1)), float(percent_of.group(2))
        return _math_result(f"{_fmt(part)}% of {_fmt(whole)}", "", part * whole / 100)
    what_percent = re.search(
        r"(?:what|how much)\s*percent(?:age)?\s*of\s*(\d+(?:\.\d+)?)\s*is\s*(\d+(?:\.\d+)?)",
        low,
    )
    if what_percent:
        whole, part = float(what_percent.group(1)), float(what_percent.group(2))
        if whole:
            return _math_result(f"{_fmt(part)} as % of {_fmt(whole)}", "", part * 100 / whole)

    # area / perimeter
    if "area" in low and "rectangle" in low and len(numbers) >= 2:
        return _math_result("area of rectangle", "", numbers[0] * numbers[1])
    if "area" in low and "square" in low and numbers:
        return _math_result("area of square", "", numbers[0] ** 2)
    if "area" in low and "circle" in low and numbers:
        import math as _m

        return _math_result("area of circle", "", _m.pi * numbers[0] ** 2)
    if "area" in low and "triangle" in low and len(numbers) >= 2:
        return _math_result("area of triangle", "", numbers[0] * numbers[1] / 2)
    if "perimeter" in low and "rectangle" in low and len(numbers) >= 2:
        return _math_result("perimeter of rectangle", "", 2 * (numbers[0] + numbers[1]))
    if "perimeter" in low and "square" in low and numbers:
        return _math_result("perimeter of square", "", 4 * numbers[0])

    # simple interest
    if "simple interest" in low and len(numbers) >= 3:
        principal, rate, years = numbers[0], numbers[1], numbers[2]
        return _math_result("simple interest", "", principal * rate * years / 100)

    # generic arithmetic: "12 * 8", "45 + 67", "12 times 8", "(3+4)*5"
    spoken = re.sub(r"(?<=\d)\s*[x×]\s*(?=\d)", " * ", low)
    for word, symbol in _OP_WORDS:
        spoken = re.sub(rf"\b{re.escape(word)}\b", f" {symbol} ", spoken)
    for word, value in _WORD_NUMBERS.items():
        spoken = re.sub(rf"\b{word}\b", f" {value} ", spoken)
    spoken = re.sub(r"\b(what is|whats|what's|calculate|solve|how much is|equals?|answer)\b", " ", spoken)
    pure_expression = bool(re.fullmatch(r"[\d\s+\-*/^%().=]+", raw)) or bool(
        re.fullmatch(r"[\d\s+\-*/^%().=]+", spoken.strip())
    )
    cues = (
        "what is", "what's", "whats", "calculate", "solve", "compute", "how much",
        "equals", "times", "plus", "minus", "divided", "multiply", "add ", "subtract",
        "sum of", "product of", "difference",
    )
    if not pure_expression and not any(cue in low for cue in cues):
        return None
    candidate = re.search(r"[-+*/^%()\d.\s]{3,}", spoken)
    if candidate:
        expr = candidate.group(0).strip()
        if re.search(r"\d", expr) and re.search(r"[+\-*/^%]", expr):
            try:
                value = safe_eval(expr)
            except (ValueError, ZeroDivisionError, SyntaxError):
                value = None
            if value is not None:
                pretty = re.sub(r"\s{2,}", " ", expr)
                return _math_result(pretty, spoken.strip(), value)
    return None


_MATH_TEMPLATES = {
    "english": "The answer is {display}. ({expression} equals {display})",
    "bengali": "উত্তর হলো {display}।",
    "hindi": "उत्तर है {display}।",
}


def math_reply(text: str) -> dict[str, Any] | None:
    solved = solve_math(text)
    if not solved:
        return None
    language = detect_language(text)
    template = _MATH_TEMPLATES.get(language, _MATH_TEMPLATES["english"])
    reply = template.format(**solved)
    if language != "english":
        reply = f"{reply}"
    return {
        "language": language,
        "is_teaching": False,
        "learned_topic": "",
        "learned_fact": "",
        "source_note": "calculator",
        "reply_text": reply,
        "mode": "offline",
    }


def quick_answer(user_text: str) -> dict[str, Any] | None:
    """Deterministic replies that never need the LLM: greetings and maths."""
    language = detect_language(user_text)
    if is_greeting(user_text):
        return greeting_reply(language)
    return math_reply(user_text)


# ---------------------------------------------------------------------------
# Text to speech
# ---------------------------------------------------------------------------


def _run_async(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _synthesize(
    text: str, voice: str, output_path: Path, rate: str, pitch: str = "+0Hz"
) -> None:
    communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    await communicate.save(str(output_path))


def normalize_gender(value: Any) -> str:
    """Accept "Male"/"male"/"m"/"female" and fall back to Female."""
    text = str(value or "").strip().lower()
    if text.startswith("m"):
        return "Male"
    return "Female"


def voice_for(language: str, gender: str = "Female") -> str:
    voices = VOICE_MAP_BY_GENDER.get(normalize_language(language), VOICE_MAP_BY_GENDER["english"])
    return voices[normalize_gender(gender)]


def synthesize_speech(
    text: str,
    language: str = "english",
    output_path: str | Path | None = None,
    rate: str | None = None,
    gender: str = "Female",
) -> Path:
    """Render speech to an MP3 file with edge-tts (free, no key needed)."""
    spoken = (text or "").strip()
    if not spoken:
        raise ValueError("Nothing to speak.")
    path = Path(output_path) if output_path else Path("/tmp/campus_reply.mp3")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _run_async(
            _synthesize(
                spoken,
                voice_for(language, gender),
                path,
                (rate or os.getenv("TTS_RATE") or "-6%").strip(),
                (os.getenv("TTS_PITCH") or "+0Hz").strip(),
            )
        )
    except Exception as exc:  # noqa: BLE001 - readable message for the UI
        raise EngineError(f"Text-to-speech failed: {exc}") from exc
    if not path.exists() or path.stat().st_size == 0:
        raise EngineError("Text-to-speech produced an empty file.")
    return path


def text_to_speech_mp3(
    text: str,
    language: str = "english",
    gender: str = "Female",
    output_path: str | Path | None = None,
) -> Path:
    """Render text to an MP3 in the requested language and voice gender."""
    return synthesize_speech(text, language, output_path, gender=gender)


def speak_bytes(text: str, language: str = "english", gender: str = "Female") -> bytes:
    return synthesize_speech(text, language, gender=gender).read_bytes()


def status() -> dict[str, Any]:
    snapshot = load_vault()
    return {
        "mode": "offline" if offline_mode() else "online",
        "api_key": bool(api_key()),
        "api_error": api_error(),
        "stt_backend": stt_backend(),
        "llm_model": active_llm_model(),
        "stt_model": STT_MODEL,
        "vault_dir": str(VAULT_DIR),
        "note_count": snapshot.note_count,
        "memory_count": len(learned_entries()),
        "auto_memory_count": len(auto_learned_entries()),
        "voices": dict(VOICE_MAP),
        "voices_by_gender": {k: dict(v) for k, v in VOICE_MAP_BY_GENDER.items()},
    }


# ---------------------------------------------------------------------------
# Real-time audio helpers (used by the FastRTC hands-free app)
# ---------------------------------------------------------------------------

SAMPLE_RATE = 24000  # edge-tts output rate; matches FastRTC's default


def pcm16_to_wav_bytes(pcm: Any, sample_rate: int) -> bytes:
    """Wrap an int16 mono PCM array in a WAV container (for Whisper upload)."""
    import wave

    import numpy as np

    samples = np.asarray(pcm)
    if samples.dtype != np.int16:
        samples = np.clip(samples, -1.0, 1.0)
        samples = (samples * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(samples.tobytes())
    return buffer.getvalue()


def _ffmpeg_executable() -> str:
    import shutil

    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        raise EngineError(
            "ffmpeg is required to decode speech. Install it, or run "
            "`pip install imageio-ffmpeg` for a bundled binary."
        ) from exc


def _iter_mp3_chunks(text: str, voice: str, rate: str) -> Any:
    """Bridge edge-tts's async stream into a sync generator of MP3 chunks."""
    import queue
    import threading

    chunks: queue.Queue = queue.Queue()

    async def produce() -> None:
        try:
            communicate = edge_tts.Communicate(text, voice, rate=rate)
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    chunks.put(chunk["data"])
        except Exception as exc:  # noqa: BLE001
            chunks.put(exc)
        finally:
            chunks.put(None)

    def run() -> None:
        try:
            _run_async(produce())
        except Exception as exc:  # noqa: BLE001
            chunks.put(exc)

    threading.Thread(target=run, daemon=True).start()
    while True:
        item = chunks.get()
        if item is None:
            return
        if isinstance(item, Exception):
            raise EngineError(f"Text-to-speech failed: {item}")
        yield item


def iter_speech_pcm(
    text: str,
    language: str = "english",
    sample_rate: int = SAMPLE_RATE,
    frame_ms: int = 60,
    gender: str = "Female",
) -> Any:
    """Stream speech as int16 PCM frames, decoding while edge-tts is still generating."""
    import subprocess
    import threading

    import numpy as np

    spoken = (text or "").strip()
    if not spoken:
        return

    rate = (os.getenv("TTS_RATE") or "+0%").strip()
    frame_bytes = max(2, int(sample_rate * frame_ms / 1000) * 2)

    process = subprocess.Popen(
        [
            _ffmpeg_executable(), "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0", "-f", "s16le", "-acodec", "pcm_s16le",
            "-ac", "1", "-ar", str(sample_rate), "pipe:1",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    def feed() -> None:
        try:
            for chunk in _iter_mp3_chunks(spoken, voice_for(language, gender), rate):
                process.stdin.write(chunk)
        except Exception:  # noqa: BLE001 - surfaced by the decoder ending early
            pass
        finally:
            try:
                process.stdin.close()
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=feed, daemon=True).start()

    pending = b""
    try:
        while True:
            data = process.stdout.read1(8192) if hasattr(process.stdout, "read1") else process.stdout.read(8192)
            if not data:
                break
            pending += data
            while len(pending) >= frame_bytes:
                frame = pending[:frame_bytes]
                pending = pending[frame_bytes:]
                yield np.frombuffer(frame, dtype=np.int16)
        if len(pending) >= 2:
            yield np.frombuffer(pending[: len(pending) // 2 * 2], dtype=np.int16)
    finally:
        try:
            process.kill()
        except Exception:  # noqa: BLE001
            pass


def speech_pcm(
    text: str,
    language: str = "english",
    sample_rate: int = SAMPLE_RATE,
    gender: str = "Female",
) -> Any:
    """Whole-utterance PCM (convenience wrapper around iter_speech_pcm)."""
    import numpy as np

    frames = list(iter_speech_pcm(text, language, sample_rate, gender=gender))
    return np.concatenate(frames) if frames else np.zeros(0, dtype=np.int16)
