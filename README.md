# Campus Voice AI

> A multilingual voice assistant for campus information, built with FastAPI, RAG, Whisper, Groq, Three.js, and edge-TTS.

[![Tests](https://github.com/kingsuriya960-web/campus-voice-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/kingsuriya960-web/campus-voice-ai/actions/workflows/tests.yml) [![Demo](https://img.shields.io/badge/demo-video-111827)](./demo/campus-voice-ai-demo.mp4) [![License](https://img.shields.io/badge/license-MIT-22c55e)](./LICENSE)

## Demo

[Watch the 70-second product demo](./demo/campus-voice-ai-demo.mp4) or view the [demo preview](./demo/preview.jpg).



A self-learning voice assistant for a college campus. Students, parents, and visitors ask
questions in **Bengali (বাংলা)**, **Hindi (हिंदी)**, or **English**, and the assistant answers
out loud in the same language. Anything you teach it is written to an **Obsidian Markdown
vault** and recalled in every later session.

```
 microphone ──▶ Whisper STT ──▶ Llama 3.3 + Obsidian vault ──▶ edge-tts ──▶ speaker
                (Groq)              (Groq, JSON mode)                (free)
```

## What it does

| Feature | Detail |
| --- | --- |
| Multilingual voice answers | Speech in, speech out, in Bengali, Hindi, or English |
| Campus knowledge base | Plain Markdown notes in `obsidian_vault/`, editable in Obsidian |
| Self-learning (teach mode) | "Remember that …" or a teach form writes to `learned_memory.md` |
| Instant recall | Taught facts are loaded into every prompt, in all three languages |
| Source attribution | Every answer shows which note it came from |
| Offline fallback | No API key? Retrieval-only answers keep the demo working |
| Terminal harness | `cli.py` for testing without a browser or microphone |

## Quick start

```bash
git clone <this-repo> && cd college-project-a-Multilingual-College-Campus-AI-Voice-Assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# paste a free Groq key into .env:  https://console.groq.com/keys
#   GROQ_API_KEY=gsk_...

./run.sh                      # http://localhost:12000
PORT=12001 ./run.sh           # when the sandbox exposes another port
```

The app starts in **offline retrieval mode** when no key is set, so you can demo the UI first
and add the key later. Settings always shows which mode is active.

## Frontend

`voice-agent/web/` is a small single-page app served by `voice-agent/server.py` (FastAPI):

| File | Role |
| --- | --- |
| `index.html` | Shell: sidebar (Chat, Voice, Teach a new fact, Settings) and the four views |
| `styles.css` | Design tokens, chat bubbles, orb stage, mobile layout |
| `orb.js` | Three.js particle sphere with `idle` / `listening` / `thinking` / `speaking` states |
| `app.js` | Chat, MediaRecorder voice capture, teach form, settings |

The sphere is generated in the browser (11k particles, glow, three orbital rings) and reacts to
the microphone level while listening and to the assistant audio level while speaking. It falls
back to a CSS sphere if WebGL is unavailable.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/chat` | `{text}` → reply text, language, MP3 URL, latency |
| `POST /api/voice` | multipart audio → transcript, reply, MP3 URL, latency |
| `POST /api/teach` | `{question, answer}` → appends to `learned_memory.md` |
| `GET /api/status` | mode, note count, remembered turns |
| `POST /api/reset` | clears the stored conversation |

`voice-agent/app.py` (the older Gradio UI) is kept for reference only.

## How it works

### 1. Ears — speech to text

The browser records a clip with `MediaRecorder` and posts it to `/api/voice`.
`transcribe_audio()` asks Google's recogniser in Bengali, Hindi, and English in parallel and
keeps the best-scoring transcript; local `faster-whisper` and Groq `whisper-large-v3-turbo` are
the fallbacks when the machine is offline or the key is missing.

### 2. Brain — LLM over the vault

Taught facts are checked first. `lookup_learned_fact()` sends only `learned_memory.md` to the
model and asks whether one of those facts answers the question, returning the answer in the
user's language. A focused prompt is what makes cross-language recall reliable: with the whole
vault in one prompt, small models pick a note that merely shares a word.

Otherwise `generate_reply()` sends the transcript, the last few turns, and the most relevant
vault notes in JSON mode. The model returns:

```json
{
  "language": "bengali",
  "is_teaching": false,
  "learned_topic": "",
  "learned_fact": "",
  "source_note": "05_library_and_labs.md",
  "reply_text": "লাইব্রেরি সকাল আটটা থেকে রাত আটটা পর্যন্ত খোলা থাকে।"
}
```

Notes are ordered by relevance and trimmed to a ~4.5k-character budget, with `learned_memory.md`
appended as a separate late system message so it stays authoritative.

`LLM_MODEL` defaults to `openai/gpt-oss-120b`, with `qwen/qwen3.8-27b` and `openai/gpt-oss-20b`
as fallbacks. A 404, 429, or 5xx on one model moves to the next one, so a retired model never
takes the assistant down.

### 3. Voice — text to speech

`edge-tts` (free, no key) renders the reply with an Indian neural voice:

| Language | Voice |
| --- | --- |
| Bengali | `bn-IN-TanishaaNeural` (male: `bn-IN-BashkarNeural`) |
| Hindi | `hi-IN-SwaraNeural` (male: `hi-IN-MadhurNeural`) |
| English | `en-IN-NeerjaExpressiveNeural` (male: `en-IN-PrabhatNeural`) |

### Self-learning without fine-tuning

Teaching is **knowledge injection**, not training. When the user says *"Remember that …"*
(or uses the teach form), the assistant extracts a topic and a fact and appends one line:

```markdown
- **[Learned 2026-11-27 09:14] Topic/Question:** Who is the coding club organizer? → **Answer:** Rahul Das is the organizer of the coding club, and meetings happen every Friday at 4 PM in Lab B-204.
```

Because that file is part of every prompt, the fact is available immediately, in all three
languages, in every session. Re-teaching the same topic **replaces** the old entry, and the
*Forget* button deletes it. The result is inspectable, diff-able, and version-controllable —
exactly what an Obsidian vault is good at.

## Project layout

```
.
├── voice-agent/
│   ├── server.py              # FastAPI app: serves web/ and the JSON API
│   ├── voice_engine.py        # STT, retrieval, maths, TTS, memory persistence
│   ├── app.py                 # retired Gradio UI, kept for reference
│   ├── cli.py                 # terminal harness (ask / teach / say / stt / chat)
│   ├── web/                   # single-page frontend (index.html, app.js, orb.js, styles.css)
│   └── obsidian_vault/        # the knowledge base (open this folder in Obsidian)
│       ├── 01_about_campus.md
│       ├── 02_admissions.md
│       ├── 03_academic_calendar.md
│       ├── 04_departments.md
│       ├── 05_library_and_labs.md
│       ├── 06_student_services.md
│       ├── 07_clubs_and_events.md
│       ├── 08_faculty_directory.md
│       ├── 09_faq_multilingual.md
│       ├── class6_7_student_knowledge.md
│       ├── advanced_knowledge.md
│       ├── learned_memory.md      # taught facts, written at runtime
│       └── auto_learned_gk.md     # general knowledge the model adds itself
├── tests/                     # 58 tests; only one touches the network
├── run.sh
├── requirements.txt
└── .env.example
```

## Using the app

The sidebar has four views:

- **Chat** — type a question; the reply streams into the thread and the orb pulses while the
  assistant thinks. Each answer shows the detected language and the latency.
- **Voice** — record a question with the microphone; the reply is spoken back automatically.
  Works on mobile too, with a text box as a fallback when microphone permission is blocked.
- **Teach a new fact** — save a question/answer pair, or say *"Remember that …"* by voice.
  Learned facts are listed with timestamps.
- **Settings** — pick the voice (Female/Male), see the active mode and model, and clear the
  conversation.

### Things to try

| Say or type | What happens |
| --- | --- |
| `When is the AI lab open?` | Answers from `05_library_and_labs.md` |
| `লাইব্রেরি কখন খোলা থাকে?` | Same fact, spoken in Bengali |
| `हॉस्टल की फीस कितनी है?` | Answers in Hindi, with the fee |
| `Who leads the robotics club?` | Uses a fact you taught earlier |
| `Remember that the robotics club meets on Saturday at 11 AM` | Saves to `learned_memory.md` and confirms by voice |
| `What is the capital of Japan?` | Answers from the model and adds the fact to `auto_learned_gk.md` |

## Terminal harness

```bash
python voice-agent/cli.py status
python voice-agent/cli.py ask "When is the techfest?"
python voice-agent/cli.py ask "पुस्तकालय कब खुला रहता है?" --speak --out /tmp/hi.mp3
python voice-agent/cli.py teach "Who is the principal?" "Dr. Ananya Sengupta is the principal."
python voice-agent/cli.py say "নমস্কার, আমি ক্যাম্পাস সহায়ক।" --lang bengali
python voice-agent/cli.py stt recording.wav
python voice-agent/cli.py chat        # /teach topic :: answer
```

## Tests

```bash
python -m pytest tests -q
```

Covered: script-based language detection, teaching-intent detection in three languages,
vault loading, memory upsert/forget, IDF-weighted line retrieval, offline answers,
end-to-end teach-then-recall, model-output normalisation, and MP3 synthesis.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | — | Enables Whisper + Llama (free tier available) |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Point at another OpenAI-compatible API |
| `LLM_MODEL` / `GROQ_LLM_MODEL` | `openai/gpt-oss-120b` | Any JSON-capable chat model |
| `LLM_FALLBACKS` | `qwen/qwen3.8-27b,openai/gpt-oss-20b` | Comma-separated retry chain |
| `GROQ_STT_MODEL` | `whisper-large-v3-turbo` | Multilingual transcription |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | — | Use Ollama, OpenRouter, vLLM, … |
| `VAULT_DIR` | `voice-agent/obsidian_vault` | Where the Markdown knowledge base lives |
| `OFFLINE_MODE` | `auto` | `auto`, `on`, or `off` |
| `TTS_RATE` / `TTS_PITCH` | `+0%` / `+0Hz` | Voice pacing |

## Troubleshooting

- **Microphone does nothing.** Browsers only allow microphone access on `https://` or
  `http://localhost`. Use the exposed HTTPS URL or open the app locally.
- **`GROQ_API_KEY` not found.** Put `.env` in the repository root (not inside `voice-agent/`).
  Both locations are read.
- **No audio plays.** edge-tts needs outbound HTTPS to Microsoft's speech endpoint; check the
  network or run `python voice-agent/cli.py say "test"` to see the error.
- **Wrong or vague answer.** The answer is only as good as the notes. Add a note in the
  **Vault** tab, or teach the fact directly.
- **Rate limits.** Groq's free tier is generous but not unlimited; the UI shows the error
  message returned by the API.

## Where to take it next

- **Streaming, interruptible audio** with LiveKit Agents or Pipecat for sub-second latency and
  barge-in, instead of record-then-reply turns.
- **Retrieval with embeddings** (FAISS or Chroma) once the vault grows past a few hundred notes;
  the current IDF line scorer is dependency-free and exact-match based.
- **A phone number** via Vapi or Twilio to serve real callers.
- **Per-department vaults** so the CSE office, library, and hostel each own their notes.
- **Analytics**: log unanswered questions into `unknown_questions.md` and turn the top ones
  into new notes — a self-improving knowledge loop.

## Notes for a college submission

- The AI never invents campus facts: the prompt forbids it, and offline mode only quotes notes.
- Memory is human-readable Markdown, so a reviewer can audit exactly what the assistant learned.
- 58 automated tests cover the logic that does not need a GPU or a paid API.
