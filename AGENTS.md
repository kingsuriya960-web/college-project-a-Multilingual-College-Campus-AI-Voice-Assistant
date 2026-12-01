# AGENTS.md

Campus Voice AI — a multilingual (English / Bengali / Hindi) campus assistant with an Obsidian
Markdown memory vault.

## Layout

- `voice-agent/server.py` — FastAPI app; the only entry point. Serves `voice-agent/web/` and the
  JSON API (`/api/chat`, `/api/voice`, `/api/teach`, `/api/status`, `/api/reset`).
- `voice-agent/web/` — single-page frontend: `index.html`, `styles.css`, `app.js`, `orb.js`
  (Three.js particle sphere), `vendor/three.module.js` (vendored, no CDN at runtime).
- `voice-agent/voice_engine.py` — STT, retrieval, maths, TTS, memory and conversation storage.
- `voice-agent/obsidian_vault/*.md` — knowledge base. `learned_memory.md` holds taught facts.
- `voice-agent/app.py` — retired Gradio UI, kept for reference.

## Running

```bash
./run.sh                 # creates .venv on first run, serves http://localhost:12000
PORT=12001 ./run.sh      # another port
```

Packages live in `.venv/` because the sandbox wipes site-packages between sessions; a bare
`pip install` in the system interpreter will disappear.

## Conventions

- STT: Google recogniser first (parallel `bn-IN` / `hi-IN` / `en-IN`), local faster-whisper as
  fallback. Groq Whisper runs only when a valid key is present.
- LLM: Groq chat completions. `LLM_MODEL` (default `openai/gpt-oss-120b`) with fallbacks
  `qwen/qwen3.8-27b` and `openai/gpt-oss-20b`. A 404/429/5xx on one model walks to the next.
  `llama-3.3-70b-versatile` is retired on this account — it 404s.
- Taught facts are answered before the vault: `lookup_learned_fact()` sends only
  `learned_memory.md` to the model and asks for the fact in the user's language. A large vault
  prompt alone picks the wrong note on small models.
- `append_memory()` also stores the question in Bengali and Hindi (`topic_variants()`), so a
  fact taught in English is retrieved when the same question arrives in another language.
- Every spoken reply is an MP3 written to `/tmp/campus_media/` and served from `/media/<id>.mp3`.
- `/`, `/app.js`, `/orb.js`, `/styles.css` are served with `Cache-Control: no-store`, so frontend
  edits show up on a plain reload.
- The orb states are `idle` / `listening` / `thinking` / `speaking`, driven from `app.js` through
  `window.CampusOrb`.
- The UI loads Inter plus Noto Sans Bengali/Devanagari from Google Fonts; keep the Indic families
  in the `body` font stack so Bengali and Hindi never fall back to boxes.
- Secrets live in `.env` at the repo root (`GROQ_API_KEY`), which is git-ignored. `.env.example`
  documents every knob; never commit a real key.
