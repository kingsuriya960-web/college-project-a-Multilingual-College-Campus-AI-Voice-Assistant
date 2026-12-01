"""Chat and voice interface for the multilingual, self-learning campus assistant.

Groq Whisper STT -> Llama-3.3 reply -> edge-tts Indian voice, with offline
retrieval from the Obsidian vault, a school maths solver, and three memory
layers: short-term (this chat), persistent (state/conversation_memory.json,
restored on reload) and long-term (obsidian_vault/*.md).

Run: PORT=12001 python app.py
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))

import voice_engine as engine  # noqa: E402

AUDIO_DIR = Path("/tmp/campus_voice")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

ENV_PATH = Path(__file__).resolve().parent / ".env"
ENV_LOADED = engine.load_env_file(ENV_PATH)

CSS = """
.gradio-container { max-width: 1080px !important; margin: 0 auto; }
#chat {
  border: 1px solid var(--border-color-primary) !important;
  border-radius: 18px !important;
  background: var(--background-fill-secondary) !important;
  padding: 10px !important;
}
#chat .message { border-radius: 16px !important; }
#composer { align-items: center; gap: 8px; flex-wrap: nowrap; }
#mic { flex: 0 0 auto; min-width: 64px; max-width: 64px; overflow: hidden; }
#mic .audio-container {
  border: none !important; background: transparent !important; padding: 0 !important;
  box-shadow: none !important; width: auto !important; min-height: 0 !important;
}
#mic .audio-container div:not(:has(button)) { display: none !important; }
#mic .audio-container button + button { display: none !important; }
#mic audio { display: none !important; }
#mic .audio-container button {
  border-radius: 50% !important;
  width: 52px !important; height: 52px !important; min-width: 52px !important;
  padding: 0 !important; font-size: 0 !important;
  background: #f97316 !important; color: #fff !important; border: none !important;
}
#mic .audio-container button::after { content: "●"; font-size: 17px !important; }
#mic .audio-container span, #mic .audio-container p { display: none !important; }
#send-btn, #send-btn button {
  border-radius: 50% !important;
  width: 46px !important; height: 46px !important; min-width: 46px !important;
  padding: 0 !important; font-size: 17px !important;
}
#voice-stage { text-align: center; padding: 26px 0 8px 0; }
#voice-stage .block, #voice-stage .form { background: transparent !important; border: none !important; box-shadow: none !important; }
#orb-hidden { position: absolute !important; width: 1px; height: 1px; overflow: hidden;
  opacity: 0; pointer-events: none; }
footer { display: none !important; }
#orb-btn, #orb-btn button {
  border-radius: 50% !important;
  width: 156px !important; height: 156px !important; min-width: 156px !important;
  padding: 0 !important; border: none !important; color: transparent !important;
  margin: 0 auto !important;
  background:
    radial-gradient(circle at 34% 28%, #fff7ed 0%, #fed7aa 18%, #fb923c 52%, #ea580c 82%, #c2410c 100%) !important;
  box-shadow:
    0 0 0 10px rgba(251,146,60,0.10),
    0 0 0 22px rgba(251,146,60,0.06),
    0 18px 50px rgba(234,88,12,0.30),
    inset 0 -10px 26px rgba(154,52,18,0.35),
    inset 0 10px 22px rgba(255,255,255,0.55) !important;
  animation: orb-breathe 3.4s ease-in-out infinite;
  transition: transform 0.2s ease, box-shadow 0.3s ease;
}
#orb-btn:hover, #orb-btn button:hover {
  transform: scale(1.04);
  box-shadow:
    0 0 0 14px rgba(251,146,60,0.14),
    0 0 0 28px rgba(251,146,60,0.08),
    0 22px 60px rgba(234,88,12,0.36),
    inset 0 -10px 26px rgba(154,52,18,0.35),
    inset 0 10px 22px rgba(255,255,255,0.55) !important;
}
@keyframes orb-breathe {
  0%, 100% { transform: scale(1); }
  50% { transform: scale(1.045); }
}
#new-chat-top button {
  background: transparent !important; border: 1px solid rgba(120,120,120,0.25) !important;
  color: inherit !important; font-size: 0.85rem !important; box-shadow: none !important;
}
#voice-status { font-size: 1.05rem; margin-top: 14px; min-height: 28px; }
"""


def status_markdown() -> str:
    state = engine.status()
    line = (
        f"**{state['note_count']}** notes · **{state['memory_count']}** taught · "
        f"**{state['auto_memory_count']}** auto-learned · "
        f"**{len(engine.load_conversation())}** turns remembered"
    )
    if state["mode"] == "online":
        return f"Online · `{state['llm_model']}`\n\n{line}"
    if state["api_key"]:
        return f"Offline · vault answers only (`{state['api_error']}`)\n\n{line}"
    return f"Offline · no `GROQ_API_KEY`\n\n{line}"


def memory_text() -> str:
    return engine.ensure_memory_file().read_text(encoding="utf-8")


def auto_memory_text() -> str:
    return engine.ensure_auto_memory_file().read_text(encoding="utf-8")


def note_names() -> list[str]:
    return [note.file for note in engine.load_vault().notes]


def _speak(text: str, language: str, gender: str) -> str:
    target = AUDIO_DIR / f"reply_{uuid.uuid4().hex[:8]}.mp3"
    return str(engine.synthesize_speech(text, language, target, gender=gender))


def _badge(reply: dict, started: float, gender: str) -> str:
    voice = engine.voice_for(reply["language"], gender)
    source = reply["source_note"] or "vault"
    return (
        f"`{reply['language']}` · `{voice}` · `{source}` · "
        f"`{time.perf_counter() - started:.2f}s`"
    )


def restore_chat() -> tuple:
    turns = engine.load_conversation(limit=40)
    messages = [{"role": t["role"], "content": t["content"]} for t in turns]
    return messages, messages, status_markdown(), memory_text(), auto_memory_text()


def new_chat() -> tuple:
    engine.clear_conversation()
    return [], [], "New conversation started.", memory_text(), auto_memory_text()


def _append(messages: list, role: str, content: str) -> list:
    return list(messages) + [{"role": role, "content": content}]


# ---------------------------------------------------------------------------
# Text turns
# ---------------------------------------------------------------------------


def process_text(text: str, gender: str, messages: list | None) -> tuple:
    messages = list(messages or [])
    question = (text or "").strip()
    if not question:
        return messages, messages, "Type a message first.", None
    started = time.perf_counter()
    try:
        reply = engine.answer_text(question)
        mp3 = _speak(reply["reply_text"], reply["language"], gender)
    except Exception as exc:  # noqa: BLE001 - surface the error, never hide it
        return (
            _append(messages, "assistant", f"⚠️ {type(exc).__name__}: {exc}"),
            _append(messages, "assistant", f"⚠️ {type(exc).__name__}: {exc}"),
            f"⚠️ `{type(exc).__name__}: {exc}`",
            None,
        )
    messages = _append(messages, "user", question)
    messages = _append(messages, "assistant", reply["reply_text"])
    return messages, messages, _badge(reply, started, gender), mp3


# ---------------------------------------------------------------------------
# Voice turns (generator so the orb can show live status)
# ---------------------------------------------------------------------------


def _transcribe_and_answer(audio_path: str | None, gender: str):
    if not audio_path:
        raise engine.EngineError("No recording yet.")
    data = Path(audio_path).read_bytes()
    if not data:
        raise engine.EngineError("The recording was empty.")
    transcript, reply = engine.answer_audio(data, Path(audio_path).name)
    mp3 = _speak(reply["reply_text"], reply["language"], gender)
    return transcript, reply, mp3



def voice_mode(audio_path: str | None, gender: str, messages: list | None):
    """Voice tab: yields Listening -> Thinking -> Speaking so the orb feels live."""
    messages = list(messages or [])
    if not audio_path:
        yield (
            messages,
            messages,
            "Tap the circle and speak — English, বাংলা or हिंदी",
            None,
            "",
        )
        return

    started = time.perf_counter()
    yield messages, messages, "Listening…", None, ""

    try:
        transcript, reply, mp3 = _transcribe_and_answer(audio_path, gender)
    except engine.NoSpeechError as exc:
        yield messages, messages, str(exc), None, ""
        return
    except Exception:  # noqa: BLE001 - never show a traceback in the voice loop
        yield (
            messages,
            messages,
            "I could not process that recording. Please tap the circle and try again.",
            None,
            "",
        )
        return

    messages = _append(messages, "user", transcript)
    yield messages, messages, "Thinking…", None, f"**You:** {transcript}"

    messages = _append(messages, "assistant", reply["reply_text"])
    exchange = f"**You:** {transcript}\n\n**Assistant:** {reply['reply_text']}"
    yield messages, messages, "Speaking…", mp3, exchange
    yield (
        messages,
        messages,
        f"Done · {_badge(reply, started, gender)} · tap again to continue",
        mp3,
        exchange,
    )


# ---------------------------------------------------------------------------
# Memory, teaching, notes
# ---------------------------------------------------------------------------


def save_memory(topic: str, fact: str) -> tuple:
    if not (topic or "").strip() or not (fact or "").strip():
        return "Enter both a Question/Topic and an Answer.", memory_text()
    try:
        entry = engine.append_memory(topic, fact)
    except Exception as exc:  # noqa: BLE001
        return f"Could not save: {type(exc).__name__}: {exc}", memory_text()
    return f"Saved to `{engine.MEMORY_FILE}`\n\n{entry}", memory_text()


def read_note(name: str) -> str:
    if not name:
        return ""
    path = engine.VAULT_DIR / name
    return path.read_text(encoding="utf-8") if path.exists() else ""


def save_note(name: str, content: str) -> tuple:
    if name not in note_names():
        return f"Refusing to write outside the vault: {name!r}", content
    try:
        (engine.VAULT_DIR / name).write_text(content or "", encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        return f"Could not write `{name}`: {exc}", content
    return f"`{name}` saved.", content


with gr.Blocks(title="Campus Voice AI", css=CSS, theme=gr.themes.Soft()) as demo:
    with gr.Row():
        with gr.Column(scale=3):
            gr.Markdown("## Campus Voice Assistant")
            gr.Markdown(
                "Ask in **English**, **বাংলা**, or **हिंदी** — by voice or by typing. "
                "I answer from my notes, solve school maths, and remember our conversation."
            )
        with gr.Column(scale=1, min_width=180):
            gender = gr.Radio(["Female", "Male"], value="Female", label="Voice")
            new_chat_top = gr.Button("New chat", size="sm", elem_id="new-chat-top")

    history_state = gr.State([])

    with gr.Tabs():
        with gr.Tab("Chat"):
            chatbot = gr.Chatbot(
                type="messages",
                height=470,
                show_label=False,
                elem_id="chat",
                show_copy_button=True,
            )
            last_turn = gr.Markdown("_No turn yet._")
            reply_audio = gr.Audio(
                label="Voice reply", autoplay=True, show_label=False
            )
            with gr.Row(elem_id="composer"):
                text_in = gr.Textbox(
                    show_label=False,
                    placeholder="Message your campus assistant…",
                    lines=1,
                    max_lines=4,
                    container=False,
                    scale=8,
                )
                send_btn = gr.Button("➤", elem_id="send-btn", scale=0, min_width=46)
            with gr.Row():
                chips = [
                    gr.Button(label, size="sm")
                    for label in (
                        "12 times 8",
                        "What is photosynthesis?",
                        "Who is the coding club lead?",
                    )
                ]

        with gr.Tab("Voice"):
            with gr.Column(elem_id="voice-stage"):
                with gr.Column(elem_id="orb-hidden"):
                    orb = gr.Audio(
                        sources=["microphone"],
                        type="filepath",
                        show_label=False,
                        waveform_options=gr.WaveformOptions(show_recording_waveform=False),
                    )
                orb_btn = gr.Button("", elem_id="orb-btn")
                voice_status = gr.Markdown(
                    "Tap the circle and speak — English, বাংলা or हिंदी",
                    elem_id="voice-status",
                )
                voice_last = gr.Markdown("")

        with gr.Tab("Teach & Memory"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Teach a new fact")
                    teach_q = gr.Textbox(
                        label="Question or Topic",
                        placeholder="Ex: Who is the coding club lead?",
                        lines=1,
                    )
                    teach_a = gr.Textbox(
                        label="Answer to remember",
                        placeholder="Ex: Rahul Das leads the coding club; sessions are Fridays at 4 PM.",
                        lines=3,
                    )
                    save_btn = gr.Button("Save to memory", variant="primary")
                    teach_status = gr.Markdown()
                with gr.Column():
                    gr.Markdown("### `learned_memory.md` · facts you taught")
                    memory_box = gr.Textbox(
                        value=memory_text(), lines=12, show_copy_button=True,
                        label="", interactive=False,
                    )
                    reload_memory = gr.Button("Refresh")
            with gr.Row():
                with gr.Column():
                    gr.Markdown(
                        "### `auto_learned_gk.md` · transferred from the model\n"
                        "_Grows by itself when the model answers something the vault lacks._"
                    )
                    auto_box = gr.Textbox(
                        value=auto_memory_text(), lines=12, show_copy_button=True,
                        label="", interactive=False,
                    )
                    reload_auto = gr.Button("Refresh")

        with gr.Tab("Notes"):
            with gr.Row():
                note_pick = gr.Dropdown(
                    choices=note_names(),
                    value=note_names()[0] if note_names() else None,
                    label="Note",
                    interactive=True,
                )
                reload_note = gr.Button("Load", scale=0, min_width=100)
            note_box = gr.Textbox(
                value=read_note(note_names()[0]) if note_names() else "",
                lines=18,
                label="Markdown content",
            )
            with gr.Row():
                write_note_btn = gr.Button("Save note", variant="primary")
                note_status = gr.Markdown()

    status_box = gr.Markdown(status_markdown(), visible=False)

    chat_outputs = [chatbot, history_state, last_turn, reply_audio]
    text_inputs = [text_in, gender, history_state]
    send_btn.click(process_text, inputs=text_inputs, outputs=chat_outputs).then(
        lambda: "", outputs=text_in
    )
    text_in.submit(process_text, inputs=text_inputs, outputs=chat_outputs).then(
        lambda: "", outputs=text_in
    )
    for chip in chips:
        chip.click(lambda value=chip.label: value, outputs=text_in)

    orb_btn.click(
        None,
        js="""() => {
            const status = document.querySelector('#voice-status');
            if (status) {
                const recording = document.querySelector('#orb-hidden .record-button[aria-label*="Stop"]');
                status.textContent = recording ? 'Listening… tap again to stop' : 'Starting the microphone…';
            }
            const root = document.querySelector('#orb-hidden');
            if (!root) return;
            const btn = root.querySelector('.record-button') || root.querySelector('button');
            if (btn) btn.click();
        }""",
    )
    voice_outputs = [chatbot, history_state, voice_status, reply_audio, voice_last]
    orb.stop_recording(voice_mode, inputs=[orb, gender, history_state], outputs=voice_outputs)

    demo.load(restore_chat, outputs=[chatbot, history_state, status_box, memory_box, auto_box])
    new_chat_top.click(new_chat, outputs=[chatbot, history_state, status_box, memory_box, auto_box])

    save_btn.click(save_memory, inputs=[teach_q, teach_a], outputs=[teach_status, memory_box])
    reload_memory.click(memory_text, outputs=memory_box)
    reload_auto.click(auto_memory_text, outputs=auto_box)
    note_pick.change(read_note, inputs=note_pick, outputs=note_box)
    reload_note.click(read_note, inputs=note_pick, outputs=note_box)
    write_note_btn.click(save_note, inputs=[note_pick, note_box], outputs=[note_status, note_box])

if __name__ == "__main__":
    state = engine.status()
    print(
        f"env_loaded={ENV_LOADED} mode={state['mode']} stt={state['stt_backend']} "
        f"notes={state['note_count']} memory={state['memory_count']} "
        f"auto={state['auto_memory_count']} turns={len(engine.load_conversation())}",
        flush=True,
    )
    if state["api_error"]:
        print(f"api_error={state['api_error']}", flush=True)
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        allowed_paths=[str(AUDIO_DIR), str(engine.VAULT_DIR), "/tmp/gradio"],
        show_error=True,
    )
