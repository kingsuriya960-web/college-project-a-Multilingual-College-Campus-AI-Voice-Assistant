#!/usr/bin/env python3
"""Terminal harness for the campus voice assistant.

Useful for testing the engine without a browser or a microphone.

    python voice-agent/cli.py status
    python voice-agent/cli.py ask "When is the AI lab open?"
    python voice-agent/cli.py ask "लाइब्रेरी कब खुली रहती है?" --speak
    python voice-agent/cli.py teach "Who leads the robotics club?" "Prof. Imran Ali leads it."
    python voice-agent/cli.py say "नमस्ते, आप कैसे हैं?" --lang hindi
    python voice-agent/cli.py stt recording.wav
    python voice-agent/cli.py chat
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import voice_engine as engine  # noqa: E402


def cmd_status(_: argparse.Namespace) -> int:
    info = engine.status()
    for key, value in info.items():
        if key == "voices":
            continue
        print(f"{key:>13}: {value}")
    print("        voices: " + ", ".join(f"{k}={v}" for k, v in info["voices"].items()))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    reply = engine.answer_text(args.question)
    print(f"language: {reply['language']}   mode: {reply['mode']}   teaching: {reply['is_teaching']}")
    if reply["source_note"]:
        print(f"source:   {reply['source_note']}")
    print(f"answer:   {reply['reply_text']}")
    if args.speak:
        path = engine.synthesize_speech(reply["reply_text"], reply["language"], args.out)
        print(f"audio:    {path}")
    return 0


def cmd_teach(args: argparse.Namespace) -> int:
    entry = engine.append_memory(args.topic, args.fact)
    print("saved:", entry)
    return 0


def cmd_say(args: argparse.Namespace) -> int:
    path = engine.synthesize_speech(args.text, args.lang, args.out, rate=args.rate)
    print(f"wrote {path} ({path.stat().st_size} bytes, voice={engine.voice_for(args.lang)})")
    return 0


def cmd_stt(args: argparse.Namespace) -> int:
    audio = Path(args.file).read_bytes()
    print(engine.transcribe_audio(audio, filename=Path(args.file).name, language=args.lang))
    return 0


def cmd_chat(_: argparse.Namespace) -> int:
    print("Campus assistant. Type a question, or /teach <topic> :: <answer>. Ctrl-D to exit.")
    history: list[dict[str, str]] = []
    while True:
        try:
            line = input("\nyou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line.startswith("/teach "):
            body = line[len("/teach ") :]
            if "::" not in body:
                print("usage: /teach topic :: answer")
                continue
            topic, fact = body.split("::", 1)
            print("saved:", engine.append_memory(topic.strip(), fact.strip()))
            continue
        try:
            reply = engine.answer_text(line, history=history)
        except (engine.EngineError, ValueError) as exc:
            print(f"error: {exc}")
            continue
        history.append({"role": "user", "content": line})
        history.append({"role": "assistant", "content": reply["reply_text"]})
        print(f"bot  > [{reply['language']} · {reply['mode']}] {reply['reply_text']}")
        if reply["is_teaching"]:
            print("       (saved to learned_memory.md)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Campus voice assistant terminal harness")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="show mode, models, vault and memory counts").set_defaults(
        func=cmd_status
    )

    ask = sub.add_parser("ask", help="ask a question and print the answer")
    ask.add_argument("question")
    ask.add_argument("--speak", action="store_true", help="also render the answer to MP3")
    ask.add_argument("--out", default="/tmp/answer.mp3")
    ask.set_defaults(func=cmd_ask)

    teach = sub.add_parser("teach", help="store a fact in learned_memory.md")
    teach.add_argument("topic")
    teach.add_argument("fact")
    teach.set_defaults(func=cmd_teach)

    say = sub.add_parser("say", help="render text to speech")
    say.add_argument("text")
    say.add_argument("--lang", default="english", choices=list(engine.LANGUAGES))
    say.add_argument("--rate", default=None)
    say.add_argument("--out", default="/tmp/say.mp3")
    say.set_defaults(func=cmd_say)

    stt = sub.add_parser("stt", help="transcribe an audio file")
    stt.add_argument("file")
    stt.add_argument("--lang", default=None, choices=list(engine.LANGUAGES))
    stt.set_defaults(func=cmd_stt)

    sub.add_parser("chat", help="interactive chat loop").set_defaults(func=cmd_chat)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (engine.EngineError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
