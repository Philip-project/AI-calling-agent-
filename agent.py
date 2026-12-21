"""Microphone demo of the loan follow-up voice agent. Run: .venv/bin/python agent.py --help"""

import argparse
import asyncio
import datetime
import json
import os
import pathlib
import sys
import threading

from dotenv import load_dotenv
from google import genai
from google.genai import types

HERE = pathlib.Path(__file__).parent
IN_RATE, OUT_RATE = 16000, 24000
LANGUAGES = {"te": "Telangana Telugu", "hi": "Hindi", "en": "Indian English"}
VOICES = {"female": "Kore", "male": "Puck"}
# Live models can be missing from the key's model list, so there is a fixed fallback.
DEFAULT_MODEL = "gemini-3.8-live"


def make_client(key):
    # The version must be explicit: without it the Live connection is refused with HTTP 404.
    return genai.Client(api_key=key, http_options={"api_version": "v1beta"})


def build_prompt(borrower):
    persona = (HERE / "persona.md").read_text(encoding="utf-8")
    details = "\n".join(f"- {k}: {v}" for k, v in borrower.items() if k != "language")
    return (
        f"{persona}\n\n## This call\nStart in {LANGUAGES[borrower['language']]}.\n"
        f"Today is {datetime.date.today():%d %B %Y}.\n{details}\n"
    )


def build_config(borrower, voice):
    def tool(name, description, properties, required):
        return types.FunctionDeclaration(
            name=name,
            description=description,
            parameters=types.Schema(
                type="OBJECT",
                properties={k: types.Schema(type="STRING", description=v) for k, v in properties.items()},
                required=required,
            ),
        )

    tools = [
        tool(
            "log_outcome",
            "Record what was agreed or learned on the call.",
            {
                "outcome": "promise_to_pay, dispute, hardship, wrong_number, callback, refused or already_paid",
                "promised_date": "Date the person promised to pay, if any",
                "amount": "Amount promised, if any",
                "notes": "One short line in English",
            },
            ["outcome", "notes"],
        ),
        tool("handover_to_human", "Ask for a human colleague to follow up.", {"reason": "Why"}, ["reason"]),
        tool("end_call", "Hang up. Call only after saying goodbye.", {}, []),
    ]
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=build_prompt(borrower),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICES[voice])
            )
        ),
        tools=[types.Tool(function_declarations=tools)],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )


def live_models(client):
    return [
        m.name.removeprefix("models/")
        for m in client.models.list()
        if "bidiGenerateContent" in (m.supported_actions or [])
    ]


def pick_model(names):
    """Prefer the newest conversational voice model the key can use."""
    usable = [n for n in names if "translate" not in n and "transcribe" not in n]
    for wanted in ("gemini-4-live", "gemini-3.8-live", "native-audio", "live"):
        for name in sorted(usable, reverse=True):
            if wanted in name:
                return name
    return None


class Speaker:
    """Playback buffer that can be emptied when the person interrupts."""

    def __init__(self):
        self.buffer = bytearray()
        self.lock = threading.Lock()

    def add(self, data):
        with self.lock:
            self.buffer.extend(data)

    def clear(self):
        with self.lock:
            self.buffer.clear()

    def callback(self, out, frames, time, status):
        with self.lock:
            chunk = bytes(self.buffer[: len(out)])
            del self.buffer[: len(out)]
        out[:] = chunk + b"\x00" * (len(out) - len(chunk))


def save_record(record, path=HERE / "outcomes.jsonl"):
    record = {"time": datetime.datetime.now().isoformat(timespec="seconds"), **record}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def receive(session, speaker, borrower, save=save_record, log=print):
    """Play the agent's audio and handle its tool calls until it ends the call."""
    lines = {"You": "", "Agent": ""}

    def flush():
        for who, text in lines.items():
            if text.strip():
                log(f"{who}: {text.strip()}")
            lines[who] = ""

    ending = False
    while True:
        got_any = False
        # receive() yields one turn at a time, so it is called again for each turn.
        async for message in session.receive():
            got_any = True
            if message.data:
                speaker.add(message.data)
            content = message.server_content
            if content:
                if content.interrupted:
                    speaker.clear()
                if content.input_transcription:
                    lines["You"] += content.input_transcription.text or ""
                if content.output_transcription:
                    lines["Agent"] += content.output_transcription.text or ""
            if message.tool_call:
                replies = []
                for call in message.tool_call.function_calls:
                    if call.name == "end_call":
                        ending = True
                    else:
                        save({"borrower": borrower["name"], "action": call.name, **(call.args or {})})
                        log(f"[{call.name}] {call.args}")
                    replies.append(
                        types.FunctionResponse(id=call.id, name=call.name, response={"result": "ok"})
                    )
                await session.send_tool_response(function_responses=replies)
        flush()
        if ending or not got_any:
            return


async def send_mic(session, queue):
    while True:
        data = await queue.get()
        await session.send_realtime_input(
            audio=types.Blob(data=data, mime_type=f"audio/pcm;rate={IN_RATE}")
        )


async def call(client, model, borrower, voice):
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    speaker = Speaker()

    def on_mic(data, frames, time, status):
        loop.call_soon_threadsafe(queue.put_nowait, bytes(data))

    async with client.aio.live.connect(model=model, config=build_config(borrower, voice)) as session:
        with sd.RawInputStream(
            samplerate=IN_RATE, channels=1, dtype="int16", blocksize=IN_RATE // 50, callback=on_mic
        ), sd.RawOutputStream(samplerate=OUT_RATE, channels=1, dtype="int16", callback=speaker.callback):
            print(f"Connected ({model}). Wear headphones. Press Ctrl+C to hang up.\n")
            await session.send_realtime_input(
                text="The person has just picked up the phone. Greet them and begin."
            )
            tasks = [
                asyncio.create_task(send_mic(session, queue)),
                asyncio.create_task(receive(session, speaker, borrower)),
            ]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
                while speaker.buffer:  # let the goodbye finish
                    await asyncio.sleep(0.1)
                await asyncio.sleep(0.5)
            finally:
                for task in tasks:
                    task.cancel()


def main():
    borrowers = json.loads((HERE / "borrowers.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Talk to the loan follow-up agent on your Mac.")
    parser.add_argument("--lang", choices=LANGUAGES, default="te")
    parser.add_argument("--voice", choices=VOICES, default="female")
    parser.add_argument("--list-models", action="store_true", help="show voice models your key can use")
    args = parser.parse_args()

    load_dotenv(HERE / ".env")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit(f"Add your key after GEMINI_API_KEY= in {HERE / '.env'}")
    client = make_client(key)

    if args.list_models:
        print("\n".join(live_models(client)))
        return
    model = os.getenv("GEMINI_MODEL") or pick_model(live_models(client)) or DEFAULT_MODEL
    borrower = {**borrowers[args.lang], "language": args.lang}
    try:
        asyncio.run(call(client, model, borrower, args.voice))
    except KeyboardInterrupt:
        print("\nCall ended.")


if __name__ == "__main__":
    main()
