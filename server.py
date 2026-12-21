"""Web page that dials a number and lets the agent talk on the call. Run: .venv/bin/python server.py

Two local ports are used on purpose:
  8000  the control page, for this Mac only. Never expose it.
  8001  the phone audio socket. Only this one goes through the public tunnel.
"""

import asyncio
import audioop
import base64
import datetime
import json
import os
import re
import secrets
from xml.sax.saxutils import quoteattr
from zoneinfo import ZoneInfo

import aiohttp
from aiohttp import web
from dotenv import load_dotenv
from google.genai import types

import agent

UI_PORT, MEDIA_PORT = 8000, 8001
MAX_CALL_SECONDS = 300
IST = ZoneInfo("Asia/Kolkata")
REQUIRED = ("GEMINI_API_KEY", "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER", "PUBLIC_URL")

calls = {}  # token -> call state


class PhoneSpeaker:
    """Turns the agent's 24 kHz audio into 8 kHz phone audio; clear() handles interruption."""

    def __init__(self, stream_sid):
        self.sid = stream_sid
        self.outbox = asyncio.Queue()
        self.state = None

    def add(self, data):
        pcm, self.state = audioop.ratecv(data, 2, 1, agent.OUT_RATE, 8000, self.state)
        payload = base64.b64encode(audioop.lin2ulaw(pcm, 2)).decode()
        self.outbox.put_nowait({"event": "media", "streamSid": self.sid, "media": {"payload": payload}})

    def clear(self):
        while not self.outbox.empty():
            self.outbox.get_nowait()
        self.state = None
        # Also drops audio the phone provider has already buffered.
        self.outbox.put_nowait({"event": "clear", "streamSid": self.sid})

    def mark(self, name):
        self.outbox.put_nowait({"event": "mark", "streamSid": self.sid, "mark": {"name": name}})


def normalise_phone(text):
    number = re.sub(r"[\s\-()]", "", text or "")
    if re.fullmatch(r"[6-9]\d{9}", number):
        number = "+91" + number
    if not re.fullmatch(r"\+[1-9]\d{9,14}", number):
        raise ValueError("Enter a 10-digit Indian mobile number, or a full number starting with +")
    return number


def calling_allowed(number, now=None):
    """8 am to 7 pm India time. Your own numbers in TEST_NUMBERS are exempt."""
    tests = [n.strip() for n in os.getenv("TEST_NUMBERS", "").split(",") if n.strip()]
    if number in [normalise_phone(n) for n in tests]:
        return True
    now = now or datetime.datetime.now(IST)
    return 8 <= now.astimezone(IST).hour < 19


def missing_settings():
    return [name for name in REQUIRED if not os.getenv(name)]


def twiml(token):
    url = os.environ["PUBLIC_URL"].rstrip("/")
    url = re.sub(r"^https?://", "wss://", url) + f"/media/{token}"
    return f"<Response><Connect><Stream url={quoteattr(url)}/></Connect></Response>"


async def twilio(method, path, data=None):
    sid = os.environ["TWILIO_ACCOUNT_SID"]
    url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/{path}"
    auth = aiohttp.BasicAuth(sid, os.environ["TWILIO_AUTH_TOKEN"])
    async with aiohttp.ClientSession(auth=auth, timeout=aiohttp.ClientTimeout(total=20)) as http:
        async with http.request(method, url, data=data) as response:
            body = await response.json(content_type=None)
            if response.status >= 300:
                raise RuntimeError(body.get("message", f"Twilio error {response.status}"))
            return body


# ---------- phone audio (public) ----------


async def instructions(request):
    """Twilio fetches this when the call is answered."""
    token = request.match_info["token"]
    if token not in calls:
        raise web.HTTPNotFound()
    return web.Response(text=twiml(token), content_type="text/xml")


async def media(request):
    token = request.match_info["token"]
    state = calls.get(token)
    if not state or state["connected"]:
        raise web.HTTPNotFound()
    state["connected"] = True
    ws = web.WebSocketResponse()
    await ws.prepare(request)

    async for message in ws:
        event = json.loads(message.data)
        if event["event"] == "start":
            try:
                state["ws"] = ws
                await asyncio.wait_for(talk(ws, state, event["start"]["streamSid"]), MAX_CALL_SECONDS)
            except asyncio.TimeoutError:
                state["log"].append("[time limit reached]")
            except Exception as error:
                state["log"].append(f"[error] {type(error).__name__}: {error}")
            break
    state["status"] = "ended"
    await ws.close()  # ends <Connect>, which hangs up
    return ws


async def talk(ws, state, stream_sid):
    borrower = state["borrower"]
    client = agent.make_client(os.environ["GEMINI_API_KEY"])
    model = os.getenv("GEMINI_MODEL") or agent.DEFAULT_MODEL
    speaker = PhoneSpeaker(stream_sid)
    goodbye_played = asyncio.Event()

    async with client.aio.live.connect(model=model, config=agent.build_config(borrower, state["voice"])) as session:
        state["status"] = "talking"
        await session.send_realtime_input(text="The person has just picked up the phone. Greet them and begin.")

        async def from_phone():
            resample = None
            async for message in ws:
                event = json.loads(message.data)
                if event["event"] == "media":
                    pcm = audioop.ulaw2lin(base64.b64decode(event["media"]["payload"]), 2)
                    pcm, resample = audioop.ratecv(pcm, 2, 1, 8000, agent.IN_RATE, resample)
                    await session.send_realtime_input(
                        audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={agent.IN_RATE}")
                    )
                elif event["event"] == "mark":
                    goodbye_played.set()
                elif event["event"] == "stop":
                    return

        async def to_phone():
            while True:
                await ws.send_json(await speaker.outbox.get())

        async def converse():
            await agent.receive(session, speaker, borrower, log=state["log"].append)
            speaker.mark("goodbye")
            try:
                await asyncio.wait_for(goodbye_played.wait(), 20)
            except asyncio.TimeoutError:
                pass

        tasks = [asyncio.create_task(t()) for t in (from_phone, to_phone, converse)]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


# ---------- control page (this Mac only) ----------


def read_details(form):
    """Returns (borrower, voice) or raises ValueError."""
    fields = {k: " ".join(str(form.get(k, "")).split())[:80] for k in ("name", "loan", "emi_amount", "due_date")}
    if not all(fields.values()):
        raise ValueError("Fill in name, loan type, amount and due date.")
    language, voice = form.get("language"), form.get("voice")
    if language not in agent.LANGUAGES or voice not in agent.VOICES:
        raise ValueError("Choose a language and a voice.")
    return {**fields, "language": language}, voice


class BrowserSpeaker:
    def __init__(self):
        self.outbox = asyncio.Queue()

    def add(self, data):
        self.outbox.put_nowait(data)

    def clear(self):
        while not self.outbox.empty():
            self.outbox.get_nowait()
        self.outbox.put_nowait({"clear": True})


async def browser_talk(request):
    """Talk to the agent through this Mac's microphone, with no phone provider."""
    # WebSockets are not covered by CORS, so the page's own origin is required.
    if request.headers.get("Origin") != f"http://{request.host}":
        raise web.HTTPForbidden()
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    speaker = BrowserSpeaker()
    log = lambda line: speaker.outbox.put_nowait({"line": line})
    try:
        borrower, voice = read_details(await ws.receive_json(timeout=10))
        client = agent.make_client(os.environ["GEMINI_API_KEY"])
        model = os.getenv("GEMINI_MODEL") or agent.DEFAULT_MODEL
        async with client.aio.live.connect(model=model, config=agent.build_config(borrower, voice)) as session:
            await session.send_realtime_input(text="The person has just picked up the phone. Greet them and begin.")

            async def from_mic():
                async for message in ws:
                    if message.type == web.WSMsgType.BINARY:
                        await session.send_realtime_input(
                            audio=types.Blob(data=message.data, mime_type=f"audio/pcm;rate={agent.IN_RATE}"))

            async def to_page():
                while True:
                    item = await speaker.outbox.get()
                    if item is None:
                        return
                    await (ws.send_bytes(item) if isinstance(item, bytes) else ws.send_json(item))

            async def converse():
                await agent.receive(session, speaker, borrower, log=log)
                speaker.outbox.put_nowait(None)
                await asyncio.Event().wait()  # to_page finishes first

            tasks = [asyncio.create_task(t()) for t in (from_mic, to_page, converse)]
            try:
                done, _ = await asyncio.wait(tasks, timeout=MAX_CALL_SECONDS, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    except Exception as error:
        if not ws.closed:
            await ws.send_json({"line": f"[error] {error}"})
    await ws.close()
    return ws


@web.middleware
async def local_only(request, handler):
    # Blocks other websites from reaching the page through the browser.
    if request.host not in (f"127.0.0.1:{UI_PORT}", f"localhost:{UI_PORT}"):
        raise web.HTTPForbidden()
    if request.method == "POST" and request.content_type != "application/json":
        raise web.HTTPForbidden()
    return await handler(request)


async def page(request):
    return web.FileResponse(agent.HERE / "index.html")


async def settings(request):
    return web.json_response({"missing": missing_settings()})


def fail(message, status=400):
    return web.json_response({"error": message}, status=status)


async def start_call(request):
    form = await request.json()
    if missing_settings():
        return fail("Add these to the .env file and restart: " + ", ".join(missing_settings()))
    try:
        number = normalise_phone(form.get("phone"))
    except ValueError as error:
        return fail(str(error))
    try:
        borrower, voice = read_details(form)
    except ValueError as error:
        return fail(str(error))
    if not calling_allowed(number):
        return fail("Calls are allowed only 8 am to 7 pm India time. For your own phone, add it to TEST_NUMBERS in .env.")
    if any(c["status"] in ("dialling", "talking") for c in calls.values()):
        return fail("A call is already in progress.")

    token = secrets.token_urlsafe(24)
    state = {"status": "dialling", "connected": False, "log": [], "voice": voice,
             "borrower": borrower, "sid": None}
    calls[token] = state
    try:
        result = await twilio("POST", "Calls.json", {
            "To": number, "From": os.environ["TWILIO_FROM_NUMBER"],
            "Url": os.environ["PUBLIC_URL"].rstrip("/") + f"/twiml/{token}",
        })
    except Exception as error:
        del calls[token]
        return fail(f"Could not place the call: {error}", 502)
    state["sid"] = result["sid"]
    return web.json_response({"id": token})


async def call_status(request):
    state = calls.get(request.match_info["token"])
    if not state:
        raise web.HTTPNotFound()
    if state["status"] == "dialling" and state["sid"] and not state["connected"]:
        try:
            status = (await twilio("GET", f"Calls/{state['sid']}.json"))["status"]
            if status in ("busy", "no-answer", "failed", "canceled", "completed"):
                state["status"] = status
        except Exception:
            pass  # try again on the next poll
    return web.json_response({"status": state["status"], "log": state["log"]})


async def hang_up(request):
    state = calls.get(request.match_info["token"])
    if not state or not state["sid"]:
        raise web.HTTPNotFound()
    if state.get("ws"):
        await state["ws"].close()  # ends <Connect>, which hangs up
    else:
        try:
            await twilio("POST", f"Calls/{state['sid']}.json", {"Status": "completed"})
        except Exception as error:
            return fail(f"Could not hang up: {error}", 502)
    state["status"] = "ended"
    return web.json_response({})


def make_apps():
    ui = web.Application(middlewares=[local_only])
    ui.add_routes([web.get("/", page), web.get("/settings", settings), web.post("/call", start_call), web.get("/talk", browser_talk),
                   web.get("/call/{token}", call_status), web.post("/call/{token}/hangup", hang_up)])
    phone = web.Application()
    phone.add_routes([web.get("/media/{token}", media), web.route("*", "/twiml/{token}", instructions)])
    return ui, phone


async def main():
    load_dotenv(agent.HERE / ".env")
    for app, port in zip(make_apps(), (UI_PORT, MEDIA_PORT)):
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
    print(f"Open http://127.0.0.1:{UI_PORT}   (tunnel port {MEDIA_PORT} only)")
    if missing_settings():
        print("Still missing in .env:", ", ".join(missing_settings()))
    await asyncio.Event().wait()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
