"""Offline tests for the phone server. Run: .venv/bin/python -m unittest -v"""

import asyncio
import audioop
import base64
import datetime
import os
import unittest
from unittest import mock

from aiohttp.test_utils import TestClient, TestServer

import server


class ServerTests(unittest.IsolatedAsyncioTestCase):
    def test_phone_numbers(self):
        self.assertEqual(server.normalise_phone("98765 43210"), "+919876543210")
        self.assertEqual(server.normalise_phone("+1 (415) 555-0100"), "+14155550100")
        for bad in ("12345", "", "abc", "09876543210"):
            with self.assertRaises(ValueError):
                server.normalise_phone(bad)

    def test_calling_hours(self):
        at = lambda hour: datetime.datetime(2026, 12, 18, hour, 0, tzinfo=server.IST)
        with mock.patch.dict(os.environ, {"TEST_NUMBERS": ""}):
            self.assertFalse(server.calling_allowed("+919876543210", at(7)))
            self.assertTrue(server.calling_allowed("+919876543210", at(8)))
            self.assertFalse(server.calling_allowed("+919876543210", at(19)))
        with mock.patch.dict(os.environ, {"TEST_NUMBERS": "9876543210"}):
            self.assertTrue(server.calling_allowed("+919876543210", at(23)))

    async def test_phone_audio_and_interrupt(self):
        speaker = server.PhoneSpeaker("S1")
        speaker.add(b"\x00\x00" * 2400)  # 0.1 s at 24 kHz
        message = speaker.outbox.get_nowait()
        self.assertAlmostEqual(len(base64.b64decode(message["media"]["payload"])), 800, delta=2)
        speaker.add(b"\x00\x00" * 2400)
        speaker.clear()
        self.assertEqual(speaker.outbox.get_nowait()["event"], "clear")
        self.assertTrue(speaker.outbox.empty())

    async def test_page_is_protected_and_call_is_placed(self):
        env = {name: "x" for name in server.REQUIRED}
        env.update(PUBLIC_URL="https://example.test", TEST_NUMBERS="+919876543210")
        ui, phone = server.make_apps()
        form = {"phone": "9876543210", "name": "A", "loan": "l", "emi_amount": "1", "due_date": "d",
                "language": "te", "voice": "female"}
        placed = mock.AsyncMock(return_value={"sid": "CA1"})
        server.calls.clear()
        with mock.patch.dict(os.environ, env), mock.patch.object(server, "twilio", placed):
            async with TestClient(TestServer(ui)) as client:
                self.assertEqual((await client.post("/call", json=form)).status, 403)  # wrong Host
                other = {"Host": f"127.0.0.1:{server.UI_PORT}", "Origin": "http://evil.test"}
                self.assertEqual((await client.get("/talk", headers=other)).status, 403)
                host = {"Host": f"127.0.0.1:{server.UI_PORT}"}
                self.assertEqual((await client.post("/call", data="x", headers=host)).status, 403)
                response = await client.post("/call", json=form, headers=host)
                self.assertEqual(response.status, 200)
                sent = placed.call_args.args[2]
                self.assertEqual(sent["To"], "+919876543210")
                self.assertIn("https://example.test/twiml/", sent["Url"])
                self.assertNotIn("Twiml", sent)
                self.assertEqual((await client.post("/call", json=form, headers=host)).status, 400)  # busy
            async with TestClient(TestServer(phone)) as client:
                self.assertEqual((await client.get("/media/wrong")).status, 404)
                self.assertEqual((await client.get("/")).status, 404)
                token = sent["Url"].rsplit("/", 1)[1]
                answer = await client.post(f"/twiml/{token}")
                self.assertIn(f"wss://example.test/media/{token}", await answer.text())
                self.assertEqual((await client.post("/twiml/wrong")).status, 404)
        server.calls.clear()


if __name__ == "__main__":
    unittest.main()
