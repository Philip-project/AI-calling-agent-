"""Offline tests: no key, network or microphone needed. Run: .venv/bin/python test_agent.py"""

import asyncio
import unittest

from google.genai import types

import agent

BORROWER = {"name": "Test", "emi_amount": "Rs 1", "language": "te"}


class FakeSession:
    def __init__(self, turns):
        self.turns, self.replies = list(turns), []

    async def receive(self):
        for message in self.turns.pop(0) if self.turns else []:
            yield message

    async def send_tool_response(self, function_responses):
        self.replies += function_responses


def tool_message(name, args):
    return types.LiveServerMessage(
        tool_call=types.LiveServerToolCall(function_calls=[types.FunctionCall(id=name, name=name, args=args)])
    )


class AgentTests(unittest.TestCase):
    def test_config_builds_for_every_language_and_voice(self):
        for language in agent.LANGUAGES:
            for voice in agent.VOICES:
                config = agent.build_config({**BORROWER, "language": language}, voice)
                self.assertIn(agent.LANGUAGES[language], config.system_instruction)

    def test_model_choice_skips_translate(self):
        names = ["gemini-4-live-translate", "gemini-3.8-live", "gemini-4-live"]
        self.assertEqual(agent.pick_model(names), "gemini-4-live")
        self.assertIsNone(agent.pick_model(["gemini-4-live-translate"]))

    def test_tools_are_logged_and_end_call_stops(self):
        session = FakeSession([[tool_message("log_outcome", {"outcome": "callback"})], [tool_message("end_call", {})]])
        saved = []
        asyncio.run(agent.receive(session, agent.Speaker(), BORROWER, save=saved.append))
        self.assertEqual([r["action"] for r in saved], ["log_outcome"])
        self.assertEqual([r.name for r in session.replies], ["log_outcome", "end_call"])

    def test_interrupt_empties_playback_and_output_pads_silence(self):
        speaker = agent.Speaker()
        speaker.add(b"\x01\x02")
        out = bytearray(4)
        speaker.callback(out, 2, None, None)
        self.assertEqual(bytes(out), b"\x01\x02\x00\x00")
        speaker.add(b"\x01\x02")
        interrupted = types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True))
        asyncio.run(agent.receive(FakeSession([[interrupted]]), speaker, BORROWER))
        self.assertEqual(len(speaker.buffer), 0)


if __name__ == "__main__":
    unittest.main()
