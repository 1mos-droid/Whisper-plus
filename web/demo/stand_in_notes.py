"""A stand-in for Groq, for recording the demo without an API key.

It speaks the OpenAI chat API and answers every request with the same
notes, written by hand for the demo meeting (make_meeting.sh). Only the
times are read from the transcript it is sent, so they point at the real
moments. The notes in the demo are therefore NOT written by a model: with
a Groq key the app writes them with gpt-oss-120b instead.

    python stand_in_notes.py 8765
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


def at(lines, *words):
    for t, text in lines:
        low = text.lower()
        if any(w in low for w in words):
            return t
    return ""


def notes(transcript: str) -> dict:
    lines = re.findall(r"\[(\d+:\d\d)\] (?:[^:\]\n]+: )?(.+)", transcript)
    return {
        "title": "Next quarter's budget",
        "overview": "The team went through next quarter's budget. Marketing's launch spend was agreed, "
                    "and Kofi will send the revised sheet on Friday. Hiring a second designer is left for next week.",
        "topics": [
            {"title": "Budget", "summary": "What next quarter needs, starting with the launch.", "at": at(lines, "budget for next")},
            {"title": "Launch spend", "summary": "Marketing's request for the February launch.", "at": at(lines, "marketing", "launch")},
            {"title": "Hiring", "summary": "Whether to hire a second designer before March.", "at": at(lines, "designer")},
        ],
        "decisions": [
            {"text": "Marketing gets 15,000 cedis for the February launch", "at": at(lines, "that works")},
            {"text": "The designer hire is decided at next week's meeting", "at": at(lines, "decide")},
        ],
        "actions": [
            {"task": "Send the revised budget sheet after finance checks it", "owner": "Kofi", "due": "Friday morning",
             "at": at(lines, "friday")},
        ],
        "key_points": [
            {"text": "The product launch is in February", "at": at(lines, "february")},
            {"text": "Finance checks the sheet before it goes out", "at": at(lines, "finance")},
        ],
        "questions": [
            {"text": "Do we hire a second designer before March?", "at": at(lines, "designer")},
        ],
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # /models
        self.reply({"data": [{"id": "stand-in"}]})

    def do_POST(self):  # /chat/completions
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = req["messages"][-1]["content"]
        content = {"ok": True} if "Reply with exactly" in user else notes(user)
        self.reply({"choices": [{"message": {"role": "assistant", "content": json.dumps(content)}}]})


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8765), Handler).serve_forever()
