"""Byte Me AI backend
python server.py run it by going to the folder where the file is located and type in cmd

    gotta do pip install truststore certifi in command prompt
"""

import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


# ---------- read the .env file (replaces "node --env-file=.env") ----------
def load_env():
    path = Path(__file__).with_name(".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        # real environment variables win over the file
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()


# ---------- SSL: fixes CERTIFICATE_VERIFY_FAILED on Windows ----------
def make_ssl_context():
    # 1st choice: the Windows certificate store (works with antivirus/proxy certs)
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        pass
    # 2nd choice: certifi's bundle of trusted certificates
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    # last resort: Python's default
    return ssl.create_default_context()


SSL_CONTEXT = make_ssl_context()

API_KEY = os.environ.get("GEMINI_API_KEY")
PORT = int(os.environ.get("PORT", 3000))  # hosts like Render set PORT for you

# it will use the model in order, if gemini3.6 is busy then it'll use gemini3.5
MODELS = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]

SYSTEM = (
    "You are ByteMe, a friendly assistant for writing, planning, talking, learning "
    "and translation, give clear, simple answers in detailed text without markdown "
    "systems, you short answers instead of long answers. personality: playful, "
    "Helpful ."
)

# what the website's mode cards tell the AI to focus on
MODE_HINTS = {
    "writing": "The user is in Writing & Editing mode: help improve drafts, rewrite text and find the right words.",
    "planning": "The user is in Planning & Ideas mode: help organize tasks, plan projects and brainstorm.",
    "learning": "The user is in Learning Assistant mode: explain concepts clearly with guided, simple explanations.",
    "translation": "The user is in Translation mode: translate naturally and keep the meaning and tone.",
}

MAX_BODY = 30 * 1024 * 1024  # photos/videos arrive as base64 text, so keep a limit

# allowed attachment types (photo, video, pdf and plain text)
OK_MIME = re.compile(r"^(image/|video/|text/plain$|text/html$|application/pdf$)")

CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
}


class ApiError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


# Settings > Response language
def build_system(language, mode):
    if language == "id":
        lang = "Always reply in Indonesian (Bahasa Indonesia), even if the user writes in another language."
    elif language == "en":
        lang = "Always reply in English, even if the user writes in another language."
    else:
        lang = "Reply in the same language the user writes in."
    return " ".join(p for p in (SYSTEM, MODE_HINTS.get(mode, ""), lang) if p)


def to_parts(message):
    parts = []
    # Gemini likes the files first, then the text
    for a in message.get("attachments") or []:
        if a and a.get("data") and OK_MIME.match(a.get("mime") or ""):
            parts.append({"inlineData": {"mimeType": a["mime"], "data": a["data"]}})
    parts.append({"text": message.get("text") or "Please look at the attached file."})
    return parts


def ask_gemini(model, messages, language, mode):
    payload = {
        "systemInstruction": {"parts": [{"text": build_system(language, mode)}]},
        "contents": [
            {
                "role": "user" if m.get("role") == "user" else "model",
                "parts": to_parts(m),
            }
            for m in messages
        ],
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": API_KEY or ""},
        method="POST",
    )
    try:
        # context=SSL_CONTEXT is the certificate fix
        with urllib.request.urlopen(req, timeout=120, context=SSL_CONTEXT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode("utf-8")).get("error", {}).get("message")
        except Exception:
            msg = None
        raise ApiError(msg or "API error", e.code)
    except urllib.error.URLError as e:
        raise ApiError(f"Could not reach Gemini: {e.reason}")

    candidates = data.get("candidates") or [{}]
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts) or "(no reply)"


def ask_with_fallback(messages, language, mode):
    if not API_KEY:
        raise ApiError("GEMINI_API_KEY is missing. Add it to your .env file.")
    last_error = None
    for model in MODELS:
        for attempt in range(2):
            try:
                print("Trying", model)
                return ask_gemini(model, messages, language, mode)
            except ApiError as err:
                last_error = err
                print(model, "failed:", err.status, err)
                # busy or rate limited: wait a moment and retry once
                if err.status in (429, 500, 503) and attempt == 0:
                    time.sleep(1.5)
                    continue
                break  # go to the next model
    raise last_error


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body=None):
        self.send_response(status)
        for k, v in CORS.items():
            self.send_header(k, v)
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_header("Content-Length", "0")
            self.end_headers()

    def do_OPTIONS(self):
        self._send(204)

    def do_POST(self):
        if self.path != "/api/chat":
            return self._send(404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise ApiError("Attachments are too large (max about 14 MB per message).", 413)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ApiError("No messages", 400)
            reply = ask_with_fallback(messages, body.get("language"), body.get("mode"))
            self._send(200, {"reply": reply})
        except json.JSONDecodeError:
            self._send(400, {"error": "Invalid JSON"})
        except ApiError as err:
            status = err.status if err.status in (400, 413) else 500
            self._send(status, {"error": str(err)})
        except Exception as err:  # anything unexpected
            print("Unexpected error:", err)
            self._send(500, {"error": str(err)})

    def do_GET(self):
        # only these files are public, so your .env can never be downloaded
        files = {"/": "ByteMe.html", "/ByteMe.html": "ByteMe.html", "/ByteMe.css": "ByteMe.css"}
        name = files.get(self.path.split("?")[0])
        if not name:
            return self._send(404)
        data = Path(__file__).with_name(name).read_bytes()
        kind = "text/css" if name.endswith(".css") else "text/html"
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    if not API_KEY:
        print("Warning: GEMINI_API_KEY not found. Add it to a .env file next to server.py.")
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"Server running on http://localhost:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")