"""Byte Me AI backend (chat + real user accounts)
python server.py run it by going to the folder where the file is located and type in cmd

    gotta do pip install truststore certifi in command prompt

.env settings (all optional except GEMINI_API_KEY):
    GEMINI_API_KEY=...
    GOOGLE_CLIENT_ID=...      (defaults to the one in ByteMe.html)
    APP_URL=https://your-site.com   (used inside password reset emails)
    SMTP_HOST / SMTP_PORT / SMTP_USER / SMTP_PASS / SMTP_FROM   (to really send reset emails)
    DB_PATH=...               (where the accounts database is stored)
    COOKIE_SECURE=1           (set when the site runs on https)
    TRUST_PROXY=1             (set when behind a proxy such as Render)
"""

import hashlib
import hmac
import json
import os
import re
import secrets
import smtplib
import sqlite3
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from email.message import EmailMessage
from http.cookies import SimpleCookie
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

GOOGLE_CLIENT_ID = os.environ.get(
    "GOOGLE_CLIENT_ID",
    "749815535933-k7gqo6c5ospjl3ppccvcd61su197ml1d.apps.googleusercontent.com",
)
APP_URL = (os.environ.get("APP_URL") or f"http://localhost:{PORT}").rstrip("/")
DB_PATH = os.environ.get("DB_PATH") or str(Path(__file__).with_name("byteme.db"))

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

class ApiError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status



class HttpError(Exception):
    """An error we want to send back to the browser with a specific status."""
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


# =====================================================================
#                              ACCOUNTS
# =====================================================================
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
SESSION_COOKIE = "byteme_session"
REMEMBER_SECS = 30 * 24 * 3600   # "Keep me signed in" ticked
SHORT_SECS = 24 * 3600           # not ticked (cookie also dies when the browser closes)
RESET_SECS = 3600                # reset links work for 1 hour


@contextmanager
def database():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with database() as c:
        c.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                pass_hash TEXT,              -- empty for people who only use Google
                created REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS resets (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires REAL NOT NULL
            );
        """)


# ---------- passwords: never stored as text, only as a salted scrypt hash ----------
def hash_password(password):
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${digest.hex()}"


def check_password(password, stored):
    try:
        _, salt, digest = stored.split("$")
        new = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt), n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(new, bytes.fromhex(digest))
    except Exception:
        return False


DUMMY_HASH = hash_password("not-a-real-password")  # keeps timing the same for unknown emails


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------- simple rate limit (stops password guessing) ----------
_hits = {}
_hits_lock = threading.Lock()


def rate_limit(key, limit, window):
    now = time.time()
    with _hits_lock:
        recent = [t for t in _hits.get(key, []) if now - t < window]
        if len(recent) >= limit:
            _hits[key] = recent
            raise HttpError("Too many attempts. Please wait a few minutes and try again.", 429)
        recent.append(now)
        _hits[key] = recent


def clear_limit(key):
    with _hits_lock:
        _hits.pop(key, None)


# ---------- validation ----------
def clean_name(value):
    name = " ".join(str(value or "").split())
    if not name:
        raise HttpError("Enter your full name.")
    if len(name) > 80:
        raise HttpError("Name is too long (max 80 characters).")
    return name


def clean_email(value):
    email = str(value or "").strip().lower()
    if not EMAIL_RE.match(email) or len(email) > 254:
        raise HttpError("Enter a valid email address.")
    return email


def clean_password(value):
    password = str(value or "")
    if len(password) < 8:
        raise HttpError("Password must be at least 8 characters.")
    if len(password) > 128:
        raise HttpError("Password is too long (max 128 characters).")
    return password


def public_user(row):
    return {"name": row["name"], "email": row["email"]}


# ---------- sessions ----------
def create_session(user_id, remember):
    token = secrets.token_urlsafe(32)
    ttl = REMEMBER_SECS if remember else SHORT_SECS
    with database() as c:
        c.execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))
        c.execute(
            "INSERT INTO sessions (token_hash, user_id, expires) VALUES (?, ?, ?)",
            (sha(token), user_id, time.time() + ttl),
        )
    return token, (REMEMBER_SECS if remember else None)  # None = cookie lasts until browser closes


def user_for_token(token):
    with database() as c:
        return c.execute(
            """SELECT users.* FROM sessions JOIN users ON users.id = sessions.user_id
               WHERE sessions.token_hash = ? AND sessions.expires > ?""",
            (sha(token), time.time()),
        ).fetchone()


# ---------- Google sign-in: the server checks the token, never trust the browser ----------
def verify_google_token(credential):
    if not credential or not isinstance(credential, str):
        raise HttpError("Google sign-in failed. Please try again.", 401)
    url = "https://oauth2.googleapis.com/tokeninfo?id_token=" + urllib.parse.quote(credential)
    try:
        with urllib.request.urlopen(url, timeout=15, context=SSL_CONTEXT) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError:
        raise HttpError("Google sign-in failed. Please try again.", 401)
    except Exception:
        raise HttpError("Could not reach Google. Check your internet connection.", 502)
    try:
        expired = int(info.get("exp", 0)) < time.time()
    except (TypeError, ValueError):
        expired = True
    if (
        info.get("aud") != GOOGLE_CLIENT_ID
        or info.get("iss") not in ("accounts.google.com", "https://accounts.google.com")
        or str(info.get("email_verified")).lower() != "true"
        or not info.get("email")
        or expired
    ):
        raise HttpError("Google sign-in failed. Please try again.", 401)
    return info


# ---------- password reset email ----------
def send_reset_email(to_email, link):
    host = os.environ.get("SMTP_HOST")
    if not host:
        # no email server set up yet: print the link so you can test it yourself
        print("\n--- PASSWORD RESET (SMTP not configured, so no email was sent) ---")
        print("For:", to_email)
        print("Link:", link)
        print("-------------------------------------------------------------------\n")
        return
    try:
        port = int(os.environ.get("SMTP_PORT", 587))
        user = os.environ.get("SMTP_USER")
        msg = EmailMessage()
        msg["Subject"] = "Reset your Byte Me AI password"
        msg["From"] = os.environ.get("SMTP_FROM") or user
        msg["To"] = to_email
        msg.set_content(
            "Hi,\n\nSomeone asked to reset the password for your Byte Me AI account.\n"
            f"Open this link within 1 hour to choose a new password:\n\n{link}\n\n"
            "If this wasn't you, you can ignore this email.\n"
        )
        if port == 465:
            server = smtplib.SMTP_SSL(host, port, context=SSL_CONTEXT, timeout=20)
        else:
            server = smtplib.SMTP(host, port, timeout=20)
            server.starttls(context=SSL_CONTEXT)
        with server:
            if user:
                server.login(user, os.environ.get("SMTP_PASS", ""))
            server.send_message(msg)
    except Exception as err:
        print("Could not send reset email:", err)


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
    # ---------- helpers ----------
    def _send(self, status, body=None, cookie=None):
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_header("Content-Length", "0")
            self.end_headers()

    def _ip(self):
        if os.environ.get("TRUST_PROXY"):
            forwarded = self.headers.get("X-Forwarded-For", "")
            if forwarded:
                return forwarded.split(",")[0].strip()
        return self.client_address[0]

    def _https(self):
        return bool(os.environ.get("COOKIE_SECURE")) or self.headers.get("X-Forwarded-Proto") == "https"

    def _session_cookie(self, token, max_age=None):
        parts = [f"{SESSION_COOKIE}={token}", "Path=/", "HttpOnly", "SameSite=Lax"]
        if max_age is not None:
            parts.append(f"Max-Age={max_age}")
        if self._https():
            parts.append("Secure")
        return "; ".join(parts)

    def _token(self):
        auth = self.headers.get("Authorization") or ""
        if auth.startswith("Bearer ") and len(auth) > 10:
            return auth[7:].strip()
        raw = self.headers.get("Cookie")
        if not raw:
            return None
        try:
            jar = SimpleCookie()
            jar.load(raw)
        except Exception:
            return None
        morsel = jar.get(SESSION_COOKIE)
        return morsel.value if morsel else None

    def _user(self):
        token = self._token()
        return user_for_token(token) if token else None

    def _need_user(self):
        user = self._user()
        if not user:
            token = self._token()
            with database() as c:
                n_sessions = c.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
                n_users = c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            print(
                "401 on", self.path,
                "| token sent:", "yes" if token else "NO (no cookie / no Authorization header)",
                "| sessions in db:", n_sessions,
                "| users in db:", n_users,
                "| db file:", DB_PATH,
            )
            raise HttpError("Please sign in first.", 401)
        return user

    def _read_json(self, limit):
        length = int(self.headers.get("Content-Length") or 0)
        if length > limit:
            raise HttpError("Attachments are too large (max about 14 MB per message).", 413)
        if length <= 0:
            raise HttpError("Empty request", 400)
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except ValueError:
            raise HttpError("Invalid JSON", 400)
        if not isinstance(data, dict):
            raise HttpError("Invalid request", 400)
        return data

    def _start_session(self, user_row, remember):
        token, max_age = create_session(user_row["id"], remember)
        self._send(200, {"user": public_user(user_row), "token": token}, self._session_cookie(token, max_age))

    # ---------- routes ----------
    def do_OPTIONS(self):
        self._send(204)

    def do_POST(self):
        routes = {
            "/api/chat": self.api_chat,
            "/api/register": self.api_register,
            "/api/login": self.api_login,
            "/api/google": self.api_google,
            "/api/logout": self.api_logout,
            "/api/forgot": self.api_forgot,
            "/api/reset": self.api_reset,
            "/api/profile": self.api_profile,
        }
        route = routes.get(self.path.split("?")[0])
        if not route:
            return self._send(404, {"error": "Not found"})
        try:
            limit = MAX_BODY if route == self.api_chat else 64 * 1024
            route(self._read_json(limit))
        except HttpError as err:
            self._send(err.status, {"error": str(err)})
        except ApiError as err:  # problems talking to Gemini
            self._send(500, {"error": str(err)})
        except Exception as err:  # anything unexpected
            print("Unexpected error:", err)
            self._send(500, {"error": "Something went wrong on the server."})

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/me":
            user = self._user()
            if not user:
                return self._send(401, {"error": "Not signed in"})
            return self._send(200, {"user": public_user(user)})
        # only these files are public, so your .env and database can never be downloaded
        files = {"/": "ByteMe.html", "/ByteMe.html": "ByteMe.html", "/ByteMe.css": "ByteMe.css"}
        name = files.get(path)
        if not name:
            return self._send(404)
        data = Path(__file__).with_name(name).read_bytes()
        kind = "text/css" if name.endswith(".css") else "text/html"
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    # ---------- account endpoints ----------
    def api_register(self, data):
        rate_limit(("register", self._ip()), 10, 3600)
        name = clean_name(data.get("name"))
        email = clean_email(data.get("email"))
        password = clean_password(data.get("password"))
        try:
            with database() as c:
                c.execute(
                    "INSERT INTO users (name, email, pass_hash, created) VALUES (?, ?, ?, ?)",
                    (name, email, hash_password(password), time.time()),
                )
        except sqlite3.IntegrityError:
            raise HttpError("An account with this email already exists. Please sign in.", 409)
        self._send(201, {"ok": True})

    def api_login(self, data):
        email = clean_email(data.get("email"))
        password = str(data.get("password") or "")
        key = ("login", self._ip(), email)
        rate_limit(key, 10, 600)
        with database() as c:
            user = c.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if not user:
            check_password(password, DUMMY_HASH)
            raise HttpError("Incorrect email or password.", 401)
        if not user["pass_hash"]:
            raise HttpError(
                "This account uses Google sign-in. Use \"Continue with Google\", "
                "or choose \"Forgot Password?\" to add a password.", 401)
        if not check_password(password, user["pass_hash"]):
            raise HttpError("Incorrect email or password.", 401)
        clear_limit(key)
        self._start_session(user, bool(data.get("remember")))

    def api_google(self, data):
        rate_limit(("google", self._ip()), 20, 600)
        info = verify_google_token(data.get("credential"))
        email = info["email"].strip().lower()
        with database() as c:
            user = c.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
            if not user:
                name = " ".join(str(info.get("name") or email.split("@")[0]).split())[:80]
                c.execute(
                    "INSERT INTO users (name, email, pass_hash, created) VALUES (?, ?, NULL, ?)",
                    (name, email, time.time()),
                )
                user = c.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        self._start_session(user, bool(data.get("remember")))

    def api_logout(self, data):
        token = self._token()
        if token:
            with database() as c:
                c.execute("DELETE FROM sessions WHERE token_hash = ?", (sha(token),))
        self._send(200, {"ok": True}, self._session_cookie("", 0))

    def api_forgot(self, data):
        rate_limit(("forgot", self._ip()), 5, 900)
        email = clean_email(data.get("email"))
        with database() as c:
            user = c.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
            token = None
            if user:
                token = secrets.token_urlsafe(32)
                c.execute("DELETE FROM resets WHERE user_id = ? OR expires < ?", (user["id"], time.time()))
                c.execute(
                    "INSERT INTO resets (token_hash, user_id, expires) VALUES (?, ?, ?)",
                    (sha(token), user["id"], time.time() + RESET_SECS),
                )
        if token:
            send_reset_email(email, f"{APP_URL}/?reset={token}")
        # same answer whether or not the account exists, so nobody can probe for emails
        self._send(200, {"ok": True})

    def api_reset(self, data):
        rate_limit(("reset", self._ip()), 10, 900)
        token = str(data.get("token") or "")
        password = clean_password(data.get("password"))
        with database() as c:
            row = c.execute(
                "SELECT user_id FROM resets WHERE token_hash = ? AND expires > ?",
                (sha(token), time.time()),
            ).fetchone()
            if not row:
                raise HttpError("This reset link is invalid or has expired. Please request a new one.", 400)
            c.execute("UPDATE users SET pass_hash = ? WHERE id = ?", (hash_password(password), row["user_id"]))
            c.execute("DELETE FROM resets WHERE user_id = ?", (row["user_id"],))
            c.execute("DELETE FROM sessions WHERE user_id = ?", (row["user_id"],))  # sign out everywhere
        self._send(200, {"ok": True})

    def api_profile(self, data):
        user = self._need_user()
        name = clean_name(data.get("name"))
        email = clean_email(data.get("email"))
        new_password = data.get("password")
        try:
            with database() as c:
                c.execute("UPDATE users SET name = ?, email = ? WHERE id = ?", (name, email, user["id"]))
                if new_password:
                    c.execute(
                        "UPDATE users SET pass_hash = ? WHERE id = ?",
                        (hash_password(clean_password(new_password)), user["id"]),
                    )
                    # a password change signs out every other device
                    c.execute(
                        "DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
                        (user["id"], sha(self._token())),
                    )
                updated = c.execute("SELECT * FROM users WHERE id = ?", (user["id"],)).fetchone()
        except sqlite3.IntegrityError:
            raise HttpError("Another account already uses this email.", 409)
        self._send(200, {"user": public_user(updated)})

    # ---------- chat (only for signed-in users) ----------
    def api_chat(self, data):
        user = self._need_user()
        rate_limit(("chat", user["id"]), 30, 60)
        messages = data.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HttpError("No messages", 400)
        reply = ask_with_fallback(messages, data.get("language"), data.get("mode"))
        self._send(200, {"reply": reply})


if __name__ == "__main__":
    init_db()
    if not os.environ.get("SMTP_HOST"):
        print("Note: SMTP_HOST is not set, so password reset links will be printed here instead of emailed.")
    if not API_KEY:
        print("Warning: GEMINI_API_KEY not found. Add it to a .env file next to server.py.")
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"Server running on http://localhost:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")