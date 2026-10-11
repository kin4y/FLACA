"""Settings for running FLACA as a hosted web app (e.g. on Hugging Face Spaces).

Everything here is driven by environment variables, so local use is unchanged:
  FLACA_TOKENS        comma-separated access tokens; unset = no access control
  FLACA_ENABLE_MESH   "0" hides the 3D mesh tool (default "1")
  FLACA_MAX_AGE_MIN   minutes before uploads/results/sessions are cleaned up (default 60)
  FLACA_MAX_SESSIONS  max in-memory sessions per tool before the oldest are dropped (default 20)
  FLACA_MAX_PARALLEL  how many CPU-heavy requests (analyses, PDFs, ...) run at the same time (default 2)
  FLACA_MAX_UPLOAD_MB largest accepted upload in MB; bigger ones are rejected before they are read (default 40)
"""
import asyncio
import os
import secrets
import threading
import time
from contextlib import contextmanager

from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware

from flaca.sessions import SessionStore

TOKENS = {t.strip() for t in os.environ.get("FLACA_TOKENS", "").split(",") if t.strip()}
ENABLE_MESH = os.environ.get("FLACA_ENABLE_MESH", "1") != "0"
MAX_AGE_SEC = int(os.environ.get("FLACA_MAX_AGE_MIN", "60")) * 60
MAX_SESSIONS = int(os.environ.get("FLACA_MAX_SESSIONS", "20"))
MAX_PARALLEL = max(1, int(os.environ.get("FLACA_MAX_PARALLEL", "2")))
MAX_UPLOAD_MB = float(os.environ.get("FLACA_MAX_UPLOAD_MB", "40"))

COOKIE_NAME = "flaca_token"

# One session store for every tool (color analysis, annotator, ...)
SESSIONS = SessionStore(max_per_kind=MAX_SESSIONS, max_age_sec=MAX_AGE_SEC)

# CPU-heavy endpoints are plain `def` functions (FastAPI runs them in its threadpool)
# and wrap their work in cpu_slot(), so at most MAX_PARALLEL of them compute at once
# while the event loop stays free for page loads and other requests.
_CPU = threading.BoundedSemaphore(MAX_PARALLEL)


@contextmanager
def cpu_slot():
    with _CPU:
        yield

DENIED_PAGE = """
<!doctype html><html><head><meta charset="utf-8"><title>FLACA - Access required</title></head>
<body style="font-family:system-ui;max-width:420px;margin:15vh auto;text-align:center;color:#333">
  <h2>🔒 Access required</h2>
  <p>FLACA is invite-only. Enter the access token you received.</p>
  <form method="get" action="/">
    <input name="token" placeholder="Access token" autofocus
           style="padding:.6rem;width:100%;box-sizing:border-box;border:1px solid #ccc;border-radius:6px">
    <button style="margin-top:.8rem;padding:.6rem 1.4rem;border:0;border-radius:6px;background:#3498db;color:#fff">Enter</button>
  </form>
</body></html>
"""


def _valid(token):
    return bool(token) and any(secrets.compare_digest(token, t) for t in TOKENS)


class TokenMiddleware(BaseHTTPMiddleware):
    """Lets a request through if it carries a valid token as ?token=... or cookie."""

    async def dispatch(self, request: Request, call_next):
        if not TOKENS:
            return await call_next(request)

        query_token = request.query_params.get("token")
        if _valid(query_token):
            # Store the token in a cookie and strip it from the URL
            resp = RedirectResponse(str(request.url.remove_query_params("token")), status_code=303)
            resp.set_cookie(COOKIE_NAME, query_token, max_age=60 * 60 * 24 * 90,
                            httponly=True, samesite="lax", secure=request.url.scheme == "https")
            return resp

        if _valid(request.cookies.get(COOKIE_NAME)):
            return await call_next(request)

        if request.url.path.startswith(("/api/", "/annotator/")):
            from fastapi.responses import JSONResponse
            return JSONResponse({"error": "unauthorized", "message": "Access required: please open FLACA with "
                                 "the link (and access token) you received."}, status_code=401)
        return HTMLResponse(DENIED_PAGE, status_code=401)


TOO_LARGE_PAGE = """
<!doctype html><html><head><meta charset="utf-8"><title>FLACA - File too large</title></head>
<body style="font-family:system-ui;max-width:460px;margin:15vh auto;text-align:center;color:#333">
  <h2>File too large</h2>
  <p>FLACA accepts files up to {mb} MB. Please use a smaller image (for example, export it as JPG).</p>
  <p><a href="/">Back to FLACA</a></p>
</body></html>
"""


class UploadLimitMiddleware:
    """Rejects request bodies over FLACA_MAX_UPLOAD_MB before they are read (by Content-Length)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or MAX_UPLOAD_MB <= 0:
            return await self.app(scope, receive, send)
        limit = int(MAX_UPLOAD_MB * 1024 * 1024) + 256 * 1024  # room for the multipart form overhead
        headers = dict(scope.get("headers") or [])
        try:
            length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            length = 0
        if length > limit:
            from starlette.responses import JSONResponse
            accept = headers.get(b"accept", b"").decode("latin-1")
            msg = f"This file is larger than {MAX_UPLOAD_MB:g} MB. Please use a smaller image."
            if scope["path"].startswith("/api/") or "application/json" in accept or scope["path"].startswith("/annotator/"):
                resp = JSONResponse({"error": "too_large", "message": msg}, status_code=413)
            else:
                resp = HTMLResponse(TOO_LARGE_PAGE.format(mb=f"{MAX_UPLOAD_MB:g}"), status_code=413)
            return await resp(scope, receive, send)
        return await self.app(scope, receive, send)


def _trim(store: dict):
    """Drops the oldest entries (dicts keep insertion order) beyond MAX_SESSIONS."""
    for key in list(store)[:max(0, len(store) - MAX_SESSIONS)]:
        store.pop(key, None)


def cleanup_once(stores=()):
    from config import STATIC_DIR, TEMP_DIR
    for store in stores:
        if isinstance(store, SessionStore):
            store.cleanup()
        else:
            _trim(store)
    # Old files go, unless a session that is still in use needs them (its own expiry deletes them)
    in_use = {os.path.abspath(p) for store in stores if isinstance(store, SessionStore) for p in store.files()}
    cutoff = time.time() - MAX_AGE_SEC
    for d in (STATIC_DIR, TEMP_DIR):
        for name in os.listdir(d):
            path = os.path.join(d, name)
            try:
                if os.path.isfile(path) and os.path.getmtime(path) < cutoff and os.path.abspath(path) not in in_use:
                    os.remove(path)
            except OSError:
                pass


async def cleanup_loop(stores=(), interval_sec=600):
    while True:
        cleanup_once(stores)
        await asyncio.sleep(interval_sec)


def register_heif():
    """Lets PIL open iPhone HEIC/HEIF photos if pillow-heif is installed."""
    from flaca.io import register_heif as _register
    _register()
