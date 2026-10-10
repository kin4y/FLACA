"""One in-memory session store for every tool.

A session is a dict of tool data plus metadata (id, kind, created, last access,
files on disk to delete with it). The store keeps at most `max_per_kind`
sessions per tool, drops the least recently used ones first, and expires
sessions that were not touched for `max_age_sec`. hosting.cleanup_loop calls
cleanup() periodically.
"""
import os
import threading
import time
import uuid
from collections import OrderedDict


class SessionExpired(KeyError):
    """The session id is unknown or the session was cleaned up."""


class Session(dict):
    def __init__(self, sid, kind, **data):
        super().__init__(**data)
        self.id = sid
        self.kind = kind
        self.created = self.touched = time.time()
        self.files = []
        self.lock = threading.RLock()  # serializes work on one session

    def add_file(self, path):
        if path not in self.files:
            self.files.append(path)
        return path

    def delete_files(self, keep=()):
        """Deletes the session's files, except those in `keep` (still used by another session)."""
        for p in self.files:
            if p in keep:
                continue
            try:
                os.remove(p)
            except OSError:
                pass
        self.files = []


class SessionStore:
    def __init__(self, max_per_kind=20, max_age_sec=3600):
        self.max_per_kind = max_per_kind
        self.max_age_sec = max_age_sec
        self._items = OrderedDict()  # least recently used first
        self._lock = threading.RLock()

    def new(self, kind, sid=None, **data):
        s = Session(sid or uuid.uuid4().hex, kind, **data)
        with self._lock:
            self._items[s.id] = s
            self._enforce_limit(kind)
        return s

    def get(self, sid, kind=None):
        """The session (marked as used), or None if unknown/expired/of another kind."""
        if not sid or not isinstance(sid, str):
            return None
        with self._lock:
            s = self._items.get(sid)
            if s is None or (kind and s.kind != kind):
                return None
            if time.time() - s.touched > self.max_age_sec:
                self._drop(sid)
                return None
            s.touched = time.time()
            self._items.move_to_end(sid)
            return s

    def require(self, sid, kind=None):
        s = self.get(sid, kind)
        if s is None:
            raise SessionExpired(sid)
        return s

    def drop(self, sid):
        with self._lock:
            self._drop(sid)

    def _drop(self, sid):
        s = self._items.pop(sid, None)
        if s is not None:
            s.delete_files(keep=self._files())

    def _files(self):
        return {p for s in self._items.values() for p in s.files}

    def files(self):
        """Paths of every file that belongs to a live session."""
        with self._lock:
            return self._files()

    def _enforce_limit(self, kind):
        same = [sid for sid, s in self._items.items() if s.kind == kind]
        for sid in same[:max(0, len(same) - self.max_per_kind)]:
            self._drop(sid)

    def cleanup(self, now=None):
        now = now or time.time()
        with self._lock:
            for sid in [sid for sid, s in self._items.items() if now - s.touched > self.max_age_sec]:
                self._drop(sid)
            for kind in {s.kind for s in self._items.values()}:
                self._enforce_limit(kind)

    def __len__(self):
        return len(self._items)

    def __contains__(self, sid):
        return sid in self._items

    def kinds(self):
        with self._lock:
            out = {}
            for s in self._items.values():
                out[s.kind] = out.get(s.kind, 0) + 1
            return out
