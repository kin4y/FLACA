"""Small thread-safe LRU caches and content digests."""
import hashlib
import json
import threading
from collections import OrderedDict

import numpy as np


class LRU:
    def __init__(self, maxsize):
        self.maxsize = maxsize
        self._d = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key not in self._d:
                return None
            self._d.move_to_end(key)
            return self._d[key]

    def put(self, key, value):
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)
        return value

    def clear(self):
        with self._lock:
            self._d.clear()

    def __len__(self):
        return len(self._d)


def file_digest(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def bytes_digest(data):
    return hashlib.sha256(data).hexdigest()


def array_digest(arr):
    if arr is None:
        return None
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(a.view(np.uint8) if a.dtype != bool else np.packbits(a))
    return h.hexdigest()


def params_key(d):
    return json.dumps(d, sort_keys=True, default=str)
