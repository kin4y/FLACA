"""Optional "smart" click-to-segment with MobileSAM (ONNX, CPU only).

The user clicks on the object (positive) or the background (negative) and gets
a mask. It needs the optional onnxruntime package and two model files (about
45 MB, MIT/Apache-2.0) that are downloaded on first use into FLACA_MODELS_DIR
(default: models/) and checked against pinned SHA-256 hashes. Without
onnxruntime, or with FLACA_SMART=off, the feature is hidden; it is never
required for anything else.

    FLACA_SMART       "auto" (default: download on first use), "local" (only use
                      files that are already there), "off"
    FLACA_MODELS_DIR  where the model files live
"""
import hashlib
import logging
import os
import threading
import urllib.request

import cv2
import numpy as np

log = logging.getLogger("flaca.smart")

MODE = os.environ.get("FLACA_SMART", "auto").lower()
MODELS_DIR = os.environ.get("FLACA_MODELS_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

# Pinned to a commit of https://huggingface.co/Acly/MobileSAM (and each file to its SHA-256)
_BASE = "https://huggingface.co/Acly/MobileSAM/resolve/0d3b403339b4674a82493d5e97964dd78089ddc8/"
FILES = {
    "encoder": ("mobile_sam_image_encoder.onnx", 28157093,
                "580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749"),
    "decoder": ("sam_mask_decoder_single.onnx", 16501323,
                "93915fc7c993ab9d59ab8c9ccd3bce37f7509c81ab4150a74abd4d2abbd8570d"),
}
INPUT_SIDE = 1024

_lock = threading.Lock()
_state = {"downloading": False, "progress": 0.0, "error": None}
_sessions = {}


def runtime_available():
    if MODE == "off":
        return False
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _path(key):
    return os.path.join(MODELS_DIR, FILES[key][0])


def models_present():
    return all(os.path.exists(_path(k)) and os.path.getsize(_path(k)) == FILES[k][1] for k in FILES)


def status():
    """What the UI needs: should the feature be shown, is it ready, is it downloading."""
    avail = runtime_available() and (MODE == "auto" or models_present())
    with _lock:
        return {"available": avail, "ready": avail and models_present(), "downloading": _state["downloading"],
                "progress": round(_state["progress"], 3), "error": _state["error"],
                "size_mb": round(sum(f[1] for f in FILES.values()) / 1e6)}


def _ssl_context():
    """System certificates where possible (python.org builds on macOS have none configured)."""
    import ssl
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        pass
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _download_all():
    try:
        os.makedirs(MODELS_DIR, exist_ok=True)
        total = sum(f[1] for f in FILES.values())
        done = 0
        for key, (name, size, sha) in FILES.items():
            dest = _path(key)
            if os.path.exists(dest) and os.path.getsize(dest) == size:
                done += size
                continue
            tmp = dest + ".part"
            h = hashlib.sha256()
            with urllib.request.urlopen(_BASE + name, timeout=60, context=_ssl_context()) as r, open(tmp, "wb") as f:
                while True:
                    block = r.read(1 << 16)
                    if not block:
                        break
                    f.write(block)
                    h.update(block)
                    done += len(block)
                    with _lock:
                        _state["progress"] = min(0.999, done / total)
            if h.hexdigest() != sha:
                os.remove(tmp)
                raise RuntimeError(f"{name}: checksum mismatch")
            os.replace(tmp, dest)
        with _lock:
            _state["progress"] = 1.0
    except Exception as e:  # network down, disk full, ...
        log.warning("smart model download failed: %s", e)
        with _lock:
            _state["error"] = "The smart selection model could not be downloaded."
    finally:
        with _lock:
            _state["downloading"] = False


def start_download():
    """Starts the one-time model download in the background (no-op if present or running)."""
    if not runtime_available() or MODE != "auto" or models_present():
        return status()
    with _lock:
        if not _state["downloading"]:
            _state.update(downloading=True, progress=0.0, error=None)
            threading.Thread(target=_download_all, daemon=True, name="flaca-model-download").start()
    return status()


def _session(key):
    with _lock:
        if key not in _sessions:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
            _sessions[key] = ort.InferenceSession(_path(key), opts, providers=["CPUExecutionProvider"])
        return _sessions[key]


class SmartUnavailable(RuntimeError):
    pass


class SmartImage:
    """The encoder's embedding of one image, plus the click history."""

    def __init__(self, rgb):
        if not (runtime_available() and models_present()):
            raise SmartUnavailable("Smart selection is not available.")
        h, w = rgb.shape[:2]
        self.size = (w, h)
        self.scale = INPUT_SIDE / max(w, h)
        small = cv2.resize(rgb, (max(1, round(w * self.scale)), max(1, round(h * self.scale))),
                           interpolation=cv2.INTER_AREA)
        self.embedding = _session("encoder").run(None, {"input_image": small.astype(np.float32)})[0]
        self.low_res = None

    def reset(self):
        self.low_res = None

    def predict(self, points, keep_history=True):
        """points: [[x, y, 1 = object | 0 = background], ...] in this image's pixels.
        Returns (mask bool (h, w), predicted IoU)."""
        if not points:
            raise ValueError("Click on the object first.")
        coords = [[float(x) * self.scale, float(y) * self.scale] for x, y, _ in points] + [[0.0, 0.0]]
        labels = [float(lab) for _, _, lab in points] + [-1.0]
        prev = self.low_res if keep_history and self.low_res is not None else None
        w, h = self.size
        masks, iou, low = _session("decoder").run(None, {
            "image_embeddings": self.embedding,
            "point_coords": np.array([coords], np.float32),
            "point_labels": np.array([labels], np.float32),
            "mask_input": prev if prev is not None else np.zeros((1, 1, 256, 256), np.float32),
            "has_mask_input": np.array([1.0 if prev is not None else 0.0], np.float32),
            "orig_im_size": np.array([h, w], np.float32),
        })
        self.low_res = low
        return masks[0, 0] > 0, float(iou.ravel()[0])
