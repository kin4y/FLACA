"""FLACA: measures colors on photos of archaeological objects.

The package holds the engine; the web app (app.py, routers/) only parses
requests and calls into it.
"""
import os
import subprocess
from functools import lru_cache

__version__ = "2.0.0"


@lru_cache(maxsize=1)
def git_hash():
    """Short commit hash of the running code ("unknown" outside a git checkout).

    Docker images have no .git folder; set FLACA_GIT_HASH at build time instead.
    """
    env = os.environ.get("FLACA_GIT_HASH")
    if env:
        return env
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                             text=True, timeout=2)
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def version_string():
    return f"FLACA {__version__} ({git_hash()})"


def bench_stages(path, k=5, timer=None, full_res=False):
    """Used by bench.py: runs the default analysis pipeline with timed stages."""
    from .pipeline import bench_pipeline
    return bench_pipeline(path, k=k, timer=timer, full_res=full_res)
