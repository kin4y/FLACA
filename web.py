"""Page rendering helpers: Jinja2 templates (autoescaped) and friendly error pages."""
import os

from fastapi import Request
from fastapi.templating import Jinja2Templates

import hosting
from flaca import __version__, git_hash, version_string

ROOT = os.path.dirname(os.path.abspath(__file__))
TEMPLATES = Jinja2Templates(directory=os.path.join(ROOT, "templates"))
TEMPLATES.env.globals.update(
    enable_mesh=hosting.ENABLE_MESH,
    max_upload_mb=int(hosting.MAX_UPLOAD_MB) if hosting.MAX_UPLOAD_MB > 0 else None,
    version=version_string(),
    asset_version=f"{__version__}-{git_hash()}",
)


def render(request: Request, name: str, status_code: int = 200, **ctx):
    return TEMPLATES.TemplateResponse(request, name, ctx, status_code=status_code)


def error_page(request: Request, title: str, message: str, status_code: int = 400, back_url: str = "/",
               back_label: str = "Back to the start"):
    return render(request, "error.html", status_code=status_code, title=title, message=message,
                  back_url=back_url, back_label=back_label)


def wants_json(request: Request) -> bool:
    accept = request.headers.get("accept", "")
    return request.url.path.startswith("/api/") or ("application/json" in accept and "text/html" not in accept)
