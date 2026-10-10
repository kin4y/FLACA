"""Page rendering helpers: Jinja2 templates (autoescaped) and friendly error pages."""
import os

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse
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

# Paths whose callers are scripts, not people: errors there are answered with JSON
JSON_PREFIXES = ("/api/", "/annotator/")


def render(request: Request, name: str, status_code: int = 200, **ctx):
    return TEMPLATES.TemplateResponse(request, name, ctx, status_code=status_code)


def error_page(request: Request, title: str, message: str, status_code: int = 400, back_url: str = "/",
               back_label: str = "Back to the start", show_tools: bool = False):
    return render(request, "error.html", status_code=status_code, title=title, message=message,
                  back_url=back_url, back_label=back_label, show_tools=show_tools)


def wants_json(request: Request) -> bool:
    accept = request.headers.get("accept", "")
    return request.url.path.startswith(JSON_PREFIXES) or ("application/json" in accept and "text/html" not in accept)


# Plain HTML for when even the template cannot be rendered
_FALLBACK = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>FLACA - {title}</title></head>
<body style="font-family:system-ui;max-width:460px;margin:15vh auto;text-align:center;color:#333">
<h1 style="font-size:1.4rem">{title}</h1><p>{message}</p><p><a href="/">Back to FLACA</a></p></body></html>"""


def friendly_error(request: Request, status_code: int, code: str, title: str, message: str, show_tools=False):
    """The same problem as a JSON answer (API callers) or as an error page (people)."""
    if wants_json(request):
        return JSONResponse({"error": code, "message": message}, status_code=status_code)
    try:
        return error_page(request, title, message, status_code, show_tools=show_tools)
    except Exception:  # a broken template must not hide the original problem
        import html
        return HTMLResponse(_FALLBACK.format(title=html.escape(title), message=html.escape(message)),
                            status_code=status_code)
