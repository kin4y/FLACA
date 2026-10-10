import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
import uvicorn

from config import STATIC_DIR, TEMP_DIR
from flaca.sessions import SessionExpired
import hosting
import web

# Import the routers
from routers import polygon, color, mesh_3d, annotator, uploads

hosting.register_heif()

# FLACA's own log (errors with tracebacks go here, users only see friendly messages)
_log = logging.getLogger("flaca")
if not _log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    _log.addHandler(_handler)
    _log.setLevel(logging.INFO)

@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(hosting.cleanup_loop(stores=(hosting.SESSIONS,)))
    yield
    task.cancel()

app = FastAPI(title="Archaeological Image Analysis Suite", lifespan=lifespan)
app.add_middleware(hosting.TokenMiddleware)
app.add_middleware(hosting.UploadLimitMiddleware)


@app.exception_handler(SessionExpired)
async def session_expired(request: Request, exc: SessionExpired):
    return JSONResponse({"error": "session_expired",
                         "message": "This session has expired. Please upload the image again."}, status_code=410)


@app.exception_handler(uploads.UploadProblem)
async def upload_problem(request: Request, exc):
    return JSONResponse({"error": "bad_request", "message": exc.message}, status_code=exc.status)


@app.exception_handler(annotator.AnnotatorError)
async def annotator_error(request: Request, exc):
    return JSONResponse({"error": "bad_request", "message": exc.message}, status_code=exc.status)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    fields = sorted({str(e["loc"][-1]) for e in exc.errors() if e.get("loc")})
    return JSONResponse({"error": "bad_request", "message": "Some values are missing or invalid: " + ", ".join(fields)},
                        status_code=400)

# Mount Static Directories
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app.mount("/static", StaticFiles(directory=ASSETS_DIR), name="static")
app.mount("/static_results", StaticFiles(directory=STATIC_DIR), name="static_results")
app.mount("/temp_uploads", StaticFiles(directory=TEMP_DIR), name="temp_uploads")

# Include Routers
app.include_router(uploads.router)
app.include_router(polygon.router)
app.include_router(color.router)
if hosting.ENABLE_MESH:
    app.include_router(mesh_3d.router)
app.include_router(annotator.router)


@app.get("/annotate")
async def annotate_alias():
    return RedirectResponse("/annotator", status_code=303)


@app.get("/mesh")
async def mesh_alias():
    return RedirectResponse("/mesh_upload", status_code=303)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return web.render(request, "home.html", active="home")


if __name__ == "__main__":
    print("🏺 Starting Archaeological Image Analysis Suite...")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)