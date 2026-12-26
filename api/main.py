"""The backend API of StyleMatch. Start it from the project root:

    .venv\\Scripts\\python -m api.main

Then open http://127.0.0.1:8000 for the web interface, or http://127.0.0.1:8000/docs to try the API.
If another program already uses port 8000, add for example: --port 8001
"""
import argparse
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated
from urllib.parse import quote, unquote

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.formparsers import MultiPartParser

from api.methods import CATALOGUE, METHODS, match_strength, start_resnet
from api.photo import MAX_BYTES, read_photo
from stylematch import person, pipeline
from stylematch.data import load_image, photo_file
from stylematch.surf_lines import surf_lines

ROTATIONS = (0, 90, 180, 270)
MAX_REQUEST = MAX_BYTES + 100_000  # the photo plus the other form fields
MultiPartParser.spool_max_size = MAX_REQUEST  # keep uploads in memory: by default they go to a temporary file


@asynccontextmanager
async def load_everything(app):
    """Runs once at startup, so the first search is as fast as the others."""
    gallery, _ = pipeline.load_catalogue(CATALOGUE)
    pipeline.load_model(), pipeline.load_garment_model(), person.load_detector()
    start_resnet()
    app.state.photos = {r["path"] for r in gallery["records"]}
    app.state.records = {r["path"]: r for r in gallery["records"]}
    app.state.items = len({r["item_id"] for r in gallery["records"]})
    yield


app = FastAPI(title="StyleMatch API", lifespan=load_everything)


@app.middleware("http")
async def refuse_large_requests(request: Request, call_next):
    """Refuse a too large upload by its announced size, before reading it."""
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isdigit():
            return JSONResponse({"detail": "The request must state its size (Content-Length)."}, 411)
        if int(size) > MAX_REQUEST:
            return JSONResponse({"detail": "The file is larger than 10 MB."}, 413)
    return await call_next(request)


# Added last, so it is the outer layer and error answers also reach a local front end.
app.add_middleware(CORSMiddleware, allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.exception_handler(RequestValidationError)
async def explain_bad_input(request, error):
    """One readable sentence instead of FastAPI's nested list."""
    text = "; ".join(f"{e['loc'][-1]}: {e['msg']}" for e in error.errors())
    return JSONResponse({"detail": text}, 422)


@app.get("/health")
def health():
    return {"status": "ok", "catalogue": {"items": app.state.items, "photos": len(app.state.photos)},
            "methods": [name for name, function in METHODS.items() if function]}


Coordinate = Annotated[float | None, Form(allow_inf_nan=False, description="Pixels of the photo after rotation")]


def read_input(file, rotate, box):
    """Check the fields that /search and /matches share. Returns the upright photo and the box, None without a box."""
    if rotate not in ROTATIONS:
        raise HTTPException(422, "rotate must be 0, 90, 180 or 270.")
    if box == (None,) * 4:
        box = None
    elif None in box:
        raise HTTPException(422, "A box needs all four values: x1, y1, x2, y2.")
    image = read_photo(file.file.read(), rotate)
    if box:
        try:
            pipeline.clean_box(box, image)
        except ValueError:
            raise HTTPException(422, "The box is empty, outside the photo, or smaller than 8 pixels.")
    return image, box


@app.post("/search")
def search(file: Annotated[UploadFile, File(description="JPEG, PNG or WebP, at most 10 MB")],
           x1: Coordinate = None, y1: Coordinate = None, x2: Coordinate = None, y2: Coordinate = None,
           rotate: Annotated[int, Form(description="Turn the photo clockwise: 0, 90, 180 or 270")] = 0,
           k: Annotated[int, Form(ge=1, le=50, description="Number of items")] = 10,
           method: Annotated[str, Form(description="classical, or resnet if /health lists it")] = "classical"):
    if method not in METHODS:
        raise HTTPException(422, f"method must be one of: {', '.join(METHODS)}.")
    if METHODS[method] is None:
        raise HTTPException(501, f"The method '{method}' is not available yet.")
    image, box = read_input(file, rotate, (x1, y1, x2, y2))

    start = time.perf_counter()
    try:
        found = METHODS[method](image, box, k)
    except Exception:
        logging.exception("search failed")  # the details go to the server window, never to the user
        raise HTTPException(500, "The search failed because of an internal error.")
    return {
        "method": method,
        "image": {"width": image.shape[1], "height": image.shape[0]},
        "crop": "manual" if box else "automatic",
        "box": dict(zip(("x1", "y1", "x2", "y2"), found["box"])),
        "route": found["route"],
        "garment_type": found["garment_type"],
        "search_seconds": round(time.perf_counter() - start, 3),
        "results": [{"rank": rank, "item_id": r["item_id"], "category": r["category"], "score": r["score"],
                     "inliers": r["inliers"], "match_strength": match_strength(r["inliers"]),
                     "photo_url": "/photos/" + quote(r["photo"])} for rank, r in enumerate(found["results"], 1)],
    }


@app.post("/matches")
def matches(file: Annotated[UploadFile, File(description="The same photo as for /search")],
            photo: Annotated[str, Form(description="photo_url of one result")],
            x1: Coordinate = None, y1: Coordinate = None, x2: Coordinate = None, y2: Coordinate = None,
            rotate: Annotated[int, Form(description="Turn the photo clockwise: 0, 90, 180 or 270")] = 0):
    """The points that SURF matches between the user's garment and one result. The ranking does not use them."""
    record = app.state.records.get(unquote(photo).removeprefix("/photos/"))
    if record is None:
        raise HTTPException(404, "There is no such catalogue photo.")
    image, box = read_input(file, rotate, (x1, y1, x2, y2))
    if box is None:
        raise HTTPException(422, "A box is needed: send the box of the /search answer.")
    try:
        result = load_image({"path": photo_file(record["path"])})  # the catalogue photos are in two folders
        found = surf_lines(image, box, result, record["box"])
    except Exception:
        logging.exception("matching failed")
        raise HTTPException(500, "The matching failed because of an internal error.")
    sides = ("x1", "y1", "x2", "y2")
    return {"query_crop": dict(zip(sides, found["crop_a"])), "photo_crop": dict(zip(sides, found["crop_b"])),
            "matches": found["matches"], "inliers": found["inliers"], "lines": found["lines"]}


@app.get("/photos/{path:path}")
def photo(path: str):
    """A catalogue photo. Only paths on the list of catalogue photos are served, so no other file can be reached."""
    if path not in app.state.photos:
        raise HTTPException(404, "There is no such catalogue photo.")
    return FileResponse(photo_file(path))


# The web interface (folder web/). Last, because "/" would otherwise catch the addresses above.
app.mount("/", StaticFiles(directory=pipeline.ROOT / "web", html=True), name="web")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the StyleMatch API and web interface.")
    parser.add_argument("--port", type=int, default=8000, help="default: 8000")
    uvicorn.run(app, host="127.0.0.1", port=parser.parse_args().port)
