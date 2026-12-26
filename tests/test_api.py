"""The API: every endpoint, every error, and real-photo problems (EXIF, 4000 px).

Run with the project environment:  .venv\\Scripts\\python -m pytest tests -q
"""
from io import BytesIO

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from PIL import Image

from api import main
from api.methods import CATALOGUE, METHODS, match_strength
from api.photo import MAX_BYTES, read_photo
from stylematch import pipeline
from stylematch.data import SUBSET, load_image, load_metadata

pytestmark = pytest.mark.skipif(not (SUBSET.exists() and (pipeline.STORE / f"{CATALOGUE}.joblib").exists()),
                                reason="needs data/ and the demo catalogue (README.md, section 5)")


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


@pytest.fixture(scope="module")
def record():
    return load_metadata("val_gallery")[0]


def encode(image, kind="PNG", **options):
    buffer = BytesIO()
    (image if isinstance(image, Image.Image) else Image.fromarray(image)).save(buffer, kind, **options)
    return buffer.getvalue()


def post(client, data, **fields):
    return client.post("/search", files={"file": ("photo.bin", data)}, data=fields)


def corners(box):
    return dict(zip(("x1", "y1", "x2", "y2"), box))


@pytest.fixture(scope="module")
def small():
    """A valid file for the error tests, which must fail before any search."""
    return encode(np.full((100, 80, 3), 200, np.uint8))


# ---------- answers ----------

def test_health(client):
    answer = client.get("/health").json()
    assert answer["status"] == "ok" and answer["methods"][0] == "classical"
    assert answer["catalogue"]["photos"] >= answer["catalogue"]["items"] > 3000


def test_manual_box_finds_the_photo_itself(client, record):
    answer = post(client, encode(load_image(record)), k=3, **corners(record["box"])).json()
    assert answer["crop"] == "manual" and answer["route"] == "manual box"
    assert tuple(answer["box"].values()) == record["box"]
    assert answer["image"] == {"width": 256, "height": 256} and answer["search_seconds"] > 0
    best = answer["results"][0]
    assert best["item_id"] == record["item_id"] and best["category"] == record["category"]
    assert best["match_strength"] == "strong" and [r["rank"] for r in answer["results"]] == [1, 2, 3]


def test_automatic_crop_and_photo_urls(client, record):
    answer = post(client, encode(load_image(record), "JPEG")).json()
    assert answer["crop"] == "automatic" and answer["route"] in ("plain background", "person", "no person")
    assert isinstance(answer["garment_type"], str) and len({r["item_id"] for r in answer["results"]}) == 10
    for r in answer["results"]:
        photo = client.get(r["photo_url"])
        assert photo.status_code == 200 and photo.headers["content-type"] == "image/jpeg"


@pytest.mark.parametrize("kind", ["JPEG", "PNG", "WEBP"])
def test_all_formats(client, record, kind):
    assert post(client, encode(load_image(record), kind), k=1).status_code == 200


def test_rotate_repairs_a_turned_photo(client, record):
    image = load_image(record)
    upright = post(client, encode(image), k=5, **corners(record["box"])).json()
    turned = encode(np.ascontiguousarray(np.rot90(image)))  # a quarter turn anticlockwise
    repaired = post(client, turned, k=5, rotate=90, **corners(record["box"])).json()
    assert repaired["results"] == upright["results"]


def test_exif_orientation_is_applied(client, record):
    image = load_image(record)
    exif = Image.Exif()
    exif[0x0112] = 6  # "turn me 90 degrees clockwise", what a phone held upright writes
    data = encode(np.ascontiguousarray(np.rot90(image)), exif=exif)
    assert np.array_equal(read_photo(data, 0), image)
    upright = post(client, encode(image), k=5, **corners(record["box"])).json()
    assert post(client, data, k=5, **corners(record["box"])).json()["results"] == upright["results"]


def test_a_4000_pixel_photo(client, record):
    scale = 4000 / 256
    large = Image.fromarray(load_image(record)).resize((4000, 4000), Image.Resampling.BICUBIC)
    data = encode(large, "JPEG", quality=85)
    manual = post(client, data, **corners([v * scale for v in record["box"]])).json()
    automatic = post(client, data).json()
    assert manual["results"][0]["item_id"] == record["item_id"]
    assert automatic["image"] == {"width": 4000, "height": 4000}
    assert automatic["box"]["x2"] - automatic["box"]["x1"] == pytest.approx(2000, abs=20)  # half the width
    assert max(manual["search_seconds"], automatic["search_seconds"]) < 10


def test_transparent_parts_become_white():
    assert (read_photo(encode(Image.new("RGBA", (50, 50), (0, 0, 0, 0))), 0) == 255).all()


def test_grey_photo_and_odd_boxes_do_not_crash(client):
    assert post(client, encode(np.random.default_rng(0).integers(0, 255, (320, 40), np.uint8)), k=1).status_code == 200
    wide = np.random.default_rng(0).integers(0, 255, (400, 4000, 3), np.uint8)
    assert post(client, encode(wide), k=1, x1=0, y1=0, x2=4000, y2=8).status_code == 200


@pytest.mark.parametrize("inliers, word", [(None, "none"), (0, "none"), (4, "weak"), (7, "weak"), (8, "medium"), (14, "medium"), (15, "strong")])
def test_match_strength(inliers, word):
    assert match_strength(inliers) == word


# ---------- errors ----------

def check(response, status, text):
    assert response.status_code == status
    assert list(response.json()) == ["detail"] and text in response.json()["detail"]
    assert "Traceback" not in response.text


@pytest.mark.parametrize("data, text", [(b"this is not a photo", "not a readable"), (b"", "empty")])
def test_not_an_image(client, data, text):
    check(post(client, data), 415, text)


def test_other_image_formats_and_damaged_files(client, record):
    check(post(client, encode(load_image(record), "GIF")), 415, "not a readable")
    check(post(client, encode(load_image(record))[:5000]), 415, "damaged")


def test_missing_file(client):
    check(client.post("/search", data={"k": 5}), 422, "file")


def test_file_too_large(client):
    check(post(client, b"x" * (MAX_BYTES + 1)), 413, "10 MB")        # just over: refused after reading
    check(post(client, b"x" * (MAX_BYTES + 200_000)), 413, "10 MB")  # refused before reading


def test_upload_without_a_size(client):
    check(client.post("/search", content=iter([b"abc"])), 411, "Content-Length")


@pytest.mark.parametrize("size", [(8000, 7000), (20000, 20000)])
def test_too_many_pixels(client, size):
    check(post(client, encode(Image.new("1", size))), 413, "pixels")


@pytest.mark.parametrize("size", [(20, 100), (4000, 100)])
def test_too_small_or_narrow(client, size):
    check(post(client, encode(Image.new("RGB", size))), 422, "too small or too narrow")


@pytest.mark.parametrize("box", [(50, 50, 50, 90), (60, 20, 20, 80), (500, 500, 600, 600), (10, 10, 14, 90)])
def test_empty_or_outside_box(client, small, box):
    check(post(client, small, **corners(box)), 422, "box")


def test_incomplete_or_wrong_box(client, small):
    check(post(client, small, x1=1, y1=2), 422, "all four")
    check(post(client, small, x1="abc", y1=0, x2=50, y2=50), 422, "x1")
    check(post(client, small, x1="nan", y1=0, x2=50, y2=50), 422, "x1")


@pytest.mark.parametrize("field, value", [("k", 0), ("k", 51), ("k", "many"), ("rotate", 45), ("rotate", "left"), ("method", "magic")])
def test_bad_parameters(client, small, field, value):
    check(post(client, small, **{field: value}), 422, field)


def test_resnet_without_a_model(client, small, monkeypatch):
    monkeypatch.setitem(METHODS, "resnet", None)
    check(post(client, small, method="resnet"), 501, "not available yet")


def test_internal_error_shows_no_details(client, small, monkeypatch):
    def broken(image, box, k):
        raise RuntimeError("secret detail")
    monkeypatch.setitem(METHODS, "classical", broken)
    answer = post(client, small)
    check(answer, 500, "internal error")
    assert "secret" not in answer.text


@pytest.mark.parametrize("path", ["nothing.jpg", "../CLAUDE.md", "..%2F..%2FCLAUDE.md", "%2e%2e/%2e%2e/CLAUDE.md", "..%5C..%5CCLAUDE.md",
                                  "C:/Windows/win.ini", "metadata.csv", "img/../../../CLAUDE.md"])
def test_no_other_file_can_be_reached(client, path):
    assert client.get(f"/photos/{path}").status_code == 404


def test_validation_query_photos_are_not_served(client):
    assert not {r["path"] for r in load_metadata("val_query")} & main.app.state.photos


# ---------- matching points (SURF) ----------

def post_matches(client, data, photo, **fields):
    return client.post("/matches", files={"file": ("photo.bin", data)}, data={"photo": photo, **fields})


def test_matches_of_a_photo_with_itself(client, record):
    answer = post_matches(client, encode(load_image(record)), "/photos/" + record["path"], **corners(record["box"])).json()
    assert answer["query_crop"] == answer["photo_crop"] and answer["matches"] > 100
    assert answer["inliers"] > 0.95 * answer["matches"] and 0 < len(answer["lines"]) <= 80
    same = [abs(xa - xb) <= 1 and abs(ya - yb) <= 1 for xa, ya, xb, yb, good in answer["lines"] if good]
    assert np.mean(same) > 0.95  # every point meets itself


def test_matches_stay_in_place_in_a_large_photo(client, record):
    """The search shrinks a large crop. The lines must still be in pixels of the large photo."""
    big = Image.fromarray(load_image(record)).resize((1024, 1024), Image.BICUBIC)
    box = corners([4 * v for v in record["box"]])
    answer = post_matches(client, encode(big), "/photos/" + record["path"], **box).json()
    inliers = np.array([line[:4] for line in answer["lines"] if line[4]])
    assert len(inliers) >= 20
    assert np.median(np.abs(inliers[:, :2] / 4 - inliers[:, 2:])) < 2


def test_matches_reads_both_photo_folders(client, record):
    """The catalogue has photos from data/subset and from data/raw/inshop ("img/...")."""
    other = next(r for p, r in main.app.state.records.items() if p.startswith("img/"))
    answer = post_matches(client, encode(load_image(record)), "/photos/" + other["path"], **corners(record["box"]))
    assert answer.status_code == 200 and answer.json()["matches"] >= answer.json()["inliers"]


def test_matches_refuses_bad_input(client, record, small):
    photo, box = "/photos/" + record["path"], dict(x1=5, y1=5, x2=70, y2=90)
    assert post_matches(client, small, "/photos/../README.md", **box).status_code == 404
    assert post_matches(client, small, photo).status_code == 422
    assert post_matches(client, small, photo, x1=5).status_code == 422
    assert post_matches(client, small, photo, **box, rotate=45).status_code == 422
    assert post_matches(client, b"no image", photo, **box).status_code == 415
    plain = post_matches(client, small, photo, **box).json()  # one grey area: no points, but no error
    assert plain["matches"] == 0 and plain["inliers"] == 0 and plain["lines"] == []


def test_web_interface_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "StyleMatch" in page.text
    for file in ("app.js", "style.css"):
        assert client.get(f"/{file}").status_code == 200


def test_cors_allows_only_a_local_front_end(client):
    def allowed(origin):
        return client.get("/health", headers={"Origin": origin}).headers.get("access-control-allow-origin")
    assert allowed("http://localhost:5173") == "http://localhost:5173"
    assert allowed("http://127.0.0.1:5500") == "http://127.0.0.1:5500"
    assert allowed("https://example.com") is None and allowed("http://localhost.example.com") is None
