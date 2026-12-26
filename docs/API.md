# StyleMatch API

The API runs on your own computer only (`127.0.0.1`). It needs the `data/` and `models/` folders.

## Start the server

Install the project once: README.md, section 5. All commands run in the project folder.

Every time:

```
.venv\Scripts\python -m api.main
```

Wait for `Uvicorn running on http://127.0.0.1:8000`. Stop it with Ctrl+C.
If port 8000 is already in use, add `--port 8001` and use that number in every address below.
If the catalogue file is missing: `python -u scripts/stage5b_catalogue.py build` (about 6 minutes, 932 MB; it needs the stage 4 and 5 files in `models/`).

**Try it without a front end:** open http://127.0.0.1:8000/docs, open `POST /search`, click "Try it out", choose a file, click "Execute". That page loads its design from the internet, so it needs a connection; the API itself does not.

The web interface in `web/` is served by the API itself at http://127.0.0.1:8000. Any other front end must be opened from a local web server (`http://localhost:...` or `http://127.0.0.1:...`, any port). A page opened by double-click (`file://`) is refused by the browser's CORS rules.

## GET /health

```json
{"status": "ok", "catalogue": {"items": 3945, "photos": 8484}, "methods": ["classical", "resnet"]}
```

`methods` lists what can be used now. `resnet` is missing until its model, its catalogue and PyTorch are there (README.md, section 15).

## POST /search

Send a form (`multipart/form-data`):

| Field | Required | Meaning |
|---|---|---|
| `file` | yes | JPEG, PNG or WebP, at most 10 MB and 50 million pixels |
| `x1`, `y1`, `x2`, `y2` | no | the garment box: all four or none. Without it the crop is automatic |
| `rotate` | no | turn the photo clockwise: 0 (default), 90, 180, 270 |
| `k` | no | number of items, 1 to 50 (default 10) |
| `method` | no | `classical` (default) or `resnet`, if `/health` lists it |

**The box is in pixels of the photo after rotation**, not of the smaller picture on the screen. The server applies the phone's EXIF orientation first, then `rotate`. Browsers also apply EXIF, so `naturalWidth` and `naturalHeight` of an `<img>` fit when `rotate` is 0. For 90 and 270 swap them.

```js
const form = new FormData();
form.append("file", fileInput.files[0]);
form.append("rotate", 90);
const scale = photoWidthAfterRotation / shownWidth;   // screen pixels -> photo pixels
form.append("x1", box.x1 * scale);                    // the same for y1, x2, y2
// ...
const response = await fetch("http://127.0.0.1:8000/search", { method: "POST", body: form });
const answer = await response.json();
if (!response.ok) showError(answer.detail);
```

Do not set the `Content-Type` header yourself; the browser does it.

Answer (real example, `outputs/stage5b/manual_box.json`, shortened to one item):

```json
{
  "method": "classical",
  "image": {"width": 256, "height": 256},
  "crop": "manual",
  "box": {"x1": 85, "y1": 1, "x2": 164, "y2": 236},
  "route": "manual box",
  "garment_type": "Pants",
  "search_seconds": 0.067,
  "results": [
    {
      "rank": 1,
      "item_id": "id_00001435",
      "category": "Pants",
      "score": 2.1707,
      "inliers": 0,
      "match_strength": "none",
      "photo_url": "/photos/val_gallery/WOMEN/Pants/id_00001435/02_1_front.jpg"
    }
  ]
}
```

- `image`: size after EXIF and rotation. `box`: the box that was used, in the same pixels; draw it on the photo.
- `crop`: `automatic` or `manual`. `route`: `plain background`, `person`, `no person` or `manual box`.
- `garment_type`: a guess, for information only (accuracy 0.55 on validation). It filters nothing.
- `score`: **not a percentage**, and it can be negative. Higher is better within one search. Do not show it as "% similar".
- `inliers`: points that agree on one rotation, scale and shift. `null`: this photo was not checked. With `resnet` it is always `null`, and `score` is the cosine similarity (-1 to 1).
- `match_strength`: `strong` (15 or more inliers), `medium` (8 to 14), `weak` (4 to 7), `none`. **`none` does not mean wrong**: most correct photos have no inliers, above all plain clothes. **`strong` is not a proof either**: among the results of 200 validation queries, 12 of 19 `strong` and 25 of 50 `medium` ones were the correct item. The matched points can lie on the same person's tattoos. So write "strong visual match", never "same item", and show nothing for `weak` and `none`.
- Each item appears once, with its best photo.

## POST /matches

The points that SURF matches between the user's garment and one result (README.md, section 14.1). Only for drawing: the ranking does not use them. It takes about two seconds.

Send `file`, `rotate`, the four box values (here required: use `box` of the `/search` answer) and `photo`, the `photo_url` of the result. Answer, with shortened lines:

```json
{
  "query_crop": {"x1": 64, "y1": 38, "x2": 192, "y2": 218},
  "photo_crop": {"x1": 58, "y1": 55, "x2": 197, "y2": 253},
  "matches": 328,
  "inliers": 49,
  "lines": [[108.5, 97.5, 87.0, 226.5, false], [104.0, 150.0, 99.5, 150.0, true]]
}
```

- `query_crop`, `photo_crop`: the parts that were compared, in pixels of each whole photo. Very thin boxes are widened, as in the search.
- `matches`: pairs left after the ratio test. `inliers`: how many of them agree on one rotation, size and position.
- `lines`: at most 80 matches, chosen at random: x and y in the user's photo after rotation, x and y in the catalogue photo, inlier or not.
- A different garment can have inliers too. Do not present them as a proof.

## GET /photos/{path}

The catalogue photo. Put the server address before `photo_url`: `http://127.0.0.1:8000` + `photo_url`. Only photos of the catalogue are served. Do not publish them: the dataset is for non-commercial research and education.

## Errors

Every error is JSON with one sentence: `{"detail": "rotate must be 0, 90, 180 or 270."}`

| Status | When |
|---|---|
| 404 | no such catalogue photo |
| 411 | the request does not state its size (browsers always do) |
| 413 | file larger than 10 MB, or more than 50 million pixels |
| 415 | empty file, not a readable JPEG/PNG/WebP, or a damaged image |
| 422 | no file; box incomplete, empty, outside the photo or under 8 pixels; `k` not 1 to 50; wrong `rotate` or `method`; photo under 32 pixels on a side or more than 10 times longer than wide |
| 500 | internal error; the details are only in the server window |
| 501 | `method=resnet`, but its model is not there |

A box that is partly outside the photo is cut to the photo. Check the 10 MB limit in the front end too, so the user gets the message before uploading. iPhone HEIC photos are not accepted.

## Recommendations for the front end

1. **Make selecting the garment an obvious step, not a hidden option.** On validation, Recall@1 is 0.751 with a box around the garment and 0.560 with the automatic crop. For example: upload, then show the automatic box and ask "Is this the garment?", with handles to move it.
2. **Offer a rotate button** (90 degrees clockwise per click). The search does not recognise turned photos: at 90 degrees Recall@1 falls from 0.775 to 0.275. Turn the preview with the same angle that you send, and clear the box when the photo is turned.
3. Show the photo with the used box next to the results, so the user sees what was searched.
4. The validation query photos in `data/subset/val_query/` are not in the catalogue, but other photos of the same items are. Use them for demonstrations.
