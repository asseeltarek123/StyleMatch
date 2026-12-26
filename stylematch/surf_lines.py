"""The lines of "Show matching points" in the web interface: SURF between the user's garment and one result (Member 7).

Only a picture for one pair of photos. It does not change the search or the ranking.
"""
import json

import numpy as np

from stylematch.crop import widen_box
from stylematch.matching import match_crops
from stylematch.pipeline import ROOT, clean_box, fit_query, load_model, load_settings
from stylematch.surf import surf

SETTINGS = ROOT / "results" / "surf" / "settings.json"  # chosen on the tuning items by scripts/surf_compare.py
LINES = 80  # more lines would hide the garments


def points_in_photo(photo, box, settings):
    """SURF points of the garment in pixels of the whole photo, their descriptors, and the crop that was used."""
    x1, y1, x2, y2 = widen_box(box, photo.shape[1])  # the same crop as in the search
    crop = photo[y1:y2, x1:x2]
    small = fit_query(crop, settings["query_limit"], settings["query_side"])
    points, descriptors = surf(small, load_model()["enlarge"], settings["surf"]["threshold"])
    shrunk = [crop.shape[1] / small.shape[1], crop.shape[0] / small.shape[0]]
    return points[:, :2], points[:, :2] * shrunk + [x1, y1], descriptors, (x1, y1, x2, y2)


def surf_lines(photo_a, box_a, photo_b, box_b):
    """Match two garments with SURF.

    Returns both crops, the number of matches and of inliers, and at most LINES matches as
    (x in A, y in A, x in B, y in B, inlier or not), chosen at random so that the picture is honest.
    """
    settings = {**load_settings(), "surf": json.loads(SETTINGS.read_text())["SURF"]}
    small_a, full_a, descriptors_a, crop_a = points_in_photo(photo_a, clean_box(box_a, photo_a), settings)
    small_b, full_b, descriptors_b, crop_b = points_in_photo(photo_b, clean_box(box_b, photo_b), settings)
    found = match_crops(small_a, descriptors_a, small_b, descriptors_b, settings["surf"]["ratio"], settings["threshold"])
    shown = np.random.default_rng(0).permutation(len(found["matches"]))[:LINES]
    lines = [(*full_a[a].round(1).tolist(), *full_b[b].round(1).tolist(), bool(good))
             for (a, b), good in zip(found["matches"][shown], found["agree"][shown])]
    return {"crop_a": crop_a, "crop_b": crop_b, "matches": len(found["matches"]), "inliers": found["inliers"], "lines": lines}
