"""Compare our SURF (stylematch/surf.py) with SIFT for checking the shortlist (Member 7).

Only the keypoints differ. Both get the same photos, the same annotated boxes, the same 50 candidates
(chosen by the combination of stage 4) and the same ratio test and RANSAC code (stylematch/matching.py).
Settings are chosen on tuning items and reported on validation items. Official test photos are never read.
The rule for the choice is "keypoints alone": how often the right item has the most inliers. The score of the
complete system hardly reacts to the keypoints, so choosing by it would mean choosing by chance.
The ratio of SIFT is chosen by the same rule, otherwise the comparison would favour SURF.
Nothing here changes the search of the app.

Run from the project root (validation needs the files of stage4_evaluate.py):
    python -u scripts/surf_compare.py tune
    python -u scripts/surf_compare.py validate
"""
import csv
import itertools
import json
import sys
import time
from functools import partial
from pathlib import Path

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage4_evaluate import compute
from stage5_robustness import change
from stylematch.bovw import InvertedIndex
from stylematch.crop import crop_garment
from stylematch.data import load_image, load_metadata, load_tuning
from stylematch.features import sift
from stylematch.matching import match_crops
from stylematch.pipeline import STORE, load_gallery, load_model, load_settings
from stylematch.search import both_recalls, combine, make_shortlist, rerank, similarities
from stylematch.surf import surf

print = partial(print, flush=True)
OUT = ROOT / "outputs" / "surf"
SETTINGS = OUT / "settings.json"
JOBS = 4
KS = (1, 5, 10, 20)
TUNING_QUERIES = 300
THRESHOLDS = (3e-5, 1e-4, 3e-4, 1e-3)  # smallest response of a keypoint
RATIOS = (0.7, 0.8, 0.9, 0.95)
WEIGHTS = (0.05, 0.1, 0.2, 0.4)
ANGLES = (0, 15, 45, 90, 180)


def surf_of(record, threshold):
    cv2.setNumThreads(1)  # the other processes already use the other cores
    return surf(crop_garment(load_image(record), record["box"]), load_model()["enlarge"], threshold)


def turned_points(record, angle, threshold):
    """SIFT and SURF of a turned crop."""
    cv2.setNumThreads(1)
    crop, enlarge = change(crop_garment(load_image(record), record["box"]), angle, 1), load_model()["enlarge"]
    return sift(crop, enlarge), surf(crop, enlarge, threshold)


def stronger(found, threshold):
    """Only the SURF keypoints with at least this response (column 4)."""
    points, descriptors = found
    keep = points[:, 4] > threshold
    return points[keep], descriptors[keep]


def inliers_of(query, candidates, ratio, threshold):
    cv2.setNumThreads(1)
    return np.array([match_crops(*query, *c, ratio, threshold)["inliers"] for c in candidates])


def count(pool, queries, gallery, shortlists, ratio, threshold):
    """RANSAC inliers of every query with its candidates. Points are given as (keypoints, descriptors)."""
    return pool(delayed(inliers_of)(q, [gallery[g] for g in s], ratio, threshold) for q, s in zip(queries, shortlists))


def verified(combined, shortlists, inliers, weight):
    return np.array([rerank(c, s, n, weight) for c, s, n in zip(combined, shortlists, inliers)])


def most_inliers(inliers, shortlists, queries, gallery):
    """Keypoints alone: share of queries whose candidate with the most inliers is the same item."""
    return np.mean([n.max() > 0 and gallery[s[n.argmax()]]["item_id"] == q["item_id"]
                    for n, s, q in zip(inliers, shortlists, queries)])


def candidates(q, g):
    """Scores of the combination and the 50 best photos of every query, as in the finished system."""
    model, settings = load_model(), load_settings()
    parts = similarities(q, g, InvertedIndex(g["bovw"]))
    combined = combine(parts, model["scaling"], model["weights"])
    return combined, [make_shortlist(c, w, settings["shortlist"], settings["join"]) for c, w in zip(combined, parts["bovw"])]


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *[[f"{v:.4f}" if isinstance(v, float) else v for v in row] for row in rows]])


def tune():
    start, settings = time.time(), load_settings()
    queries, gallery = load_tuning()
    chosen = np.random.default_rng(42).choice(len(queries), TUNING_QUERIES, replace=False)
    queries = [queries[i] for i in chosen]
    with Parallel(n_jobs=JOBS) as pool:
        q, g = (compute(r, load_model(), pool, keep_sift=True) for r in (queries, gallery))
        combined, shortlists = candidates(q, g)
        points = {"SIFT": [list(zip(d["keypoints"], d["descriptors"])) for d in (q, g)]}
        print(f"candidates ready, {time.time() - start:.0f} s")
        points["SURF"] = [pool(delayed(surf_of)(r, min(THRESHOLDS)) for r in records) for records in (queries, gallery)]
        print(f"SURF ready, {time.time() - start:.0f} s")

        rows, best = [], {}
        for name, threshold, ratio in [("SIFT", None, r) for r in RATIOS] + [("SURF", *s) for s in itertools.product(THRESHOLDS, RATIOS)]:
            few_q, few_g = points[name] if name == "SIFT" else ([stronger(f, threshold) for f in p] for p in points[name])
            inliers = count(pool, few_q, few_g, shortlists, ratio, settings["threshold"])
            alone, scores = float(most_inliers(inliers, shortlists, queries, gallery)), {}
            for weight in WEIGHTS:
                standard, cross, _ = both_recalls(verified(combined, shortlists, inliers, weight), queries, gallery, (1, 10))
                scores[weight] = float((standard[1] + cross[10]) / 2)  # the rule of stages 4 and 5
                rows.append([name, str(threshold or ""), str(ratio), str(weight), alone, float(standard[1]), float(cross[10]), scores[weight]])
            weight = max(scores, key=scores.get)
            if alone > best.get(name, {"alone": -1})["alone"]:
                best[name] = {"alone": alone, "threshold": threshold, "ratio": ratio, "weight": weight}
            print(f"{name}, threshold {threshold}, ratio {ratio}: keypoints alone {alone:.3f}, "
                  f"best score {scores[weight]:.4f}, {time.time() - start:.0f} s")
    write("tuning.csv", ["keypoints", "threshold", "ratio", "weight", "keypoints_alone", "standard_recall_1", "cross_recall_10", "score"], rows)
    SETTINGS.write_text(json.dumps(best, indent=2))
    print("chosen:", SETTINGS.read_text())


def measure_speed(records, chosen, settings):
    """Milliseconds on one processor core: finding the points of a photo, and checking 50 candidates."""
    cv2.setNumThreads(1)
    crops, enlarge, rows = [crop_garment(load_image(r), r["box"]) for r in records[:51]], load_model()["enlarge"], []
    for name, find, ratio in (("SIFT (OpenCV, compiled)", lambda c: sift(c, enlarge), chosen["SIFT"]["ratio"]),
                              ("SURF (ours, Python)", lambda c: surf(c, enlarge, chosen["SURF"]["threshold"]), chosen["SURF"]["ratio"])):
        find(crops[0])
        begin = time.perf_counter()
        points = [find(c) for c in crops]
        middle = time.perf_counter()
        inliers_of(points[0], points[1:], ratio, settings["threshold"])
        rows.append([name, round(1000 * (middle - begin) / len(crops)), round(1000 * (time.perf_counter() - middle)),
                     int(np.median([len(p) for p, _ in points])), points[0][1].shape[1]])
    return rows


def validate():
    start, settings, chosen = time.time(), load_settings(), json.loads(SETTINGS.read_text())
    q, g = load_gallery("val_query"), load_gallery("val_gallery")
    queries, gallery = load_metadata("val_query"), load_metadata("val_gallery")
    for stored, records in ((q, queries), (g, gallery)):
        assert [r["path"] for r in stored["records"]] == [r["path"] for r in records], "stored features of other photos"
    combined, shortlists = candidates(q, g)
    sift_q, sift_g = (list(zip(d["keypoints"], d["descriptors"])) for d in (q, g))

    with Parallel(n_jobs=JOBS) as pool:
        surf_q, surf_g = (pool(delayed(surf_of)(r, chosen["SURF"]["threshold"]) for r in records) for records in (queries, gallery))
        joblib.dump({"query": surf_q, "gallery": surf_g, "settings": chosen["SURF"]}, STORE / "surf_validation.joblib")
        print(f"SURF ready, {time.time() - start:.0f} s")
        methods = {"SIFT + RANSAC (finished system)": (sift_q, sift_g, settings), "SIFT + RANSAC": (sift_q, sift_g, chosen["SIFT"]),
                   "SURF + RANSAC": (surf_q, surf_g, chosen["SURF"])}
        systems, alone = {"no keypoint check": combined}, []
        for name, (a, b, s) in methods.items():
            inliers = count(pool, a, b, shortlists, s["ratio"], settings["threshold"])
            systems[name] = verified(combined, shortlists, inliers, s["weight"])
            alone.append([name, len(queries), float(most_inliers(inliers, shortlists, queries, gallery)),
                          float(np.mean([n.max() > 0 for n in inliers]))])
            print(f"{name} counted, {time.time() - start:.0f} s")

        rows = []
        for name, scores in systems.items():
            standard, cross, used = both_recalls(scores, queries, gallery, KS)
            rows.append([name, "standard", len(queries), *(float(standard[k]) for k in KS)])
            rows.append([name, "cross-variant", used, *(float(cross[k]) for k in KS)])

        # Turned queries: the candidates stay those of the upright photo, so only the keypoints are tested.
        some = np.random.default_rng(42).choice(len(queries), 200, replace=False)  # the same 200 as in stages 5 and 6
        lists, turned = [shortlists[i] for i in some], []
        for angle in ANGLES:
            points = pool(delayed(turned_points)(queries[i], angle, chosen["SURF"]["threshold"]) for i in some)
            for name, mine, theirs, ratio in (("SIFT", [p[0] for p in points], sift_g, chosen["SIFT"]["ratio"]),
                                              ("SURF", [p[1] for p in points], surf_g, chosen["SURF"]["ratio"])):
                inliers = count(pool, mine, theirs, lists, ratio, settings["threshold"])
                turned.append([angle, name, float(most_inliers(inliers, lists, [queries[i] for i in some], gallery))])
            print(f"turned by {angle}, {time.time() - start:.0f} s")

    write("results.csv", ["system", "metric", "queries", *(f"recall_{k}" for k in KS)], rows)
    write("keypoints_alone.csv", ["system", "queries", "right_item_has_most_inliers", "queries_with_any_inliers"], alone)
    write("rotation.csv", ["degrees", "keypoints", "right_item_has_most_inliers"], turned)
    write("speed.csv", ["keypoints", "ms_per_photo", "ms_for_50_candidates", "median_points", "numbers_per_point"],
          measure_speed(gallery, chosen, settings))
    for name in ("results.csv", "keypoints_alone.csv", "rotation.csv", "speed.csv"):
        print(f"\n{name}\n{(OUT / name).read_text()}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"tune": tune, "validate": validate}[sys.argv[1]]()
